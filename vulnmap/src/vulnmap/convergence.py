"""
VulnMap: Polygenic Convergence Bias & Similarity Decomposition
===============================================================

Phase 5d of the VulnMap pipeline (novel methodological contribution).

Problem
-------
Imaging-transcriptomic studies summarise a disorder's GWAS gene set as a
regional map (mean z-scored AHBA expression of the set's genes) and then
compare these maps across disorders. Large, polygenic gene sets average over
hundreds of genes, so their maps converge towards the brain's dominant
transcriptional gradient (the first principal component of AHBA expression,
the sensorimotor-association axis). Two *unrelated* large gene sets will
therefore produce highly correlated maps. We call this **polygenic
convergence bias**: cross-disorder similarity inflated by gene-set size,
independent of disorder biology.

Contribution
------------
1. ``convergence_curve``: quantifies, for random gene sets of size k, how
   strongly their maps align with the AHBA gradient and with each other.
2. ``decompose_pair_similarity``: decomposes an observed disorder-pair map
   correlation r_obs into
     * r_shared   - similarity expected from the genes the two sets share
                    (random sets with the same sizes and the same overlap),
     * r_generic  - similarity expected from size alone (disjoint random sets
                    of the same sizes), and
     * r_excess   - r_obs minus the overlap-preserving null mean, i.e. the
                    disorder-specific similarity the data actually support,
   with an empirical p-value for r_excess.
3. A **gradient-matched null**: random genes are drawn from the same strata of
   gene-level PC1 loading as the real set, so the null reproduces the set's
   gradient bias. This is the strictest test of shared biology.
4. ``gradient_partial_similarity``: map similarity after regressing the
   top-k AHBA gradients out of every map.

All functions are deterministic given ``seed`` and operate on the real
regions x genes AHBA matrix; nothing is simulated.
"""

from __future__ import annotations

from itertools import combinations
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from vulnmap.enrichment import bh_fdr
from vulnmap.utils import ensure_dir, get_project_root, load_disorders, logger


# =============================================================================
# Expression preparation
# =============================================================================

def zscore_genes(expression_df: pd.DataFrame) -> pd.DataFrame:
    """Z-score each gene across regions (the same transform used for scores)."""
    x = expression_df.astype(np.float64)
    mu = x.mean(axis=0)
    sd = x.std(axis=0, ddof=0).replace(0, 1.0).fillna(1.0)
    return ((x - mu) / sd).fillna(0.0)


def expression_gradients(
    expression_df: pd.DataFrame, n_components: int = 3
) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """
    Principal transcriptional gradients of the AHBA matrix.

    Returns
    -------
    region_scores : DataFrame (regions x PCs)
    gene_loadings : DataFrame (genes x PCs)
    explained_variance_ratio : array (n_components,)
    """
    z = zscore_genes(expression_df)
    u, s, vt = np.linalg.svd(z.values, full_matrices=False)
    var = s ** 2 / np.sum(s ** 2)
    cols = [f"PC{i + 1}" for i in range(n_components)]
    region_scores = pd.DataFrame(u[:, :n_components] * s[:n_components], index=z.index, columns=cols)
    gene_loadings = pd.DataFrame(vt[:n_components].T, index=z.columns, columns=cols)
    # Fix sign so PC1 correlates positively with the mean map of all genes
    mean_map = z.mean(axis=1).values
    for c in cols:
        if np.corrcoef(region_scores[c].values, mean_map)[0, 1] < 0 and c == "PC1":
            region_scores[c] *= -1
            gene_loadings[c] *= -1
    return region_scores, gene_loadings, var[:n_components]


def _set_map(z: np.ndarray, idx: np.ndarray) -> np.ndarray:
    return z[:, idx].mean(axis=1)


def _corr_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Row-wise Pearson r between two (n, regions) arrays."""
    a = a - a.mean(axis=1, keepdims=True)
    b = b - b.mean(axis=1, keepdims=True)
    num = np.sum(a * b, axis=1)
    den = np.sqrt(np.sum(a * a, axis=1) * np.sum(b * b, axis=1))
    den[den == 0] = np.nan
    return num / den


# =============================================================================
# Random gene-set sampling (naive and gradient-matched)
# =============================================================================

class GeneSampler:
    """
    Samples random gene index sets from the AHBA gene universe.

    mode='naive'    : uniform over all genes.
    mode='gradient' : stratified by deciles of |PC1 loading| so that each
                      random set reproduces the gradient-loading profile of
                      the template set it is matched to.
    """

    def __init__(
        self,
        genes: Sequence[str],
        pc1_loading: Optional[pd.Series] = None,
        n_bins: int = 10,
        seed: int = 42,
    ):
        self.genes = np.asarray(genes)
        self.n = len(self.genes)
        self.pos = {g: i for i, g in enumerate(self.genes)}
        self.rng = np.random.default_rng(seed)
        self.bins = None
        if pc1_loading is not None:
            load = pc1_loading.reindex(self.genes).fillna(0.0).values
            # Signed loading deciles: captures direction and strength of gradient
            edges = np.quantile(load, np.linspace(0, 1, n_bins + 1))
            self.bins = np.clip(np.searchsorted(edges, load, side="right") - 1, 0, n_bins - 1)
            self.bin_members = [np.where(self.bins == b)[0] for b in range(n_bins)]

    def indices(self, gene_set: Sequence[str]) -> np.ndarray:
        return np.array([self.pos[g] for g in gene_set if g in self.pos], dtype=np.int64)

    def sample(
        self,
        template_idx: np.ndarray,
        n_draws: int,
        mode: str = "naive",
        exclude: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Draw ``n_draws`` random sets of the same size as ``template_idx``.

        Returns an (n_draws, k) integer array. ``exclude`` genes are never drawn.
        """
        k = len(template_idx)
        out = np.empty((n_draws, k), dtype=np.int64)
        if k == 0:
            return out
        excl = np.zeros(self.n, dtype=bool)
        if exclude is not None and len(exclude):
            excl[exclude] = True

        if mode == "naive" or self.bins is None:
            pool = np.where(~excl)[0]
            for i in range(n_draws):
                out[i] = self.rng.choice(pool, size=k, replace=False)
            return out

        # gradient-matched: same number of genes from each loading stratum
        counts = np.bincount(self.bins[template_idx], minlength=len(self.bin_members))
        pools = [m[~excl[m]] for m in self.bin_members]
        for i in range(n_draws):
            parts = []
            for b, c in enumerate(counts):
                if c == 0:
                    continue
                pool = pools[b]
                parts.append(self.rng.choice(pool, size=min(c, len(pool)), replace=False))
            draw = np.concatenate(parts)
            if len(draw) < k:  # tiny strata: top up uniformly
                rest = np.setdiff1d(np.where(~excl)[0], draw)
                draw = np.concatenate([draw, self.rng.choice(rest, size=k - len(draw), replace=False)])
            out[i] = draw
        return out


# =============================================================================
# 1. Convergence curve
# =============================================================================

def convergence_curve(
    expression_df: pd.DataFrame,
    sizes: Sequence[int] = (5, 10, 20, 50, 100, 200, 400, 800),
    n_draws: int = 500,
    seed: int = 42,
) -> pd.DataFrame:
    """
    For random gene sets of size k, measure (a) |r| between the set map and
    the AHBA PC1 gradient and (b) r between the maps of two disjoint random
    sets of size k.

    Returns
    -------
    DataFrame with columns: k, r_pc1_mean, r_pc1_sd, r_pair_mean, r_pair_sd,
    r_pair_q05, r_pair_q95.
    """
    z = zscore_genes(expression_df)
    zv = z.values
    pcs, _, _ = expression_gradients(expression_df, 1)
    pc1 = pcs["PC1"].values[None, :]
    rng = np.random.default_rng(seed)
    n_genes = zv.shape[1]
    rows = []
    for k in sizes:
        if 2 * k > n_genes:
            continue
        maps_a = np.empty((n_draws, zv.shape[0]))
        maps_b = np.empty_like(maps_a)
        for i in range(n_draws):
            idx = rng.choice(n_genes, size=2 * k, replace=False)
            maps_a[i] = zv[:, idx[:k]].mean(axis=1)
            maps_b[i] = zv[:, idx[k:]].mean(axis=1)
        r_pc1 = np.abs(_corr_rows(maps_a, np.repeat(pc1, n_draws, axis=0)))
        r_pair = _corr_rows(maps_a, maps_b)
        rows.append({
            "k": k,
            "r_pc1_mean": float(np.nanmean(r_pc1)),
            "r_pc1_sd": float(np.nanstd(r_pc1)),
            "r_pair_mean": float(np.nanmean(r_pair)),
            "r_pair_sd": float(np.nanstd(r_pair)),
            "r_pair_q05": float(np.nanquantile(r_pair, 0.05)),
            "r_pair_q95": float(np.nanquantile(r_pair, 0.95)),
        })
    return pd.DataFrame(rows)


# =============================================================================
# 2. Pairwise similarity decomposition
# =============================================================================

def decompose_pair_similarity(
    z: np.ndarray,
    idx_a: np.ndarray,
    idx_b: np.ndarray,
    sampler: GeneSampler,
    n_draws: int = 1000,
    mode: str = "naive",
) -> Dict[str, float]:
    """
    Decompose the map correlation between two gene sets.

    Null 1 (generic):  two *disjoint* random sets with sizes |A|, |B|.
    Null 2 (overlap):  random sets with sizes |A|, |B| that share exactly
                       |A n B| genes (the shared genes are themselves random).
    r_excess = r_obs - mean(Null 2); p_excess is one-sided (r_null >= r_obs).
    """
    map_a = _set_map(z, idx_a)
    map_b = _set_map(z, idx_b)
    r_obs = float(np.corrcoef(map_a, map_b)[0, 1])

    shared = np.intersect1d(idx_a, idx_b)
    only_a = np.setdiff1d(idx_a, shared)
    only_b = np.setdiff1d(idx_b, shared)
    r_disjoint = float(np.corrcoef(_set_map(z, only_a), _set_map(z, only_b))[0, 1]) \
        if len(only_a) and len(only_b) else np.nan

    # Null 1: disjoint random sets matched to A and B
    ra = sampler.sample(idx_a, n_draws, mode=mode)
    r_generic = np.empty(n_draws)
    for i in range(n_draws):
        rb = sampler.sample(idx_b, 1, mode=mode, exclude=ra[i])[0]
        r_generic[i] = np.corrcoef(z[:, ra[i]].mean(1), z[:, rb].mean(1))[0, 1]

    # Null 2: overlap-preserving random sets
    r_overlap = np.empty(n_draws)
    if len(shared):
        rs = sampler.sample(shared, n_draws, mode=mode)
        for i in range(n_draws):
            ra_only = sampler.sample(only_a, 1, mode=mode, exclude=rs[i])[0] if len(only_a) else np.array([], int)
            excl = np.concatenate([rs[i], ra_only])
            rb_only = sampler.sample(only_b, 1, mode=mode, exclude=excl)[0] if len(only_b) else np.array([], int)
            a_i = np.concatenate([rs[i], ra_only])
            b_i = np.concatenate([rs[i], rb_only])
            r_overlap[i] = np.corrcoef(z[:, a_i].mean(1), z[:, b_i].mean(1))[0, 1]
    else:
        r_overlap = r_generic.copy()

    null_mean = float(np.nanmean(r_overlap))
    null_sd = float(np.nanstd(r_overlap))
    p_excess = float((np.sum(r_overlap >= r_obs) + 1) / (n_draws + 1))
    return {
        "k_a": int(len(idx_a)),
        "k_b": int(len(idx_b)),
        "n_shared": int(len(shared)),
        "jaccard": float(len(shared) / len(np.union1d(idx_a, idx_b))) if len(idx_a) + len(idx_b) else np.nan,
        "r_obs": r_obs,
        "r_disjoint_genes": r_disjoint,
        "r_null_generic": float(np.nanmean(r_generic)),
        "r_null_overlap": null_mean,
        "r_null_overlap_sd": null_sd,
        "r_excess": r_obs - null_mean,
        "z_excess": (r_obs - null_mean) / null_sd if null_sd > 0 else np.nan,
        "p_excess": p_excess,
    }


def gradient_partial_similarity(
    maps: pd.DataFrame, gradients: pd.DataFrame
) -> pd.DataFrame:
    """
    Correlation between disorder maps after regressing the given AHBA
    gradients (regions x PCs) out of every map.
    """
    g = gradients.loc[maps.columns].values
    X = np.column_stack([np.ones(len(g)), g])
    beta, *_ = np.linalg.lstsq(X, maps.values.T, rcond=None)
    resid = maps.values.T - X @ beta
    r = np.corrcoef(resid.T)
    return pd.DataFrame(r, index=maps.index, columns=maps.index)


def evaluate_joint_overlap(
    expression: pd.DataFrame,
    genesets: Dict[str, List[str]],
    categories: Dict[str, str],
    n_draws: int = 5000,
    seed: int = 42,
    min_genes: int = 10,
) -> Dict[str, float]:
    """Compare the H3 contrast on mean expression maps with a joint gene-label null.

    Relabel whole rows of the gene-by-disorder membership matrix together.
    This preserves every gene-set size and all shared-gene counts, including
    overlaps involving more than two disorders.
    """
    z = zscore_genes(expression.dropna(axis=1, how="all"))
    names = sorted(genesets)
    membership = np.column_stack([z.columns.isin(genesets[name]) for name in names])
    keep = membership.sum(axis=0) >= min_genes
    groups = np.array([categories.get(name, "other") for name in names])[keep]
    membership = membership[:, keep]
    psychiatric = np.flatnonzero(groups == "psychiatric")
    neurodegenerative = np.flatnonzero(groups == "neurodegenerative")
    if len(psychiatric) < 2 or not len(neurodegenerative) or n_draws < 1:
        raise ValueError("The joint test needs two psychiatric sets, one neurodegenerative set and at least one draw.")

    observed_genes = np.flatnonzero(membership.any(axis=1))
    weights = membership[observed_genes].T.astype(float)
    weights /= weights.sum(axis=1, keepdims=True)
    weights = csr_matrix(weights)
    expression_by_gene = np.ascontiguousarray(z.to_numpy().T)
    within = np.triu_indices(len(psychiatric), k=1)

    def means(gene_indices: np.ndarray) -> Tuple[float, float]:
        corr = np.corrcoef(weights @ expression_by_gene[gene_indices])
        mean_within = corr[np.ix_(psychiatric, psychiatric)][within].mean()
        mean_between = corr[np.ix_(psychiatric, neurodegenerative)].mean()
        return float(mean_within), float(mean_between)

    mean_within, mean_between = means(observed_genes)
    delta = mean_within - mean_between
    rng = np.random.default_rng(seed)
    null = np.array([
        means(rng.choice(len(z.columns), size=len(observed_genes), replace=False))
        for _ in range(n_draws)
    ])
    null_delta = null[:, 0] - null[:, 1]
    if not np.isfinite(delta) or not np.isfinite(null_delta).all():
        raise ValueError("The joint test encountered a constant gene-set expression map.")
    q05, q95 = np.quantile(null_delta, [0.05, 0.95])
    return {
        "n_regions": len(z),
        "n_background_genes": len(z.columns),
        "n_psychiatric": len(psychiatric),
        "n_neurodegenerative": len(neurodegenerative),
        "mean_within_psychiatric": mean_within,
        "mean_psych_vs_neuro": mean_between,
        "delta_obs": delta,
        "null_mean": float(null_delta.mean()),
        "null_q05": float(q05),
        "null_q95": float(q95),
        "p_value": float((1 + np.count_nonzero(null_delta >= delta)) / (1 + n_draws)),
        "n_draws": n_draws,
    }


def run_joint_overlap(
    expression: pd.DataFrame,
    genesets: Dict[str, List[str]],
    donors: Dict[str, pd.DataFrame],
    n_draws: int,
    seed: int,
    mirrored: bool = True,
) -> pd.DataFrame:
    """Release the group contrast and left-cortex/donor sensitivity checks."""
    categories = {
        name: cfg.get("category", "other").lower()
        for name, cfg in load_disorders()["disorders"].items()
    }
    datasets = {"group_all_regions": expression} if mirrored else {}
    datasets["group_left_cortex"] = expression.loc[expression.index.str.startswith("lh_")].dropna(axis=0, how="all")
    for name, donor in donors.items():
        left = donor.loc[donor.index.str.startswith("lh_")].dropna(axis=0, how="all")
        if not left.empty:
            datasets[f"{name}_left_cortex"] = left
    return pd.DataFrame([
        {"sample": name, "hemisphere_mirroring": "bidirectional" if mirrored else "none",
         **evaluate_joint_overlap(matrix, genesets, categories, n_draws=n_draws, seed=seed)}
        for name, matrix in datasets.items()
    ])


# =============================================================================
# Pipeline
# =============================================================================

def run_convergence_analysis(
    expression_df: Optional[pd.DataFrame] = None,
    genesets: Optional[Dict[str, List[str]]] = None,
    geneset_def: str = "catalog_5e8",
    min_genes: int = 10,
    n_draws: int = 1000,
    n_gradients: int = 3,
    seed: int = 42,
    output_dir: Optional[Union[str, Path]] = None,
) -> Dict[str, pd.DataFrame]:
    """
    Run the full polygenic-convergence analysis on real AHBA data.

    Outputs (data/processed/):
      convergence_curve.csv, convergence_gradient_alignment.csv,
      convergence_pairs.csv, convergence_partial_similarity.csv
    """
    from vulnmap.utils import load_cached_dataframe, load_cached_json

    root = get_project_root()
    if expression_df is None:
        expression_df = load_cached_dataframe(root / "data" / "interim", "expression_desikan_killiany")
        if expression_df is None:
            raise FileNotFoundError("AHBA expression matrix not cached. Run `make expression` first.")
    if genesets is None:
        raw = load_cached_json(root / "data" / "interim", "harmonized_genesets") or {}
        genesets = {
            k.split("__", 1)[0]: v for k, v in raw.items()
            if k.endswith("__" + geneset_def)
        }
    if output_dir is None:
        output_dir = root / "data" / "processed"
    output_dir = ensure_dir(Path(output_dir))

    expression_df = expression_df.dropna(axis=1, how="all")
    z = zscore_genes(expression_df)
    zv = z.values
    pcs, loadings, evr = expression_gradients(expression_df, n_gradients)
    logger.info(f"AHBA gradients: variance explained {np.round(evr, 3).tolist()}")

    naive = GeneSampler(z.columns, seed=seed)
    matched = GeneSampler(z.columns, pc1_loading=loadings["PC1"], seed=seed + 1)

    sets = {d: naive.indices(g) for d, g in genesets.items()}
    sets = {d: i for d, i in sets.items() if len(i) >= min_genes}
    logger.info(f"Convergence analysis on {len(sets)} gene sets ({geneset_def}).")

    # Disorder maps and their alignment with gradients
    maps = pd.DataFrame({d: _set_map(zv, i) for d, i in sets.items()}, index=z.index).T
    align_rows = []
    for d, i in sets.items():
        row = {"disorder": d, "n_genes": len(i)}
        for c in pcs.columns:
            row[f"r_{c}"] = float(np.corrcoef(maps.loc[d].values, pcs[c].values)[0, 1])
        # Expected |r_PC1| for random sets of this size (naive)
        rand = naive.sample(i, 200)
        rr = [abs(np.corrcoef(zv[:, s].mean(1), pcs["PC1"].values)[0, 1]) for s in rand]
        row["r_PC1_null_mean"] = float(np.mean(rr))
        row["mean_abs_pc1_loading"] = float(np.abs(loadings["PC1"].values[i]).mean())
        row["mean_abs_pc1_loading_genome"] = float(np.abs(loadings["PC1"].values).mean())
        align_rows.append(row)
    align_df = pd.DataFrame(align_rows).sort_values("n_genes", ascending=False)

    # Convergence curve
    curve = convergence_curve(expression_df, n_draws=min(n_draws, 500), seed=seed)

    # Pairwise decomposition (naive and gradient-matched nulls)
    pair_rows = []
    for a, b in combinations(sorted(sets), 2):
        for mode, sampler in [("naive", naive), ("gradient_matched", matched)]:
            res = decompose_pair_similarity(zv, sets[a], sets[b], sampler, n_draws=n_draws, mode=mode)
            pair_rows.append({"disorder_a": a, "disorder_b": b, "null": mode, **res})
    pairs = pd.DataFrame(pair_rows)
    for mode in pairs["null"].unique():
        m = pairs["null"] == mode
        pairs.loc[m, "p_excess_fdr"] = bh_fdr(pairs.loc[m, "p_excess"].values)

    partial = gradient_partial_similarity(maps, pcs)

    curve.to_csv(output_dir / "convergence_curve.csv", index=False)
    align_df.to_csv(output_dir / "convergence_gradient_alignment.csv", index=False)
    pairs.to_csv(output_dir / "convergence_pairs.csv", index=False)
    partial.to_csv(output_dir / "convergence_partial_similarity.csv")
    maps.to_csv(output_dir / "convergence_raw_maps.csv")
    pd.DataFrame({"pc": pcs.columns, "variance_explained": evr}).to_csv(
        output_dir / "ahba_gradients_variance.csv", index=False
    )
    pcs.to_csv(output_dir / "ahba_gradients_regions.csv")
    logger.info(f"[OK] Convergence analysis saved to {output_dir}")

    return {
        "curve": curve,
        "alignment": align_df,
        "pairs": pairs,
        "partial_similarity": partial,
        "maps": maps,
    }


def convergence_summary(results: Dict[str, pd.DataFrame]) -> Dict[str, float]:
    """Headline numbers for the paper / hypothesis table."""
    pairs = results["pairs"]
    out = {}
    for mode in pairs["null"].unique():
        p = pairs[pairs["null"] == mode]
        out[f"{mode}_mean_r_obs"] = float(p["r_obs"].mean())
        out[f"{mode}_mean_r_null"] = float(p["r_null_overlap"].mean())
        out[f"{mode}_mean_r_excess"] = float(p["r_excess"].mean())
        out[f"{mode}_n_pairs"] = int(len(p))
        out[f"{mode}_n_sig_fdr"] = int((p["p_excess_fdr"] < 0.05).sum())
        out[f"{mode}_frac_explained"] = float(
            np.clip(p["r_null_overlap"], 0, None).sum() / np.clip(p["r_obs"], 1e-9, None).sum()
        )
    return out
