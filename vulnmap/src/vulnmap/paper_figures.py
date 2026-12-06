"""
VulnMap: figures for the new contributions (Figures 6 and 7).

Figure 6 - Polygenic convergence bias
  A  Random-gene-set map similarity vs set size (mean and 90% band), with the
     alignment of random maps to the AHBA principal gradient.
  B  Each disorder's |r| with AHBA PC1 vs its gene-set size.
  C  Observed cross-disorder map similarity vs the overlap- and size-matched
     null expectation (points above the diagonal = excess shared biology).
  D  Similarity matrix before / after removing the convergence expectation.

Figure 7 - Individual MRI profiling (proof of concept)
  A  Similarity to the ENIGMA epilepsy signature, patients vs controls.
  B  Rank of the epilepsy signature among 8 disorders per subject.

All panels read files written by the real pipeline; nothing is simulated.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from vulnmap.utils import ensure_dir, get_project_root, logger

# Validated categorical slots 1-3 (dataviz reference palette, light mode)
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def _style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9,
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "axes.titleweight": "bold",
        "axes.titlesize": 10, "axes.titlelocation": "left",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "xtick.color": INK2, "ytick.color": INK2, "legend.frameon": False,
        "savefig.dpi": 300, "savefig.bbox": "tight",
    })


def _save(fig, name: str, out: Path) -> Dict[str, Path]:
    paths = {}
    for ext in ("png", "svg"):
        p = out / f"{name}.{ext}"
        fig.savefig(p)
        paths[ext] = p
    plt.close(fig)
    logger.info(f"Saved {name}")
    return paths


def _pretty(s: str) -> str:
    return s.replace("_", " ").replace("disorder", "dis.").replace("major depressive dis.", "MDD") \
        .replace("parkinsons disease", "Parkinson's").replace("alzheimers disease", "Alzheimer's")


def plot_convergence(proc: Path, out: Path) -> Optional[Dict[str, Path]]:
    files = ["convergence_curve.csv", "convergence_gradient_alignment.csv", "convergence_pairs.csv"]
    if not all((proc / f).exists() for f in files):
        logger.warning("Convergence outputs missing; skipping Figure 6.")
        return None
    curve = pd.read_csv(proc / files[0])
    align = pd.read_csv(proc / files[1])
    pairs = pd.read_csv(proc / files[2])

    fig, ax = plt.subplots(2, 2, figsize=(11, 8.5))

    # A: convergence curve
    a = ax[0, 0]
    a.fill_between(curve["k"], curve["r_pair_q05"], curve["r_pair_q95"], color=BLUE, alpha=0.15, lw=0)
    a.plot(curve["k"], curve["r_pair_mean"], color=BLUE, lw=2, marker="o", ms=4,
           label="r between two disjoint random sets")
    a.plot(curve["k"], curve["r_pc1_mean"], color=ORANGE, lw=2, marker="s", ms=4,
           label="|r| of random-set map with AHBA PC1")
    a.set_xscale("log")
    a.set_ylim(-0.05, 1.02)
    a.set_xlabel("Gene-set size k (log scale)")
    a.set_ylabel("Correlation")
    a.set_title("A. Random gene sets converge as k grows")
    a.legend(loc="lower right", fontsize=8)

    # B: disorder alignment with PC1 vs size
    b = ax[0, 1]
    b.scatter(align["n_genes"], align["r_PC1"].abs(), s=36, color=BLUE, edgecolor="white", lw=1.5,
              zorder=3, label="Disorder GWAS set")
    b.plot(curve["k"], curve["r_pc1_mean"], color=ORANGE, lw=1.5, ls="--", label="Random-set expectation")
    for _, r in align.nlargest(4, "n_genes").iterrows():
        b.annotate(_pretty(r["disorder"]), (r["n_genes"], abs(r["r_PC1"])), fontsize=7, color=INK2,
                   xytext=(4, -10), textcoords="offset points")
    b.set_xscale("log")
    b.set_ylim(-0.05, 1.02)
    b.set_xlabel("Harmonised GWAS genes (log scale)")
    b.set_ylabel("|r| with AHBA PC1")
    b.set_title("B. GWAS sets align with PC1 more than random sets")
    b.legend(loc="lower right", fontsize=8)

    # C: observed vs null expectation
    c = ax[1, 0]
    nv = pairs[pairs["null"] == "naive"]
    gm = pairs[pairs["null"] == "gradient_matched"]
    lim = [min(-0.2, pairs[["r_obs", "r_null_overlap"]].min().min() - 0.05), 1.02]
    c.plot(lim, lim, color=INK2, lw=1, ls=":")
    c.scatter(nv["r_null_overlap"], nv["r_obs"], s=24, color=BLUE, edgecolor="white", lw=1.2,
              label="Size + overlap matched null", zorder=3)
    c.scatter(gm["r_null_overlap"], gm["r_obs"], s=24, color=ORANGE, marker="D", edgecolor="white",
              lw=1.2, label="+ gradient-matched null", zorder=3)
    sig = gm[gm["p_excess_fdr"] < 0.05]
    c.scatter(sig["r_null_overlap"], sig["r_obs"], s=70, facecolor="none", edgecolor=INK, lw=1,
              label="Excess similarity, FDR < 0.05", zorder=4)
    c.set_xlim(lim)
    c.set_ylim(lim)
    c.set_xlabel("Expected similarity under null (r)")
    c.set_ylabel("Observed cross-disorder similarity (r)")
    c.set_title("C. Most similarity is expected by chance")
    c.legend(loc="upper left", fontsize=8)

    # D: excess similarity matrix (gradient-matched)
    d = ax[1, 1]
    dis = sorted(set(gm["disorder_a"]) | set(gm["disorder_b"]))
    m = pd.DataFrame(np.nan, index=dis, columns=dis)
    for _, r in gm.iterrows():
        m.loc[r["disorder_a"], r["disorder_b"]] = r["r_obs"]          # upper: observed
        m.loc[r["disorder_b"], r["disorder_a"]] = r["r_excess"]       # lower: excess
    im = d.imshow(m.values.astype(float), cmap="RdBu_r", vmin=-1, vmax=1)
    d.set_xticks(range(len(dis)))
    d.set_yticks(range(len(dis)))
    d.set_xticklabels([_pretty(x) for x in dis], rotation=60, ha="right", fontsize=7)
    d.set_yticklabels([_pretty(x) for x in dis], fontsize=7)
    d.grid(False)
    d.set_title("D. Observed r (upper) vs excess r (lower)")
    fig.colorbar(im, ax=d, fraction=0.046, pad=0.04, label="Correlation")

    fig.tight_layout()
    return _save(fig, "fig6_polygenic_convergence", out)


def plot_individual(proc: Path, out: Path) -> Optional[Dict[str, Path]]:
    f = proc / "individual_validation_enigma_example.csv"
    if not f.exists():
        logger.warning("Individual validation missing; skipping Figure 7.")
        return None
    v = pd.read_csv(f)
    from vulnmap.individual import auc

    fig, ax = plt.subplots(1, 2, figsize=(9, 3.8))
    groups = [("Controls", v[v.Dx == 0], BLUE), ("TLE patients", v[v.Dx == 1], ORANGE)]
    rng = np.random.default_rng(0)  # horizontal jitter for display only
    for i, (lab, g, col) in enumerate(groups):
        x = i + rng.uniform(-0.12, 0.12, len(g))
        ax[0].scatter(x, g["r_epilepsy"], s=40, color=col, edgecolor="white", lw=1.5, zorder=3)
        ax[0].hlines(g["r_epilepsy"].median(), i - 0.25, i + 0.25, color=INK, lw=2)
    ax[0].set_xticks([0, 1])
    ax[0].set_xticklabels([g[0] for g in groups])
    ax[0].set_xlim(-0.6, 1.6)
    ax[0].axhline(0, color=INK2, lw=0.8)
    ax[0].set_ylabel("r with ENIGMA epilepsy signature")
    ax[0].set_title(f"A. Signature similarity (AUC = {auc(v['r_epilepsy'].values, v['Dx'].values):.2f})")

    ranks = np.arange(1, 9)
    w = 0.38
    for i, (lab, g, col) in enumerate(groups):
        cnt = g["rank_target"].value_counts().reindex(ranks, fill_value=0)
        ax[1].bar(ranks + (i - 0.5) * w, cnt.values, width=w - 0.04, color=col, label=lab)
    ax[1].set_xticks(ranks)
    ax[1].set_xlabel("Rank of epilepsy among 8 disorder signatures (1 = best match)")
    ax[1].set_ylabel("Subjects")
    ax[1].set_title("B. Where the true signature ranks")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    return _save(fig, "fig7_individual_validation", out)


def make_paper_figures(output_dir: Optional[Path] = None) -> Dict[str, Optional[Dict[str, Path]]]:
    _style()
    root = get_project_root()
    proc = root / "data" / "processed"
    out = ensure_dir(Path(output_dir) if output_dir else root / "reports" / "figures")
    return {"fig6": plot_convergence(proc, out), "fig7": plot_individual(proc, out)}
