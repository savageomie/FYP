"""
Run the complete VulnMap analysis on REAL data, end to end.

    python scripts/run_pipeline.py            # FAST mode (params.yaml)
    python scripts/run_pipeline.py --full     # FULL mode (10,000 permutations)
    python scripts/run_pipeline.py --from damage   # resume from a phase

Phases: expression-check -> enrichment -> damage -> celltypes -> crossdisorder
        -> robustness -> convergence -> individual-validation -> figures -> report

Every phase reads real cached inputs; any missing input raises an error
rather than falling back to simulated data. A machine-readable summary of
all headline statistics is written to data/processed/results_summary.json.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

import numpy as np
import pandas as pd

from vulnmap.utils import (
    cache_dataframe,
    get_n_perm,
    load_cached_dataframe,
    load_cached_json,
    load_disorders,
    load_params,
    logger,
    set_global_seed,
)

PHASES = [
    "expression", "enrichment", "damage", "celltypes", "crossdisorder",
    "robustness", "convergence", "individual", "figures", "report",
]
INTERIM = ROOT / "data" / "interim"
PROC = ROOT / "data" / "processed"
SUMMARY_FILE = PROC / "results_summary.json"


def _load_summary() -> dict:
    return json.loads(SUMMARY_FILE.read_text()) if SUMMARY_FILE.exists() else {}


def _save_summary(summary: dict) -> None:
    SUMMARY_FILE.write_text(json.dumps(summary, indent=2, default=float))


def phase_expression(params, summary):
    """Verify the cached AHBA matrix and make sure regions are NAMED by atlas ID."""
    import abagen
    from vulnmap.damage import DK_ALL_REGIONS
    from vulnmap.expression import apply_dk_region_names

    info = pd.read_csv(abagen.fetch_desikan_killiany()["info"])
    base = "expression_desikan_killiany"
    expr = load_cached_dataframe(INTERIM, base)
    if expr is None:
        raise FileNotFoundError("Run `make expression` first.")
    names = [base] + [f"{base}_donor_{i}" for i in range(6)]
    for n in names:
        df = load_cached_dataframe(INTERIM, n)
        if df is not None and not isinstance(df.index[0], str):
            cache_dataframe(apply_dk_region_names(df, info), INTERIM, n)
            logger.info(f"Renamed {n} rows by atlas label ID.")
    cov = load_cached_dataframe(INTERIM, f"{base}_coverage")
    if cov is not None and not isinstance(cov.index[0], str):
        cache_dataframe(apply_dk_region_names(cov, info), INTERIM, f"{base}_coverage")
    expr = load_cached_dataframe(INTERIM, base)
    assert list(expr.index) == DK_ALL_REGIONS, "Region order/naming mismatch"
    summary["expression"] = {
        "n_regions": int(expr.shape[0]),
        "n_genes": int(expr.shape[1]),
        "n_donors": sum(load_cached_dataframe(INTERIM, f"{base}_donor_{i}") is not None for i in range(6)),
    }


def phase_enrichment(params, summary):
    from vulnmap.enrichment import run_enrichment_pipeline

    res = run_enrichment_pipeline(params=params)
    # Correct shrinkage summary (counts are FDR-significant regions)
    rows = []
    for (gdef, null), g in res.groupby(["geneset_def", "null_model"]):
        rows.append({
            "geneset_def": gdef, "null_model": null,
            "n_sig_fdr": int(g["significant_fdr"].sum()),
            "n_sig_fwe": int(g["significant_fwe"].sum()),
            "n_disorders_with_sig": int(g.groupby("disorder")["significant_fdr"].any().sum()),
            "n_tests": int(len(g)),
        })
    shrink = pd.DataFrame(rows)
    shrink.to_csv(PROC / "enrichment_shrinkage_summary.csv", index=False)
    summary["enrichment"] = {
        "n_perm": int(res["n_perm"].iloc[0]),
        "null_models": sorted(res["null_model"].unique()),
        "shrinkage": shrink.to_dict(orient="records"),
        "sig_regions_spatial_5e8": (
            res[(res.null_model == "spatial_coexpr") & (res.geneset_def == "catalog_5e8") & res.significant_fdr]
            [["disorder", "region", "z", "p_fdr"]].to_dict(orient="records")
        ),
    }


def phase_damage(params, summary):
    from vulnmap.damage import run_damage_comparison

    res = run_damage_comparison(params=params)
    p = res[(res.corr_type == "pearson")]
    summary["damage"] = {
        "n_tests": int(len(res)),
        "spin_n_perm": int(params["damage"]["spin_n_perm"]),
        "disorders": sorted(res["disorder"].unique()),
        "pearson": p[["disorder", "geneset_def", "null_model", "r", "p_param", "p_spin", "p_fdr"]]
        .to_dict(orient="records"),
        "n_sig_param": int((p["p_param"] < 0.05).sum()),
        "n_sig_spin": int((p["p_spin"] < 0.05).sum()),
        "n_sig_spin_fdr": int((p["p_fdr"] < 0.05).sum()),
    }


def phase_celltypes(params, summary):
    from vulnmap.celltypes import run_celltype_analysis

    res = run_celltype_analysis(params=params)
    summary["celltypes"] = {
        "median_r2": float(res["r_squared"].median()),
        "range_r2": [float(res["r_squared"].min()), float(res["r_squared"].max())],
        "top_cell_type_counts": res["top_cell_type"].value_counts().to_dict(),
    }


def phase_crossdisorder(params, summary):
    from vulnmap.crossdisorder import run_crossdisorder_pipeline

    out = run_crossdisorder_pipeline(params=params)
    out["pval_matrix"].to_csv(PROC / "crossdisorder_spin_pvalues.csv")
    h3 = out["h3_test"]
    sim = out["sim_matrix"].values
    iu = np.triu_indices_from(sim, 1)
    summary["crossdisorder"] = {
        "mean_pairwise_r": float(sim[iu].mean()),
        "h3": {k: v for k, v in h3.items() if not isinstance(v, (pd.DataFrame, np.ndarray))},
    }


def phase_robustness(params, summary):
    from vulnmap.robustness import run_robustness_pipeline

    thr = run_robustness_pipeline(params=params)
    donor_f = PROC / "robustness_donor_results.csv"
    donor = pd.read_csv(donor_f) if donor_f.exists() else pd.DataFrame()
    summary["robustness"] = {
        "threshold_median_r": float(thr["pearson_r"].median()) if len(thr) else None,
        "donor_icc_median": float(donor["icc_2_1"].median()) if len(donor) else None,
        "donor_icc_range": [float(donor["icc_2_1"].min()), float(donor["icc_2_1"].max())] if len(donor) else None,
        "donor_mean_r_median": float(donor["mean_donor_r"].median()) if len(donor) else None,
    }


def phase_convergence(params, summary):
    from vulnmap.convergence import convergence_summary, run_convergence_analysis

    n = params.get("convergence", {}).get("pair_draws", 1000)
    res = run_convergence_analysis(n_draws=n, seed=params.get("seed", 42))
    s = convergence_summary(res)
    s["n_draws"] = n
    curve = res["curve"]
    s["curve"] = curve.to_dict(orient="records")
    al = res["alignment"]
    s["corr_setsize_vs_abs_r_pc1"] = float(
        np.corrcoef(np.log(al["n_genes"]), al["r_PC1"].abs())[0, 1]
    )
    s["gradient_variance_explained"] = pd.read_csv(PROC / "ahba_gradients_variance.csv")[
        "variance_explained"].tolist()
    summary["convergence"] = s


def phase_individual(params, summary):
    from vulnmap.individual import auc, validate_on_enigma_example

    v = validate_on_enigma_example(n_spin=1000)
    v.to_csv(PROC / "individual_validation_enigma_example.csv", index=False)
    summary["individual"] = {
        "n_patients": int((v.Dx == 1).sum()),
        "n_controls": int((v.Dx == 0).sum()),
        "auc_r_epilepsy": auc(v["r_epilepsy"].values, v["Dx"].values),
        "auc_llr_epilepsy": auc(v["llr_epilepsy"].values, v["Dx"].values),
        "patients_top1_epilepsy": int(((v.Dx == 1) & (v.top_match == "epilepsy")).sum()),
        "patients_median_rank_epilepsy": float(v[v.Dx == 1]["rank_target"].median()),
        "controls_median_rank_epilepsy": float(v[v.Dx == 0]["rank_target"].median()),
    }


def phase_figures(params, summary):
    from vulnmap.viz import generate_all_figures
    generate_all_figures()
    from vulnmap.paper_figures import make_paper_figures
    make_paper_figures()


def phase_report(params, summary):
    from vulnmap.report import generate_all_reports
    generate_all_reports(params=params)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="FULL mode (10,000 permutations)")
    ap.add_argument("--from", dest="start", default="expression", choices=PHASES)
    ap.add_argument("--only", choices=PHASES)
    args = ap.parse_args()

    params = load_params()
    if args.full:
        params["mode"] = "FULL"
    set_global_seed(params.get("seed", 42))
    summary = _load_summary()
    phases = [args.only] if args.only else PHASES[PHASES.index(args.start):]
    if "enrichment" in phases:
        summary["mode"] = params["mode"]
        summary["n_perm"] = get_n_perm(params)
        summary["seed"] = params["seed"]
    for ph in phases:
        t = time.time()
        logger.info(f"===== Phase: {ph} =====")
        globals()[f"phase_{ph}"](params, summary)
        summary.setdefault("runtime_s", {})[ph] = round(time.time() - t, 1)
        _save_summary(summary)
        logger.info(f"===== {ph} done in {time.time() - t:.0f}s =====")


if __name__ == "__main__":
    main()
