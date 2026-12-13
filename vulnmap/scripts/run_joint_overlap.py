"""Run the overlap-preserving group contrast and left-cortex sensitivity checks."""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vulnmap.convergence import run_joint_overlap
from vulnmap.expression import build_expression
from vulnmap.utils import load_cached_dataframe, load_cached_json, load_params


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--unmirrored", action="store_true", help="Build a separate AHBA cache with mirroring disabled.")
    parser.add_argument("--draws", type=int, default=5000)
    args = parser.parse_args()

    params = load_params()
    interim = ROOT / "data" / "interim"
    key = "expression_desikan_killiany"
    if args.unmirrored:
        params["expression"]["lr_mirror"] = None
        expression_data = build_expression(params=params, cache_dir=interim / "unmirrored")
        expression = expression_data["expression"]
        donors = {f"donor_{i + 1}": donor for i, donor in enumerate(expression_data["donor_expressions"] or [])}
    else:
        expression = load_cached_dataframe(interim, key)
        donors = {}
        for i in range(6):
            donor = load_cached_dataframe(interim, f"{key}_donor_{i}")
            if donor is not None:
                donors[f"donor_{i + 1}"] = donor
    if expression is None:
        raise FileNotFoundError("Build the AHBA expression cache before running the joint overlap test.")

    harmonized = load_cached_json(interim, "harmonized_genesets") or {}
    gene_sets = {name.split("__", 1)[0]: genes for name, genes in harmonized.items() if name.endswith("__catalog_5e8")}
    results = run_joint_overlap(expression, gene_sets, donors, args.draws, params["seed"], mirrored=not args.unmirrored)
    suffix = "_unmirrored" if args.unmirrored else ""
    output = ROOT / "data" / "processed" / f"convergence_joint_overlap{suffix}.csv"
    results.to_csv(output, index=False)
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()
