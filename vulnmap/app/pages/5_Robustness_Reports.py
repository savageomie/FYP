"""
Page 5: Robustness Audits, Publication Figures & Summary Tables
==============================================================
"""

import sys
import json
from pathlib import Path

# Add project root and src to path
project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(project_root / "src"))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

from vulnmap.app_service import load_app_datasets
from vulnmap.utils import get_project_root

st.set_page_config(page_title="Robustness & Figures | VulnMap", page_icon="📑", layout="wide")

st.title("📑 Robustness Audits & Publication Gallery")
st.markdown(
    "Explore pipeline sensitivity evaluations, download high-resolution publication figures "
    "(dual PNG & vector SVG), and inspect summary tables."
)

data = load_app_datasets()
release = data["release"]
if release:
    st.caption(f"Analysis release {release['run_id']}")
    st.download_button(
        "Download release manifest", json.dumps(release, indent=2),
        "vulnmap_release_manifest.json", "application/json",
    )
rob_df = data["robustness"]
manifest = data["manifest"]

tab_rob, tab_figs, tab_tables = st.tabs([
    "GWAS Threshold & Donor Robustness",
    "Publication Figures Gallery (Dual PNG / SVG)",
    "Summary Data Tables",
])

with tab_rob:
    st.subheader("1. GWAS Significance Threshold Sensitivity (5e-8 vs 1e-5)")
    st.markdown(
        "Evaluates whether regional vulnerability patterns remain stable when expanding "
        "the gene set from strict genome-wide significance ($5\\times 10^{-8}$) to suggestive significance ($1\\times 10^{-5}$)."
    )

    if not rob_df.empty:
        st.dataframe(rob_df, use_container_width=True)

        melted = rob_df.melt(
            id_vars=["disorder", "null_model"],
            value_vars=["pearson_r", "spearman_rho", "jaccard_overlap"],
            var_name="metric",
            value_name="score",
        )
        metric_map = {
            "pearson_r": "Pearson r",
            "spearman_rho": "Spearman ρ",
            "jaccard_overlap": "Jaccard Overlap",
        }
        melted["metric_name"] = melted["metric"].map(metric_map)

        fig_rob = px.bar(
            melted,
            x="metric_name",
            y="score",
            color="null_model",
            barmode="group",
            text=melted["score"].apply(lambda v: f"{v:.3f}"),
            labels={"metric_name": "Stability Metric", "score": "Metric Value"},
            title="Threshold Sensitivity Across Null Models",
            height=400,
        )
        fig_rob.add_hline(y=0.8, line_dash="dash", line_color="#c0392b", annotation_text="High Stability Threshold (0.80)")
        fig_rob.update_layout(yaxis_range=[0, 1.1])
        st.plotly_chart(fig_rob, use_container_width=True)
    else:
        st.info("Robustness results not found. Please run `make crossdis`.")

    st.subheader("2. Between-Donor Consistency (AHBA Stability)")
    st.markdown(
        "Each disorder's regional score map is computed separately in each of the 6 AHBA donors; "
        "agreement is the intraclass correlation ICC(2,1) across donors."
    )
    donor_file = get_project_root() / "data" / "processed" / "robustness_donor_results.csv"
    if donor_file.exists():
        donor_df = pd.read_csv(donor_file)
        fig_donor = px.bar(
            donor_df, x="disorder", y="icc_2_1",
            text=donor_df["icc_2_1"].apply(lambda v: f"{v:.2f}"),
            labels={"disorder": "", "icc_2_1": "ICC(2,1)"}, height=380,
        )
        fig_donor.add_hline(y=0.75, line_dash="dash", annotation_text="Good agreement (0.75)")
        st.plotly_chart(fig_donor)
    else:
        st.info("Donor consistency not computed yet. Run `python scripts/run_pipeline.py --only robustness`.")

with tab_figs:
    st.subheader("Publication-Grade Vector Figures (Phase 6)")
    fig_dir = get_project_root() / "reports" / "figures"

    figure_list = [
        ("fig1_data_qc", "Figure 1: AHBA Expression Quality Control & Gene Sets", "Differential stability distribution, donor coverage, and gene set sizes."),
        ("fig2_regional_enrichment_shrinkage", "Figure 2: Regional enrichment under three null models", "Topography, significant regions by direction, and empirical p-value distributions."),
        ("fig3_damage_alignment", "Figure 3: Risk Gene Vulnerability vs Clinical MRI Damage", "Scatter alignment, spherical spin-test null distribution, and cross-disorder effect sizes."),
        ("fig4_crossdisorder_and_celltypes", "Figure 4: Cross-Disorder Topography & Cell-Type Deconvolution", "Pairwise similarity matrix, hierarchical clustering, PCA biplot, and cell-type variance explained."),
        ("fig5_robustness_sensitivity", "Figure 5: Pipeline Robustness & Sensitivity Analyses", "GWAS threshold sensitivity, regional score preservation, and donor cross-validation."),
        ("fig6_polygenic_convergence", "Figure 6: Polygenic Convergence Bias (H5)", "Random gene-set convergence, gradient alignment, and observed vs null cross-disorder similarity."),
        ("fig7_individual_validation", "Figure 7: Individual MRI Profiling (Proof of Concept)", "Similarity to the ENIGMA epilepsy signature in patients vs controls."),
    ]

    for fig_id, fig_title, fig_desc in figure_list:
        with st.expander(fig_title, expanded=(fig_id == "fig1_data_qc")):
            st.caption(fig_desc)
            png_path = fig_dir / f"{fig_id}.png"
            svg_path = fig_dir / f"{fig_id}.svg"

            if png_path.exists():
                st.image(str(png_path), use_container_width=True)

                btn_col1, btn_col2 = st.columns([1, 1])
                with btn_col1:
                    with open(png_path, "rb") as f:
                        st.download_button(
                            label=f"📥 Download High-Res PNG ({fig_id})",
                            data=f.read(),
                            file_name=f"{fig_id}.png",
                            mime="image/png",
                            key=f"dl_png_{fig_id}",
                        )
                with btn_col2:
                    if svg_path.exists():
                        with open(svg_path, "rb") as f:
                            st.download_button(
                                label=f"📥 Download Vector SVG ({fig_id})",
                                data=f.read(),
                                file_name=f"{fig_id}.svg",
                                mime="image/svg+xml",
                                key=f"dl_svg_{fig_id}",
                            )
            else:
                st.info(f"Figure file {fig_id}.png not found in reports/figures. Run `make figures` to generate.")

with tab_tables:
    st.subheader("Publication Summary Tables (Phase 6)")
    tbl_dir = get_project_root() / "reports" / "tables"

    table_files = [
        ("table1_expression_genesets_qc.csv", "Table 1: Expression & Gene Sets QC Specifications"),
        ("table2_enrichment_shrinkage.csv", "Table 2: Regional enrichment by null model"),
        ("table3_damage_comparison.csv", "Table 3: Damage Comparison & Spin-Test Statistics"),
        ("table4_celltype_regression.csv", "Table 4: Cell-Type Deconvolution & Regression"),
        ("table5_crossdisorder_similarity.csv", "Table 5: Cross-Disorder Pairwise Similarity"),
        ("table6_robustness_summary.csv", "Table 6: Robustness & Threshold Sensitivity"),
    ]

    for fname, t_title in table_files:
        p = tbl_dir / fname
        with st.expander(t_title, expanded=(fname == "table1_expression_genesets_qc.csv")):
            if p.exists():
                t_df = pd.read_csv(p)
                st.dataframe(t_df, use_container_width=True)
                with open(p, "rb") as f:
                    st.download_button(
                        label=f"📥 Download {fname}",
                        data=f.read(),
                        file_name=fname,
                        mime="text/csv",
                        key=f"dl_tbl_{fname}",
                    )
            else:
                st.info(f"Table {fname} not found in reports/tables. Run `make figures`.")
