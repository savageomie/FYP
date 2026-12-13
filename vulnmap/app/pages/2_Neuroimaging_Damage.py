"""Explore the released cortical transcriptomic–MRI comparisons."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

project_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project_root / "src"))

from vulnmap.app_service import load_app_datasets
from vulnmap.brain3d import create_dual_3d_comparison
from vulnmap.damage import load_enigma_map
from vulnmap.nulls import NULL_LABELS

st.set_page_config(page_title="Damage Map Alignment | VulnMap", page_icon="🧲", layout="wide")
st.title("Transcriptomic vulnerability and MRI cortical thinning")

data = load_app_datasets()
damage = data["damage"]
enrichment = data["enrichment"]
if damage.empty or enrichment.empty:
    st.info("Released damage comparisons are unavailable. Build them with `python scripts/run_pipeline.py --full --from damage`.")
    st.stop()

pearson = damage[damage["corr_type"] == "pearson"]
disorder = st.sidebar.selectbox("Disorder", sorted(pearson["disorder"].unique()), format_func=lambda name: name.replace("_", " ").title())
available = pearson[pearson["disorder"] == disorder]
measure = st.sidebar.selectbox("MRI measure", sorted(available["measure"].unique()), format_func=lambda name: name.replace("_", " ").title())
available = available[available["measure"] == measure]
gene_set = st.sidebar.selectbox("Gene-set threshold", sorted(available["geneset_def"].unique(), reverse=True))
available = available[available["geneset_def"] == gene_set]
models = sorted(available["null_model"].unique(), key=lambda name: (name != "spatial_coexpr", name))
model = st.sidebar.selectbox("Regional gene-set null", models, format_func=lambda name: NULL_LABELS.get(name, name))
result = available[available["null_model"] == model].iloc[0]

manifest = data["release"]
run_id = manifest.get("run_id", "Unversioned")
spin_path = project_root / "data" / "processed" / "damage_spin_histograms.csv"
spin = pd.read_csv(spin_path) if spin_path.is_file() else pd.DataFrame()
if not spin.empty:
    spin = spin[(spin["disorder"] == disorder) & (spin["measure"] == measure)
                & (spin["geneset_def"] == gene_set) & (spin["null_model"] == model)]
    if not spin.empty and not (np.allclose(spin["r"], result.r) and np.allclose(spin["p_spin"], result.p_spin)):
        spin = spin.iloc[:0]
n_perm = int(spin["n_perm"].iat[0]) if not spin.empty else manifest.get("damage", {}).get("spin_n_perm")
st.caption(
    f"Release {run_id} · {n_perm:,} permutations · BH-FDR across all released MRI tests (Pearson and Spearman)"
    if n_perm else f"Release {run_id} · BH-FDR across all released MRI tests (Pearson and Spearman)"
)
for column, (label, value) in zip(st.columns(4), [
    ("Pearson r", f"{result.r:+.3f}"),
    ("Permutation p", f"{result.p_spin:.4f}"),
    ("FDR-adjusted p", f"{result.p_fdr:.4f}"),
    ("Cortical parcels", int(result.n_regions)),
]):
    column.metric(label, value)

enigma = load_enigma_map(disorder, measure).set_index("region")["effect_size"]
scores = enrichment[
    (enrichment["disorder"] == disorder) & (enrichment["geneset_def"] == gene_set)
    & (enrichment["null_model"] == model)
].set_index("region")["z"]
paired = pd.concat([scores.rename("enrichment_z"), enigma.rename("cohens_d")], axis=1).dropna()

scatter_tab, spin_tab, brain_tab, table_tab = st.tabs(["Regional scatter", "Spatial null", "3D maps", "Results table"])
with scatter_tab:
    st.plotly_chart(px.scatter(
        paired.reset_index(), x="enrichment_z", y="cohens_d", hover_name="region",
        labels={"enrichment_z": "Regional gene-set enrichment (z)", "cohens_d": "ENIGMA cortical thickness (Cohen’s d)"},
    ), width="stretch")

with spin_tab:
    if spin.empty:
        st.info("This comparison has no matching precomputed distribution.")
    else:
        null_label = "Spherical spins" if spin["null_method"].iat[0] == "spin" else "Region-label permutations"
        fig = go.Figure(go.Bar(
            x=(spin["bin_left"] + spin["bin_right"]) / 2,
            y=spin["count"], width=spin["bin_right"] - spin["bin_left"],
        ))
        fig.add_vline(x=result.r, line_dash="dash", annotation_text=f"Observed r = {result.r:+.3f}")
        fig.update_layout(xaxis_title="Null Pearson r", yaxis_title="Permutation count", title=null_label)
        st.plotly_chart(fig, width="stretch")

with brain_tab:
    surface = st.checkbox("Show cortical surface meshes")
    left, right, _ = create_dual_3d_comparison(
        scores, enigma, disorder_label=disorder.replace("_", " ").title(),
        render_mode="realistic" if surface else "glass_centroids",
    )
    for column, figure in zip(st.columns(2), [left, right]):
        column.plotly_chart(figure, width="stretch")

with table_tab:
    release_table = damage.assign(
        release_id=run_id,
        n_perm=manifest.get("damage", {}).get("spin_n_perm"),
        null_label=damage["null_model"].map(NULL_LABELS).fillna(damage["null_model"]),
        fdr_scope="All released MRI tests (Pearson and Spearman)",
    )
    st.dataframe(release_table, width="stretch")
    st.download_button("Download MRI comparisons", release_table.to_csv(index=False), "vulnmap_damage_comparisons.csv", "text/csv")
