"""
Page 6: Individual MRI Profile (Gene-Atrophy Concordance)
=========================================================

Upload one person's regional brain morphometry (or a raw T1 MRI when
FastSurfer is installed) and compare their deviation pattern with
published ENIGMA disorder signatures and VulnMap genetic vulnerability maps.
"""

import sys
import tempfile
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(project_root / "src"))

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from vulnmap.individual import (
    DISCLAIMER,
    ENIGMA_RESOURCE_DIR,
    NormativeModel,
    SubjectMorphometry,
    load_freesurfer_subject,
    load_reference_cohort,
    morphometry_from_row,
    parse_aparc_stats,
    parse_aseg_stats,
    parse_morphometry_csv,
    profile_subject,
    load_vulnerability_maps,
)
from vulnmap import fastsurfer

st.set_page_config(page_title="Individual MRI profile | VulnMap", page_icon="🧬", layout="wide")

st.title("Individual MRI profile")
st.caption(
    "Compare one brain's regional atrophy pattern with published ENIGMA disorder signatures "
    "and with VulnMap's risk-gene vulnerability maps."
)
st.warning(DISCLAIMER, icon=":material/info:")


@st.cache_resource(show_spinner="Fitting normative model...")
def get_model(reference_bytes: bytes | None) -> NormativeModel:
    if reference_bytes is None:
        return NormativeModel().fit(load_reference_cohort(), "ENIGMA example controls (demo)")
    with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as f:
        f.write(reference_bytes)
    return NormativeModel().fit(load_reference_cohort(f.name), "uploaded reference cohort")


@st.cache_data
def get_vuln_maps() -> pd.DataFrame:
    return load_vulnerability_maps()


# -----------------------------------------------------------------------------
# Sidebar: reference cohort
# -----------------------------------------------------------------------------
with st.sidebar:
    st.header("Normative reference")
    ref_file = st.file_uploader(
        "Healthy reference cohort (CSV, optional)",
        type=["csv"],
        help="One row per control subject in ENIGMA wide layout "
             "(L_bankssts_thickavg, ..., Lhippo, ..., Age, Sex, ICV). "
             "With n >= 30 the model adjusts for age, sex and ICV.",
    )
    model = get_model(ref_file.getvalue() if ref_file else None)
    st.metric("Reference subjects", model.n)
    if model.n < 30:
        st.caption(
            "Demo reference is very small: z-scores are noisy and not adjusted for age or sex. "
            "Upload a larger control cohort for meaningful results."
        )
    n_spin = st.select_slider("Spin permutations", [200, 500, 1000, 5000], value=1000)

# -----------------------------------------------------------------------------
# Input tiers
# -----------------------------------------------------------------------------
subj: SubjectMorphometry | None = None
tab_stats, tab_csv, tab_mri, tab_demo = st.tabs(
    ["FreeSurfer stats (instant)", "CSV (instant)", "Raw MRI (FastSurfer)", "Example subject"]
)

with tab_stats:
    files = st.file_uploader(
        "Upload lh.aparc.stats, rh.aparc.stats and/or aseg.stats",
        type=["stats"],
        accept_multiple_files=True,
    )
    age = st.number_input("Age (years, optional)", 0, 110, value=None)
    sex = st.radio("Sex (optional)", ["Not given", "Male", "Female"], horizontal=True)
    if files:
        th, vol, icv = pd.Series(dtype=float), pd.Series(dtype=float), None
        for f in files:
            name = f.name.lower()
            if "aparc" in name:
                hemi = "lh" if name.startswith("lh") else "rh" if name.startswith("rh") else None
                th = pd.concat([th, parse_aparc_stats(f.getvalue(), hemi)])
            elif "aseg" in name:
                vol, icv = parse_aseg_stats(f.getvalue())
        subj = SubjectMorphometry(
            th, vol, icv=icv, age=age,
            sex={"Male": 1, "Female": 2}.get(sex), subject_id="uploaded", source="stats",
        )

with tab_csv:
    csv = st.file_uploader(
        "One-subject CSV (ENIGMA wide layout, or long layout with region,value columns)",
        type=["csv"],
    )
    if csv is not None:
        try:
            subj = parse_morphometry_csv(csv.getvalue())
        except ValueError as e:
            st.error(str(e))

with tab_mri:
    backend = fastsurfer.detect_backend()
    if not backend.available:
        st.info(
            "FastSurfer is not installed on this machine, so raw MRI processing is unavailable. "
            "Install it with `docker pull deepmi/fastsurfer:latest` (GPU recommended), "
            "or upload FreeSurfer/FastSurfer stats files instead.",
            icon=":material/memory:",
        )
    else:
        st.success(f"FastSurfer found ({backend.kind}, {'GPU' if backend.gpu else 'CPU'}).")
    mode = st.radio(
        "Processing mode",
        ["fast", "full"],
        format_func=lambda m: "Fast: subcortical volumes (~1-10 min)" if m == "fast"
        else "Full: cortical thickness + volumes (~1 hour)",
        horizontal=True,
    )
    t1 = st.file_uploader("T1-weighted MRI (.nii, .nii.gz, .mgz)", type=["nii", "gz", "mgz"])
    if t1 is not None and st.button("Process scan", icon=":material/play_arrow:",
                                    disabled=not backend.available):
        work = Path(tempfile.mkdtemp(prefix="vulnmap_"))
        t1_path = work / t1.name
        t1_path.write_bytes(t1.getvalue())
        with st.status("Running FastSurfer...", expanded=True) as status:
            try:
                subj_dir = fastsurfer.run_fastsurfer(t1_path, work / "out", "subject", mode=mode)
                st.session_state["mri_subject"] = load_freesurfer_subject(subj_dir)
                status.update(label="Processing complete", state="complete")
            except Exception as e:
                status.update(label="Processing failed", state="error")
                st.error(str(e))
    if "mri_subject" in st.session_state:
        subj = st.session_state["mri_subject"]

with tab_demo:
    cohort = pd.read_csv(ENIGMA_RESOURCE_DIR / "individual_example" / "cov.csv")
    th_df = pd.read_csv(ENIGMA_RESOURCE_DIR / "individual_example" / "metr2_CortThick.csv").drop(columns=["ICV"], errors="ignore")
    sv_df = pd.read_csv(ENIGMA_RESOURCE_DIR / "individual_example" / "metr1_SubVol.csv").drop(columns=["ICV"])
    full = cohort.merge(th_df, on="SubjID").merge(sv_df, on="SubjID")
    pick = st.selectbox(
        "Example subject from the ENIGMA Toolbox cohort",
        full["SubjID"],
        format_func=lambda s: f"{s} ({'epilepsy patient' if s.startswith('sub-PX') else 'healthy control'})",
    )
    if st.toggle("Use this example subject"):
        subj = morphometry_from_row(full[full["SubjID"] == pick].iloc[0])
        st.caption("Note: example controls are also in the demo reference cohort.")

# -----------------------------------------------------------------------------
# Results
# -----------------------------------------------------------------------------
if subj is None:
    st.stop()

cov = subj.coverage()
if cov["cortical_regions"] == 0 and cov["subcortical_regions"] == 0:
    st.error("No Desikan-Killiany regions recognised in the input.")
    st.stop()

result = profile_subject(subj, model=model, vulnerability_maps=get_vuln_maps(), n_spin=n_spin)
prof, summary = result["profile"], result["summary"]

st.divider()
st.subheader("Pattern-similarity profile")
with st.container(horizontal=True):
    st.metric("Cortical regions", f"{cov['cortical_regions']}/68", border=True)
    st.metric("Subcortical regions", f"{cov['subcortical_regions']}/14", border=True)
    st.metric("Mean thickness z", f"{summary['mean_thickness_z']:+.2f}", border=True)
    st.metric("Regions with z < -2", summary["n_cortical_below_-2"] + summary["n_subcortical_below_-2"], border=True)

plot_df = prof.melt(
    id_vars="disorder", value_vars=["r_combined", "r_genetic", "gacs"],
    var_name="measure", value_name="value",
).dropna()
plot_df["measure"] = plot_df["measure"].map({
    "r_combined": "Similarity to ENIGMA MRI signature",
    "r_genetic": "Similarity to genetic vulnerability map",
    "gacs": "Gene-Atrophy Concordance Score",
})
fig = px.bar(
    plot_df, x="value", y="disorder", color="measure", barmode="group", orientation="h",
    category_orders={"disorder": list(prof["disorder"])}, height=460,
    labels={"value": "Correlation (r)", "disorder": ""},
)
fig.update_layout(legend=dict(orientation="h", y=-0.2))
st.plotly_chart(fig, alt="Bar chart of the subject's pattern similarity to each disorder")

st.dataframe(
    prof[["disorder", "r_combined", "p_spin_ct", "p_spin_ct_fdr", "r_sv", "r_genetic", "gacs", "llr"]],
    hide_index=True,
    column_config={
        "disorder": "Disorder",
        "r_combined": st.column_config.NumberColumn("MRI pattern r", format="%.3f"),
        "p_spin_ct": st.column_config.NumberColumn("Cortex spin p", format="%.4f"),
        "p_spin_ct_fdr": st.column_config.NumberColumn("Spin p (FDR)", format="%.4f"),
        "r_sv": st.column_config.NumberColumn("Subcortical r", format="%.3f"),
        "r_genetic": st.column_config.NumberColumn("Genetic map r", format="%.3f"),
        "gacs": st.column_config.NumberColumn("GACS", format="%.3f"),
        "llr": st.column_config.NumberColumn("Signature LLR", format="%.1f"),
    },
    alt="Table of similarity statistics per disorder",
)
st.caption(
    f"Reference: {result['reference']}. MRI pattern r correlates the subject's regional z-scores with "
    "ENIGMA case-control Cohen's d maps (positive = thinner where patients are thinner). Cortical "
    "significance uses spin permutations that preserve spatial autocorrelation."
)

left, right = st.columns(2)
with left:
    st.subheader("Most atrophic cortical regions")
    zt = result["z_thickness"].sort_values().head(10).rename("z").rename_axis("region").reset_index()
    st.dataframe(zt, hide_index=True, alt="Ten cortical regions with the lowest thickness z-scores")
with right:
    st.subheader("Subcortical volumes")
    zv = result["z_volume"].sort_values().rename("z").rename_axis("structure").reset_index()
    st.dataframe(zv, hide_index=True, alt="Subcortical volume z-scores")

report = prof.copy()
report.insert(0, "subject_id", result["subject_id"])
st.download_button(
    "Download profile (CSV)",
    report.to_csv(index=False).encode(),
    file_name=f"vulnmap_profile_{result['subject_id']}.csv",
    icon=":material/download:",
)
