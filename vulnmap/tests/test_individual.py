"""Tests for vulnmap.individual and vulnmap.fastsurfer."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from vulnmap.damage import DK_CORTICAL_REGIONS, load_enigma_map
from vulnmap import fastsurfer
from vulnmap.individual import (
    NormativeModel,
    SubjectMorphometry,
    auc,
    gacs,
    load_freesurfer_subject,
    load_reference_cohort,
    morphometry_from_row,
    parse_aparc_stats,
    parse_aseg_stats,
    parse_morphometry_csv,
    profile_subject,
    signature_llr,
    similarity_profile,
)

APARC = """# Table of FreeSurfer cortical parcellation anatomical statistics
# hemi lh
# ColHeaders StructName NumVert SurfArea GrayVol ThickAvg ThickStd MeanCurv GausCurv FoldInd CurvInd
bankssts                                 1434    970   2385  2.512 0.512 0.110 0.023  10  1.2
caudalanteriorcingulate                  1022    700   2100  2.700 0.600 0.120 0.030  12  1.0
superiorfrontal                          9000   6000  23000  2.800 0.550 0.115 0.025  80  8.0
"""

ASEG = """# Title Segmentation Statistics
# Measure EstimatedTotalIntraCranialVol, eTIV, Estimated Total Intracranial Volume, 1500000.000000, mm^3
# ColHeaders  Index SegId NVoxels Volume_mm3 StructName normMean normStdDev normMin normMax normRange
  1   4   5000   5000.0  Left-Lateral-Ventricle  30.0 10.0 5.0 80.0 75.0
  2  10   7800   7800.0  Left-Thalamus           90.0  8.0 40.0 110.0 70.0
  3  17   4100   4100.0  Left-Hippocampus        75.0  9.0 30.0 100.0 70.0
"""


class TestParsers:
    def test_aparc(self):
        s = parse_aparc_stats(APARC.encode())
        assert s["lh_bankssts"] == pytest.approx(2.512)
        assert s["lh_superiorfrontal"] == pytest.approx(2.8)
        assert len(s) == 3

    def test_aseg_and_icv(self):
        vol, icv = parse_aseg_stats(ASEG.encode())
        assert icv == pytest.approx(1_500_000)
        assert vol["Left-Thalamus-Proper"] == pytest.approx(7800)  # alias applied
        assert vol["Left-Hippocampus"] == pytest.approx(4100)

    def test_subject_dir(self, tmp_path):
        stats = tmp_path / "sub01" / "stats"
        stats.mkdir(parents=True)
        (stats / "lh.aparc.stats").write_text(APARC)
        (stats / "rh.aparc.stats").write_text(APARC.replace("# hemi lh", "# hemi rh"))
        (stats / "aseg+DKT.stats").write_text(ASEG)  # FastSurfer seg_only name
        subj = load_freesurfer_subject(tmp_path / "sub01")
        assert "rh_bankssts" in subj.thickness.index
        assert subj.icv == pytest.approx(1_500_000)
        assert subj.coverage()["cortical_regions"] == 6

    def test_csv_long(self):
        csv = "region,value\nlh_bankssts,2.5\nLeft-Hippocampus,4000\nnonsense,1\n"
        subj = parse_morphometry_csv(csv.encode())
        assert subj.thickness["lh_bankssts"] == 2.5
        assert subj.volume["Left-Hippocampus"] == 4000

    def test_csv_wide_rejects_multiple_rows(self):
        with pytest.raises(ValueError):
            parse_morphometry_csv(b"L_bankssts_thickavg\n2.5\n2.6\n")

    def test_enigma_row(self):
        ref = load_reference_cohort()
        subj = morphometry_from_row(ref.iloc[0])
        assert subj.coverage() == {"cortical_regions": 68, "subcortical_regions": 14}
        assert subj.age is not None and subj.icv is not None


class TestNormative:
    def test_reference_is_controls_only(self):
        ref = load_reference_cohort()
        assert len(ref) == 10 and (ref["Dx"] == 0).all()

    def test_mean_subject_has_zero_z(self):
        ref = load_reference_cohort()
        model = NormativeModel().fit(ref)
        mean_row = ref.mean(numeric_only=True)
        zt, zv = model.zscores(morphometry_from_row(mean_row))
        assert np.allclose(zt.values, 0, atol=1e-8)
        assert np.allclose(zv.values, 0, atol=1e-8)

    def test_covariates_used_only_for_large_cohorts(self):
        ref = load_reference_cohort()
        small = NormativeModel().fit(ref)
        assert all(len(v) == 0 for v in small.covariates.values())
        big = NormativeModel(min_n_for_covariates=5).fit(ref)
        assert any("age" in v for v in big.covariates.values())

    def test_json_roundtrip(self):
        m = NormativeModel().fit(load_reference_cohort(), "x")
        m2 = NormativeModel.from_json(m.to_json())
        subj = morphometry_from_row(load_reference_cohort().iloc[3])
        a, b = m.zscores(subj), m2.zscores(subj)
        pd.testing.assert_series_equal(a[0], b[0])


class TestMatching:
    def test_subject_shaped_like_disorder_ranks_it_first(self):
        """A subject whose deviations equal the SCZ ENIGMA map must match SCZ."""
        ct = load_enigma_map("schizophrenia", "cortical_thickness").set_index("region")["effect_size"]
        sv = load_enigma_map("schizophrenia", "subcortical_volume").set_index("region")["effect_size"]
        prof = similarity_profile(ct * 3, sv * 3, n_spin=100)
        assert prof.iloc[0]["disorder"] == "schizophrenia"
        assert prof.iloc[0]["r_combined"] == pytest.approx(1.0)
        assert prof.iloc[0]["p_spin_ct"] < 0.05
        assert prof.iloc[0]["null_method_ct"] == "spin"

    def test_llr(self):
        d = np.array([-0.5, -0.4, -0.3, -0.2, -0.1])
        assert signature_llr(d, d) > 0
        assert signature_llr(-d, d) < 0
        assert np.isnan(signature_llr(d[:3], d[:3]))

    def test_gacs_bounds_and_fallback(self):
        g = gacs(pd.Series([0.5, 0.9, 0.2]), pd.Series([0.5, np.nan, -0.2]))
        assert g.iloc[0] == pytest.approx(0.5)
        assert g.iloc[1] == pytest.approx(0.9)  # no genetic map -> MRI only
        assert g.iloc[2] == pytest.approx(0.0, abs=1e-9)
        assert (g.abs() <= 1).all()

    def test_profile_subject_end_to_end(self):
        subj = morphometry_from_row(load_reference_cohort().iloc[0])
        res = profile_subject(subj, vulnerability_maps=pd.DataFrame(), n_spin=50)
        assert len(res["profile"]) == 8
        assert "Research use only" in res["disclaimer"]

    def test_auc(self):
        assert auc(np.array([3, 4, 1, 2]), np.array([1, 1, 0, 0])) == 1.0
        assert auc(np.array([1, 2, 3, 4]), np.array([1, 1, 0, 0])) == 0.0


class TestFastSurfer:
    def test_rejects_non_nifti(self, tmp_path):
        f = tmp_path / "scan.dcm"
        f.write_bytes(b"x")
        with pytest.raises(ValueError):
            fastsurfer.validate_input(f)

    def test_command_fast_docker_cpu(self, tmp_path):
        backend = fastsurfer.FastSurferBackend("docker", "docker", gpu=False)
        t1 = tmp_path / "t1.nii.gz"
        cmd = fastsurfer.build_command(t1, tmp_path / "out", "s1", "fast", backend=backend)
        assert "--seg_only" in cmd and "--device" in cmd and "cpu" in cmd
        assert fastsurfer.DOCKER_IMAGE in cmd

    def test_full_mode_requires_license(self, tmp_path, monkeypatch):
        monkeypatch.delenv("FS_LICENSE", raising=False)
        backend = fastsurfer.FastSurferBackend("native", "run_fastsurfer.sh", gpu=True)
        with pytest.raises(RuntimeError):
            fastsurfer.build_command(tmp_path / "t1.nii", tmp_path, "s1", "full", backend=backend)

    def test_unavailable_backend(self, tmp_path):
        with pytest.raises(RuntimeError):
            fastsurfer.build_command(
                tmp_path / "t1.nii", tmp_path, "s1", "fast",
                backend=fastsurfer.FastSurferBackend("none", None),
            )
