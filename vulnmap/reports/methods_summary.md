# Methods Summary & Computational Provenance

Automated documentation of pipeline algorithms, parameter specifications, runtime software environment, and output checksums.

---

## 1. Algorithmic Specifications

- **AHBA Microarray Preprocessing**:
  - Parcellation: Desikan-Killiany (82 anatomical regions: 68 cortical + 14 subcortical).
  - Normalization: Scaled Robust Sigmoid (SRS) per donor to eliminate donor batch effects while preserving dynamic range.
  - Probe Selection: Differential Stability ($DS \ge 0.1$) across 6 post-mortem donors.
- **Polygenic Risk Gene Sets**:
  - Sources: GWAS Catalog & MAGMA gene-level scoring.
  - Significance Thresholds: Genome-wide ($p < 5\times 10^{-8}$) and Suggestive ($p < 1\times 10^{-5}$).
  - Harmonization: Ensembl BioMart mapping to AHBA background gene symbols.
- **Statistical Null Models**:
  - Permutations: Mode `FAST` ($N = 1,000$ draws per test).
  - Spatial Null: Preserves regional empirical spatial autocorrelation (Moran's I tolerance: 0.1).
- **Neuroimaging Damage Comparison**:
  - Clinical Maps: ENIGMA Consortium cortical thickness case-control Cohen's $d$.
  - Spatial Significance: Alexander-Bloch spherical spin permutations ($N = 10,000$ spins).
- **Cell-Type Deconvolution**:
  - Regression: Ordinary Least Squares (OLS) against canonical human brain single-cell markers.

---

## 2. Software Runtime Environment

| Package / Resource | Version |
|---|---|
| `os` | `Windows 11 (AMD64)` |
| `python` | `3.14.3` |
| `numpy` | `2.5.3` |
| `scipy` | `1.18.1` |
| `pandas` | `2.3.3` |
| `matplotlib` | `3.11.2` |
| `seaborn` | `0.13.2` |
| `scikit-learn` | `not installed` |
| `statsmodels` | `0.15.0` |
| `nilearn` | `0.14.1` |
| `nibabel` | `5.4.2` |
| `streamlit` | `1.65.0` |
| `plotly` | `7.1.0` |
| `pytest` | `9.1.1` |

---

## 3. Processed Data Artifacts & SHA-256 Checksums

| Artifact File | Size | SHA-256 (first 16 chars) |
|---|---|---|
| `celltype_regression_results.parquet` | 13,202 bytes | `9ed889596d3c88c0` |
| `crossdisorder_matrix.parquet` | 64,058 bytes | `9950c13f66142835` |
| `crossdisorder_similarity.parquet` | 12,737 bytes | `5addd93210c49f7c` |
| `damage_comparison_results.parquet` | 10,865 bytes | `830294b223ca117e` |
| `enrichment_results.parquet` | 247,729 bytes | `b692afd70cca268d` |
| `robustness_donor_results.parquet` | 4,589 bytes | `d170de817c2b233d` |
| `robustness_threshold_results.parquet` | 6,617 bytes | `5d25271fff01fcdf` |
