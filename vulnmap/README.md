# VulnMap: Transcriptomic Brain Vulnerability & Spatially Aware Null Models

> **Does regional brain vulnerability follow risk-gene expression? A multi-disorder test with spatially aware null models, and an open tool for the community.**

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/pytest-see%20CI-brightgreen.svg)](tests/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Streamlit](https://img.shields.io/badge/App-Streamlit-FF4B4B.svg)](http://localhost:8501)

---

## 📖 Scientific Overview

Neurological and psychiatric disorders exhibit striking regional selectivity:
- **Parkinson's Disease:** Substantia nigra and basal ganglia
- **Alzheimer's Disease:** Entorhinal cortex and hippocampus
- **Huntington's Disease:** Striatum (caudate and putamen)
- **Schizophrenia / Bipolar:** Frontal, temporal, and cingulate cortices

Yet every cell contains identical risk genes. This fundamental enigma is termed **selective regional vulnerability**.

**VulnMap** tests whether macroscale patterns of regional brain vulnerability can be explained by healthy transcriptomic architecture using the **Allen Human Brain Atlas (AHBA)** and risk genes from the **GWAS Catalog** and **MAGMA**. Crucially, VulnMap audits false-positive inflation by benchmarking findings across three regional gene-set null models:
1. **Naive Null:** Random gene sets matched only on set size ($k$).
2. **Matched Null:** Gene sets matched on biological confounders (gene length, GC content, mean expression).
3. **Moran’s I–matched null:** Gene sets matched on gene-level spatial autocorrelation using MNI centroid distances. Cortical MRI comparisons use a separate spherical spin test.

---

## Hypotheses and released results

The [generated hypotheses table](reports/results_hypotheses_table.md) and
[release manifest](data/processed/release_manifest.json) record the tables, permutation
counts and file checksums used by the manuscript and the Streamlit explorer. The
release uses the FULL enrichment run. The follow-up joint permutation test preserves
all gene-set sizes and overlaps and reports the psychiatric contrast for group and donor
expression maps. The release uses 10,000 draws per enrichment test, 1,000 draws per
pairwise overlap test, and 5,000 draws per joint overlap test.

## 🧬 New modules

* `convergence.py` - polygenic convergence curve, similarity decomposition (overlap / size /
  gradient-matched nulls), gradient-partialled similarity. `make convergence`
* `individual.py` - one-subject profiling: FreeSurfer/FastSurfer stats or CSV -> normative
  z-scores -> similarity to real ENIGMA signatures (spin-tested) and genetic maps -> Gene-Atrophy
  Concordance Score. App page *Individual MRI Profile*. **Research use only - not a diagnosis.**
* `fastsurfer.py` - raw T1 MRI -> morphometry via FastSurfer (fast: volumes, minutes; full:
  thickness, ~1 h). Requires a local FastSurfer install (Docker or native).
* `scripts/run_pipeline.py` - runs everything on real data; `make pipeline` (or `pipeline-full`).

## ⚠️ Corrections made in this version

Earlier results in this repository were invalid and have been regenerated: regions were
relabelled by row position (48/82 wrong), ENIGMA maps and sphere coordinates were hand-typed
placeholders, the spatial null used expression rather than physical distance, the matched null
ignored gene length/GC, and Figure 3B / Figure 5C / the robustness page displayed simulated values.

---

## 📊 Figure Gallery

All publication figures are rendered at **300 DPI** and exported in both vector (`.svg`) and raster (`.png`) formats in `reports/figures/`.

| Figure | Overview | Key Takeaway |
|---|---|---|
| **Figure 1** | ![Fig 1 Data QC](reports/figures/fig1_data_qc.png) | **AHBA & GWAS Data Quality Control:** Demonstrates differential stability ($DS \ge 0.10$) probe selection, complete donor regional coverage across Desikan-Killiany parcels, and statistical power of GWAS gene sets. |
| **Figure 2** | ![Fig 2 Shrinkage](reports/figures/fig2_regional_enrichment_shrinkage.png) | **Enrichment by null model:** Compares FDR-significant region–disorder results by direction under three nulls. |
| **Figure 3** | ![Fig 3 Damage Alignment](reports/figures/fig3_damage_alignment.png) | **In Vivo Damage Map Alignment:** Correlates regional transcriptomic vulnerability with ENIGMA clinical MRI cortical thickness using 10,000 Alexander–Bloch spins. |
| **Figure 4** | ![Fig 4 Cross-Disorder](reports/figures/fig4_crossdisorder_and_celltypes.png) | **Cross-Disorder Architecture & Cell Types:** Clustered dendrogram and similarity network demonstrating phenotypic clustering alongside cell-type composition deconvolution ($R^2$). |
| **Figure 5** | ![Fig 5 Robustness](reports/figures/fig5_robustness_sensitivity.png) | **Sensitivity & Robustness Analysis:** Validates stability across genome-wide ($5\times 10^{-8}$) vs suggestive ($1\times 10^{-5}$) thresholds and AHBA leave-one-donor-out cross-validation. |

---

## 💻 Repository Structure

```
vulnmap/
├── README.md                      # Complete project documentation & guide
├── Makefile                       # One-line commands (make install, test, analysis, app)
├── pyproject.toml                 # Package configuration
├── requirements.txt               # Pinned dependencies
├── config/
│   ├── params.yaml                # Global parameters (seeds, thresholds, null models)
│   └── disorders.yaml             # EFO IDs and disorder metadata (all verified)
├── data/
│   ├── raw/                       # AHBA, GWAS, ENIGMA, and custom atrophy maps (git-ignored)
│   ├── interim/                   # Parcellated expression matrices and cached surrogates
│   └── processed/                 # Empirical enrichment tables, damage correlations, matrices
├── src/vulnmap/
│   ├── __init__.py                # Package initialization
│   ├── utils.py                   # Seeding (seed=42), run logging, parquet caching, timer
│   ├── expression.py              # Phase 1: abagen AHBA processing, DS filtering, coverage QC
│   ├── genesets.py                # Phase 2: GWAS Catalog REST API, symbol harmonization, Jaccard
│   ├── nulls.py                   # Phase 3a: Naive, Matched, and Spatially Aware null engines
│   ├── enrichment.py              # Phase 3b: Regional scores, empirical p-values, BH-FDR, FWE
│   ├── damage.py                  # Phase 4: ENIGMA toolbox maps, custom loaders, spin tests
│   ├── celltypes.py               # Phase 5a: Cell-type marker deconvolution & regression
│   ├── crossdisorder.py           # Phase 5b: Phenotypic correlation, hierarchical clustering, PCA
│   ├── robustness.py              # Phase 5c: Threshold sensitivity, donor ICC, subsampling
│   ├── viz.py                     # Phase 6: 300 DPI publication visualization suite
│   ├── app_service.py             # Phase 7: Backend caching and service layer for Streamlit
│   └── report.py                  # Phase 8: Reproducibility checklists, methods summary, BibTeX
├── notebooks/                     # Step-by-step runnable workflows (01 to 07)
├── app/
│   ├── app.py                     # Interactive Streamlit Explorer entry point
│   └── pages/                     # Multi-page dashboard modules
├── tests/                         # Full Pytest test suite (118 passing tests)
├── reports/
│   ├── figures/                   # 300 DPI PNG and SVG publication figures
│   ├── tables/                    # Formatted CSV and LaTeX statistical tables
│   ├── methods_summary.md         # Full algorithmic parameters and environment specs
│   ├── thesis_figures_index.md    # Figure-to-hypothesis mapping
│   ├── results_hypotheses_table.md# Hypotheses evaluation matrix
│   ├── thesis_outline.md          # Dissertation chapter structure
│   └── references.bib             # Complete academic bibliography
└── docs/                          # Scientific explainers and methodology guides
```

---

## 🚀 Quickstart & Installation

### 1. Environment Setup

```bash
# Clone the repository
git clone https://github.com/savageomie/FYP.git
cd FYP/vulnmap

# Create and activate virtual environment
python -m venv .venv
source .venv/bin/activate       # On Linux / macOS
# or
.venv\Scripts\activate          # On Windows

# Install dependencies
pip install -r requirements.txt
pip install -e .
```

### 2. Run the Verification Test Suite

Run the Python test suite:

```bash
pytest tests/ -v
```

### 3. Run Pipeline End-to-End

```bash
# Run complete analysis pipeline (Phases 1-6)
make analysis

# Or execute individual phases:
make expression   # Phase 1: Build AHBA expression matrices
make genesets     # Phase 2: Fetch and harmonize GWAS Catalog gene sets
make enrichment   # Phase 3: Run Naive, Matched, and Spatial null enrichment
make damage       # Phase 4: Compute ENIGMA damage-map concordance
make celltypes    # Phase 5a: Cell-type deconvolution
make crossdis     # Phase 5b: Cross-disorder hierarchical clustering
make figures      # Phase 6: Render all 300 DPI figures and tables
```

### 4. Launch VulnMap Explorer Web App

Launch the interactive local dashboard on `http://localhost:8501`:

```bash
streamlit run app/app.py
```

---


### Run the explorer from a fresh clone

From `vulnmap/`, create and activate a Python 3.14 virtual environment, then run:

```bash
python -m pip install -r requirements-py314-no-enigma.txt
python -m pip install -e .
python -m streamlit run app/app.py
```

The main explorer reads the included result tables and ENIGMA maps. The custom
gene-list page shows a released example until the full AHBA cache is available.
To enable live gene lists, run `make expression` in this directory, or run
`python -c "from vulnmap.expression import build_expression; build_expression()"`
on systems without Make. MRI upload and profiling are research workflows.

To regenerate the released tables and manuscript statistics from prepared
expression and gene-set inputs, run:

```bash
python scripts/run_pipeline.py --full --from damage
python scripts/run_joint_overlap.py
python scripts/run_joint_overlap.py --unmirrored
python scripts/run_pipeline.py --full --only report
```

For a run beginning at regional enrichment, omit `--from damage`. The unmirrored
analysis uses a separate cache. The report step writes the release manifest and
`reports/paper/latex/release_results.tex`.

The internal IDs `spatial_coexpr` and `spatial_surrogate` are legacy names for
the same Moran’s I–matched null. New runs use one ID and released views display
one result for this method.

## 🌐 VulnMap Explorer Features

The dashboard provides a clinical and scientific interface:
1. **Overview:** Introduction to the hypotheses and the released analysis.
2. **Regional Enrichment:** Interactive brain parcel viewer displaying transcriptomic vulnerability z-scores and empirical FDR-corrected p-values.
3. **Neuroimaging Damage:** Scatter plots and correlation metrics comparing transcriptomic predictions with ENIGMA case-control structural MRI cortical thinning.
4. **Cross-Disorder & Cell Types:** Phenotypic clustering dendrograms and marker-based cellular regression panels.
5. **Custom Gene List Analyzer:** Paste any set of gene symbols (e.g., from exome sequencing or a novel GWAS hit) to generate null-controlled regional enrichment maps when the AHBA cache is available. A precomputed example is available immediately.
6. **Robustness & Thesis Reports:** Downloadable summary reports, LaTeX tables, and reproducibility checksums.

---

## ⚠️ Critical Scientific Caveats & Limitations

To ensure publication-grade scientific integrity, all analyses and reports encode the following caveats:
1. **AHBA Donor Sampling:** The Allen Human Brain Atlas is derived from 6 neurotypical adult donors; only 2 possess right-hemisphere tissue. All analyses default to bidirectional mirroring or left-hemisphere evaluation.
2. **Subcortical Coverage:** Brainstem, cerebellar, and subcortical sampling is sparse relative to the neocortex. Substantia nigra is not an independent parcel in Desikan-Killiany; conclusions regarding deep nuclei carry low coverage warnings.
3. **GWAS Gene Mapping:** Nearest-gene mapping from the GWAS Catalog does not establish functional causality; MAGMA gene-level analysis is recommended when full summary statistics are available.
4. **Healthy Adult Tissue Baseline:** AHBA reflects healthy adult baseline gene expression, identifying regions where risk genes are normally active—not reactive or secondary disease-state expression changes.
5. **Correlation vs Causation:** We strictly employ phrasing such as *"consistent with"* or *"spatially aligned with"*, never *"explains"* or *"causes"*.

---

## 📚 References & Citation

If you use VulnMap in your research, please cite:

```bibtex
@article{vulnmap2026,
  title={VulnMap: Does regional brain vulnerability follow risk-gene expression? A multi-disorder test with spatially aware null models},
  author={Adsul, Omkar and Collaborators},
  journal={Antigravity Computational Neuroscience Laboratory},
  year={2026}
}
```

Key foundational methodology citations include:
- **abagen:** Markello et al. (2021) *eLife* 10:e68222.
- **AHBA:** Hawrylycz et al. (2012) *Nature* 489:391–399; Hawrylycz et al. (2015) *Nat Neurosci* 18:1832–1844.
- **Spatial Null Autocorrelation:** Fulcher et al. (2021) *PNAS* 118:e2013125118; Burt et al. (2020) *NeuroImage* 220:117038.
- **Spin Test Permutations:** Alexander-Bloch et al. (2018) *NeuroImage* 178:540–551.
- **ENIGMA Toolbox:** Larivière et al. (2021) *Nat Methods* 18:698–700.
