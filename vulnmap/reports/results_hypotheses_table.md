# Empirical Hypotheses Evaluation Table

Release `f027f684c02d` (mode FULL, 10000 enrichment permutations). Each verdict applies the stated rule to the real results.

| Hypothesis | Decision rule | Verdict | Evidence |
|---|---|---|---|
| **H1: Regional enrichment survives spatial nulls** | Supported if >= 1 disorder has an FDR-significant region under the spatial null | **SUPPORTED** | FDR-significant region-disorder tests (5e-8 sets, 10000 perms): naive 34 -> spatial 39 (15% more; no shrinkage); 7 disorder(s) retain >= 1 region. The Moran’s I null yielded 19 higher and 20 lower results. |
| **H2: Transcriptomic vulnerability aligns with MRI damage** | Supported if >= 1 disorder shows r<0 with spin-FDR<0.05; partial if only uncorrected spin p<0.05 | **SUPPORTED** | 48 Pearson tests vs real ENIGMA maps (8 disorders, 10000 spins). Parametric p<0.05: 20; spin p<0.05: 15; spin FDR<0.05: 14. Median r = -0.13. FDR-significant: 8 negative (expected direction: major_depressive_disorder, ocd, parkinsons_disease), 6 positive (adhd). |
| **H3: Psychiatric disorders share vulnerability topography** | Supported if within-psychiatric similarity exceeds psych-neuro (perm p<0.05) | **SUPPORTED** in the category-label test | Mean pairwise r = 0.43; within-psychiatric 0.84 vs psychiatric-neurodegenerative 0.41 (perm p = 0.001). After the gradient-matched convergence null, mean excess r = -0.04; 0/91 pairs FDR<0.05. |
| **H3 follow-up (with mirroring)** | Group contrast on mean-expression maps against jointly relabeled sets | Exploratory | group all regions: Δ=+0.359, null mean=+0.312, p=0.2793 (5000 draws). group left cortex: Δ=+0.308, null mean=+0.310, p=0.4783 (5000 draws). |
| **H3 follow-up (without mirroring)** | Group contrast on mean-expression maps against jointly relabeled sets | Exploratory | group left cortex: Δ=+0.430, null mean=+0.318, p=0.1422 (5000 draws). |
| **H5 (new): Polygenic convergence inflates similarity** | Supported if the size/overlap null explains >= 50% of mean observed similarity | **SUPPORTED** | Random-set map similarity rises with k (r = 0.04 at k=5 -> 0.84 at k=800). The size+overlap null has a positive-part null/observed correlation ratio of 1.01. Correlation of log set size with absolute PC1 alignment = -0.18. |
| **H4: Cell-type association and robustness** | Supported if threshold r >= 0.8 and donor ICC >= 0.5 | **PARTIALLY SUPPORTED** | Cell-type regression median R^2 = 0.59. GWAS-threshold stability median r = 0.92. Between-donor ICC(2,1) median = 0.12. |
| **Individual profiling (proof of concept)** | Report pilot discrimination and first-ranked signature | Pilot | ENIGMA example cohort (10 TLE patients, 10 controls, leave-one-out norms): AUC = 0.72; epilepsy ranked first in 1/10 patients. |
