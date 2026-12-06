# Empirical Hypotheses Evaluation Table

Generated from `results_summary.json` (mode FAST, 1000 permutations). Each verdict applies the stated rule to the real results.

| Hypothesis | Decision rule | Verdict | Evidence |
|---|---|---|---|
| **H1: Regional enrichment survives spatial nulls** | Supported if >= 1 disorder has an FDR-significant region under the spatial null | **SUPPORTED** | FDR-significant region-disorder tests (5e-8 sets, 1000 perms): naive 22 -> spatial 27 (23% more; no shrinkage); 4 disorder(s) retain >= 1 region. |
| **H2: Transcriptomic vulnerability aligns with MRI damage** | Supported if >= 1 disorder shows r<0 with spin-FDR<0.05; partial if only uncorrected spin p<0.05 | **SUPPORTED** | 64 Pearson tests vs real ENIGMA maps (8 disorders, 10000 spins). Parametric p<0.05: 27; spin p<0.05: 20; spin FDR<0.05: 19. Median r = -0.13. FDR-significant: 11 negative (expected direction: major_depressive_disorder, ocd, parkinsons_disease), 8 positive (adhd). |
| **H3: Psychiatric disorders share vulnerability topography** | Supported if within-psychiatric similarity exceeds psych-neuro (perm p<0.05) | **SUPPORTED** (but fully explained by H5) | Mean pairwise r = 0.43; within-psychiatric 0.84 vs psychiatric-neurodegenerative 0.41 (perm p = 0.001). After the gradient-matched convergence null, mean excess r = -0.04; 0/91 pairs FDR<0.05. |
| **H5 (new): Polygenic convergence inflates similarity** | Supported if the size/overlap null explains >= 50% of mean observed similarity | **SUPPORTED** | Random-set map similarity rises with k (r = 0.04 at k=5 -> 0.84 at k=800). Size+overlap null reproduces 101% of observed cross-disorder similarity; corr(log set size, |r PC1|) = -0.18. |
| **H4: Cell-type mediation and robustness** | Supported if threshold r >= 0.8 and donor ICC >= 0.5 | **PARTIALLY SUPPORTED** | Cell-type regression median R^2 = 0.59. GWAS-threshold stability median r = 0.92. Between-donor ICC(2,1) median = 0.12. |
| **Individual profiling (proof of concept)** | Supported if AUC >= 0.7 (pre-registered threshold for a pilot) | **SUPPORTED** | ENIGMA example cohort (10 TLE patients, 10 controls, leave-one-out norms): AUC = 0.72; epilepsy ranked first in 1/10 patients. |
