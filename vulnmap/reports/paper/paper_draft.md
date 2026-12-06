---
title: "Polygenic convergence inflates cross-disorder similarity in imaging transcriptomics, and a gene-atrophy concordance framework for individual MRI"
short_title: "VulnMap: convergence bias and gene-atrophy concordance"
authors: "[Author names, affiliations - to be completed]"
status: "DRAFT - results section is generated from data/processed/results_summary.json"
---

# Abstract

**Background.** Imaging-transcriptomic studies map disorder risk genes onto brain regions using
post-mortem gene expression (Allen Human Brain Atlas, AHBA) and compare these maps with
neuroimaging and across disorders. Two problems limit this approach: spatial autocorrelation
inflates significance, and summarising hundreds of GWAS genes into one regional map may wash out
disorder specificity.

**Methods.** We built VulnMap, an open pipeline that tests 15 neurological and psychiatric
disorders (GWAS Catalog gene sets at two thresholds) against naive, confounder-matched (gene
length, GC content, expression) and spatial (Moran's I on MNI distances) null models, compares the
resulting maps with real ENIGMA case-control cortical-thickness maps using spherical spin tests,
and evaluates between-donor reliability. We introduce (i) a *similarity decomposition* that
separates observed cross-disorder map similarity into gene-overlap, set-size (convergence) and
excess components using size-, overlap- and gradient-matched random gene sets, and (ii) a
*Gene-Atrophy Concordance Score* (GACS) that scores one person's MRI deviation map against both
the ENIGMA signature and the genetic-vulnerability map of each disorder.

**Results.** With correctly labelled regions and real ENIGMA maps, gene-level
spatial matching did not shrink regional enrichment (22 naive vs 27 spatial FDR-significant
region tests; risk genes have genome-typical spatial autocorrelation). Spin tests reduced
damage-map associations from 27 to 20 nominally significant tests; OCD showed the hypothesised
negative alignment (r = -0.41, p_spin = 0.003), ADHD an opposite-signed one (r = +0.56). Psychiatric
maps were highly similar (mean within-psychiatric r = 0.84 vs 0.41 with neurodegenerative
disorders, p = 0.001), but random gene sets matched for size and overlap reproduced 101% of
observed similarity and no disorder pair (0/91) showed excess similarity after FDR. Random-set
map similarity rose from r = 0.04 (k = 5) to r = 0.84 (k = 800). Between-donor reliability of
disorder maps was low (median ICC = 0.12) while GWAS-threshold stability was high (median r = 0.92).
In a 20-subject pilot, GACS-framework similarity to the ENIGMA epilepsy signature separated
temporal-lobe epilepsy patients from controls with AUC = 0.72.

**Conclusions.** Apparent shared "vulnerability architecture" across psychiatric
disorders in imaging transcriptomics is fully accounted for by polygenic convergence and gene
overlap. Cross-disorder comparisons should be benchmarked against size- and overlap-matched gene
sets. We release VulnMap, including an individual-MRI concordance module, as open software.

# 1. Introduction

Brain disorders show striking regional selectivity: entorhinal cortex in Alzheimer's disease,
striatum in Huntington's disease, fronto-temporal cortex in schizophrenia. Because every cell
carries the same genome, one hypothesis is that regions are vulnerable where a disorder's risk genes
are most strongly expressed. Imaging transcriptomics tests this by projecting GWAS risk genes onto
regional expression from the Allen Human Brain Atlas (AHBA; Hawrylycz et al., 2012) and comparing
the resulting maps with neuroimaging phenotypes (Arnatkeviciute et al., 2019; Markello et al.,
2021).

Two statistical pitfalls are now recognised. First, brain maps are spatially autocorrelated, so
naive permutation tests are anti-conservative; spin tests (Alexander-Bloch et al., 2018) and
spatially constrained nulls (Burt et al., 2020; Markello and Misic, 2021) address this. Second,
gene-category enrichment on spatial data is biased by within-category co-expression (Fulcher et
al., 2021; Wei et al., 2022).

A third, related issue has received less attention: **gene-set size**. A disorder's regional
"vulnerability" is usually the mean z-scored expression of its risk genes. As the number of genes
grows, the mean converges towards the brain's dominant transcriptional gradient (the first
principal component of AHBA expression). Two large, biologically unrelated gene sets will then
yield similar maps. Because modern GWAS for psychiatric disorders implicate hundreds to thousands
of genes, high cross-disorder map similarity could reflect polygenicity rather than shared biology.
We call this **polygenic convergence bias** and quantify it here.

Finally, group-level maps are rarely used to interpret one person's scan. The Regional
Vulnerability Index (Kochunov et al., 2019, 2021) scores an individual against ENIGMA effect-size
maps, but it does not use genetic information. We extend this idea with a concordance score that
requires agreement with both the disorder's MRI signature and its genetic-vulnerability map.

**Hypotheses.**
H1: regional enrichment of risk-gene expression survives spatially aware null models.
H2: transcriptomic vulnerability maps align with ENIGMA cortical-thinning maps under spin tests.
H3: psychiatric disorders share vulnerability topography more than psychiatric-neurodegenerative pairs.
H4: maps are robust to GWAS threshold and consistent across AHBA donors; cell-type composition explains part of the variance.
H5 (new): a substantial part of cross-disorder map similarity is explained by gene-set size and overlap (polygenic convergence).

# 2. Methods

## 2.1 Gene expression
AHBA microarray data (6 adult donors) were processed with abagen 0.1.3 (Markello et al., 2021):
Desikan-Killiany atlas (68 cortical + 14 subcortical regions; brainstem excluded), differential
stability probe selection, scaled robust sigmoid normalisation of samples and genes, bidirectional
left-right mirroring, per-donor matrices retained. Genes with differential stability >= 0.1 were
kept. Regions were labelled by atlas ID (left cortex, left subcortex, right cortex, right subcortex),
never by row position.

## 2.2 Gene sets
For each of 15 disorders, genes mapped to GWAS Catalog associations at p < 5e-8 (primary) and
p < 1e-5 (sensitivity) were harmonised to AHBA gene symbols; sets with < 10 genes were excluded
from set-level analyses.

## 2.3 Regional enrichment and null models
Regional score = mean across set genes of the gene's z-scored expression across regions. Empirical
p-values came from 1,000 (FAST) or 10,000 (FULL) null gene sets of equal size, drawn
(a) uniformly (naive), (b) within strata of mean expression, gene length and GC content (matched;
Ensembl GRCh38 annotations), or (c) matched on each gene's spatial autocorrelation (Moran's I with
inverse Euclidean distance between region centroids in MNI space) and, for the co-expression
variant, on within-set co-expression. P-values were FDR-corrected (Benjamini-Hochberg) per
disorder and null model; max-statistic FWE was also computed.

## 2.4 Comparison with MRI case-control maps
Cohen's d maps for cortical thickness and subcortical volume were taken from ENIGMA meta-analyses
distributed with the ENIGMA Toolbox (Lariviere et al., 2021): schizophrenia, bipolar disorder
(adult), major depression (adult), ADHD, autism, OCD (adult), epilepsy (all) and Parkinson's
disease. Disorders without an ENIGMA map were not imputed. Pearson and Spearman correlations
between enrichment z-maps and thickness d-maps (68 parcels) were tested with 10,000 spin
permutations of parcel centroids measured on the fsaverage5 sphere (hemispheres measured
independently; right hemisphere rotated by the reflected rotation; Hungarian re-assignment).

## 2.5 Polygenic convergence and similarity decomposition (new)
Let Z be the regions x genes z-scored matrix and m(S) the mean of Z over the genes in set S.
*Convergence curve:* for k in {5,...,800}, we drew 500 pairs of disjoint random sets and recorded
r(m(A), m(B)) and |r(m(A), PC1)|, where PC1 is the first principal component of Z.
*Decomposition:* for each disorder pair (A, B) with observed r_obs = r(m(A), m(B)), we generated
1,000 random pairs (A', B') with |A'| = |A|, |B'| = |B| and |A' n B'| = |A n B| (overlap-preserving
null), either uniformly or stratified by deciles of each gene's PC1 loading (gradient-matched
null). We report r_null (mean null similarity), r_excess = r_obs - r_null, a one-sided empirical
p-value and its FDR. We also report similarity after regressing the first three AHBA gradients out
of all maps.

## 2.6 Robustness and cell types
Threshold robustness: correlation between maps from the two GWAS thresholds. Donor consistency:
for each disorder, the regional score map was computed in each AHBA donor separately and
agreement summarised by ICC(2,1) and mean pairwise r. Cell-type composition: regional marker-gene
scores for canonical brain cell classes were regressed against each enrichment map.

## 2.7 Individual MRI profiling and GACS (new)
Input: FreeSurfer/FastSurfer regional statistics (instant), or a T1 MRI processed by FastSurfer
(Henschel et al., 2020) in segmentation-only (volumes, minutes) or full mode (thickness, ~1 h).
Each region is converted to a z-score with a normative model fitted to a reference cohort
(linear age, sex and ICV adjustment when n >= 30; mean/SD otherwise; predictive inflation
sqrt(1 + 1/n)). For each disorder: r_MRI = correlation between the subject's z-map and the ENIGMA
d-map (cortex + subcortex; cortical spin-test p), r_gene = correlation between the subject's
thickness z-map and the negated VulnMap vulnerability map, and
GACS = tanh(0.5 atanh(r_MRI) + 0.5 atanh(r_gene)). An effect-size log-likelihood ratio
sum_i(z_i d_i - d_i^2/2) is reported as a secondary score. Proof-of-concept validation used the
ENIGMA Toolbox example cohort (10 temporal-lobe epilepsy patients, 10 controls) with
leave-one-out normative models.

## 2.8 Software and reproducibility
Python 3.14, numpy 2.x, pandas, scipy, abagen 0.1.3 (with a documented numpy-2 compatibility
shim), nilearn, brainsmash. Seed 42 throughout. All headline numbers are written to
`results_summary.json` by `scripts/run_pipeline.py`; the hypothesis table is generated from it
with pre-stated decision rules. Code and tests: [repository URL].

# 3. Results

All numbers below are produced by `scripts/run_pipeline.py` (FAST mode: 1,000 enrichment
permutations; 10,000 spins) and stored in `results_summary.json`.

## 3.1 Data
82 Desikan-Killiany regions x 13,449 genes (6 donors; DS >= 0.1). Two regions had low coverage
(left and right frontal pole). 14 of 15 disorders had >= 10 harmonised genes at p < 5e-8
(Huntington's disease: 1 gene).

## 3.2 H1 - regional enrichment and null models
At p < 5e-8, 22 region-disorder tests were FDR-significant under the naive null, 32 under the
matched null and 27 under the Moran's-I spatial null (4 disorders: ADHD 12 regions, schizophrenia
9, Alzheimer's 4, MDD 2). Spatial matching therefore did **not** shrink findings. Risk-gene sets
had genome-typical spatial autocorrelation (median percentile of Moran's I 0.49-0.54 across
disorders), so matching on it barely changes the null. H1 is supported in its weak form (signal
survives) but the "shrinkage" narrative of earlier drafts is not.

## 3.3 H2 - alignment with ENIGMA cortical thinning (Fig. 3)
Across 64 Pearson tests (8 disorders x 2 thresholds x 4 nulls), 27 were nominally significant
parametrically, 20 under spin tests and 19 after FDR. For the primary analysis (5e-8, naive),
OCD showed the hypothesised negative alignment (higher risk-gene expression, more thinning;
r = -0.41, p_spin = 0.003, FDR 0.019) whereas ADHD showed a positive alignment (r = +0.56,
p_spin = 0.002) despite ADHD's near-zero ENIGMA thickness effects. Schizophrenia (r = +0.05),
bipolar (+0.19), MDD (-0.19), autism (-0.22), epilepsy (-0.26) and Parkinson's (-0.17) were not
significant after spin correction.

## 3.4 H3 and H5 - cross-disorder similarity is explained by polygenic convergence (Fig. 6)
Naively, psychiatric maps were strongly similar (within-psychiatric mean r = 0.84 vs 0.41 for
psychiatric-neurodegenerative pairs; permutation p = 0.001), replicating the typical H3 result.
However, two disjoint random gene sets become increasingly similar as their size grows (mean
r = 0.04 at k = 5, 0.43 at k = 100, 0.84 at k = 800; Fig. 6A). For each of the 91 disorder pairs
we compared the observed similarity with random pairs matched on both sizes and on the number of
shared genes. The null reproduced 101% (naive) and 103% (gradient-matched) of the mean observed
similarity (mean observed r = 0.52, mean null r = 0.55), and **no pair exceeded its null after FDR**
(0/91 under both nulls; Fig. 6C-D). The most similar pairs (OCD-Tourette r = 0.98, autism-
schizophrenia r = 0.95, bipolar-schizophrenia r = 0.93) were all within 0.03 of their null
expectation. Disorder gene sets aligned more with AHBA PC1 (29.8% of expression variance) than
random sets of equal size (e.g. schizophrenia |r| = 0.61 vs 0.17 expected), motivating the
gradient-matched null, which did not change the conclusion.

## 3.5 H4 - robustness and cell types (Fig. 4-5)
Maps were stable across GWAS thresholds (median r = 0.92) but showed low between-donor
reliability (ICC(2,1) median 0.12, range -0.03 to 0.44), indicating that donor-level maps are
noisy and group-level results rely on averaging six brains. Canonical cell-type marker scores
explained a median R^2 = 0.59 (range 0.14-0.78) of map variance; microglia was most often the top
predictor. H4 is partially supported.

## 3.6 Individual MRI profiling (Fig. 7)
In the ENIGMA Toolbox example cohort, similarity to the ENIGMA epilepsy signature was higher in
TLE patients than controls (AUC = 0.72; median rank of the epilepsy signature 2 of 8 in patients
vs 4 in controls), but epilepsy was the single best match for only 1/10 patients. The effect-size
likelihood ratio performed worse (AUC = 0.55) because, with a 9-subject reference, it is dominated
by global thickness offsets.

# 4. Discussion

**Main finding.** The high similarity of psychiatric vulnerability maps, a frequently reported
imaging-transcriptomic result, is what one expects from any two large gene sets sharing as many
genes as these do. Averaging hundreds of genes collapses each map onto the genome-average
expression pattern, and GWAS sets for related disorders share 100-290 genes. Once size and
overlap are matched, no excess shared topography remains. This does not mean psychiatric
disorders have no shared biology; it means this particular measurement cannot detect it, and
published cross-disorder topographies should be re-tested against size- and overlap-matched
nulls. The decomposition implemented here makes that test routine.

**Spatial nulls.** Gene-level Moran's-I matching did not shrink regional enrichment because GWAS
genes are not unusually spatially autocorrelated. Set-level properties (size, overlap, co-
expression) appear to matter more than gene-level ones, consistent with Fulcher et al. (2021).

**MRI alignment.** Only OCD showed the hypothesised alignment robust to spin testing; ADHD's
positive association with near-zero effect-size maps cautions against interpreting signs when
the imaging signal is weak.

**Translational module.** The individual module shows the full path from a T1 scan to a ranked,
explainable disorder-similarity profile. The pilot AUC of 0.72 indicates feasibility, not
diagnostic validity; larger cohorts with proper normative references (e.g. BrainCharts) are
required. In light of H5, the genetic component of GACS should use convergence-corrected maps.

**Methodological corrections.** During this work we found and fixed several errors in the
earlier pipeline that would invalidate published conclusions: positional region relabelling that
scrambled 48/82 regions, hand-typed placeholder ENIGMA values, mirrored hand-typed sphere
coordinates, expression-based instead of physical distances in the spatial null, and simulated
values in two figures. We report this as a cautionary example for pipeline validation.

# 5. Limitations

* The co-expression-matched spatial null is not yet implemented; "spatial_coexpr" and
  "spatial_surrogate" are the same Moran's-I-matched null.
* AHBA has six adult donors, only two with right-hemisphere samples; maps are left-mirrored.
* GWAS Catalog nearest-gene mapping is not causal-gene assignment; MAGMA or fine-mapped genes
  would sharpen sets.
* Several disorders (Alzheimer's, ALS, FTD, MS, Tourette, migraine, Huntington's) lack ENIGMA maps
  in the toolbox and were excluded from H2; Huntington's and FTD have too few genes.
* The individual validation cohort is tiny (n = 20) and single-disorder; results are a feasibility
  demonstration, not clinical evidence.
* The normative reference shipped for demonstration (n = 10) is far too small for real use.

# References (to be formatted)
Alexander-Bloch et al. 2018 NeuroImage; Arnatkeviciute et al. 2019 NeuroImage; Burt et al. 2020
NeuroImage; Fulcher et al. 2021 Nat Commun; Hawrylycz et al. 2012 Nature; Hawrylycz et al. 2015
Nat Neurosci; Henschel et al. 2020 NeuroImage; Kochunov et al. 2019 Hum Brain Mapp / 2021;
Lariviere et al. 2021 Nat Methods; Markello et al. 2021 eLife; Markello and Misic 2021 NeuroImage;
Rutherford et al. 2022 eLife; Wei et al. 2022 (null models in imaging transcriptomics); van Erp et
al. 2018; Hibar et al. 2018; Schmaal et al. 2017; Hoogman et al. 2019; van Rooij et al. 2018;
Boedhoe et al. 2018; Whelan et al. 2018; Laansma et al. 2021.
