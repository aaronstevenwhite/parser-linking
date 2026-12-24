---
title: "The 100-model crossing"
description: "The sample of 100 language-model checkpoints that is frozen before the factorial assessment is inspected."
---

## The 100-model crossing

A sample of 100 checkpoints is frozen before the factorial assessment is inspected. The sample starts with documented families and uses matched comparisons to distinguish model size, architecture, and training regime where coverage permits. Base and instruction-tuned versions of a checkpoint test a within-lineage change when both exist, and a sequence of checkpoints from the same pretraining run gives a training-budget contrast.

Differences between dense Transformers, state-space models, and hybrids are estimable where parameter counts and training conditions overlap. Checkpoints from one recipe are related observations.

The manifest records repository and revision, nominal context length, vocabulary size, architecture, attention and position scheme where documented, training regime, and total and active parameter counts. The scoring receipt must identify the tokenizer and the effective left context actually used. Documented training budgets are recorded, and missing values are marked.

The sample's rank and overlap are examined before interactions are fitted, including whether dropping one lineage removes a planned level. This check is needed because the candidate inventory includes reasoning checkpoints only among dense Transformers, and includes state-space and hybrid checkpoints only among base models. Stratum quotas are set after the matched sets and scoring contracts are verified and before assessment outcomes are examined. The [checkpoint panel](model_sample.qvr.md) records the pinned revisions and the estimability analysis.

For a candidate pool, let $x_m$ be an inclusion indicator, let $I_{mg}$ mark membership in design stratum $g$, and let $n_g$ be its provisional target count. A concrete panel selection minimizes $\sum_g w_g|\sum_m I_{mg}x_m-n_g|$ subject to $\sum_m x_m=100$ and the inclusion of both members of each selected matched comparison. The weights $w_g$ and the caps within a lineage are fixed using coverage and documentation.

Before the panel is frozen, each planned contrast is checked for membership in the row space of its design matrix. Equivalently, a coefficient contrast must be orthogonal to every direction in the design's null space. Under a rank deficiency, the estimable contrasts are kept and the levels that remain confounded are reported.

**Comparisons within a checkpoint.** Let $B$ denote the common acoustic, word, and parser-search controls, and let $C_j$ be one eligible measure cell. For each $M$, the following table pairs each of four word-expectation baselines with the fit that adds $C_j$ to it.

| Word expectations | Matched baseline | Augmented fit |
| --- | --- | --- |
| Intact surprisal | $B+S_M$ | $B+S_M+C_j$ |
| Category split | $B+F_{M,1}+L_{M,1}$ | $B+F_{M,1}+L_{M,1}+C_j$ |
| Category and feature split | $B+F_{M,2}+L_{M,2}$ | $B+F_{M,2}+L_{M,2}+C_j$ |
| Finest split | $B+F_{M,3}+L_{M,3}$ | $B+F_{M,3}+L_{M,3}+C_j$ |

Each baseline is fitted once per analysis regime and matched observation set. The intact row has a single surprisal link, whereas the split rows learn separate links for $F$ and $L$. When those links are linear, share their anchors and lag basis, and have equal coefficients, $F+L=S$ recovers the intact link.

The comparison thus concerns the estimable difference between links as well as the additional fit from including $C_j$. The operators, parameter budget, and fitting rule for $C_j$ are the same in the intact and split comparisons.

The four rows yield at most $4+4\cdot44=180$ distinct fits per checkpoint in one modality and scoring regime. Across 100 eligible checkpoints, that is at most 18,000 fits and 17,600 matched gains per modality and scoring regime. These counts assume complete cell availability and one common observation set in each row.

The parser-only columns depend on the parser and stimulus, so they can be computed once for a frozen parser and reused across checkpoints. The prior over formal outcomes involves $p_M$ and is calculated separately for each language model and scoring regime. The parser's annotation of a word candidate can be reused when the candidate, prefix, and parser state agree. Digests are retained for each stimulus, parser checkpoint and feature table, scoring manifest, candidate policy, projection, and assembly, which separates changes in a feature computation from changes in the fit.

**Contrasts over measures.** Let $D_j$ be the held-out gain for cell $j$ relative to its matched word-expectation baseline. A factor contrast between levels $a$ and $a'$ within one block is

$$
\mathcal C(a,a')=\frac{1}{|J|}
 \sum_{k\in J}\big(D_{a,k}-D_{a',k}\big),
$$

where $J$ contains the matched settings of the remaining factors. The model, parser, rows, folds, and scoring regime are the same for both cells in each difference.

A difference of two such contrasts specifies an interaction. For instance, the difference between trace and endpoint measurements may be larger for withdrawals than for introductions.

For confirmatory interpretation, the contrasts, their grouping, and the multiplicity procedure are frozen before independent recordings are scored. Uncertainty is estimated from paired listener or recording blocks, and model-lineage-level variation is reported alongside checkpoint-level variation. A gain common to several checkpoints from one family can thus be distinguished from a gain that recurs across independent families.

## Matched fits on the full EEG and MEG assemblies

The development benchmark uses the locked Alice EEG assembly of 39 listeners and 60 common channels and the locked MEG-MASC assembly of 196 acquisitions from 27 listeners, with 3,381 annotated story segments and 208 common sensors. Both use 20 Hz recordings. In the benchmark split, the EEG assessment consists of eight listeners to the same chapter, whereas the MEG split uses tasks 0 and 1 for training, task 2 for development, and task 3 for assessment. Task 3 tests new story segments and can include listeners whose other tasks contributed to training.

The pooled analysis records each acquisition's clock, geometry, annotation intervals, and calibration mask. The [neural guide](../neural.qvr.md) describes the assembly and the benchmark fits.

**Alignment and response model.** A feature enters a fit only after the cut at which the parser has computed it. For spoken text, after-word features such as $S,F,L$ and realized update costs use the word offset, as in the [benchmark fits](../neural.qvr.md#predictors-and-anchors). A state available before the word can be held over the interval in which it was available, honoring resets and gaps. A measure computed using the word that triggers a parser restart becomes available at that word's offset.

The 44 initial readouts are defined at the end of each scan window and enter as offset events. The anchor is part of a cell's analysis contract and stays fixed when the language model or its scoring regime changes.

Represent predictor $j$ in recording $r$ by a signed measure $X_{r,j}$ on that recording's clock. A word event has an atom at its anchor, and a held state contributes a density on its availability interval. If $k_\ell$ is lag basis function $\ell$ of the [source model](meeg_models.qvr.md#lag-basis-and-design-matrix), the lagged predictor at sample $\tau$ is

$$
Z_{r,j,\ell}(\tau)=\int k_\ell(\tau-s)\,dX_{r,j}(s).
$$

Let $A_r$ be the fixed calibrated lead field from the common source basis to that recording's sensors and let $\beta_{j,\ell}$ be source coefficients. The predicted mean response has the form

$$
\mu_r(\tau)=b_r(\tau)+A_r\sum_{j,\ell}\beta_{j,\ell}Z_{r,j,\ell}(\tau).
$$

The nuisance term and predictors include the same acoustic envelope and onsets, ordinary word controls, and search indicators in each matched comparison. The EEG reference, MEG geometry, calibration, segmentation, rejection masks, lag basis, and penalty-selection rule are held fixed. The primary time-course comparisons use the triangular lag basis of the source model and a common residual family across paired fits.

The EEG fits estimate Student AR(2) innovations in 59 orthonormal coordinates of the average-reference range, and the MEG fits use the retained sensor coordinates. A comparison that uses both Gaussian and Student autoregressive innovations treats the residual family as a separate condition and compares predictors within each condition.

A later analysis can allow the parser measure to modulate response gain or latency. For instance, an anchored event can contribute $A_t k(\tau-a_t-\lambda_t)$ with $A_t=A_{0t}\exp(\gamma C_t)$ and a bounded nonnegative delay $\lambda_t$ depending on the same measured state. The gain-only and latency-only models can be compared on the same held-out observations with the same nuisance terms. The finding of [Slaats et al. (2024)](https://doi.org/10.1162/nol_a_00155) about timing motivates this extension, though the first factorial analysis compares measure definitions while the encoding form is fixed.

**Scoring and scope.** Parameters are estimated on training observations, and regularization and other declared choices are selected on development observations. The assessment refits with the selected settings and evaluates held-out recordings with aligned masks. For an evaluation block $r$ with $N_r$ scored sensor samples, the paired gain is

$$
D_{r,M,\ell,j}
= \frac{\log p_{\mathrm{aug}}(y_r)-\log p_{\mathrm{base}}(y_r)}{N_r}.
$$

Both densities use the same observed response, including the same conditional history for autoregressive terms. One scored sample is a retained reference-coordinate sample in EEG and a sensor sample in MEG.

Differences are reported in nats per scored sample, and the paired block differences are aggregated under a declared listener weighting. In MEG, blocks are combined within listener before listeners are resampled, and differences can also be reported by held-out task or story. Sensor sample counts are reported as coverage, and the listener or declared recording block is the unit of paired inference.

The [summary script](../../../benchmarks/neural/factorial_results.py) computes the interval for each gain and contrast by a paired listener [bootstrap](https://en.wikipedia.org/wiki/Bootstrapping_(statistics)). It resamples listeners with replacement 2,000 times, keeps each sampled listener's blocks under both fits, and reports the 2.5th and 97.5th percentiles of the resampled mean difference. The intervals are pointwise, with no adjustment for the number of cells.

The locked assemblies have already been used for model development and assessment. Against the matched audio and GPT-2 baseline, the [follow-up assessment](follow_up.qvr.md#follow-up-assessment) reports a lower EEG score with Gaussian AR(2) innovations and listener intervals that include zero in both modalities with Student AR(2) innovations whose scale does not depend on the predictors. The factorial runs on those assemblies are thus further development fits.

An independent evaluation requires recording cohorts whose responses were never used to select the parser features, formal projections, model sample, or encoding rules. Generalization to new listeners and generalization to new stories are separate claims, and the choice of an independent cohort needs to keep those splits apart.

## References

- Slaats, S., Meyer, A. S., & Martin, A. E. (2024). Lexical surprisal shapes the time course of syntactic structure building. *Neurobiology of Language*, 5(4), 942–980. [doi:10.1162/nol_a_00155](https://doi.org/10.1162/nol_a_00155)
