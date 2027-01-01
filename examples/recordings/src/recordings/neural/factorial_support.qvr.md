---
title: "Word support, truncation, and left context"
description: "The candidate words, left context, and treatment of unavailable analyses under which surprisal is divided into formal and lexical terms."
---

## Word support, truncation, and left context

The [additive identity](factorial_expectations.qvr.md#the-additive-identity) divides the surprisal $S_M(w,h)$ of a word $w$ after a prefix $h$ into a formal term $F$ and a lexical term $L$, and it presupposes a normalized law $p_M(w\mid h)$ over whole words and an analysis of every candidate word. A language model and a parser do not supply these directly. The model assigns probabilities to tokens, a comparison across models requires one set $C(h)$ of candidate words at each prefix, and the parser may return no analysis for a candidate.

This page states the conventions that fix these choices: (i) how a word law is obtained from token probabilities and restricted to $C(h)$; (ii) the left context under which each word is scored; and (iii) how a word or an analysis that is unavailable enters the scores. It uses the notation of the additive identity.

An autoregressive model provides conditional probabilities for tokens, whereas a normalized whole-word law requires a declared start and completion rule for the linguistic unit. For a native law, generated continuations are partitioned by their first complete unit, and the probabilities of the compatible token paths are summed. In schematic form, writing $\mathcal T_h(w)$ for the disjoint stopping paths that yield $w$,

$$
p_M(w\mid h)=\sum_{\boldsymbol t\in \mathcal T_h(w)}
    \prod_{j=1}^{|\boldsymbol t|}
    p_M(t_j\mid \operatorname{tok}(h),t_{<j}).
$$

The convention records the treatment of punctuation, separators, sentence end, and token paths that cross a boundary. A scorer that sums log probabilities along the recorded tokenization produces a useful raw word-aligned column, though an exact partition of that column requires a verification that it corresponds to the same next-unit event law.

The stored record holds the actual left context used to score each word. A comparable text-level context window is imposed across models, and all predictors from a word use the same onset and offset alignment.

For a finite-support comparison, the candidate policy is fixed before fitting and kept across models. An inductive protocol selects $C(h)$ using only the permitted prefix and a candidate inventory frozen outside the assessment transcripts. The development protocol used here fixes $C$ to all normalized word forms in the locked stimuli. Its vocabulary is thus transductive, because the transcripts determine the set, even though each candidate's score uses only left context.

If the native mass $m_C=\sum_{w\in C(h)}p_M(w\mid h)$ is positive, restrict and renormalize as $p_M^C(w\mid h)=p_M(w\mid h)/m_C$ for $w\in C(h)$. Then $S_M^C=S_M+\log m_C$ on the common set. This restricted score and the corresponding restricted factors are used together.

A protocol that retains a single pooled tail can instead assign the tail an explicit word symbol and an annotation distribution, in which case the fitted factors describe the resulting outcome space, including the tail. The reports give excluded words, retained word mass when known, and coverage by model, projection, and recording.

Models without native next-word probabilities require a separate scoring protocol. For masked models, a possible protocol iteratively scores tokens with a mask following the permitted left context and the candidate tokens already entered. Each query contains only the permitted left context, the preceding candidate tokens, and the mask and boundary markers declared by the scoring protocol, and the same boundary rule applies to all candidates. Given scores $a_M(w,h)$ on the common support, define

$$
\widetilde p_M^C(w\mid h)=
\frac{\exp a_M(w,h)}{\sum_{v\in C(h)}\exp a_M(v,h)}.
$$

The additive identity holds for this normalized distribution. It is analyzed with autoregressive scores restricted to the same support, and that comparison is reported separately from native word probabilities. The probability normalization and the conditioning information are thus fixed within a comparison.

A candidate with unsupported analysis receives the reserved formal outcome $\bot$, which retains the candidate's probability in the joint and survives each forget map.

Separate provenance records the parser's failure, search truncation, or unsupported input. The stored record holds the marginal mass of $\bot$ and whether the observed word maps there. A formal comparison whose declared coverage rule fails remains unavailable.

If a scorer needs a floor, one option is a smooth mixture $\widetilde p=(1-\epsilon)p+\epsilon\nu$ with a fixed $0<\epsilon<1$ and a reference law $\nu$ that has positive mass on each word in the declared alphabet. In that case $S,F,L$ are recomputed under $\widetilde p$ and the result is labeled as smoothed. A true zero-probability observed event has infinite surprisal under the unsmoothed law.

When an entire cell lacks a prerequisite, that cell is omitted from the matched contrast and the missing prerequisite is reported. For occasional unavailability within a supported cell, one declared protocol is to give the missing word's readout zero event amplitude and to include a separate availability indicator in both the baseline and the augmented fit.

For sampled recordings, this indicator is aligned to the same evidence boundary as the measure. The indicator distinguishes this modeled absence from an available readout of zero. The evaluated observations, timing, and missingness treatment are matched in each contrast.
