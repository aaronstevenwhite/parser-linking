---
title: "Valuing a trace and averaging over analyses"
description: "The two parameters of the linking model that concern analyses: the probability the parser assigns to an analysis and the cost assigned to it."
---

## Valuing a trace and averaging over analyses

A linking model has two parameters that concern analyses: the probability the parser assigns to an analysis and the cost assigned to that analysis. We first hold the parser law fixed and vary the cost. For learned valuations, let $\tau(c)$ be the type of a commitment or an operation and replace its fixed weight $v(c)$ with $v_\eta(c)=v(c)\exp\eta_{\tau(c)}$.

The constraint $\sum_k\eta_k=0$ over learned types makes the geometric mean of the multipliers one. Under a homogeneous readout, this removes the exchange between a global scale on the costs and the response coefficient.

The weights are estimated on training recordings, and shrinkage is selected on development recordings. A parser reweighting experiment would change the law itself and is a separate comparison.

Some readouts can be averaged without enumerating the derivations. Suppose an edge $e$ has weight $p_e$ and contributes an additive feature $f_e$, and map $e$ to $(p_e,p_e f_e)$. Given a commutative weight [semiring](https://en.wikipedia.org/wiki/Semiring) and a semimodule of features, the first-order expectation semiring of [Eisner (2002)](https://doi.org/10.3115/1073083.1073085) has operations

$$
\begin{aligned}
(a,u)\oplus(b,v)&=(a+b,u+v), \qquad 0_{\oplus}=(0,0),\\
(a,u)\otimes(b,v)&=(ab,b\,u+a\,v), \qquad 1_{\otimes}=(1,0).
\end{aligned}
$$

The weight operations are associative and distribute, and the semimodule action distributes over addition of both weights and features. These laws give the same value for an expanded sum over derivations and a packed computation that shares subderivations. With nonnegative real weights, the goal evaluates to $(Z,H)$ where

$$
Z=\sum_d p(d),\qquad H=\sum_d p(d)\sum_{e\in d}f_e,\qquad
\mathbb E[f(D)]=H/Z
$$

for $Z>0$. [Li and Eisner (2009)](https://doi.org/10.3115/1699510.1699517) extend this semiring to second moments and compute such moments over packed translation forests.

With an exponential tilt $p_\eta(d)=p_0(d)\exp(\eta^\top f(d))$, $\nabla_\eta\log Z_\eta=\mathbb E_\eta[f(D)]$ under the normalized tilted law, assuming the sums and derivatives exist. This identity gives a parser reweighting and its derivatives when the features factor over edges. Width, transport, and some interval readouts do not factor in this way, since they require access to a projected graph, a distribution, or a trace. They can be evaluated there, or on an augmented packed state when that representation retains the needed structure.

**Average measure and predictive mixture.** Let $D$ be a parser trajectory and let $C_D$ be its history of readouts, aligned to word events and intervals. An encoding that uses the average readout has a predictive density of the form $p(y\mid \mathbb E[C_D],\theta)$. The trajectory mixture has density $\mathbb E_D[p(y\mid C_D,\theta)]$. A linear mapping can give the same predicted mean under the two constructions, while varying component means changes the mixture's variance and log density. For a nonlinear mapping, even the means can differ.

The construction under test is declared before fitting. For a trajectory mixture, one compatible trajectory is evaluated throughout each likelihood calculation, including overlapping time windows, which preserves dependence across readouts from the same trajectory. A causal prior on trajectories can be specified by $\prod_t p_G(S_t\mid S_{<t},w_{\le t})$, where each factor receives input permitted by its cut. An analysis that smooths earlier decisions using later words uses a replay horizon and belongs to a separate comparison.

The average-readout analysis is the first crossed fit. It can be compared with mixture fits on cells for which the parser exposes a usable joint law.

## Formal and lexical expectations from each language model

[Roark et al. (2009)](https://doi.org/10.3115/1699510.1699553) derive lexical and syntactic expectation measures from the successive operations of a lexicalized incremental top-down parser. Their additive partition follows the parser's own factorization.

[Arehalli et al. (2022)](https://doi.org/10.18653/v1/2022.conll-1.20) obtain CCG supertag expectations from a neural language model and use them together with ordinary word surprisal in reading-time models. Their syntactic score is $-\log\sum_c p_{\mathrm{pre}}(c)q_{\mathrm{post}}(c)$, using a prior and posterior over supertags at the observed word. It predicts difficulty under ambiguity, though it underestimates the human garden-path effect in their tests. Both studies are precedents for linking separate lexical and formal predictors to a response.

[Heilbron et al. (2022)](https://doi.org/10.1073/pnas.2201968119) aggregate GPT-2 lexical predictions to part-of-speech expectations and study their contributions alongside other predictions in naturalistic EEG and MEG. Their study is a precedent for using multiple linguistic projections of a single model on acquisition-aligned observations.

In a study of the model's own computations, [Eisape et al. (2022)](https://doi.org/10.18653/v1/2022.findings-emnlp.203) intervene on GPT-2 activations using their MLP Action Probe and shift the model's preference at an ambiguity between an object noun phrase and a zero-complement analysis. The construction below makes a weaker claim about the model. An external parser can identify how probability is distributed among outcomes that the design defines, whereas evidence about which internal computations produce that distribution would require an intervention or a separate test of the model.

### A joint law over words and formal outcomes

Let $h=w_{<t}$ and let $p_M(w\mid h)$ be the next-word law for language model $M$ under a declared scoring protocol. For each candidate $w$, the parser $G$ estimates $q_G(z_3\mid h,w)$ over its formal outcomes for that candidate. The parser, its calibration, and its search policy are fixed across the language-model sample, and every candidate starts from the same state at prefix $h$. The finest outcome records the category assigned to the word, its grammatical features, and the commitments or operations licensed by the word at this cut, whereas the two coarser outcomes retain the category and features, and the category alone.

Writing $\rho_{32}\colon Z_3\to Z_2$ and $\rho_{21}\colon Z_2\to Z_1$ for the forget maps gives $q_2=(\rho_{32})_*q_3$ and $q_1=(\rho_{21})_*q_2$. Each coarsening sums over the entire preimage. Thus the three projections give three estimates of the formal update under the same parser annotation and word law.

For each projection $\ell$, the joint law and its formal prior are

$$
p_\ell(w,z\mid h)=p_M(w\mid h)q_\ell(z\mid h,w),\qquad
p_\ell(z\mid h)=\sum_v p_M(v\mid h)q_\ell(z\mid h,v).
$$

Each $q_\ell$ is normalized, so summing the joint over $z$ gives $p_M(w\mid h)$. This construction makes the prior over formal outcomes depend on how $M$ distributes probability over possible continuations of the same prefix. The prior is thus computed from candidate continuations, and the analyses of the words that happened to be recorded do not enter it.

### The additive identity

For a word with positive probability and each $z$ with $q_\ell(z\mid h,w)>0$, Bayes's rule gives

$$
\log\frac{q_\ell(z\mid h,w)}{p_\ell(z\mid h)}
=\log p_\ell(w\mid h,z)-\log p_M(w\mid h).
$$

Averaging this equality under $q_\ell(z\mid h,w)$ and rearranging yields

$$
\begin{aligned}
S_M(w,h)&=-\log p_M(w\mid h)=F_{M,\ell}(w,h)+L_{M,\ell}(w,h), \tag{1}\\
F_{M,\ell}(w,h)&=D_{\mathrm{KL}}\big(q_\ell(Z\mid h,w)\Vert p_\ell(Z\mid h)\big),\\
L_{M,\ell}(w,h)&=\mathbb E_{q_\ell(Z\mid h,w)}[-\log p_\ell(w\mid h,Z)].
\end{aligned}
$$

The first term measures the update about the chosen formal object, and the second averages lexical surprisal within that outcome over the parser's analyses of the word. Both terms are nonnegative. For a deterministic category assignment $z_w$, the formal term is $-\log p_\ell(z_w\mid h)$ and the lexical term is $-\log p_\ell(w\mid h,z_w)$, but the identity also applies when the word has several possible formal outcomes.

[Zhou et al. (2026, §3.2)](https://doi.org/10.18653/2026.emnlp-main.1805) apply an earlier decomposition to syntactic belief update and call the second term reconstruction information. Their comparison of Rényi divergences motivates revision measures beyond the KL update, though the additive identity here uses KL.

The [expectation scorer](../../../benchmarks/shared/expectation_scores.py) evaluates (1) on a finite support. It normalizes the candidate log weights of $M$ over the candidates with finite weight, forms the prior $p_\ell(z\mid h)$ by summing the parser's outcome distributions under those weights, and computes

$$
F=\max\Big\{0,\ \sum_z q(z)\big[\log q(z)-\log p(z)\big]\Big\},\qquad
L=\sum_z q(z)\max\big\{0,\ \log p(z)-\log p(w)-\log q(z)\big\},
$$

where $q=q_\ell(\cdot\mid h,w)$ for the observed word, $p(z)=p_\ell(z\mid h)$, and $p(w)=p^C_M(w\mid h)$ is the normalized probability of the observed word. The summand of $L$ is $-\log p_\ell(w\mid h,z)$ by Bayes's rule. Both quantities are nonnegative in exact arithmetic, and the two bounds at zero remove negative values that arise from rounding.

The scorer rejects a word for which $|F+L-S|$ exceeds $10^{-8}$ nats, at every surprisal, and the code that reads the score tables applies the same absolute bound. The [expectation checks](../../../../../checks/test_factorial_expectations.py) place a discrepancy at a word of 40 nats in the scorer's input and in a table row, and they require a discrepancy of $5\times10^{-9}$ to be accepted and one of $3\times10^{-8}$ to be refused.

The scorer writes $S$, $F$, and $L$ as the columns `matched_word_surprisal`, `formal_belief_update`, and `conditional_lexical_surprisal`, with an availability indicator, for the projections named `category`, `features`, and `operations`.

For two adjacent projections, write $z_f$ for the fine outcome and $z_c=\rho(z_f)$ for the coarse outcome. The KL chain rule gives the amount of update lost when distinctions are forgotten:

$$
F_f-F_c=
\mathbb E_{q_c(z_c\mid h,w)}
 D_{\mathrm{KL}}\big(q_f(z_f\mid h,w,z_c)\Vert p_f(z_f\mid h,z_c)\big)
 \ge 0.
$$

Thus $F_1\le F_2\le F_3$ and $L_1\ge L_2\ge L_3$ on the same word law, with equality when the corresponding conditional fine distributions agree, and the total is constant. These equalities and inequalities are checks on the joint estimation. The [projection check](../../../benchmarks/neural/factorial_predictors.py) requires equal word scores, nondecreasing formal scores, and nonincreasing lexical scores across the three projections to within $10^{-8}$.

The interpretation of $L_\ell$ depends on the projection, since grammatical information can still affect which lexical item is favored within an outcome.

### Word support, truncation, and left context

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

The identity holds for this normalized distribution. It is analyzed with autoregressive scores restricted to the same support, and that comparison is reported separately from native word probabilities. The probability normalization and the conditioning information are thus fixed within a comparison.

A candidate with unsupported analysis receives the reserved formal outcome $\bot$, which retains the candidate's probability in the joint and survives each forget map.

Separate provenance records the parser's failure, search truncation, or unsupported input. The stored record holds the marginal mass of $\bot$ and whether the observed word maps there. A formal comparison whose declared coverage rule fails remains unavailable.

If a scorer needs a floor, one option is a smooth mixture $\widetilde p=(1-\epsilon)p+\epsilon\nu$ with a fixed $0<\epsilon<1$ and a reference law $\nu$ that has positive mass on each word in the declared alphabet. In that case $S,F,L$ are recomputed under $\widetilde p$ and the result is labeled as smoothed. A true zero-probability observed event has infinite surprisal under the unsmoothed law.

When an entire cell lacks a prerequisite, that cell is omitted from the matched contrast and the missing prerequisite is reported. For occasional unavailability within a supported cell, one declared protocol is to give the missing word's readout zero event amplitude and to include a separate availability indicator in both the baseline and the augmented fit.

For sampled recordings, this indicator is aligned to the same evidence boundary as the measure. The indicator distinguishes this modeled absence from an available readout of zero. The evaluated observations, timing, and missingness treatment are matched in each contrast.

### Regression residuals and the formal split

A cross-fitted regression asks a different question about overlap. If $U_t$ is a fixed set of parser measures and $X_t$ a set of permitted word controls, fit $g_M$ on training text to predict $S_M$ and evaluate

$$
R_{M,t}=S_M(w_t,h_t)-\widehat g_M^{(-b)}(U_t,X_t)
$$

on a held-out text block $b$. The predictions of $g_M$ quantify how much surprisal is recoverable from the specified measures under its fitting rule. The residual changes if the predictors, function class, or training text changes, and its values can be negative.

This comparison can be reported alongside the additive split as a measure of statistical overlap. The conditional lexical term $L_\ell$, in contrast, is defined by a probability law, and it can still include grammatical information within the chosen formal outcome.

## References

- Arehalli, S., Dillon, B., & Linzen, T. (2022). Syntactic surprisal from neural models predicts, but underestimates, human processing difficulty from syntactic ambiguities. *Proceedings of the 26th Conference on Computational Natural Language Learning*, 301–313. [doi:10.18653/v1/2022.conll-1.20](https://doi.org/10.18653/v1/2022.conll-1.20)
- Eisape, T., Gangireddy, V., Levy, R., & Kim, Y. (2022). Probing for incremental parse states in autoregressive language models. *Findings of the Association for Computational Linguistics: EMNLP 2022*, 2801–2813. [doi:10.18653/v1/2022.findings-emnlp.203](https://doi.org/10.18653/v1/2022.findings-emnlp.203)
- Eisner, J. (2002). Parameter estimation for probabilistic finite-state transducers. *Proceedings of the 40th Annual Meeting of the Association for Computational Linguistics*, 1–8. [doi:10.3115/1073083.1073085](https://doi.org/10.3115/1073083.1073085)
- Heilbron, M., Armeni, K., Schoffelen, J.-M., Hagoort, P., & de Lange, F. P. (2022). A hierarchy of linguistic predictions during natural language comprehension. *Proceedings of the National Academy of Sciences*, 119(32), e2201968119. [doi:10.1073/pnas.2201968119](https://doi.org/10.1073/pnas.2201968119)
- Li, Z., & Eisner, J. (2009). First- and second-order expectation semirings with applications to minimum-risk training on translation forests. *Proceedings of the 2009 Conference on Empirical Methods in Natural Language Processing*, 40–51. [doi:10.3115/1699510.1699517](https://doi.org/10.3115/1699510.1699517)
- Roark, B., Bachrach, A., Cardenas, C., & Pallier, C. (2009). Deriving lexical and syntactic expectation-based measures for psycholinguistic modeling via incremental top-down parsing. *Proceedings of the 2009 Conference on Empirical Methods in Natural Language Processing*, 324–333. [doi:10.3115/1699510.1699553](https://doi.org/10.3115/1699510.1699553)
- Zhou, A., Stanojević, M., & Hale, J. T. (2026). Syntactic belief update as the driver of garden path processing difficulty. *Proceedings of the 2026 Conference on Empirical Methods in Natural Language Processing*, 41137–41156. [doi:10.18653/2026.emnlp-main.1805](https://doi.org/10.18653/2026.emnlp-main.1805)
