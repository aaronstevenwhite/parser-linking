---
title: "The parser distinctions that a recording can resolve"
description: "Conditions under which an experiment can distinguish two hypotheses about a parser, for reading times, EEG, fMRI, gaze-contingent displays and comprehension questions."
---

Two hypotheses about parsing can differ in what they say about the parser's states and nonetheless make the same predictions for an experiment. An experiment can distinguish them only if its recordings have different distributions under the two.

Let $x$ be a hypothesis about the parser, possibly a probability distribution over its histories, and let $K_e(x)$ be the distribution of everything recorded under experimental design $e$. Two hypotheses are *observationally equivalent* for a set of designs $\mathcal E$ if

$$K_e(x) = K_e(x') \quad \text{for every } e \in \mathcal E.$$

This page considers five cases: (i) averaging a predictor before relating it to reading times; (ii) EEG designs that change how often each of several histories occurs; (iii) the loss of information in fMRI; (iv) eye movements that determine what is read next; and (v) comprehension questions asked after reading. The arguments below are stated in prose and are not checked by the type checker. The two modules listed under [Run the examples](#run-the-examples) test numerical instances of cases (i), (ii), (iii), and (v), and the module for case (ii) also checks its two identities on generated weights and coefficients.

## More and less detailed models

Let $f$ be a detailed history of the parser, and let $c = q(f)$ be a less detailed view of it, which keeps the times and what was available at each. A model of the responses based on the view, $L_c(\cdot \mid c)$, can be applied to $f$ through $q$. A more detailed model $L_f(\cdot \mid f)$ can distinguish histories that have the same view.

The detailed model is a refinement of the other, relative to a distribution $\rho(df \mid c)$ over histories with a given view, if

$$\int L_f(\cdot \mid f)\, \rho(df \mid c) = L_c(\cdot \mid c).$$

The equation concerns the distribution of the entire recording. [Beckers and Halpern (2019)](https://doi.org/10.1609/aaai.v33i01.33012678) consider a related question for causal models, with a condition that must hold for every distribution over the contexts of the detailed model. Here the distribution $\rho$ is fixed, and the question is which changes to it an experiment can detect.

## Averaging before predicting reading times

Suppose that the probability of the next word depends on the parser's history, which the experimenter does not observe. One model predicts the reading time from the probability $p$ in each history, and the other from its average $\bar p$. If $L_p$ is the distribution of reading times given $p$, the two models predict $\int L_p\, d\rho(p)$ and $L_{\bar p}$.

These agree for every $\rho$ with finitely many values if and only if $p \mapsto L_p$ is affine. Surprisal is not affine in $p$, since the negative logarithm is strictly convex:

$$\mathbb E[-\log p] > -\log \mathbb E[p]$$

whenever $p$ is positive and not constant and the expectation exists. If mean reading time is an increasing affine function of surprisal, with additive noise whose mean is finite and the same in both models, the two thus predict different mean reading times.

[Maina-Kilaas and Levy (2026)](https://doi.org/10.48550/arXiv.2603.11412) give a case of this in a parser that represents its beliefs by a finite sample of analyses. Resampling leaves the expected probability of the next word unchanged but increases expected surprisal if the probability varies across samples.

A more detailed model need not make different predictions. [Levy (2008, §2.3, fn. 7)](https://doi.org/10.1016/j.cognition.2007.05.006) notes that dividing the noun phrases of a grammar into animate and inanimate ones leaves the probabilities of strings, and thus surprisal, unchanged if animate and inanimate noun phrases occur in verb phrases at their corpus rate.

## Changing the frequency of histories in EEG

Consider two histories with the same events and the same number of open dependencies at each time. In one, the older of two dependencies remains open at the end, and in the other, the younger one does. Let $P$ and $Q$ be the distributions of the EEG recordings that they give rise to, including the effects of the sensors and of sampling.

If the first history occurs with probability $p$, the recordings have distribution $pP + (1 - p)Q$. In a design that changes this probability to $q$, the distribution changes by

$$(q - p)(P - Q),$$

while a model based on the number of open dependencies predicts no change. For $q \neq p$, the design thus distinguishes the two models if and only if $P \neq Q$. With more histories, a difference among them cannot be detected if it sums to zero against every change of probabilities that the designs allow.

The [EEG example](../refinement_example.qvr.md) gives two detailed predictions whose average is the less detailed one. In that example, a recording that samples only the first and last points cannot distinguish the two histories, however often each occurs.

## Loss of information in fMRI

Let two hypotheses predict neural activity $a$ and $b$. The scanner measures $Aa + N$ and $Ab + N$, where the linear operator $A$ combines convolution with the hemodynamic response and sampling at the times of the volumes, and $N$ is noise with finite mean and the same distribution under both hypotheses. The two measurements have the same distribution if and only if

$$A(a - b) = 0.$$

If the difference is zero, the two measurements are the same shift of $N$, and conversely, equal distributions have equal means. The result is specific to $A$, so a different set of sampling times might reveal the difference. If $A(a - b)$ is small but not zero, the hypotheses make different predictions, and whether a study can detect the difference is a question of statistical power.

[Stanojević et al. (2023, §2.3)](https://doi.org/10.1111/cogs.13312) give an example from naturalistic listening. After convolution, resampling, and adjustment for word rate and the intercept, their predictors for top-down and left-corner parsing had a correlation above $.95$, and they kept only the first. If the amplitudes of the predictors are to be estimated, the comparison is between the spaces of signals that each set of predictors can produce, which [`patterns.design`](https://github.com/quivers-dev/timeseries/blob/v0.1.0/packages/patterns/src/patterns/design.qvr.md) computes.

## When the reader controls the display

In a gaze-contingent experiment, what is shown next can depend on where the reader looks. The recording then includes the decision to look back, what became visible, and the fixations that followed.

Suppose that two models can be projected to a common view such that, for every input, the joint distribution of the next recorded output and the next view is the same. By induction on the number of steps, they predict the same recordings in any experiment with finitely many steps that chooses its inputs from what has been recorded so far, whether deterministically or at random.

Conversely, a difference that appears only in the response to an earlier word cannot be detected if that word is masked, and a design that reveals it on request can detect the difference. The [timed parser](../../../../packages/parser_observers/src/parser_observers/timed.qvr.md) can represent such designs, and the [comparison of two grammars](../../../proof_ports/src/proof_ports/timed.qvr.md) includes a masked and a responsive display.

## Reading times and comprehension

Two models can predict the same distribution of reading times and the same accuracy on questions, and differ in how the two are related. If each trial yields a reading record $R$ and an answer $A$, the experiment observes their joint distribution

$$\mu(dr)\, C(da \mid r).$$

For discrete records, two models with the same $\mu$ predict the same joint distribution if and only if their distributions of answers $C(\cdot \mid r)$ agree for every record with $\mu(r) > 0$.

[Paape et al. (2026)](https://doi.org/10.48550/arXiv.2602.04489) model reading times, regressions, and answers jointly, with a latent process of reanalysis that affects all three. Their comparisons for garden-path sentences favor a model that combines reanalysis with surprisal. Because the answer is given after the sentence, a model of reading must not use it to predict earlier reading times.

## An example in which a view is sufficient and necessary

Consider a reader with a list $\ell$ of operations still to be completed, each with a label that is not observed. Let $t$ be the time elapsed and $a$ the number of words shown. An experiment can show a word, which adds an operation to $\ell$; complete the oldest operation; or do neither.

Each step advances the time. The recording contains $t$, $a$, and whether the reader asks for the next word, which the reader does exactly when $\ell$ is empty.

The view $(t, a, |\ell|)$ is sufficient for every experiment of this kind. Each step changes $|\ell|$ in a way that does not depend on the labels, and the recording is determined by the view, so the condition stated under [When the reader controls the display](#when-the-reader-controls-the-display) holds.

The view is also necessary. Suppose that two states have $m < n$ operations to complete. After $m$ completions, or a single step that does neither if $m = 0$, the first reader asks for the next word, and the second, with $n - m > 0$ operations left, does not.

## Run the examples

[One module](observations.qvr.md) gives an instance of averaging, of the loss of information in fMRI, and of joint observation, and [another](../refinement_example.qvr.md) gives the EEG comparison. From the root of the repository, the following commands test both modules and the comparison of two grammars.

```sh
qvr test examples/proof_ports/src/proof_ports/timed.qvr.md
(cd examples/refinement_example && qvr test --no-cache src)
```

## References

- Beckers, S., & Halpern, J. Y. (2019). Abstracting causal models. *Proceedings of the AAAI Conference on Artificial Intelligence*, 33(1), 2678–2685. [doi:10.1609/aaai.v33i01.33012678](https://doi.org/10.1609/aaai.v33i01.33012678)
- Levy, R. (2008). Expectation-based syntactic comprehension. *Cognition*, 106(3), 1126–1177. [doi:10.1016/j.cognition.2007.05.006](https://doi.org/10.1016/j.cognition.2007.05.006)
- Maina-Kilaas, A., & Levy, R. (2026). Algorithmic consequences of particle filters for sentence processing: Amplified garden-paths and digging-in effects. *arXiv*, version 2. [doi:10.48550/arXiv.2603.11412](https://doi.org/10.48550/arXiv.2603.11412)
- Paape, D., Linzen, T., & Vasishth, S. (2026). LLM surprisal is necessary but not sufficient to capture English garden-path effects: Evidence from joint latent modeling of reading paradigms. *arXiv*, version 2. [doi:10.48550/arXiv.2602.04489](https://doi.org/10.48550/arXiv.2602.04489)
- Stanojević, M., Brennan, J. R., Dunagan, D., Steedman, M., & Hale, J. T. (2023). Modeling structure-building in the brain with CCG parsing and large language models. *Cognitive Science*, 47(7), e13312. [doi:10.1111/cogs.13312](https://doi.org/10.1111/cogs.13312)
