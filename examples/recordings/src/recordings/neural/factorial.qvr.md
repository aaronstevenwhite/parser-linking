---
title: "Parser-state measures and formal expectations in EEG and MEG"
description: "A factorial design that compares measures of parser state with formal expectations as predictors of EEG and MEG responses."
---

Consider a listener who hears *the horse raced past the barn fell*. Before *fell*, *raced* can be the main verb or part of a reduced relative clause, and hearing *fell* can change which analysis the parser favors, which commitments remain unresolved, and which operations the parser performs. A count of unresolved commitments, a change in preference between analyses, and the surprisal of *fell* describe different properties of this prefix, and two of them can differ in value while the third is held fixed.

This example shows how to set up a comparison of many such properties as predictors of the time course of a response, with a language model's expectations as controls. The design defines 44 measures in six blocks, each block a [factorial](https://en.wikipedia.org/wiki/Factorial_experiment) crossing of choices about what is measured and how. With GPT-2 Small and OLMo 2 1B, it compares ordinary word surprisal with a decomposition that assigns separate effects to a formal update and to lexical choice within the formal outcome.

The design separates two hypotheses about what makes a word difficult. If difficulty tracks the sequence of commitments that must be discharged in order, the critical-path measure would be expected to distinguish arrangements that have the same total load. If difficulty instead tracks overall load, rearranging an equal-weight set of commitments should contribute little. The design also allows a test of whether a parser measure adds less predictive information once the formal and lexical terms have separate response functions. The fits given here illustrate the design, and they cannot decide between these possibilities, since the parser has [known limitations](../parsers.qvr.md#accuracy-of-the-parser).

The page begins with the comparisons in the literature that motivate the design. It then states the inputs that a parser must expose, defines the six blocks of measures, and describes how a measure is valued on a trace and averaged over analyses. The following sections derive the decomposition of surprisal into formal and lexical terms, specify a crossing of the measures with 100 language-model checkpoints, and give the response model and score for the EEG and MEG pools. The last two sections give the state of the implementation and the complete GPT-2 Small and OLMo 2 1B comparisons on the development and assessment partitions of both pools. The 100-checkpoint crossing is specified here as a design and has not been run.

## What the existing comparisons establish

[Graf et al. (2017)](https://doi.org/10.15398/jlm.v5i1.157) vary the quantity read from a [Minimalist Grammar](https://en.wikipedia.org/wiki/Minimalist_grammar) (MG) parser and the nodes over which it is measured. They combine 40 basic measures into 1,600 ordered pairs, using the second member to break ties in the first. A small subset accounts for the relative-clause contrasts they consider, and which measures succeed depends on the syntactic analysis. Their study motivates varying the measure while holding the parser fixed, and repeating a comparison under a second analysis when the same measure is defined there.

[De Santo (2025)](https://doi.org/10.18653/v1/2025.cmcl-1.5) gives an online example of this comparison. A measure based on how long a node remains in the MG parser's priority queue improves fit to word-by-word relative-clause reading times under both AIC and BIC when added to GPT-2 surprisal. This motivates testing the age of outstanding items and the age of recently resolved items on the same trace.

In Dutch naturalistic listening, [Slaats et al. (2024)](https://doi.org/10.1162/nol_a_00155) associate higher word surprisal with a later delta-band MEG response to bottom-up node count. The design thus considers the time course of a measure's contribution as well as its overall amplitude.

A separate line of work asks how to compare structural distributions at successive prefixes. [Wang et al. (2025)](https://aclanthology.org/2025.coling-main.329/) generate continuations with GPT-2, parse those continuations with spaCy, and use restriction to compare distributions over dependency structures on a common prefix. Their fitted measures predict a critical-region reading-time difference between garden-path sentences and controls in a benchmark of 128 sentences. [Zhou et al. (2026)](https://doi.org/10.18653/2026.emnlp-main.1805) compare [Rényi divergences](https://en.wikipedia.org/wiki/R%C3%A9nyi_entropy#R%C3%A9nyi_divergence) between incremental distributions over dependency parses and find stronger evidence for differences among garden-path constructions than for differences among items within a construction. These analyses motivate comparing belief revision and uncertainty reduction on the same structural projections.

## Inputs to the measure families

Let $w_{1:T}$ be the observed word sequence, $b_t^-$ the cut just before the parser admits $w_t$, and $b_t^+$ the cut just after it finishes the update associated with $w_t$. The cuts describe what the parser can have read, whereas the acquisition clock used to score a response is a separate object. An interval with the same endpoints on a parser-step clock and a word clock can have a different length, and a parser event at a word offset can influence an acquisition sample much later.

A parser adapter declares an input shape and an evidence horizon. For a point or transition the shape specifies the states available at the cuts, and a trace also records the ordered events between them and the identities of commitments that persist across events. A distribution declares its hypothesis carrier, normalization, and available projections, and a retrieval trace declares the requests, candidates, and cues present at each request. Each quantity is evaluated on prefix evidence in the primary analysis, though analyses of a completed proof can be projected and scored separately under the replay horizon.

An adapter is a map from a parser's own representation to the carrier of a measure. For instance, an MG queue and a [Combinatory Categorial Grammar](https://en.wikipedia.org/wiki/Combinatory_categorial_grammar) (CCG) parser can both be projected to a graph of unresolved commitments if their items and precedence relations have the intended interpretation. A precedence edge expresses a dependency among commitments, whereas queue order is a separate relation that describes their processing order. Each projection is recorded with its parser and search policy, and a structure that the parser does not expose is marked as unavailable.

**Renamings and projections.** Let $a \colon X\to X'$ be an admissible change of representation and $\rho(a)$ its action on the output. A measure with components $m_X$ and $m_{X'}$ respects $a$ when

$$
m_{X'}\circ a=\rho(a)\circ m_X.
$$

For a real-valued cost, $\rho(a)$ is the identity, and for a returned attachment site, $\rho(a)$ renames the site. Admissible graph isomorphisms preserve order, labels used by the measure, and word positions. A trace transformation that inserts a step with no linguistic operation preserves a measure on the word clock, though the same transformation can increase a duration on the parser-step clock.

A projection that forgets information defines a different relation. Given $P_{D\leftarrow C}\colon C\to D$ and a measure on $D$, the [pullback](https://en.wikipedia.org/wiki/Pullback#Precomposition) is $P_{D\leftarrow C}^{*}m=m\circ P_{D\leftarrow C}$. Pullbacks compose according to

$$
P_{D\leftarrow C}^{*}\big(P_{E\leftarrow D}^{*}m\big)
=\big(P_{E\leftarrow D}\circ P_{D\leftarrow C}\big)^{*}m.
$$

This law gives a check: measuring the coarse carrier after two successive projections must agree with measuring it after their composition. In QVR, the carrier, horizon, and domain can determine the input type of an expression. The input type of a trace measure admits views with the required trace, and a returned category or site can retain its own result type before a later expression assigns a numerical cost. Representational invariances are tested on matched inputs, and cells that coincide identically on a given adapter are reported as equivalent on that adapter.

## Implementation and open comparisons

The packages represent typed point and transition measures, prefix and replay horizons, parameterized expressions, and expectation-semiring aggregation. The trained causal FeatureMG adapter and the neural pipeline provide structural readouts, time alignment, and matched likelihoods on the full recording pools.

A set of exploratory development fits is separate from the 44-cell crossing. With the 60-channel EEG likelihood of the [first published analysis](https://github.com/aaronstevenwhite/parser-linking/blob/v0.1.0/examples/recordings/neural/FACTORIAL.md#implementation-and-open-comparisons), adding the original, history, and native FeatureMG measures to the acoustic and raw-surprisal controls increased mean log density by about $2.31\times 10^{-5}$ nats per sensor sample in EEG and $1.95\times 10^{-8}$ in MEG with either GPT-2 or OLMo 2. Those same development recordings were used to select penalties, and each paired listener interval included zero.

The staged scorer produces per-model token-sequence scores using left context and calibrates them to the fixed transcription-derived word support. It retains the raw score as a separate artifact. The finite-support scores are surrogate word probabilities under the declared normalization.

For each candidate, the FeatureMG causal tagger starts from the observed prefix and evaluates candidate scans using supported surface lexicon tags, and an explicit unparsed outcome receives the mass of candidates with no retained scan. The category forecast shares a retained beam within each grammatical category and restricts it to the candidate's feature bundles. A separate per-signature search can quantify sensitivity to this approximation. After a failed observed scan, the following prefix begins from an initial state. The staged calculations provide category, category-and-feature, and category-feature-operation projections and independently paired neural fits.

The scorer checks normalization and the equality of $S$ with $F+L$ in (1) on the declared support, and the design requires preservation of the word marginal and monotonicity under the two forget maps. Each matrix entry records the parser search, lexical support, and projection availability needed to recreate the fit.

The FeatureMG adapter defines all 44 cells under the stated carriers: the pending-subproof graph defines outstanding structure, the retained proof trace defines persistence and transition measures, and the Merge selector defines the cue at mover retrieval. The adapter records exact structural equivalences and zeros. The queue projection remains a sensitivity analysis for the cells it can express.

Across 461,351 recorded word events, 35 cells varied in every split for EEG and MEG. The introduced trace footprint, four withdrawal cells, and four local retrieval cells were zero wherever available. A word with no retained retrieval request and one with a singleton candidate set both yield zero retrieval cost under the declared normalization. The nine zero-valued cells are retained in the fit inventory, though graded-effect contrasts depend on cells that vary within the relevant split. The [range and availability audit](factorial_runs.qvr.md#factorial-contrasts) produces these counts.

## Anchor results

This section describes the reports that the factorial fits produce and how to read them. Their numbers are the output of this example on two checkpoints, and they illustrate the form of a report. For GPT-2 Small and OLMo 2 1B, all 44 cells were fitted at each of the three formal projections. Each cell was fitted against two baselines with the same controls, one with matched finite-support word surprisal and one with separate formal and lexical terms. An ordinary raw-surprisal arm was also fitted once per checkpoint and modality. The 12 development reports set the penalties for the 12 assessment reports. The response model estimates a separate lagged source coefficient for each readout, and the graph weights are those defined above.

In the EEG fits, every cell with a positive pointwise interval in one partition or checkpoint had at least one interval reaching zero or below across the partitions and checkpoints. The following table gives one row of an assessment report for each checkpoint: the gain for change in footprint-weighted subproof width under the category split, with its interval. Both intervals include zero, and the feature and operation splits gave similar estimates for this measure.

| Checkpoint | Gain ($10^{-5}$ nats per retained coordinate sample) | 95% pointwise listener interval ($10^{-5}$) |
| --- | ---: | ---: |
| GPT-2 Small | −5.858 | [−13.278, 0.534] |
| OLMo 2 1B | −5.861 | [−13.282, 0.526] |

The [first published analysis](https://github.com/aaronstevenwhite/parser-linking/blob/v0.1.0/examples/recordings/neural/FACTORIAL.md#anchor-results) scored the 60 average-referenced EEG channels as separate coordinates, and its fits gave positive intervals for this measure under both checkpoints and both partitions with the intact word baseline. The EEG likelihood reported here uses independently scaled Student innovations along the retained reference coordinates, so the change of basis can affect both the estimated coefficients and the measured gain.

In the archived MEG assessment, the interval for coarse posterior min-entropy under the feature split is positive for both checkpoints, with a gain of about $1.30\times 10^{-8}$ nats per sensor sample, but its development intervals include zero. Every MEG cell had an interval reaching zero or below in at least one partition or checkpoint for each baseline family. The pointwise assessment intervals for the formal and lexical split alone had lower endpoints at or below zero in both modalities.

With this many cells, some intervals may exclude zero by chance, so a single positive interval does not support a claim about its measure. The listener intervals are pointwise across the factorial comparisons, and both checkpoints reuse the same responses and parser measures. A test of whether gains generalize across recording cohorts would require a new cohort and a fixed measure, projection, and response law.

The anchor predictor archive contains the EEG summaries in the average-reference coordinates and the MEG summaries of the first published analysis under `reference/`. The [replay guide](factorial_runs.qvr.md) gives the commands that refit those comparisons, and the [checkpoint panel](model_sample.qvr.md) lists the models of the planned crossing.

## References

- Arehalli, S., Dillon, B., & Linzen, T. (2022). Syntactic surprisal from neural models predicts, but underestimates, human processing difficulty from syntactic ambiguities. *Proceedings of the 26th Conference on Computational Natural Language Learning*, 301–313. [doi:10.18653/v1/2022.conll-1.20](https://doi.org/10.18653/v1/2022.conll-1.20)
- De Santo, A. (2025). Capturing online SRC/ORC effort with memory measures from a Minimalist parser. *Proceedings of the Workshop on Cognitive Modeling and Computational Linguistics*, 24–35. [doi:10.18653/v1/2025.cmcl-1.5](https://doi.org/10.18653/v1/2025.cmcl-1.5)
- Eisape, T., Gangireddy, V., Levy, R., & Kim, Y. (2022). Probing for incremental parse states in autoregressive language models. *Findings of the Association for Computational Linguistics: EMNLP 2022*, 2801–2813. [doi:10.18653/v1/2022.findings-emnlp.203](https://doi.org/10.18653/v1/2022.findings-emnlp.203)
- Graf, T., Monette, J., & Zhang, C. (2017). Relative clauses as a benchmark for Minimalist parsing. *Journal of Language Modelling*, 5(1), 57–106. [doi:10.15398/jlm.v5i1.157](https://doi.org/10.15398/jlm.v5i1.157)
- Heilbron, M., Armeni, K., Schoffelen, J.-M., Hagoort, P., & de Lange, F. P. (2022). A hierarchy of linguistic predictions during natural language comprehension. *Proceedings of the National Academy of Sciences*, 119(32), e2201968119. [doi:10.1073/pnas.2201968119](https://doi.org/10.1073/pnas.2201968119)
- Li, Z., & Eisner, J. (2009). First- and second-order expectation semirings with applications to minimum-risk training on translation forests. *Proceedings of the 2009 Conference on Empirical Methods in Natural Language Processing*, 40–51. [doi:10.3115/1699510.1699517](https://doi.org/10.3115/1699510.1699517)
- Roark, B., Bachrach, A., Cardenas, C., & Pallier, C. (2009). Deriving lexical and syntactic expectation-based measures for psycholinguistic modeling via incremental top-down parsing. *Proceedings of the 2009 Conference on Empirical Methods in Natural Language Processing*, 324–333. [doi:10.3115/1699510.1699553](https://doi.org/10.3115/1699510.1699553)
- Slaats, S., Meyer, A. S., & Martin, A. E. (2024). Lexical surprisal shapes the time course of syntactic structure building. *Neurobiology of Language*, 5(4), 942–980. [doi:10.1162/nol_a_00155](https://doi.org/10.1162/nol_a_00155)
- Wang, D., Sadrzadeh, M., Stanojević, M., Chow, W.-Y., & Breheny, R. (2025). Extracting structure from an LLM - how to improve on surprisal-based models of human language processing. *Proceedings of the 31st International Conference on Computational Linguistics*, 4938–4944. [aclanthology.org/2025.coling-main.329](https://aclanthology.org/2025.coling-main.329/)
- Zhou, A., Stanojević, M., & Hale, J. T. (2026). Syntactic belief update as the driver of garden path processing difficulty. *Proceedings of the 2026 Conference on Empirical Methods in Natural Language Processing*, 41137–41156. [doi:10.18653/2026.emnlp-main.1805](https://doi.org/10.18653/2026.emnlp-main.1805)
