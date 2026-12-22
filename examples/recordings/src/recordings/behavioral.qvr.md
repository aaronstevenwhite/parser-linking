---
title: "Reading times and eye movements across texts"
description: "Fits of parser measures to self-paced reading times and eye movements, assessed on readers and texts that played no part in choosing or fitting the model."
---

A parser measure should improve the prediction of reading behavior for readers and texts that played no part in choosing or fitting the model. A reader can spend longer on a word because of that word or because an earlier word still affects processing, and a measure tuned to one set of stories can track their vocabulary and not their structure. This example thus sets up the comparison in two stages. In the first, validation readers and texts determine which parser measures enter the model and whether measures from the two preceding words are included. In the second, the selected parser model is compared with a baseline on assessment readers and texts that neither the fit nor the selection has seen.

The example uses self-paced reading times from Natural Stories ([Futrell et al., 2021](https://doi.org/10.1007/s10579-020-09503-7)) and first-pass fixations and gaze durations from the Provo Corpus ([Luke & Christianson, 2018](https://doi.org/10.3758/s13428-017-0908-4)). [Prepare the recordings](#prepare-the-recordings) covers the two pools. [Fit and assess](#fit-and-assess) covers the models, their estimation, and the partition into fitting, validation, and assessment units. The two sections after it give the scores that the commands produce, and the last two give the host checks and the single-recording pilots. The scores are illustrative output of the procedure, and the [limitations of the parser](parsers.qvr.md#accuracy-of-the-parser) apply to all of them.

Run the commands from the repository root after [setting up the recording examples](../recordings.qvr.md#set-up-the-tools). The [replication guide](reproduce.qvr.md) replays the reported fits from the published predictor archive without a parser checkpoint.

## Prepare the recordings

This section describes the responses that enter the two behavioral pools and how they are stored. The Natural Stories pool contains 848,875 eligible durations from 180 readers across all ten stories. The Provo pool contains 225,540 first-pass fixation outcomes from 84 readers across all 55 passages, including 125,810 positive gaze durations.

The [benchmark driver](../../benchmarks/behavioral/behavior_benchmark.py) downloads the public stimulus and response files into a shared cache and checks the source digests before mapping the data. [Recording data in Layers](mapping.qvr.md) gives the source releases and units. The two commands below prepare one pool each.

```sh
python -m examples.recordings.benchmarks.behavioral.behavior_benchmark prepare spr work/recordings/behavior-spr \
  --cache work/recordings/cache
python -m examples.recordings.benchmarks.behavioral.behavior_benchmark prepare eye work/recordings/behavior-eye \
  --cache work/recordings/cache
```

Each reader has a pseudonymous Layers participant record, and each recorded presentation has an acquisition session with one run. The run names its text and indexes a range in the packed response table, which a Layers media record pins by digest. The fitter opens the local Lairs commit and checks the digest and the committed run ranges before reading the responses.

The parser input has one row per word in each text, and the response table indexes the same words for every reader. In Natural Stories, a duration is the interval to the next keypress, in seconds, and elapsed time can be reconstructed from a contiguous sequence of reveals. Provo contributes a first-pass fixation indicator and, when the reader fixated the word, first-pass gaze duration in seconds. The importer retains the recorded onset when it is available and excludes interest-area rows whose recorded word differs from the stimulus at that coordinate.

## Fit and assess

The baseline and the parser model are specified, estimated, and scored on readers and texts held apart from both. This section gives the commands, the predictors, the models for durations and for fixations, the partition of readers and texts, and the lexical controls of the stricter comparison.

Run the causal FeatureMG parser over the stimulus tables, with the model archive and lexicon that the [parser guide](parsers.qvr.md#causal-feature-based-parser) describes. The public ParsePort backend supports the count-based comparisons. The first command below writes the parser measures for both pools, and the other two fit and assess each pool.

```sh
python -m examples.recordings.benchmarks.shared.parser_features \
  work/recordings/behavior-spr work/recordings/behavior-eye \
  --backend trf --checkpoint "$CHECKPOINT" --lexicon "$LEXICON"
python -m examples.recordings.benchmarks.behavioral.behavior_benchmark fit work/recordings/behavior-spr \
  --reader-holdout --output work/recordings/behavior-spr/fit.json
python -m examples.recordings.benchmarks.behavioral.behavior_benchmark fit work/recordings/behavior-eye \
  --output work/recordings/behavior-eye/fit.json
```

### Predictors

Every model has a predictor row $x_i$ for the word that response $i$ refers to. The baseline row holds $\log(1+\text{length})$ for the word's length in characters and the indicators for a failed and a truncated parser search. A parser model adds one of three families of [readouts](parsers.qvr.md#causal-feature-based-parser): the *counts* family holds the expected Merge and Move counts; the *search* family holds the update, prefix entropy, tag entropy, pending predictions, and parse depth; and the *combined* family is the union of the two.

Each family has a lagged version that also includes the same measures at the two preceding words of the sentence, with zeros where a sentence has no such word. There are thus six candidate parser designs. The lagged designs express the possibility that an earlier word still affects the response to the current one, as in the spillover effects that [`reading.links`](https://github.com/aaronstevenwhite/process-models/blob/main/packages/reading/src/reading/links.qvr.md) describes.

Each column is centered and scaled by its mean and standard deviation over the observation rows used for fitting, and an intercept column is added. The response of any reader to a word is thus paired with the same standardized measures of that word.

### Durations

For a positive duration $y_i$ from reader $r(i)$, the model is linear in the log duration with coefficients $\beta$, a reader intercept $u_r$, and an error $\varepsilon_i$:

$$
\log y_i=x_i^\top\beta+u_{r(i)}+\varepsilon_i. \tag{1}
$$

The driver estimates $\beta$ and the intercepts jointly by penalized least squares, a [ridge](https://en.wikipedia.org/wiki/Ridge_regression) estimator ([Hoerl & Kennard, 1970](https://doi.org/10.1080/00401706.1970.10488634)) with penalty $\alpha$ on the coefficients and a separate penalty $\kappa$ on the reader intercepts:

$$
(\hat\beta,\hat u)=\arg\min_{\beta,u}\ \sum_i\big(\log y_i-x_i^\top\beta-u_{r(i)}\big)^2+\alpha\sum_{j\ge1}\beta_j^2+\kappa\sum_r u_r^2,\qquad\kappa=20. \tag{2}
$$

The fixed-effect intercept $\beta_0$ is not penalized. For a given $\beta$, the minimizing intercept of a reader $r$ with $n_r$ observations is a shrunken mean residual,

$$
\hat u_r=\frac{1}{n_r+\kappa}\sum_{i:\,r(i)=r}\big(\log y_i-x_i^\top\beta\big). \tag{3}
$$

The intercept of a reader with few observations is thus pulled toward zero, which is the partial pooling of a [random-intercept model](https://en.wikipedia.org/wiki/Random_effects_model) with a fixed variance ratio. Substituting (3) into (2) leaves a linear system in $\beta$ alone, which the driver solves from per-reader sums without forming one column per reader.

An assessment reader has no fitted intercept, so the driver integrates over it with $\hat\sigma^2$, the mean squared residual of the fit, and $\hat\tau^2$, the mean of $\hat u_r^2$ over readers with data. The predictive distribution of $\log y_i$ is then normal with mean $x_i^\top\hat\beta$ and variance $\hat\sigma^2+\hat\tau^2$, and the score of a held-out duration is the corresponding log-normal log density over seconds.

### Fixations

For a first-pass fixation outcome $y_i\in\{0,1\}$, the reader intercept enters the log odds, $\Pr(y_i=1)=\operatorname{expit}(x_i^\top\beta+u_{r(i)})$. The driver minimizes the negative Bernoulli log likelihood plus $\tfrac{\alpha}{2}\sum_{j\ge1}\beta_j^2+\tfrac{8}{2}\sum_r u_r^2$ numerically. For a reader outside the fit, it averages the fixation probability over $u\sim\mathcal N(0,\hat\tau^2)$ by nine-node [Gauss-Hermite quadrature](https://en.wikipedia.org/wiki/Gauss%E2%80%93Hermite_quadrature) with nodes $z_k$ and weights $w_k$,

$$
\bar p_i=\frac{1}{\sqrt\pi}\sum_{k=1}^{9}w_k\operatorname{expit}\big(x_i^\top\hat\beta+\sqrt2\,\hat\tau\,z_k\big), \tag{4}
$$

and scores the observed outcome by its Bernoulli log mass at $\bar p_i$. Gaze durations are fitted with (1) to (3) on the words that the reader fixated.

The [behavioral scoring programs](behavioral/behavior_scores.qvr.md) evaluate the log-normal density, the Bernoulli mass, and the quadrature in (4) for each observation, and their module derives both predictive distributions. The same programs give the values used to select a model and to score each held-out response.

### Held-out readers and texts

Readers and texts are partitioned independently, and an observation enters a fold only when both its reader and its text belong to it. The table below gives the texts reserved for validation and for assessment in each corpus; every other text is used for fitting.

| Corpus | Validation texts | Assessment texts |
| --- | --- | --- |
| Natural Stories | Item 9 | Items 2 and 10 |
| Provo | Passages 5, 15, 25, 35, 45, and 55 | Passages 2, 10, 20, 30, 40, and 50 |

A reader's bucket is the first 64 bits of the SHA-256 digest of the source reader identifier with a corpus-specific prefix, reduced modulo ten. Buckets 0–5 are used for fitting, buckets 6–7 for validation, and buckets 8–9 for assessment. The first two readers of item 1 in each corpus, whom the [pilots](behavioral/pilots.qvr.md#single-recording-pilots) use, are ineligible for the assessment fold and are assigned to validation when their bucket is 8 or 9.

The next table gives the readers and texts of the four folds and what each fold is used for. The refit fold contains the fitting and validation folds together with the observations that pair a reader of one with a text of the other.

| Fold | Readers | Texts | Use |
| --- | --- | --- | --- |
| Fitting | Fitting | Neither validation nor assessment | Estimate each candidate |
| Validation | Validation | Validation | Choose the penalty and the parser design |
| Refit | All but assessment | All but assessment | Estimate the two selected models |
| Assessment | Assessment | Assessment | Report |

Let $V$ be the validation observations and $\bar\ell_V(m,\alpha)$ the mean log density that design $m$ with penalty $\alpha\in\{10,100,1000\}$ assigns to them after estimation on the fitting fold. The baseline takes the $\alpha$ that maximizes $\bar\ell_V$, whereas the parser model takes the pair $(m,\alpha)$ that maximizes it over the six parser designs and the three penalties. Each selected model is then re-estimated on the refit fold, and the report gives

$$
\Delta=\bar\ell_A(\text{parser})-\bar\ell_A(\text{baseline}),\qquad
\bar\ell_A(m)=\frac{1}{|A|}\sum_{i\in A}\log p_m(y_i), \tag{5}
$$

for the assessment observations $A$, in nats per observation. A positive $\Delta$ favors the parser model. The aggregate weights each scored observation equally, and the report also gives $\Delta$ for each assessment text.

With `--reader-holdout`, the report adds a second evaluation set, which contains the responses of assessment readers to the texts used for refitting, scored with the same model selections and fitted coefficients. Since its readers are new and its texts are not, this set separates the two sources of novelty.

### Lexical controls

A parser measure might improve on the baseline only because the baseline says little about the word itself. For a stricter comparison, first generate GPT-2 [surprisal](parseport.qvr.md#lexical-surprisal) from the preceding words in the same sentence. With `--nested-lexical`, both models include surprisal and log word length at the current and two preceding words, along with squared log length, $\log(1+\text{position})$ in the sentence, a sentence-initial indicator, and an indicator for a word without a surprisal score, all for the current word.

The `--frequency-archive` option adds SUBTLEX-US log frequency ([Brysbaert & New, 2009](https://doi.org/10.3758/BRM.41.4.977)) at the same three lags, with an indicator for words absent from the table. The output records the digest of the [frequency archive](https://www.ugent.be/pp/experimentele-psychologie/en/research/documents/subtlexus/subtlexus2.zip). The commands below download the archive, score surprisal, and repeat both fits with the lexical controls.

```sh
SUBTLEX_ARCHIVE=work/recordings/cache/subtlexus2.zip
curl --fail --location --output "$SUBTLEX_ARCHIVE" \
  https://www.ugent.be/pp/experimentele-psychologie/en/research/documents/subtlexus/subtlexus2.zip
python -m examples.recordings.benchmarks.shared.word_surprisal \
  work/recordings/behavior-spr work/recordings/behavior-eye
python -m examples.recordings.benchmarks.behavioral.behavior_benchmark fit work/recordings/behavior-spr \
  --nested-lexical --reader-holdout --frequency-archive "$SUBTLEX_ARCHIVE" \
  --output work/recordings/behavior-spr/fit-lexical.json
python -m examples.recordings.benchmarks.behavioral.behavior_benchmark fit work/recordings/behavior-eye \
  --nested-lexical --frequency-archive "$SUBTLEX_ARCHIVE" \
  --output work/recordings/behavior-eye/fit-lexical.json
```

## Tests

The [benchmark checks](../../../../checks/test_behavior_benchmark.py) contain three tests, each on a constructed input.

The first constructs a local Layers commit and reads its response array back through the committed media record, and it requires the reader to reject the array once those bytes are changed. The second builds four observations, two of which come from an assessment reader, one on a fitting text and one on an assessment text. It requires that only the latter enters the assessment fold and that the former enters the reader holdout. The third runs the four scoring programs through the driver and compares their values with closed forms and with a NumPy nine-node quadrature.

## References

- Brysbaert, M., & New, B. (2009). Moving beyond Kučera and Francis: A critical evaluation of current word frequency norms and the introduction of a new and improved word frequency measure for American English. *Behavior Research Methods*, 41(4), 977–990. [doi:10.3758/BRM.41.4.977](https://doi.org/10.3758/BRM.41.4.977)
- Futrell, R., Gibson, E., Tily, H. J., Blank, I., Vishnevetsky, A., Piantadosi, S. T., & Fedorenko, E. (2021). The Natural Stories corpus: A reading-time corpus of English texts containing rare syntactic constructions. *Language Resources and Evaluation*, 55(1), 63–77. [doi:10.1007/s10579-020-09503-7](https://doi.org/10.1007/s10579-020-09503-7)
- Hoerl, A. E., & Kennard, R. W. (1970). Ridge regression: Biased estimation for nonorthogonal problems. *Technometrics*, 12(1), 55–67. [doi:10.1080/00401706.1970.10488634](https://doi.org/10.1080/00401706.1970.10488634)
- Luke, S. G., & Christianson, K. (2018). The Provo Corpus: A large eye-tracking corpus with predictability norms. *Behavior Research Methods*, 50(2), 826–833. [doi:10.3758/s13428-017-0908-4](https://doi.org/10.3758/s13428-017-0908-4)
