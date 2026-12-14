# Reading times and eye movements across texts

A reader can spend longer on a word because of that word or because an earlier word still affects processing. A parser measure that predicts reading behavior should do so for readers and texts that played no part in choosing or fitting it, since a measure tuned to one set of stories can track their vocabulary and not their structure. We thus pose the comparison in two stages. We use validation readers and texts to choose which parser measures enter the model and whether measures from the two preceding words are included. We then compare the selected parser model with a baseline on assessment readers and texts that neither stage has seen.

The benchmark covers self-paced reading times from Natural Stories ([Futrell et al., 2021](https://doi.org/10.1007/s10579-020-09503-7)) and first-pass fixations and gaze durations from the Provo Corpus ([Luke & Christianson, 2018](https://doi.org/10.3758/s13428-017-0908-4)). We describe the preparation of the two pools, the models and their estimation, the partition into fitting, validation, and assessment units, and the held-out results. The last section gives the single-recording pilots.

Run the commands from the repository root after [setting up the recording examples](../README.md#set-up-the-tools). The [replication guide](../REPRODUCE.md) replays the reported fits from the published predictor archive without a parser checkpoint.

## Prepare the recordings

The Natural Stories pool contains 848,875 eligible durations from 180 readers across all ten stories. The Provo pool contains 225,540 first-pass fixation outcomes from 84 readers across all 55 passages, including 125,810 positive gaze durations. The [benchmark driver](behavior_benchmark.py) downloads the public stimulus and response files into a shared cache and checks the source digests before mapping the data. [Recording data in Layers](../MAPPING.md) gives the source releases and units.

```sh
python -m examples.recordings.behavioral.behavior_benchmark prepare spr work/recordings/behavior-spr \
  --cache work/recordings/cache
python -m examples.recordings.behavioral.behavior_benchmark prepare eye work/recordings/behavior-eye \
  --cache work/recordings/cache
```

Each reader has a pseudonymous Layers participant record, and each recorded presentation has an acquisition session and a trial record. The trial names its text and indexes a range in the packed response table, which a Layers media record pins by digest. The fitter opens the local Lairs commit and checks the digest and the committed trial ranges before reading the responses.

The parser input has one row per word in each text, and the response table indexes the same words for every reader. In Natural Stories, a duration is the interval to the next keypress, in seconds, and elapsed time is reconstructible through a contiguous sequence of reveals. Provo contributes a first-pass fixation indicator and, when the reader fixated the word, first-pass gaze duration in seconds. The importer retains the recorded onset when it is available and excludes interest-area rows whose recorded word differs from the stimulus at that coordinate.

## Fit and assess

Run the causal FeatureMG parser over the stimulus tables, with the model archive and lexicon that the [parser guide](../PARSERS.md#causal-feature-based-parser) describes. The public ParsePort backend supports the count-based comparisons.

```sh
python -m examples.recordings.shared.parser_features \
  work/recordings/behavior-spr work/recordings/behavior-eye \
  --backend trf --checkpoint "$CHECKPOINT" --lexicon "$LEXICON"
python -m examples.recordings.behavioral.behavior_benchmark fit work/recordings/behavior-spr \
  --reader-holdout --output work/recordings/behavior-spr/fit.json
python -m examples.recordings.behavioral.behavior_benchmark fit work/recordings/behavior-eye \
  --output work/recordings/behavior-eye/fit.json
```

### Predictors

Every model has a predictor row $x_i$ for the word that response $i$ refers to. The baseline row holds $\log(1+\text{length})$ for the word's length in characters and the indicators for a failed and a truncated parser search. A parser model adds one of three families of [readouts](../PARSERS.md#causal-feature-based-parser):

1. *counts*, the expected Merge and Move counts;
2. *search*, the update, prefix entropy, tag entropy, pending predictions, and parse depth; and
3. *combined*, the union of the two.

Each family has a lagged version that also includes the same measures at the two preceding words of the sentence, with zeros where a sentence has no such word, which gives six candidate parser designs. The lagged designs express the possibility that an earlier word still affects the response to the current one.

Each column is centered and scaled by its mean and standard deviation over the observation rows used for fitting, and an intercept column is added. A response from a reader on a word thus sees the standardized measures of that word, whatever the reader.

### Durations

For a positive duration $y_i$ from reader $r(i)$, the model is linear in the log duration with a reader intercept $u_r$:

$$
\log y_i=x_i^\top\beta+u_{r(i)}+\varepsilon_i. \tag{1}
$$

We estimate $\beta$ and the intercepts jointly by penalized least squares, a [ridge](https://en.wikipedia.org/wiki/Ridge_regression) estimator ([Hoerl & Kennard, 1970](https://doi.org/10.1080/00401706.1970.10488634)) with a separate penalty on the reader intercepts:

$$
(\hat\beta,\hat u)=\arg\min_{\beta,u}\ \sum_i\big(\log y_i-x_i^\top\beta-u_{r(i)}\big)^2+\alpha\sum_{j\ge1}\beta_j^2+\kappa\sum_r u_r^2,\qquad\kappa=20. \tag{2}
$$

The fixed-effect intercept $\beta_0$ is not penalized. For a given $\beta$, the minimizing reader intercept is a shrunken mean residual: with $n_r$ observations from reader $r$,

$$
\hat u_r=\frac{1}{n_r+\kappa}\sum_{i:\,r(i)=r}\big(\log y_i-x_i^\top\beta\big). \tag{3}
$$

A reader with few observations is thus pulled toward zero, which is the partial pooling of a [random-intercept model](https://en.wikipedia.org/wiki/Random_effects_model) with a fixed variance ratio. Substituting (3) into (2) leaves a linear system in $\beta$ alone, which the driver solves from per-reader sums without forming one column per reader.

An assessment reader has no fitted intercept, so the driver integrates over it with $\hat\sigma^2$, the mean squared residual of the fit, and $\hat\tau^2$, the mean of $\hat u_r^2$ over readers with data. The predictive distribution of $\log y_i$ is then normal with mean $x_i^\top\hat\beta$ and variance $\hat\sigma^2+\hat\tau^2$, and the score of a held-out duration is the corresponding log-normal log density over seconds.

### Fixations

For a first-pass fixation outcome $y_i\in\{0,1\}$, the reader intercept enters the log odds, $\Pr(y_i=1)=\operatorname{expit}(x_i^\top\beta+u_{r(i)})$. The driver minimizes the negative Bernoulli log likelihood plus $\tfrac{\alpha}{2}\sum_{j\ge1}\beta_j^2+\tfrac{8}{2}\sum_r u_r^2$ numerically. For a reader outside the fit, it averages the fixation probability over $u\sim\mathcal N(0,\hat\tau^2)$ by nine-node [Gauss-Hermite quadrature](https://en.wikipedia.org/wiki/Gauss%E2%80%93Hermite_quadrature),

$$
\bar p_i=\frac{1}{\sqrt\pi}\sum_{k=1}^{9}w_k\operatorname{expit}\big(x_i^\top\hat\beta+\sqrt2\,\hat\tau\,z_k\big), \tag{4}
$$

and scores the observed outcome by its Bernoulli log mass at $\bar p_i$. Gaze durations are fitted with (1) to (3) on the words that the reader fixated.

The [behavioral scoring program](behavior_scores.qvr.md) evaluates the log-normal density and the Bernoulli mass for each observation and derives both predictive distributions. The same program gives the values used to select a model and to score each held-out response.

### Held-out readers and texts

Readers and texts are partitioned independently, and an observation enters a fold only when both its reader and its text belong to it.

| Corpus | Validation texts | Assessment texts |
| --- | --- | --- |
| Natural Stories | Item 9 | Items 2 and 10 |
| Provo | Passages 5, 15, 25, 35, 45, and 55 | Passages 2, 10, 20, 30, 40, and 50 |

Reader allocation is defined by the first 64 bits of the SHA-256 digest of the source reader identifier with a corpus-specific prefix, reduced modulo ten. Buckets 0–5 are used for fitting, buckets 6–7 for validation, and buckets 8–9 for assessment. The first two readers of item 1 in each corpus, whom the [pilots](#single-recording-pilots) use, are ineligible for the assessment fold and are assigned to validation when their bucket is 8 or 9.

The four folds are then as follows.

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

With `--reader-holdout`, the report adds a second evaluation set: assessment readers on the texts used for refitting, scored with the same model selections and fitted coefficients. This set separates the two sources of novelty, since its readers are new and its texts are not.

### Lexical controls

A parser measure might improve on the baseline only because the baseline says little about the word itself. For a stricter comparison, first generate GPT-2 [surprisal](../PARSERS.md#lexical-surprisal) from the preceding words in the same sentence. With `--nested-lexical`, both models include surprisal and log word length at the current and two preceding words, along with squared log length, the log sentence position, and a sentence-initial indicator for the current word. Supplying `--frequency-archive` adds SUBTLEX-US log frequency ([Brysbaert & New, 2009](https://doi.org/10.3758/BRM.41.4.977)) at the same three lags, with an indicator for words absent from the table. The output records the digest of the [frequency archive](https://www.ugent.be/pp/experimentele-psychologie/en/research/documents/subtlexus/subtlexus2.zip).

```sh
SUBTLEX_ARCHIVE=work/recordings/cache/subtlexus2.zip
curl --fail --location --output "$SUBTLEX_ARCHIVE" \
  https://www.ugent.be/pp/experimentele-psychologie/en/research/documents/subtlexus/subtlexus2.zip
python -m examples.recordings.shared.word_surprisal \
  work/recordings/behavior-spr work/recordings/behavior-eye
python -m examples.recordings.behavioral.behavior_benchmark fit work/recordings/behavior-spr \
  --nested-lexical --reader-holdout --frequency-archive "$SUBTLEX_ARCHIVE" \
  --output work/recordings/behavior-spr/fit-lexical.json
python -m examples.recordings.behavioral.behavior_benchmark fit work/recordings/behavior-eye \
  --nested-lexical --frequency-archive "$SUBTLEX_ARCHIVE" \
  --output work/recordings/behavior-eye/fit-lexical.json
```

## Held-out Natural Stories results

We refitted on 561,359 observations. The joint assessment contains 27,655 durations from 25 readers across two stories. The additional reader holdout requested by `--reader-holdout` contains 130,300 durations from 32 readers on the eight other stories.

The first table reports the mean held-out log density of each model and the difference in (5), under each comparator and for each evaluation set.

| Assessment | Comparator | Baseline | With parser features | Difference |
| --- | --- | ---: | ---: | ---: |
| New readers and stories | Word length and search controls | 0.527172 | 0.525527 | −0.001646 |
| New readers and stories | Additional lexical controls | 0.528225 | 0.527131 | −0.001094 |
| New readers on fitted stories | Word length and search controls | 0.682667 | 0.683595 | +0.000928 |
| New readers on fitted stories | Additional lexical controls | 0.683941 | 0.683821 | −0.000120 |

For new readers and stories, the parser model scores lower than the baseline under both comparators. On fitted stories, it scores higher than the baseline with word length and search controls, and the difference is slightly negative with the additional lexical controls. The second table gives the difference on the joint holdout by story.

| Comparator | Item 2 | Item 10 |
| --- | ---: | ---: |
| Word length and search controls | −0.003990 | +0.001928 |
| Additional lexical controls | −0.001898 | +0.000132 |

The change in mean log density varies in sign across the two stories. With two assessment stories, these differences cannot separate an effect of the parser measures from variation between texts.

## Held-out Provo results

The assessment contains 4,500 fixation observations and 2,380 positive gaze durations from 15 readers across six passages. We fitted the baseline and parser models to 164,565 fixation observations or 91,825 positive gaze durations after validation. The table reports the scores for the reader and passage holdout.

| Comparator | Outcome | Baseline | With parser features | Difference |
| --- | --- | ---: | ---: | ---: |
| Word length and search controls | Fixation | −0.614979 | −0.614424 | +0.000555 |
| Word length and search controls | Gaze duration | 0.944468 | 0.944950 | +0.000483 |
| Additional lexical controls | Fixation | −0.607636 | −0.608059 | −0.000424 |
| Additional lexical controls | Gaze duration | 0.949365 | 0.949718 | +0.000353 |

The parser features improve the fixation and gaze duration scores relative to the first comparator. With the additional controls, the difference remains positive for gaze duration and is negative for fixation. The fixation difference varies in sign across passages under both comparisons.

These tables are the results of the original fits. The [replay driver](../REPRODUCE.md#what-the-replay-has-shown) reruns them from the published predictors, though the archive holds no original reports for the behavioral fits and its comparison step does not cover them.

## Tests

The [benchmark checks](../../../checks/test_behavior_benchmark.py) construct a local Layers commit and read its response array back through the committed media record, and changing those bytes causes the reader to reject the array. A split test puts one response from a new reader on a training text and one on a new text, and only the latter enters the assessment.

## Single-recording pilots

A pilot fits one reader of one text and holds out the end of that text. These commands use the [shared pilot setup](../README.md#obtain-parser-measures-for-the-pilots), including the `parse_words` shell function. [Inspect a pilot fit](../README.md#inspect-a-pilot-fit) describes the fields in the output, and the [pilot likelihoods](../shared/recording_models.qvr.md) state the models.

### Self-paced reading

The Natural Stories dataset provides a presentation order and the time between successive word reveals. We use item 1 and select a reader from the prepared runs, where the fitter uses the first run by default or the run named by `--run`. Adding the measured intervals yields elapsed presentation times. The duration likelihood uses the positive interval in seconds as the response and links each interval to the word that was visible during it.

```sh
python -m examples.recordings.shared.import_recordings spr work/recordings/spr --cache work/recordings/cache
parse_words work/recordings/spr
python -m examples.recordings.shared.fit_recording work/recordings/spr \
  --outcome duration --channel reading_time --output work/recordings/spr/fit
```

The [Natural Stories repository](https://github.com/languageMIT/naturalstories) gives the source data and license.

### Eye tracking

The Provo Corpus provides the word regions and first-pass behavior for a paragraph displayed as a whole. For a selected reader of item 1, we ask whether each region received a first-pass fixation. The same preparation also yields positive gaze durations for regions that were fixated, so we can fit a duration model conditional on fixation. We use text order to split these observations between fitting and evaluation, and fixation timestamps, when present, remain on the observation rows.

```sh
python -m examples.recordings.shared.import_recordings eye work/recordings/eye --cache work/recordings/cache
parse_words work/recordings/eye
python -m examples.recordings.shared.fit_recording work/recordings/eye \
  --outcome fixation --channel fixated --output work/recordings/eye/fixation
python -m examples.recordings.shared.fit_recording work/recordings/eye \
  --outcome duration --channel gaze_duration --output work/recordings/eye/duration
```

The [Provo repository](https://osf.io/sjefs/) gives the source data and license.

### Pilot results

The table reports fits from the causal feature-based parser, using the default split, channels, and penalty. The last column subtracts the baseline's mean held-out log density from that of the model with Merge and Move counts, in nats per observation.

| Outcome | Training observations | Held-out observations | Difference |
| --- | ---: | ---: | ---: |
| Natural Stories reading time | 858 | 215 | −0.00440 |
| Provo first-pass fixation | 45 | 11 | −0.01925 |
| Provo gaze duration | 30 | 7 | −0.04324 |

We obtain a lower held-out score with the count predictors in each run. With as few as seven held-out observations from one reader, these differences say little about the measures themselves, and the pooled benchmark above is the comparison to read.

## References

- Brysbaert, M., & New, B. (2009). Moving beyond Kučera and Francis: A critical evaluation of current word frequency norms and the introduction of a new and improved word frequency measure for American English. *Behavior Research Methods*, 41(4), 977–990. [doi:10.3758/BRM.41.4.977](https://doi.org/10.3758/BRM.41.4.977)
- Futrell, R., Gibson, E., Tily, H. J., Blank, I., Vishnevetsky, A., Piantadosi, S. T., & Fedorenko, E. (2021). The Natural Stories corpus: A reading-time corpus of English texts containing rare syntactic constructions. *Language Resources and Evaluation*, 55(1), 63–77. [doi:10.1007/s10579-020-09503-7](https://doi.org/10.1007/s10579-020-09503-7)
- Hoerl, A. E., & Kennard, R. W. (1970). Ridge regression: Biased estimation for nonorthogonal problems. *Technometrics*, 12(1), 55–67. [doi:10.1080/00401706.1970.10488634](https://doi.org/10.1080/00401706.1970.10488634)
- Luke, S. G., & Christianson, K. (2018). The Provo Corpus: A large eye-tracking corpus with predictability norms. *Behavior Research Methods*, 50(2), 826–833. [doi:10.3758/s13428-017-0908-4](https://doi.org/10.3758/s13428-017-0908-4)
