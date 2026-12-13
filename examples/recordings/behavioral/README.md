# Reading times and eye movements across texts

A reader can spend longer on a word because of the current input or because an earlier word still affects processing. We use validation readers and texts to choose the parser measures and whether to include measures from the two preceding words. We then compare the selected parser model with a baseline on held-out readers and texts.

Run the commands from the repository root after [setting up the recording examples](../README.md#set-up-the-tools).

## Prepare the recordings

The Natural Stories pool contains 848,875 eligible durations from 180 readers across all ten stories. The Provo pool contains 225,540 first-pass fixation outcomes from 84 readers across all 55 passages, including 125,810 positive gaze durations. The importers below download the public stimulus and response files into a shared cache and check the source digests before mapping the data. See [the recording guide](../MAPPING.md) for the source releases and units.

```sh
python -m examples.recordings.behavioral.behavior_benchmark prepare spr work/recordings/behavior-spr \
  --cache work/recordings/cache
python -m examples.recordings.behavioral.behavior_benchmark prepare eye work/recordings/behavior-eye \
  --cache work/recordings/cache
```

Each reader has a pseudonymous Layers participant record, and each recorded presentation has an acquisition session and a trial record. The trial names its text and indexes a range in the packed response table. A Layers media record pins that table by digest. The fitter opens the local Lairs commit and checks the digest and the committed trial ranges before reading the responses.

The parser input has one row per word in each text. The response table indexes the same words for every reader. In Natural Stories, a duration is the interval to the next keypress, in seconds. Elapsed time is reconstructible through a contiguous sequence of reveals. Provo contributes a first-pass fixation indicator and, when the reader fixated the word, first-pass gaze duration in seconds. The importer retains the recorded onset when it is available and excludes interest-area rows whose recorded word differs from the stimulus at that coordinate.

## Fit and assess

Run the causal FeatureMG parser over the stimulus tables. The model archive and lexicon are described in [the parser guide](../PARSERS.md). The public ParsePort backend supports the count-based comparisons.

```sh
python -m examples.recordings.shared.parser_features \
  work/recordings/behavior-spr work/recordings/behavior-eye \
  --backend trf --checkpoint "$CHECKPOINT" --lexicon "$LEXICON"
python -m examples.recordings.behavioral.behavior_benchmark fit work/recordings/behavior-spr \
  --reader-holdout --output work/recordings/behavior-spr/fit.json
python -m examples.recordings.behavioral.behavior_benchmark fit work/recordings/behavior-eye \
  --output work/recordings/behavior-eye/fit.json
```

The baseline uses word length and the flags for unavailable or truncated parser searches. Both the baseline and the parser model estimate reader intercepts with partial pooling. The model choices use the validation texts and validation readers. After selection, each model is refitted on all readers and texts outside the assessment groups. Its predictive distribution integrates over the intercept of an assessment reader. This adds the reader-intercept variance to the residual variance on the log-duration scale. For fixations, we average the probability over a normal reader intercept by nine-node Gauss–Hermite quadrature. The QVR scoring program evaluates the resulting lognormal density or Bernoulli mass for each observation. The same program gives the values used to select the model and to score each held-out response. [Behavioral scoring program](behavior_scores.qvr.md)

Natural Stories items 2 and 10 are the assessment texts, and item 9 is used for validation. Provo passages 2, 10, 20, 30, 40, and 50 are the assessment texts. Passages 5, 15, 25, 35, 45, and 55 are used for validation. Reader allocation is defined by the first 64 bits of the SHA-256 digest of the source reader identifier with a corpus-specific prefix, reduced modulo ten. Buckets 0–5 are used for fitting, buckets 6–7 for validation, and buckets 8–9 for assessment. Readers from the first prepared examples are ineligible for the assessment fold.

For a lexical comparison, first generate GPT-2 surprisal from preceding words in the same sentence. With `--nested-lexical`, both models include surprisal and log word length at the current and two preceding words. Both also include squared log length, the sentence position, and a sentence-initial indicator for the current word. Supplying `--frequency-archive` adds SUBTLEX-US log frequency at the same three lags. The output records the archive digest. [SUBTLEX-US word-frequency archive](https://www.ugent.be/pp/experimentele-psychologie/en/research/documents/subtlexus/subtlexus2.zip)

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

The output reports mean held-out log density in nats per observation, its difference between the two models, and the difference by assessment text. The aggregate weights each scored observation equally.

## Held-out Natural Stories results

We refit on 561,359 observations. The joint assessment contains 27,655 durations from 25 readers across two stories. The additional reader holdout requested by `--reader-holdout` contains 130,300 durations from 32 readers on the eight other stories. We assess those readers with the same model selections and fitted coefficients. Their texts were available during fitting.

| Assessment | Comparator | Baseline | With parser features | Difference |
| --- | --- | ---: | ---: | ---: |
| New readers and stories | Word length and search controls | 0.527172 | 0.525527 | −0.001646 |
| New readers and stories | Additional lexical controls | 0.528225 | 0.527131 | −0.001094 |
| New readers on fitted stories | Word length and search controls | 0.682667 | 0.683595 | +0.000928 |
| New readers on fitted stories | Additional lexical controls | 0.683941 | 0.683821 | −0.000120 |

On fitted stories, the parser model scores higher than the baseline with word length and search controls. The difference is slightly negative with the additional lexical controls. On the joint holdout, the change in mean log density varies by story.

| Comparator | Item 2 | Item 10 |
| --- | ---: | ---: |
| Word length and search controls | −0.003990 | +0.001928 |
| Additional lexical controls | −0.001898 | +0.000132 |

## Held-out Provo results

The assessment contains 4,500 fixation observations and 2,380 positive gaze durations from 15 readers across six passages. We fit the baseline and parser models to 164,565 fixation observations or 91,825 positive gaze durations after validation. The table reports the QVR scores for the reader and passage holdout.

| Comparator | Outcome | Baseline | With parser features | Difference |
| --- | --- | ---: | ---: | ---: |
| Word length and search controls | Fixation | −0.614979 | −0.614424 | +0.000555 |
| Word length and search controls | Gaze duration | 0.944468 | 0.944950 | +0.000483 |
| Additional lexical controls | Fixation | −0.607636 | −0.608059 | −0.000424 |
| Additional lexical controls | Gaze duration | 0.949365 | 0.949718 | +0.000353 |

The parser features improve fixation and gaze duration scores relative to the first comparator. With the additional controls, the difference remains positive for gaze duration. The fixation difference varies in sign across passages under both comparisons.

## Tests

The benchmark tests construct a local Layers commit and read its response array back through the committed media record. Changing those bytes causes the reader to reject the array. A split test puts one response from a new reader on a training text and one on a new text. Only the latter enters the assessment.

## Single-recording pilots

These commands use the [shared pilot setup](../README.md#obtain-parser-measures-for-the-pilots), including the parser shell function. See [Inspect a pilot fit](../README.md#inspect-a-pilot-fit) for the fields in the output.

### Self-paced reading
The Natural Stories dataset provides a presentation order and the time between successive word reveals. We use item 1 and select a reader from the prepared runs. The fitter uses the first run by default or the run named by `--run`. Adding the measured intervals yields elapsed presentation times. The duration likelihood uses the positive interval in seconds as the response and links each interval to the word that was visible during it.

```sh
python -m examples.recordings.shared.import_recordings spr work/recordings/spr --cache work/recordings/cache
parse_words work/recordings/spr
python -m examples.recordings.shared.fit_recording work/recordings/spr \
  --outcome duration --channel reading_time --output work/recordings/spr/fit
```

[Source data and license](https://github.com/languageMIT/naturalstories)

### Eye tracking

The Provo Corpus provides the word regions and first-pass behavior for a paragraph displayed as a whole. For a selected reader of item 1, we ask whether each region received a first-pass fixation. The same preparation also yields positive gaze durations for regions that were fixated, so we can fit a duration model conditional on fixation. We use text order to split these observations between fitting and evaluation. Fixation timestamps, when present, remain on the observation rows.

```sh
python -m examples.recordings.shared.import_recordings eye work/recordings/eye --cache work/recordings/cache
parse_words work/recordings/eye
python -m examples.recordings.shared.fit_recording work/recordings/eye \
  --outcome fixation --channel fixated --output work/recordings/eye/fixation
python -m examples.recordings.shared.fit_recording work/recordings/eye \
  --outcome duration --channel gaze_duration --output work/recordings/eye/duration
```

[Source data and license](https://osf.io/sjefs/)

### Pilot results

The table reports fits from the causal feature-based parser, using the default split, channels, and penalty. The last column subtracts the baseline's mean held-out log density from that of the model with Merge and Move counts, in nats per observation. We obtain a lower held-out score with the count predictors in each run.

| Outcome | Training observations | Held-out observations | Difference |
| --- | ---: | ---: | ---: |
| Natural Stories reading time | 858 | 215 | −0.00440 |
| Provo first-pass fixation | 45 | 11 | −0.01925 |
| Provo gaze duration | 30 | 7 | −0.04324 |
