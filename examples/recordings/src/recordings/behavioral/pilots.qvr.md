---
title: "Single-recording pilots for reading"
description: "Pilot fits that check that the recording, the parser table and the fitter work together for one reader of one text."
---

## Single-recording pilots

A pilot checks that the recording, the parser table, and the fitter work together for one reader of one text. It fits that reader and holds out the end of the same text, which makes it a check to run before a pooled fit.

The commands in this section use the [shared pilot setup](../../recordings.qvr.md#obtain-parser-measures-for-the-pilots), including the `parse_words` shell function. [Inspect a pilot fit](../../recordings.qvr.md#inspect-a-pilot-fit) describes the fields in the output, and the [pilot likelihoods](../shared/recording_models.qvr.md) state the models.

### Self-paced reading

The Natural Stories dataset provides a presentation order and the time between successive word reveals. The pilot uses item 1 and one reader from the prepared runs, which is the first run by default or the run named by `--run`. Adding the measured intervals yields elapsed presentation times. The duration likelihood uses the positive interval in seconds as the response and links each interval to the word that was visible during it. The commands below import the recording, parse its words, and fit the pilot.

```sh
python -m examples.recordings.benchmarks.shared.import_recordings spr work/recordings/spr --cache work/recordings/cache
parse_words work/recordings/spr
python -m examples.recordings.benchmarks.shared.fit_recording work/recordings/spr \
  --outcome duration --channel reading_time --output work/recordings/spr/fit
```

The [Natural Stories repository](https://github.com/languageMIT/naturalstories) gives the source data and license.

### Eye tracking

The Provo Corpus provides the word regions and first-pass behavior for a paragraph displayed as a whole. For a selected reader of item 1, the fixation pilot models whether each region received a first-pass fixation. The same preparation also yields positive gaze durations for regions that were fixated, which support a duration model conditional on fixation. The observations are split between fitting and evaluation by text order, and fixation timestamps, when present, remain on the observation rows. The commands below import the recording, parse its words, and fit the fixation and the duration pilots.

```sh
python -m examples.recordings.benchmarks.shared.import_recordings eye work/recordings/eye --cache work/recordings/cache
parse_words work/recordings/eye
python -m examples.recordings.benchmarks.shared.fit_recording work/recordings/eye \
  --outcome fixation --channel fixated --output work/recordings/eye/fixation
python -m examples.recordings.benchmarks.shared.fit_recording work/recordings/eye \
  --outcome duration --channel gaze_duration --output work/recordings/eye/duration
```

The [Provo repository](https://osf.io/sjefs/) gives the source data and license.

### Pilot results

The table below gives the output of fits with the causal feature-based parser, using the default split, channels, and penalty. The last column subtracts the baseline's mean held-out log density from that of the model with Merge and Move counts, in nats per observation.

| Outcome | Training observations | Held-out observations | Difference |
| --- | ---: | ---: | ---: |
| Natural Stories reading time | 858 | 215 | −0.00440 |
| Provo first-pass fixation | 45 | 11 | −0.01925 |
| Provo gaze duration | 30 | 7 | −0.04324 |

With as few as seven held-out observations from one reader, these differences do not bear on the measures themselves.
