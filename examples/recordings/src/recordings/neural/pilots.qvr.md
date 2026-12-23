---
title: "Single-recording pilots for neural recordings"
description: "Pilot fits that check that the recording, the parser table and the fitter work together on one channel of one recording."
---

## Single-recording pilots

A pilot checks that the recording, the parser table, and the fitter work together on one channel of one recording. It fits that channel and holds out the end of the same recording, so it checks that these three parts work together and supports no comparison across listeners or stories.

The commands in this section use the [shared pilot setup](../../recordings.qvr.md#obtain-parser-measures-for-the-pilots), including the `parse_words` shell function. [Inspect a pilot fit](../../recordings.qvr.md#inspect-a-pilot-fit) describes the fields in the output, and the [pilot likelihoods](../shared/recording_models.qvr.md#lag-kernels) state the lag kernels.

### EEG

The Alice in Wonderland EEG recording contains word annotations on the acquisition clock. The pilot uses a 90-second window of subject 001 and resamples channel `27` to 20 Hz. The temporal response function (TRF) uses triangular basis functions whose peaks range from 0.1 to 0.7 seconds after the predictor's anchor. The response is expressed in microvolts.

The commands below import the recording, parse its words, and fit the pilot.

```sh
python -m examples.recordings.benchmarks.shared.import_recordings eeg work/recordings/eeg --cache work/recordings/cache
parse_words work/recordings/eeg
python -m examples.recordings.benchmarks.shared.fit_recording work/recordings/eeg \
  --outcome amplitude --channel 27 --output work/recordings/eeg/fit
```

The [EEG repository](https://github.com/nemarDatasets/nm000180) gives the source data and BIDS metadata.

### MEG

MEG-MASC provides word onsets aligned to the listening recording. The pilot uses subject 01, session 0, and task 0, and fits the TRF to one axial gradiometer (`MEG 001`). It retains up to 90 seconds from the first continuous story stretch, resampled to 20 Hz and expressed in femtotesla. When a gap in the word annotations interrupts the parser input, parsing resumes from the first word with evidence after that gap.

The commands below follow the same three steps as the EEG pilot.

```sh
python -m examples.recordings.benchmarks.shared.import_recordings meg work/recordings/meg --cache work/recordings/cache
parse_words work/recordings/meg
python -m examples.recordings.benchmarks.shared.fit_recording work/recordings/meg \
  --outcome amplitude --channel 'MEG 001' --output work/recordings/meg/fit
```

The [MEG-MASC project](https://osf.io/ag3kj/) gives the source data and license, and the [MEG repository](https://github.com/nemarDatasets/nm000229) gives the BIDS metadata.

### fMRI

The Alice in Wonderland fMRI example uses subject 18 and the 10 mm left anterior temporal lobe region of interest (`LATL`). The published region series contains one observation per 2-second repetition interval, and its first ten volumes were discarded, which places the first retained value 20 seconds after the start of acquisition. The pilot takes word times from the accompanying stimulus annotations and convolves each word predictor with the double-gamma hemodynamic response function.

An untimed transcript word remains in the parser input, though its measures do not become time-locked predictors. A valid onset with a missing offset enters the onset baseline. The commands below import the regional series, parse the words, and fit the pilot.

```sh
python -m examples.recordings.benchmarks.shared.import_recordings fmri work/recordings/fmri --cache work/recordings/cache
parse_words work/recordings/fmri
python -m examples.recordings.benchmarks.shared.fit_recording work/recordings/fmri \
  --outcome amplitude --channel LATL --output work/recordings/fmri/fit
```

The [region-of-interest archive](https://sites.lsa.umich.edu/cnllab/2016/06/11/data-sharing-fmri-timecourses-story-listening/) gives the regional time courses and license, and the [OpenNeuro release](https://openneuro.org/datasets/ds002322/versions/1.0.4) gives the stimulus annotations and BIDS metadata.

### Pilot results

The table below gives the output of fits with the causal feature-based parser, using the default split, channels, and penalty. The last column subtracts the baseline's mean held-out log density from that of the model with Merge and Move counts, in nats per observation.

| Outcome | Training observations | Held-out observations | Difference |
| --- | ---: | ---: | ---: |
| Alice EEG amplitude | 1,440 | 360 | −0.00075 |
| MEG-MASC amplitude | 643 | 161 | −0.00024 |
| Alice fMRI left anterior temporal lobe amplitude | 290 | 72 | −0.00747 |

Each pilot uses one channel and one held-out stretch of one recording. Its difference thus does not bear on new listeners or stories.
