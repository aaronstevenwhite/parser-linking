# Change in prediction across the neural recordings

We ask whether parser measures improve predictions on recordings held apart from fitting and validation. In EEG and MEG, the predicted current at a source gives a sensor waveform through a lead field. In fMRI, the input drives a vascular response before it enters the regional BOLD measurement. The [literate neural models](neural_models.qvr.md) state the observation models and the sources for them. Both sides of each statistical comparison use the same observation model.

Run the commands from the repository root after [setting up the recording examples](../README.md#set-up-the-tools).

## Predictors and evaluation

Our baseline includes word onset, length, and duration, with indicators for parser failure and truncation. The stronger lexical comparison also includes surprisal from GPT-2. A model with structural readouts adds Merge and Move counts, prefix entropy, the expected number of pending predictions, the change in retained probability mass, lexical tag entropy, and parse depth. These quantities come from the causal parser and are indexed by a word and evidence horizon. [Parser guide](../PARSERS.md)

We place lexical features and after-scan parser measures at word offsets. We treat prefix entropy and pending predictions as held values within the word, from the later of the current onset and the preceding offset through the current offset. The response to an interval uses the integral of the kernel between its boundaries. In this analysis, ahead-of-input parser information enters only once the earlier word that determines it is available.

For the neural amplitudes we compare Gaussian predictive log densities. We reserve calibration samples at the beginning of each EEG recording, MEG story segment, or fMRI regional series. Each segment has its own center. For MEG, we estimate one scale per channel and acquisition by pooling the variance within its calibration windows, weighted by the number of samples in each window. Thus a brief interval of nearly constant signal cannot set the scale for the rest of that segment. Both the observations and the forward operator use the same scale.

Regularization is chosen on development recordings. The reported assessment fits use the selected regularization after refitting on the training and development recordings. The coefficients and scores exclude the calibration samples.

## EEG and MEG pools

The inventory script lists each source recording, gives its participant assignment, and selects the common good channels from the published channel tables independently of the response. The EEG split holds out listeners to the same chapter. It also assigns nonassessment listeners whose IDs are congruent to 1 modulo 7 to development. The EEG pool contains 39 listeners, eight of whom enter the assessment. The MEG inventory lists 196 eligible acquisitions across 27 listeners. Their imports contain 3,381 annotated story segments. For MEG, tasks 0 and 1 form the training set, task 2 is used for development, and task 3 is held out. The importer keeps the individual story intervals of a task and retains their original placement on the acquisition clock. Both EEG and MEG are resampled to 20 Hz.

```sh
python -m examples.recordings.neural.prepare_neural_pool work/recordings/inventory \
  --cache work/recordings/cache
mkdir -p work/recordings/decoded
tail -n +2 work/recordings/inventory/runs.tsv | cut -f1-4 |
while IFS="$(printf '\t')" read -r modality subject session task; do
  python -m examples.recordings.shared.import_recordings "$modality" \
    "work/recordings/decoded/$modality-$subject-$session-$task" \
    --cache work/recordings/cache --subject "$subject" \
    --session "$session" --task "$task" --full \
    --channels "work/recordings/inventory/$modality-channels.txt" || exit
done
```

Each output directory contains a Layers commit that links the signal array and the geometry used to construct its forward operator. The fitter opens those commits and verifies the array, channel order, and geometry. A run stages one recording at a time, so the import command can also run independently for each manifest row. [Source data and timing](../MAPPING.md)

After setting the checkpoint and lexicon paths as described in the [parser guide](../PARSERS.md), run the predictor and fit commands for each pool. The independent lexical scorer can run in the same input directories.

```sh
for modality in eeg meg; do
  python -m examples.recordings.shared.parser_features work/recordings/decoded/"$modality"-* \
    --backend trf --checkpoint "$CHECKPOINT" --lexicon "$LEXICON" || exit
  python -m examples.recordings.shared.word_surprisal work/recordings/decoded/"$modality"-* || exit
  python -m examples.recordings.neural.fit_meeg_pool work/recordings/decoded/"$modality"-* \
    --modality "$modality" --pool work/recordings/inventory/pool.json \
    --assessment --require-full --output "work/recordings/$modality-assessment.json" || exit
done
```

The source basis has twelve modes by default, obtained from the training recordings' calibrated lead fields. For the structural fit paired with the word baseline, we compare NumPy and QVR sensor predictions on the first eight samples of one evaluation run. The fit report gives the training and assessment run counts and any exclusions. It averages the marginal Gaussian log densities over channels and samples within each run, then averages the run scores.

## EEG assessment

The EEG fit uses all 39 eligible listeners and 60 EEG channels. The final training set contains 451,018 sample times from 31 listeners. Evaluation uses 116,653 sample times from 8 held-out listeners to the same chapter.

| Model | Held-out mean log density |
| --- | ---: |
| Word covariates and parser search controls | -4.47125201 |
| Baseline plus parser-state measures | -4.47191413 |
| Lexical baseline with GPT-2 surprisal | -4.47127162 |
| Lexical baseline plus parser-state measures | -4.47192920 |

Adding the parser-state panel slightly lowers the held-out score in both comparisons. This fit tests whether the panel improves prediction of the sampled waveforms across the recorded channels.

## MEG assessment

The first assessment estimated a separate scale for each story segment. In one 5-second calibration window, all 100 samples on one channel were identical. Rounding gave the channel an estimated standard deviation of about `5.8e-11` fT, so later variation on that channel dominated the mean loss under every model. Inspection at the native sampling rate found sustained plateaux and large excursions in several acquisition segments, consistent with sensor clipping.

We rerun the same model comparisons after pooling the calibration windows within each acquisition. The correction uses only the reserved calibration samples and retains all story segments and channels. Since the calibration failure was discovered in the assessment, the corrected comparison reevaluates the same held-out task. The scores still reflect the native acquisition artifacts.

The final fit uses 1,838,404 sample times in 1,911 story segments from 147 acquisitions. The task-3 assessment uses 1,432,579 sample times in 1,470 segments from 49 acquisitions. We average over channels and time within each segment and then average the segment scores.

| Model | Held-out mean log density |
| −-- | −--: |
| Word covariates and parser search controls | −2.20930397 |
| Baseline plus parser-state measures | −2.20937818 |
| Lexical baseline with GPT-2 surprisal | −2.20930502 |
| Lexical baseline plus parser-state measures | −2.20938069 |

Adding the structural measures lowers the held-out mean by 0.000074 nats per sensor sample with the word controls and by 0.000076 with the lexical controls.

## fMRI pool

The regional archive contains 362 retained BOLD frames for each of six regions at each of two sphere radii, 6 mm and 10 mm. The primary analysis uses the 10-mm left anterior temporal lobe (LATL) series. The comparison across regions and radii uses the same listener assignments for every fit. We use the same chapter to estimate the group effects and to predict new listeners' recordings. Subject 33 has constant series at both radii, leaving 27 listeners in each comparison. We use the first 20 retained volumes in each series to calibrate the remaining 342.

```sh
for radius in 10 6; do
  pool="work/recordings/fmri-${radius}mm"
  python -m examples.recordings.shared.import_recordings fmri "$pool" \
    --cache work/recordings/cache --subject all --all-rois --roi-radius "$radius" || exit
  python -m examples.recordings.shared.parser_features "$pool" \
    --backend trf --checkpoint "$CHECKPOINT" --lexicon "$LEXICON" || exit
  python -m examples.recordings.shared.word_surprisal "$pool" || exit
  python -m examples.recordings.neural.fit_fmri_pool "$pool" \
    --all-regions --roi-radius "$radius" --assessment --require-full \
    --output "work/recordings/fmri-${radius}mm-assessment.json" || exit
done
```

The primary 10-mm LATL fit uses 7,524 observations across 22 listeners. We assess 1,710 volumes across five other listeners. The table gives the held-out mean log density per standardized volume. The first-order Balloon response is shared by all models in the comparison.

| Model | Held-out mean log density |
| --- | ---: |
| Word covariates and parser search controls | −2.12370 |
| Baseline plus Merge and Move | −2.12386 |
| Baseline plus the full parser-state panel | −2.12146 |
| Lexical baseline with GPT-2 surprisal | −2.12329 |
| Lexical baseline plus the full parser-state panel | −2.12122 |

The full panel increases the score by 0.00224 nats per volume over the first baseline and by 0.00207 over the lexical baseline. The count-only fit scores slightly below its baseline. This comparison concerns new listeners to the same chapter.

We evaluate the same model at both radii for every region in the release. The table gives the change in held-out log density after adding the full parser-state panel, in nats per standardized volume. For each radius, the lexical comparator adds GPT-2 surprisal to the word covariates and search controls.

| Region | 10 mm, word controls | 10 mm, lexical controls | 6 mm, word controls | 6 mm, lexical controls |
| --- | ---: | ---: | ---: | ---: |
| LATL | +0.002241 | +0.002065 | +0.003633 | +0.003732 |
| RATL | +0.000083 | +0.000088 | +0.000155 | +0.000156 |
| LPTL | −0.000722 | −0.000674 | −0.001353 | −0.001269 |
| LIPL | +0.000559 | +0.000666 | +0.000370 | +0.000093 |
| LPreM | +0.000039 | +0.000213 | +0.000075 | +0.000080 |
| LIFG | −0.000537 | −0.000514 | −0.002554 | −0.002507 |

## Single-recording pilots

These commands use the [shared pilot setup](../README.md#obtain-parser-measures-for-the-pilots), including the parser shell function. See [Inspect a pilot fit](../README.md#inspect-a-pilot-fit) for the fields in the output.

### EEG
The Alice in Wonderland EEG recording contains word annotations on the acquisition clock. We use a 90-second window of subject 001 and resample channel `27` to 20 Hz. The temporal response function (TRF) uses triangular basis functions whose peaks range from 0.1 to 0.7 seconds after the predictor's anchor. The response is expressed in microvolts.

```sh
python -m examples.recordings.shared.import_recordings eeg work/recordings/eeg --cache work/recordings/cache
parse_words work/recordings/eeg
python -m examples.recordings.shared.fit_recording work/recordings/eeg \
  --outcome amplitude --channel 27 --output work/recordings/eeg/fit
```

[Source data and BIDS metadata](https://github.com/nemarDatasets/nm000180)

### MEG

MEG-MASC provides word onsets aligned to the listening recording. We use subject 01, session 0, and task 0, and fit the TRF to one axial gradiometer (`MEG 001`). We retain up to 90 seconds from the first continuous story stretch, resample it to 20 Hz, and express it in femtotesla. When a gap in the word annotations interrupts the parser input, parsing resumes from the first word with evidence after that gap.

```sh
python -m examples.recordings.shared.import_recordings meg work/recordings/meg --cache work/recordings/cache
parse_words work/recordings/meg
python -m examples.recordings.shared.fit_recording work/recordings/meg \
  --outcome amplitude --channel 'MEG 001' --output work/recordings/meg/fit
```

[Source data and license](https://osf.io/ag3kj/) · [BIDS metadata](https://github.com/nemarDatasets/nm000229)

### fMRI

The Alice in Wonderland fMRI example uses subject 18 and the 10-mm left anterior temporal lobe region of interest (`LATL`). The published region series contains one observation per 2-second repetition interval. Its first ten volumes were discarded, which places the first retained value 20 seconds after the start of acquisition. We use word times from the accompanying stimulus annotations and convolve each word predictor with the double-gamma hemodynamic response function. An untimed transcript word remains in the parser input. Its measures do not become time-locked predictors. A valid onset with a missing offset enters the onset baseline.

```sh
python -m examples.recordings.shared.import_recordings fmri work/recordings/fmri --cache work/recordings/cache
parse_words work/recordings/fmri
python -m examples.recordings.shared.fit_recording work/recordings/fmri \
  --outcome amplitude --channel LATL --output work/recordings/fmri/fit
```

[Regional time courses and license](https://sites.lsa.umich.edu/cnllab/2016/06/11/data-sharing-fmri-timecourses-story-listening/) · [Stimulus annotations and BIDS metadata](https://openneuro.org/datasets/ds002322/versions/1.0.4)

### Pilot results

The table reports fits from the causal feature-based parser, using the default split, channels, and penalty. The last column subtracts the baseline's mean held-out log density from that of the model with Merge and Move counts, in nats per observation. We obtain a lower held-out score with the count predictors in each run.

| Outcome | Training observations | Held-out observations | Difference |
| --- | ---: | ---: | ---: |
| Alice EEG amplitude | 1,440 | 360 | −0.00075 |
| MEG-MASC amplitude | 643 | 161 | −0.00024 |
| Alice fMRI left anterior temporal lobe amplitude | 290 | 72 | −0.00747 |
