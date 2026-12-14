# Change in prediction across the neural recordings

The [factorial design](FACTORIAL.md) specifies the parser measures and the comparison of ordinary word surprisal with formal and lexical expectations on the full EEG and MEG pools. The [crossed comparison guide](FACTORIAL-RUNS.md) gives the commands for replaying the complete GPT-2 and OLMo 2 analyses. The [results section](FACTORIAL.md#anchor-results) reports the gains on the existing assessment partitions.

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

## Follow-up models for EEG and MEG

The previous fits imposed one ridge penalty on every parser predictor. We allow the penalty to vary across groups of measures while retaining a coefficient for every standardized measure, lag, and source mode. We estimate these coefficients jointly. A single penalty is chosen for all parser predictors in the shared fit. For the banded fit, we start from that shared penalty and vary one group at a time on the development set. The first follow-up compared six values from 0.01 to 1,000. The default now searches nine powers of ten from 0.0001 to 10,000. The report retains the candidate grid and marks the bands whose penalties reach a grid boundary. Once the baseline's penalties have been selected, we reuse them in the models with parser measures. For each standardized measure we report the Euclidean norm of its coefficients across lags and source modes. Correlated predictors can exchange weight, so their norms need not measure their individual predictive contributions. [Dupré la Tour et al. (2022), §3](https://doi.org/10.1016/j.neuroimage.2022.119728)

The original parser measures form three groups. The first contains expected Merge and Move counts. The second contains the two quantities reported for the prefix beam, and the third contains the change in retained probability mass, tag entropy, and scan depth. With `--panel history`, we add the decayed sum of preceding operations, the decrease in expected scan depth, and the difference between current update cost and its running average. A FeatureMG restart can depend on the word that triggered it. The follow-up fit thus places both legacy prefix measures at that word's offset. The decayed operation count uses a within-word interval after the preceding scan. Depth retreat and update innovation enter at the current word's offset.

The `native` panel adds the accumulated ages of pending predictions and movers, the change in beam entropy, revision to the previous word's attachment distribution, and expected word distances for head and argument retrievals. The age measures use the preceding successful scan. The other native measures enter at the current word's offset. When we fit the native panel, parser restart and attachment-revision availability enter both sets of predictors as controls. Obtain the native columns with `parser_features --backend trf --rich` in each fitted pool. The `both` panel includes the history and native measures. [Readout definitions](state_readouts.py)

The source model projects a current to the recorded sensors. The follow-up fits use the same predictors and source-to-sensor map with independent residuals or with autoregressive residuals of order one or two. We re-estimate the mean coefficients under each observation model. We estimate the residual parameters on the training signals and restart the process for each segment. In the spatial variant, training innovations also estimate a common sensor correlation matrix. We bound values at six estimated innovation scales for estimating that matrix and mix it with 20% identity. Both the lead field and the innovations are transformed into the resulting coordinates. Every post-calibration assessment sample enters the likelihood, including amplitudes beyond the bound used in estimation. The log density includes the stationary initial distribution and, for the spatial model, the sensor transformation's determinant. This is a joint predictive density of the recorded sequence. The `ar2_student` model assigns a segment's innovations a joint Student distribution with eight degrees of freedom and a common latent scale. We estimate training precision weights from the segment's innovations before fitting either stimulus model. This reduces the influence of high-energy segments during estimation while scoring their complete responses. `--smooth-lags` adds a squared second-difference penalty to each predictor's lag coefficients in both fits. [Literate observation model](neural_models.qvr.md)

We compare two ways to modify the pooled prediction. One adapts it to a listener's training stories. The other shrinks the parser-associated change toward the baseline. In the MEG comparison, each assessment listener contributes earlier stories to fitting. With `--listener-effects`, we estimate a listener's coefficients from those stories with a penalty toward the pooled source coefficients. The development stories determine the strength of that penalty. With `--tune-parser-gain`, we interpolate from the matched baseline's mean to the augmented mean while holding the baseline's residual scale fixed. Development chooses the interpolation weight, including zero. These two comparisons fit separate models.

The `--variance-only` comparison holds the matched baseline's source mean fixed. One model uses the controls to estimate an innovation scale multiplier shared by all sensors at each sample. The other adds parser measures to the scale model. We average each predictor's columns over the seven lags, estimate a regression for log innovation energy, and calibrate its scale on the training recordings. Log variance changes are bounded to the interval from −6 to 6. The assessment evaluates the resulting time-varying likelihood for every sample.

With `--acoustic`, the baseline also includes broadband envelope and positive envelope changes from the aligned audio. We tune the acoustic block and the GPT-2 lexical block separately before fitting any parser weights. Both models receive the same aligned audio. The lexical comparison also gives both models GPT-2 surprisal and its availability indicator. Prepare the acoustic sidecars with the command below. EEG uses the synchronous auxiliary tracks and reconstructs the two silent tracks from the released WAVs using matched word annotations. MEG uses the released WAVs and their acquisition onset events. [Acoustic mapping and validation](acoustic_controls.py) This acoustic representation has fewer dimensions than the spectral envelope and onset features used in some continuous-speech MEG studies. [Brodbeck, Hong, and Simon (2018), Fig. 1 and STAR Methods](https://doi.org/10.1016/j.cub.2018.10.042)

```sh
python -m examples.recordings.neural.acoustic_controls work/recordings/decoded/eeg-* work/recordings/decoded/meg-* \
  --cache work/recordings/cache
```

These commands reproduce the first history comparison with independent and AR(1) residuals. For the combined comparison, use `--panel both --acoustic --smooth-lags --observation ar2 ar2_student` and the default penalty grid in both commands. Select the corresponding array of decoded acquisition directories and the same flags for each command. The assessment command reads the development report, checks the pool and feature digests, and reuses the selected penalties. It fits the coefficients again using the training and development recordings. These recordings and splits are the same as those in the initial analysis. We evaluate the follow-up models on the previously scored assessment partitions.

```sh
python -m examples.recordings.neural.compare_meeg_models work/recordings/decoded/eeg-* \
  --modality eeg --pool work/recordings/inventory/pool.json --panel history \
  --penalties 0.01 0.1 1 10 100 1000 \
  --output work/recordings/eeg-model-comparison-development.json
python -m examples.recordings.neural.compare_meeg_models work/recordings/decoded/eeg-* \
  --modality eeg --pool work/recordings/inventory/pool.json --panel history --assessment \
  --penalties 0.01 0.1 1 10 100 1000 \
  --development-report work/recordings/eeg-model-comparison-development.json \
  --output work/recordings/eeg-model-comparison-assessment.json
```

### Follow-up assessment

All comparisons use the full pools and the previously scored assessment splits. The EEG assessment contains 116,653 sample times from eight listeners. The MEG assessment contains 1,432,579 sample times across task-3 story segments from 27 listeners. The table gives the gain from adding parser measures to the matched GPT-2 comparator, in nats per sensor sample. Rows marked “with audio” include the acoustic controls in both fits. The AR(2) rows use the smooth-lag prior. For the innovation-scale row, the comparator also predicts the scale from word, acoustic, and GPT-2 features. The interval resamples listeners in pairs across the two models.

| Data | Parser panel | Observation model | Mean difference | 95% listener bootstrap interval | Listeners with gains |
| --- | --- | --- | ---: | ---: | ---: |
| EEG | History | Independent | −0.000273 | [−0.000764, −5.07e−06] | 3/8 |
| EEG | History | AR(1) | −0.000138 | [−0.00025, +1.39e−05] | 1/8 |
| EEG | History | AR(2), smooth lags | +0.000173 | [−0.00096, +0.00218] | 1/8 |
| EEG | History | Spatial AR(2), smooth lags | +0.000394 | [−0.00129, +0.00331] | 1/8 |
| EEG | Native and history, with audio | AR(2) | +0.000322 | [−0.00356, +0.00723] | 1/8 |
| EEG | Native and history, with audio | Student AR(2) | −4.1e−05 | [−0.000132, +2.05e−05] | 5/8 |
| EEG | Native and history, with audio | AR(2), tuned parser gain | 0 | [0, 0] | 0/8 |
| EEG | Native and history, with audio | Student AR(2), tuned parser gain | −6.51e−06 | [−1.63e−05, +2.64e−06] | 4/8 |
| EEG | Native and history, with audio | Student AR(2), innovation scale | −0.00112 | [−0.00281, +0.000278] | 5/8 |
| MEG | History | Independent | +8.75e−08 | [−3.13e−09, +1.62e−07] | 22/27 |
| MEG | History | AR(1) | −5.37e−09 | [−3.57e−08, +1.54e−08] | 16/27 |
| MEG | History | AR(2), smooth lags | −4.07e−06 | [−1.11e−05, +3.16e−07] | 12/27 |
| MEG | Native and history, with audio | AR(2) | −3.87e−07 | [−1.12e−06, +6.46e−08] | 12/27 |
| MEG | Native and history, with audio | Student AR(2) | +1.7e−08 | [−9.15e−10, +3.58e−08] | 19/27 |
| MEG | Native and history, with audio | AR(2), listener effects | −3.87e−07 | [−1.12e−06, +6.46e−08] | 12/27 |
| MEG | Native and history, with audio | Student AR(2), listener effects | −8.65e−06 | [−2.55e−05, +3.29e−06] | 18/27 |
| MEG | Native and history, with audio | Student AR(2), innovation scale | −1.81e−05 | [−3.28e−05, −2.99e−06] | 9/27 |

The positive EEG averages under Gaussian AR(2) come from one of eight listeners. With audio and native readouts, the AR(2) Student model improves five listeners and slightly lowers the pooled mean. Development selects a gain of zero for the Gaussian model and 0.5 for the Student model. The former reproduces the baseline score. The latter reduces the size of the Student model's loss. The innovation-scale comparison improves the EEG development score and lowers the assessment score. For MEG, the waveform and native panel changes the aggregate mean by less than 0.0000004 nats per sample with either Gaussian or Student AR(2). The Gaussian model's development fit selects the pooled solution over listener-specific coefficients. The Student model selects listener effects and lowers the pooled assessment score when the parser measures are added. The MEG innovation-scale model also scores lower with parser measures, despite a gain on development.

Changing the observation model had a larger effect than adding parser measures. With waveform and GPT-2 controls, the mean log density increases from −2.22581 to 0.57619 in EEG and from −1.01166 to −0.87175 in MEG when we replace Gaussian AR(2) with Student AR(2). These differences compare the same scored observations under the two noise models. The added parser measures then lower the Student EEG score and make a change of about 0.000000017 nats per sample in Student MEG. The experiments use the previously scored splits.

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
