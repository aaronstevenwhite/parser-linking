# Change in prediction across the neural recordings

We ask whether parser measures improve predictions on recordings held apart from fitting and validation. In EEG and MEG, the predicted current at a source gives a sensor waveform through a lead field. In fMRI, the input drives a vascular response before it enters the regional BOLD measurement. The [literate neural models](neural_models.qvr.md) state the observation models and the sources for them. Both sides of each statistical comparison use the same observation model.

## Predictors and evaluation

Our baseline includes word onset, length, and duration, with indicators for parser failure and truncation. The stronger lexical comparison also includes surprisal from GPT-2. A model with structural readouts adds Merge and Move counts, prefix entropy, the expected number of pending predictions, the change in retained probability mass, lexical tag entropy, and parse depth. These quantities come from the causal parser and are indexed by a word and evidence horizon. [Parser guide](PARSERS.md)

We place lexical features and after-scan parser measures at word offsets. We treat prefix entropy and pending predictions as held values within the word, from the later of the current onset and the preceding offset through the current offset. The response to an interval uses the integral of the kernel between its boundaries. In this analysis, ahead-of-input parser information enters only once the earlier word that determines it is available.

For the neural amplitudes we compare Gaussian predictive log densities. We use calibration samples from the beginning of each run to center and scale that run, and exclude those samples from fitting and assessment. Regularization is chosen on development recordings. The reported assessment fits use the selected regularization after refitting on the training and development recordings.

## EEG and MEG pools

The inventory script lists each source recording, gives its participant assignment, and selects the common good channels from the published channel tables independently of the response. The EEG split holds out listeners to the same chapter. For MEG, tasks 0 and 1 form the training set, task 2 is used for development, and task 3 is held out. The importer keeps the individual story intervals of a task and retains their original placement on the acquisition clock.

```sh
python examples/recordings/prepare_neural_pool.py work/recordings/inventory \
  --cache work/recordings/cache
mkdir -p work/recordings/decoded
tail -n +2 work/recordings/inventory/runs.tsv | cut -f1-4 |
while IFS="$(printf '\t')" read -r modality subject session task; do
  python examples/recordings/import_recordings.py "$modality" \
    "work/recordings/decoded/$modality-$subject-$session-$task" \
    --cache work/recordings/cache --subject "$subject" \
    --session "$session" --task "$task" --full \
    --channels "work/recordings/inventory/$modality-channels.txt" || exit
done
```

Each output directory contains a Layers commit that links the signal array and the geometry used to construct its forward operator. The fitter opens those commits and verifies the array, channel order, and geometry. A run stages one recording at a time, so the import command can also run independently for each manifest row. [Source data and timing](MAPPING.md)

After setting the checkpoint and lexicon paths as described in the [parser guide](PARSERS.md), run the predictor and fit commands for each pool. The independent lexical scorer can run in the same input directories.

```sh
python examples/recordings/parser_features.py work/recordings/decoded/eeg-* \
  --backend trf --checkpoint "$CHECKPOINT" --lexicon "$LEXICON"
python examples/recordings/word_surprisal.py work/recordings/decoded/eeg-*
python examples/recordings/fit_meeg_pool.py work/recordings/decoded/eeg-* \
  --modality eeg --pool work/recordings/inventory/pool.json --assessment \
  --output work/recordings/eeg-assessment.json
```

Use `meg-*` and `--modality meg` for MEG. The source basis has twelve modes by default, obtained from the training recordings' calibrated lead fields. QVR verifies the voltages or magnetic values predicted by the fitted source model. The fit report gives the training and assessment run counts and any exclusions. It averages the marginal Gaussian log densities over channels and samples within each run, then averages the run scores.

## EEG assessment

The EEG fit uses all 39 eligible listeners and 60 EEG channels. The final training set contains 451,018 sample times from 31 listeners. Evaluation uses 116,653 sample times from 8 held-out listeners to the same chapter.

| Model | Held-out mean log density |
| --- | ---: |
| Word covariates and parser search controls | -4.47125201 |
| Baseline plus parser-state measures | -4.47191413 |
| Lexical baseline with GPT-2 surprisal | -4.47127162 |
| Lexical baseline plus parser-state measures | -4.47192920 |

Adding the parser-state panel slightly lowers the held-out score in both comparisons. This fit tests whether the panel improves prediction of the sampled waveforms across the recorded channels.

## fMRI pool

This analysis uses the complete 362-volume left anterior temporal lobe time course for each listener in the author's 10-mm regional release. We use the same chapter to estimate the group effects and to predict new listeners' recordings. One archived series is constant. We use the first 20 retained volumes in the regional series to calibrate the remaining 342 per listener.

```sh
python examples/recordings/import_recordings.py fmri work/recordings/fmri-pool \
  --cache work/recordings/cache --subject all
python examples/recordings/parser_features.py work/recordings/fmri-pool \
  --backend trf --checkpoint "$CHECKPOINT" --lexicon "$LEXICON"
python examples/recordings/word_surprisal.py work/recordings/fmri-pool
python examples/recordings/fit_fmri_pool.py work/recordings/fmri-pool \
  --assessment --output work/recordings/fmri-assessment.json
```

The final fit uses 7,524 observations across 22 listeners. We assess 1,710 volumes across five other listeners. The table gives the held-out mean log density per standardized volume. The first-order Balloon response is shared by all models in the comparison.

| Model | Held-out mean log density |
| --- | ---: |
| Word covariates and parser search controls | −2.12370 |
| Baseline plus Merge and Move | −2.12386 |
| Baseline plus the full parser-state panel | −2.12146 |
| Lexical baseline with GPT-2 surprisal | −2.12329 |
| Lexical baseline plus the full parser-state panel | −2.12122 |

The full panel increases the score by 0.00224 nats per volume over the first baseline and by 0.00207 over the lexical baseline. The count-only fit scores slightly below its baseline. This comparison concerns new listeners to the same chapter.
