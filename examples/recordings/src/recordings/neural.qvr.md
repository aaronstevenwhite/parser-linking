---
title: "Fitting parser measures to EEG, MEG, and fMRI"
description: "Fits that add measures of the state of an incremental parser to word-level covariates and assess them on held-out EEG, MEG and fMRI recordings."
---

A model of a neural response may predict held-out recordings better when measures of the state of an incremental parser are added to its word-level covariates. The outcome of such a comparison depends on how it is set up. A parser measure can appear to help when it is fitted and scored on the same listeners, when the baseline omits what a language model knows about the word, or when the noise model is poor enough that any added predictor absorbs unmodeled structure. Every comparison in this guide thus holds three things fixed: (i) the two models differ only in the parser measures; (ii) both use the same observation model; and (iii) the score is a predictive log density on recordings held apart from fitting and from the choice of regularization.

The observation models differ by modality. In EEG and MEG, the predicted current at a source gives a sensor waveform through a lead field. In fMRI, the input drives a vascular response before it enters the regional BOLD measurement. The [literate neural models](neural/neural_models.qvr.md) derive both observation models, and the fits in this guide use them.

[Predictors and evaluation](#predictors-and-evaluation) states the predictors, the calibration, the score, and the held-out units. The next four sections cover the EEG and MEG pools, their first assessments, and the follow-up models that vary the penalties, the parser measures, and the noise model. The last two cover the fMRI pool and the single-recording pilots. The scores are illustrative output of each fit. They depend on a parser with [known limitations](parsers.qvr.md#accuracy-of-the-parser), and they support no conclusion about neural responses.

The [factorial design](neural/factorial.qvr.md) extends these fits to 44 parser measures crossed with language-model expectations, the [factorial run guide](neural/factorial_runs.qvr.md) gives the commands for the GPT-2 and OLMo 2 analyses, and its [results section](neural/factorial.qvr.md#anchor-results) gives the scores for the same assessment partitions. Run the commands from the repository root after [setting up the recording examples](../recordings.qvr.md#set-up-the-tools). The [replication guide](reproduce.qvr.md) replays the fits in this guide from the published predictor archive.

## Predictors and evaluation

This section defines the predictors and the times at which they act, the calibration that fixes the unit of each response, the score in (3) that every table reports, and the three parts of each pool.

### Predictors and anchors

The baseline includes a word-onset impulse, word length, and word duration, with indicators for parser failure and truncation. The stronger lexical comparison also includes surprisal from GPT-2. A model with structural readouts adds Merge and Move counts, prefix entropy, the expected number of pending predictions, the change in retained probability mass, lexical tag entropy, and parse depth. These quantities come from the causal parser and are indexed by a word and an evidence horizon, as the [parser guide](parsers.qvr.md#causal-feature-based-parser) describes.

The evidence horizon fixes the anchor of each predictor, that is, the time or interval on the acquisition clock at which the predictor acts. Lexical features and after-scan parser measures sit at word offsets. Prefix entropy and pending predictions are held within the word, from the later of the current onset and the preceding offset through the current offset, and the response to such an interval is the integral of the kernel between its boundaries. Parser information that is available ahead of a word thus enters only once the earlier word that determines it has been heard. The [source model](neural/meeg_models.qvr.md#lag-basis-and-design-matrix) gives the lag basis and the design matrix that these anchors induce.

### Calibration and score

Sensor and regional values have arbitrary units, so a log density is interpretable only after a scale is fixed without reference to the samples being scored. The fitters reserve *calibration samples* at the beginning of each EEG recording, MEG story segment, or fMRI regional series. For EEG and MEG, these are the first 5 seconds or the first fifth of the series, whichever is shorter, and for fMRI they are the first 20 retained volumes. With calibration mean $c$ and standard deviation $s$ for a channel, the response that enters a fit is

$$
\tilde y(t)=\frac{y(t)-c}{s}. \tag{1}
$$

Each segment has its own center. For EEG, each sample is first average-referenced and expressed in an orthonormal Helmert basis for the reference range, and the calibration scale is estimated per contrast and recording. For MEG, there is one scale per channel and acquisition, which pools the variance within the acquisition's calibration windows, weighted by the number of samples $n_w$ in each window $w$:

$$
s^2=\frac{\sum_w n_w\,s_w^2}{\sum_w n_w}. \tag{2}
$$

Because the scale in (2) pools the windows of an acquisition, a brief interval of nearly constant signal cannot set the scale for the rest of its segment. The observations and the forward operator use the same scale, and the coefficients and scores exclude the calibration samples.

The first assessments compare Gaussian predictive log densities of the neural amplitudes. Let run $r$ have $n_r$ scored samples and $C$ channels, fitted mean $\hat\mu_{r}$, and residual scale $\hat\sigma_c$ on channel $c$ estimated from the training residuals. The score of the run and the reported mean over the $R$ held-out runs are

$$
\ell_r=\frac{1}{n_rC}\sum_{t,c}\Big[-\tfrac12\log2\pi-\log\hat\sigma_c-\frac{\big(\tilde y_{rc}(t)-\hat\mu_{rc}(t)\big)^2}{2\hat\sigma_c^2}\Big],\qquad
\bar\ell=\frac1R\sum_r\ell_r. \tag{3}
$$

The unit is nats per calibrated coordinate and sample time. For EEG, the 60 recorded channels give 59 orthogonal coordinates of the average-reference range, and the lead field is expressed in the same basis before fitting. Every table reports $\bar\ell$ or the difference $\Delta=\bar\ell_{\mathrm{parser}}-\bar\ell_{\mathrm{base}}$, and a positive $\Delta$ favors the parser model.

### Held-out units

Each pool has three parts. The *training* recordings determine coefficients, the *development* recordings determine the regularization, and the *assessment* recordings are scored once the regularization is fixed. The assessment fits use the selected regularization after refitting on the training and development recordings together. The table below gives the development and assessment units of each pool.

| Pool | Development | Assessment |
| --- | --- | --- |
| EEG | Listeners labeled for development in the inventory, and other nonassessment listeners whose IDs are congruent to 1 modulo 7 | Eight listeners to the same chapter |
| MEG | Task 2 | Task 3, with tasks 0 and 1 for training |
| fMRI | Listeners 18, 24, 31, 38, and 45 | Listeners 22, 28, 36, 43, and 49 |

The EEG and fMRI assessments thus concern new listeners to a chapter that the fit has seen, and the MEG assessment concerns a new story heard by listeners whose other stories the fit has seen.

## EEG and MEG pools

This section gives the inventory and import of the two pools, the commands that compute the predictors and run the first assessments, and the ridge estimator that those assessments use.

The [inventory script](../../benchmarks/neural/prepare_neural_pool.py) lists each source recording, gives its participant assignment, and selects the common good channels from the published channel tables independently of the response. The EEG pool ([Bhattasali et al., 2020](https://aclanthology.org/2020.lrec-1.15/)) contains 39 listeners, eight of whom enter the assessment. The MEG inventory ([Gwilliams et al., 2023](https://doi.org/10.1038/s41597-023-02752-5)) lists 196 eligible acquisitions across 27 listeners, and their imports contain 3,381 annotated story segments. The importer keeps the individual story intervals of a task and retains their original placement on the acquisition clock. Both EEG and MEG are resampled to 20 Hz. The commands below write the inventory and then import each of its recordings.

```sh
python -m examples.recordings.benchmarks.neural.prepare_neural_pool work/recordings/inventory \
  --cache work/recordings/cache
mkdir -p work/recordings/decoded
tail -n +2 work/recordings/inventory/runs.tsv | cut -f1-4 |
while IFS="$(printf '\t')" read -r modality subject session task; do
  python -m examples.recordings.benchmarks.shared.import_recordings "$modality" \
    "work/recordings/decoded/$modality-$subject-$session-$task" \
    --cache work/recordings/cache --subject "$subject" \
    --session "$session" --task "$task" --full \
    --channels "work/recordings/inventory/$modality-channels.txt" || exit
done
```

Each output directory contains a Layers commit that links the signal array and the geometry used to construct its forward operator. The fitter opens those commits and verifies the array, channel order, and geometry. A run stages one recording at a time, so the import command can also run independently for each manifest row. [Recording data in Layers](mapping.qvr.md#preparing-recording-pools) gives the source data and timing.

After setting the checkpoint and lexicon paths as described in the [parser guide](parsers.qvr.md#causal-feature-based-parser), run the predictor and fit commands for each pool, as in the loop below. The independent lexical scorer can run in the same input directories.

```sh
for modality in eeg meg; do
  python -m examples.recordings.benchmarks.shared.parser_features work/recordings/decoded/"$modality"-* \
    --backend trf --checkpoint "$CHECKPOINT" --lexicon "$LEXICON" || exit
  python -m examples.recordings.benchmarks.shared.word_surprisal work/recordings/decoded/"$modality"-* || exit
  python -m examples.recordings.benchmarks.neural.fit_meeg_pool work/recordings/decoded/"$modality"-* \
    --modality "$modality" --pool work/recordings/inventory/pool.json \
    --assessment --require-full --output "work/recordings/$modality-assessment.json" || exit
done
```

The [pool fitter](../../benchmarks/neural/fit_meeg_pool.py) estimates the source coefficients $W$ by the ridge criterion of the [source model](neural/meeg_models.qvr.md#the-estimator-in-sensor-coordinates). With $\tilde Y_r$ the calibrated response of run $r$, $Z_r$ its standardized design, $A_r$ its calibrated field, and $N$ the number of training samples, the estimate is

$$
\hat W=\arg\min_W\ \sum_r\big\lVert\tilde Y_r-Z_rWA_r^\top\big\rVert_F^2+N\sum_j\lambda_j\lVert W_{j\cdot}\rVert^2. \tag{4}
$$

where $\lambda_j$ is the penalty on the coefficients $W_{j\cdot}$ of design column $j$. The first assessments use two penalties: $\lambda_{\mathrm{base}}$ for the control columns and $\lambda_{\mathrm{parser}}$ for the parser columns. Development selects $\lambda_{\mathrm{base}}$ from five powers of ten between 0.0001 and 1 for the baseline, and then $\lambda_{\mathrm{parser}}$ from the same grid with $\lambda_{\mathrm{base}}$ held fixed.

The source basis has twelve modes by default (`--rank`), obtained from the training recordings' calibrated lead fields. For the structural fit paired with the word baseline, the fitter compares NumPy and QVR sensor predictions on the first eight samples of one evaluation run. The fit report gives the training and assessment run counts and any exclusions.

## EEG assessment

This section reports the scores of the four models on EEG recordings from listeners that the fit has not seen. The score is the mean held-out Gaussian log density in (3) of [Calibration and score](#calibration-and-score), in nats per calibrated coordinate and sample time, and the estimator is the ridge criterion in (4) of [EEG and MEG pools](#eeg-and-meg-pools).

The EEG fit uses all 39 eligible listeners and 60 EEG channels. The final training set contains 451,018 sample times from 31 listeners, and evaluation uses 116,653 sample times from 8 held-out listeners to the same chapter. The table below gives the score of the four models, each of the two parser models directly under the baseline that it extends.

| Model | Held-out mean log density |
| --- | ---: |
| Word covariates and parser search controls | −5.45482355 |
| Baseline plus parser-state measures | −5.45521753 |
| Lexical baseline with GPT-2 surprisal | −5.45486987 |
| Lexical baseline plus parser-state measures | −5.45526899 |

Each comparison is thus between a baseline and the row below it. The scores are densities of the sampled waveforms in the average-reference range under independent Gaussian residuals.

## MEG assessment

This section reports the scores of the four models on a story that the fit has not seen, heard by listeners whose other stories it has seen. The score is again the mean held-out Gaussian log density in (3), and the calibration scale is the pooled scale in (2) of [Calibration and score](#calibration-and-score). This section first gives the reason for that pooling, which the MEG recordings supply.

With a separate scale for each story segment, one 5-second calibration window has 100 identical samples on one channel. Rounding gives that channel an estimated standard deviation of about `5.8e-11` fT, so later variation on the channel dominates the mean loss under every model. Inspection at the native sampling rate found sustained plateaux and large excursions in several acquisition segments, consistent with sensor clipping.

Pooling the calibration windows within each acquisition uses only the reserved calibration samples and retains all story segments and channels. A potential worry is that the failure of segment-level scales was identified on the assessment task, so the comparison with pooled scales evaluates a held-out task that had already been scored once. The change is to the calibration, which both models share, and it does not use the scored samples. But the MEG assessment is nonetheless a second look at task 3, and the scores still reflect the native acquisition artifacts.

The final fit uses 1,838,404 sample times in 1,911 story segments from 147 acquisitions, and the task-3 assessment uses 1,432,579 sample times in 1,470 segments from 49 acquisitions. Each segment's score is the average over its channels and sample times. The table below gives the average of the segment scores for the four models, in the same order as the EEG table.

| Model | Held-out mean log density |
| --- | ---: |
| Word covariates and parser search controls | −2.20930397 |
| Baseline plus parser-state measures | −2.20937818 |
| Lexical baseline with GPT-2 surprisal | −2.20930502 |
| Lexical baseline plus parser-state measures | −2.20938069 |

The difference between each baseline and the row below it is −0.000074 nats per sensor sample with the word controls and −0.000076 with the lexical controls.

## References

- Bhattasali, S., Brennan, J., Luh, W.-M., Franzluebbers, B., & Hale, J. (2020). The Alice datasets: fMRI & EEG observations of natural language comprehension. *Proceedings of the Twelfth Language Resources and Evaluation Conference*, 120–125. [aclanthology.org/2020.lrec-1.15](https://aclanthology.org/2020.lrec-1.15/)
- Brodbeck, C., Hong, L. E., & Simon, J. Z. (2018). Rapid transformation from auditory to linguistic representations of continuous speech. *Current Biology*, 28(24), 3976–3983.e5. [doi:10.1016/j.cub.2018.10.042](https://doi.org/10.1016/j.cub.2018.10.042)
- Dupré la Tour, T., Eickenberg, M., Nunez-Elizalde, A. O., & Gallant, J. L. (2022). Feature-space selection with banded ridge regression. *NeuroImage*, 264, 119728. [doi:10.1016/j.neuroimage.2022.119728](https://doi.org/10.1016/j.neuroimage.2022.119728)
- Friston, K. J., Mechelli, A., Turner, R., & Price, C. J. (2000). Nonlinear responses in fMRI: The balloon model, Volterra kernels, and other hemodynamics. *NeuroImage*, 12(4), 466–477. [doi:10.1006/nimg.2000.0630](https://doi.org/10.1006/nimg.2000.0630)
- Gwilliams, L., Flick, G., Marantz, A., Pylkkänen, L., Poeppel, D., & King, J.-R. (2023). Introducing MEG-MASC a high-quality magneto-encephalography dataset for evaluating natural speech processing. *Scientific Data*, 10, 862. [doi:10.1038/s41597-023-02752-5](https://doi.org/10.1038/s41597-023-02752-5)
