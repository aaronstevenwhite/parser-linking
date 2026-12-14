# Change in prediction across the neural recordings

Does the state of an incremental parser predict a neural response beyond what word-level covariates predict? The answer depends on how the question is posed. A parser measure can appear to help when it is fitted and scored on the same listeners, when the baseline omits what a language model knows about the word, or when the noise model is poor enough that any added predictor absorbs unmodeled structure. We thus hold three things fixed in every comparison below: (i) the two models differ only in the parser measures; (ii) both use the same observation model; and (iii) the score is a predictive log density on recordings held apart from fitting and from the choice of regularization.

In EEG and MEG, the predicted current at a source gives a sensor waveform through a lead field. In fMRI, the input drives a vascular response before it enters the regional BOLD measurement. The [literate neural models](neural_models.qvr.md) derive both observation models, and this guide describes the fits that use them. We first state the predictors and the evaluation. We then describe the EEG and MEG pools, their first assessments, and the follow-up models that vary the penalties, the parser measures, and the noise model. The fMRI pool and the single-recording pilots follow.

The [factorial design](FACTORIAL.md) extends these fits to 44 parser measures crossed with language-model expectations, the [factorial run guide](FACTORIAL-RUNS.md) gives the commands for the GPT-2 and OLMo 2 analyses, and its [results section](FACTORIAL.md#anchor-results) reports their gains on the same assessment partitions. Run the commands from the repository root after [setting up the recording examples](../README.md#set-up-the-tools). The [replication guide](../REPRODUCE.md) replays the fits in this guide from the published predictor archive.

## Predictors and evaluation

### Predictors and anchors

Our baseline includes a word-onset impulse, word length, and word duration, with indicators for parser failure and truncation. The stronger lexical comparison also includes surprisal from GPT-2. A model with structural readouts adds Merge and Move counts, prefix entropy, the expected number of pending predictions, the change in retained probability mass, lexical tag entropy, and parse depth. These quantities come from the causal parser and are indexed by a word and an evidence horizon, as the [parser guide](../PARSERS.md#causal-feature-based-parser) describes.

The evidence horizon fixes the anchor of each predictor. We place lexical features and after-scan parser measures at word offsets. We treat prefix entropy and pending predictions as held values within the word, from the later of the current onset and the preceding offset through the current offset, and the response to such an interval is the integral of the kernel between its boundaries. Ahead-of-input parser information thus enters only once the earlier word that determines it is available. The [source model](neural_models.qvr.md#lag-basis-and-design-matrix) gives the lag basis and the design matrix that these anchors induce.

### Calibration and score

Sensor and regional values have arbitrary units, so a log density is interpretable only after a scale is fixed without reference to the samples being scored. We reserve *calibration samples* at the beginning of each EEG recording, MEG story segment, or fMRI regional series: the first 5 seconds or the first fifth of the series, whichever is shorter, for EEG and MEG, and the first 20 retained volumes for fMRI. With calibration mean $c$ and standard deviation $s$ for a channel, the response that enters a fit is

$$
\tilde y(t)=\frac{y(t)-c}{s}. \tag{1}
$$

Each segment has its own center. For EEG, the scale is estimated per channel and recording, whereas for MEG, we estimate one scale per channel and acquisition by pooling the variance within its calibration windows, weighted by the number of samples $n_w$ in each window $w$:

$$
s^2=\frac{\sum_w n_w\,s_w^2}{\sum_w n_w}. \tag{2}
$$

A brief interval of nearly constant signal thus cannot set the scale for the rest of its segment. The observations and the forward operator use the same scale, and the coefficients and scores exclude the calibration samples.

For the neural amplitudes, we compare Gaussian predictive log densities. Let run $r$ have $n_r$ scored samples and $C$ channels, fitted mean $\hat\mu_{r}$, and residual scale $\hat\sigma_c$ on channel $c$ estimated from the training residuals. The score of the run and the reported mean over the $R$ held-out runs are

$$
\ell_r=\frac{1}{n_rC}\sum_{t,c}\Big[-\tfrac12\log2\pi-\log\hat\sigma_c-\frac{\big(\tilde y_{rc}(t)-\hat\mu_{rc}(t)\big)^2}{2\hat\sigma_c^2}\Big],\qquad
\bar\ell=\frac1R\sum_r\ell_r. \tag{3}
$$

The unit is nats per sensor sample of the calibrated response. Every table reports $\bar\ell$ or the difference $\Delta=\bar\ell_{\mathrm{parser}}-\bar\ell_{\mathrm{base}}$, and a positive $\Delta$ favors the parser model.

### Held-out units

Each pool has three parts: *training* recordings determine coefficients, *development* recordings determine the regularization, and *assessment* recordings are scored once the regularization is fixed. The reported assessment fits use the selected regularization after refitting on the training and development recordings together.

| Pool | Development | Assessment |
| --- | --- | --- |
| EEG | Listeners labeled for development in the inventory, and other nonassessment listeners whose IDs are congruent to 1 modulo 7 | Eight listeners to the same chapter |
| MEG | Task 2 | Task 3, with tasks 0 and 1 for training |
| fMRI | Listeners 18, 24, 31, 38, and 45 | Listeners 22, 28, 36, 43, and 49 |

The EEG and fMRI assessments thus concern new listeners to a chapter that the fit has seen, and the MEG assessment concerns a new story heard by listeners whose other stories the fit has seen.

## EEG and MEG pools

The [inventory script](prepare_neural_pool.py) lists each source recording, gives its participant assignment, and selects the common good channels from the published channel tables independently of the response. The EEG pool ([Bhattasali et al., 2020](https://aclanthology.org/2020.lrec-1.15/)) contains 39 listeners, eight of whom enter the assessment. The MEG inventory ([Gwilliams et al., 2023](https://doi.org/10.1038/s41597-023-02752-5)) lists 196 eligible acquisitions across 27 listeners, and their imports contain 3,381 annotated story segments. The importer keeps the individual story intervals of a task and retains their original placement on the acquisition clock. Both EEG and MEG are resampled to 20 Hz.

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

Each output directory contains a Layers commit that links the signal array and the geometry used to construct its forward operator. The fitter opens those commits and verifies the array, channel order, and geometry. A run stages one recording at a time, so the import command can also run independently for each manifest row. [Recording data in Layers](../MAPPING.md#preparing-recording-pools) gives the source data and timing.

After setting the checkpoint and lexicon paths as described in the [parser guide](../PARSERS.md#causal-feature-based-parser), run the predictor and fit commands for each pool. The independent lexical scorer can run in the same input directories.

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

The [pool fitter](fit_meeg_pool.py) estimates the source coefficients $W$ by the ridge criterion of the [source model](neural_models.qvr.md#the-estimator-in-sensor-coordinates). With $Z_r$ the standardized design of run $r$, $A_r$ its calibrated field, and $N$ the number of training samples,

$$
\hat W=\arg\min_W\ \sum_r\big\lVert\tilde Y_r-Z_rWA_r^\top\big\rVert_F^2+N\sum_j\lambda_j\lVert W_{j\cdot}\rVert^2. \tag{4}
$$

The first assessments use two penalties: $\lambda_{\mathrm{base}}$ for the control columns and $\lambda_{\mathrm{parser}}$ for the parser columns. Development selects $\lambda_{\mathrm{base}}$ from five powers of ten between 0.0001 and 1 for the baseline, and then $\lambda_{\mathrm{parser}}$ from the same grid with $\lambda_{\mathrm{base}}$ held fixed.

The source basis has twelve modes by default (`--rank`), obtained from the training recordings' calibrated lead fields. For the structural fit paired with the word baseline, the fitter compares NumPy and QVR sensor predictions on the first eight samples of one evaluation run. The fit report gives the training and assessment run counts and any exclusions.

## EEG assessment

The EEG fit uses all 39 eligible listeners and 60 EEG channels. The final training set contains 451,018 sample times from 31 listeners, and evaluation uses 116,653 sample times from 8 held-out listeners to the same chapter. The table gives the mean held-out log density in (3) for the four models.

| Model | Held-out mean log density |
| --- | ---: |
| Word covariates and parser search controls | −4.47125201 |
| Baseline plus parser-state measures | −4.47191413 |
| Lexical baseline with GPT-2 surprisal | −4.47127162 |
| Lexical baseline plus parser-state measures | −4.47192920 |

Adding the parser-state panel slightly lowers the held-out score in both comparisons. This fit tests whether the panel improves prediction of the sampled waveforms across the recorded channels under independent Gaussian residuals, and it does not test other ways in which a parser measure might relate to the signal.

## MEG assessment

The MEG recordings motivate the pooled scale in (2). With a separate scale for each story segment, one 5-second calibration window has 100 identical samples on one channel. Rounding gives that channel an estimated standard deviation of about `5.8e-11` fT, so later variation on the channel dominates the mean loss under every model. Inspection at the native sampling rate found sustained plateaux and large excursions in several acquisition segments, consistent with sensor clipping.

Pooling the calibration windows within each acquisition uses only the reserved calibration samples and retains all story segments and channels. A potential worry is that we identified the failure of segment-level scales on the assessment task, so the comparison with pooled scales evaluates a held-out task that had already been scored once. The change is to the calibration, which both models share, and it does not use the scored samples. It nonetheless means that the MEG assessment is not a first look at task 3, and the scores still reflect the native acquisition artifacts.

The final fit uses 1,838,404 sample times in 1,911 story segments from 147 acquisitions, and the task-3 assessment uses 1,432,579 sample times in 1,470 segments from 49 acquisitions. We average over channels and time within each segment and then average the segment scores.

| Model | Held-out mean log density |
| --- | ---: |
| Word covariates and parser search controls | −2.20930397 |
| Baseline plus parser-state measures | −2.20937818 |
| Lexical baseline with GPT-2 surprisal | −2.20930502 |
| Lexical baseline plus parser-state measures | −2.20938069 |

Adding the structural measures lowers the held-out mean by 0.000074 nats per sensor sample with the word controls and by 0.000076 with the lexical controls.

## Follow-up models for EEG and MEG

The first assessments leave three explanations for the absence of a gain other than the absence of an effect. First, one penalty for every parser predictor might suppress a useful measure along with the others. Second, the measures themselves might be the wrong summaries of the parser state. Third, independent Gaussian residuals describe a continuous recording poorly, which could hide a small improvement in the mean. The [comparison driver](compare_meeg_models.py) and the [observation fitter](observation_fit.py) address each in turn. All follow-up fits keep the predictors' anchors, the source-to-sensor map, and the partitions of the first assessments.

### Penalties by group

We allow the penalty to vary across groups of measures while retaining a coefficient for every standardized measure, lag, and source mode, following banded ridge regression ([Dupré la Tour et al., 2022](https://doi.org/10.1016/j.neuroimage.2022.119728)). In (4), $\lambda_j=\lambda_{b(j)}$ for the band $b(j)$ of column $j$, and the coefficients are estimated jointly. In the shared fit, a single penalty is chosen for all parser predictors. For the banded fit, we start from that shared penalty and vary one group at a time on the development set. The default grid has nine powers of ten from 0.0001 to 10,000, and `--penalties` replaces it. The report retains the candidate grid and marks the bands whose penalties reach a grid boundary. Once the baseline's penalties have been selected, we reuse them in the models with parser measures.

With `--smooth-lags`, each predictor's seven lag coefficients in each source mode, $w\in\mathbb R^7$, are also penalized for roughness. The penalty on that predictor becomes

$$
N\lambda_j\big(\lVert w\rVert^2+\lVert D_2w\rVert^2\big),\qquad (D_2w)_k=w_k-2w_{k+1}+w_{k+2}, \tag{5}
$$

in both members of a comparison.

For each standardized measure, we report the Euclidean norm of its coefficients across lags and source modes. Correlated predictors can exchange weight, so their norms need not measure their individual predictive contributions.

### Parser panels

The original parser measures form three bands: the first contains expected Merge and Move counts, the second contains the two quantities reported for the prefix beam, and the third contains the change in retained probability mass, tag entropy, and scan depth. Two further panels, defined in the [readout module](state_readouts.py), add measures of how the state has changed over preceding words.

With `--panel history`, we add the decayed sum of preceding operations (with a half-life of two words), the decrease in expected scan depth, and the difference between the current update cost and its running average. A FeatureMG restart can depend on the word that triggered it, so the follow-up fits place both prefix measures at that word's offset. The decayed operation count uses a within-word interval after the preceding scan, whereas depth retreat and update innovation enter at the current word's offset.

The `native` panel adds the accumulated ages of pending predictions and movers, the change in beam entropy, the revision to the previous word's attachment distribution, and expected word distances for head and argument retrievals. The age measures use the preceding successful scan, whereas the other native measures enter at the current word's offset. When we fit the native panel, parser restart and attachment-revision availability enter both sets of predictors as controls. Obtain the native columns with `parser_features --backend trf --rich` in each fitted pool. The `both` panel includes the history and native measures.

### Observation models

The `--observation` option selects the residual model, and the mean coefficients are re-estimated under each. Let $e_t$ be the residual of one sensor at sample $t$ of a segment. The `ar1` model is the first-order [autoregression](https://en.wikipedia.org/wiki/Autoregressive_model) whose score the [neural models](neural_models.qvr.md#sensor-noise-in-continuous-recordings) derive. The `ar2` model has innovations

$$
\nu_t=e_t-\phi_1e_{t-1}-\phi_2e_{t-2}\quad(t>2),\qquad
\begin{pmatrix}\nu_1\\\nu_2\end{pmatrix}=L^{-1}\begin{pmatrix}e_1\\e_2\end{pmatrix}, \tag{6}
$$

where $LL^\top$ is the stationary covariance of two successive residuals under unit innovation variance, which solves a discrete [Lyapunov equation](https://en.wikipedia.org/wiki/Lyapunov_equation). The log density includes $-\log\det L$ for the initial pair, so that it is a joint predictive density of the recorded sequence, and the process restarts at each segment.

We estimate the residual parameters on the training signals before fitting either stimulus model. For `ar1`, $\rho$ is the median over training runs and channels of the lag-one autocorrelation, bounded to $\pm0.98$. For `ar2`, with $r_1$ and $r_2$ the corresponding medians at lags one and two ($r_1$ bounded to $\pm0.995$), the coefficients are $\phi_2=\kappa$ and $\phi_1=r_1(1-\kappa)$, where the reflection coefficient $\kappa=(r_2-r_1^2)/(1-r_1^2)$ is bounded to $\pm0.97$. Channels are weighted in the estimator by the inverse of their median training innovation variance, relative to the median channel and bounded to a factor of 20 either way.

The filter in (6) is linear, so the fitter applies it to the designs and the responses and solves the estimator in (4) on the filtered arrays. Three variants build on it.

1. *Spatial* (`ar2_spatial`). Training innovations also estimate a common sensor correlation matrix. We bound values at six estimated innovation scales for estimating that matrix and mix it with 20% identity. Both the lead field and the innovations are transformed into the resulting coordinates, and the log density includes the determinant of the sensor transformation.
2. *Student* (`ar2_student`). A segment's innovations receive a joint [Student distribution](https://en.wikipedia.org/wiki/Multivariate_t-distribution) with $\nu=8$ degrees of freedom and a common latent scale. For a segment with $d=n_rC$ innovations and energy $E=\sum_{t,c}\nu_{tc}^2/\hat\sigma_c^2$, the log density is

$$
\log\Gamma\big(\tfrac{\nu+d}{2}\big)-\log\Gamma\big(\tfrac{\nu}{2}\big)-\tfrac d2\log(\nu\pi)-n_r\sum_c\log\hat\sigma_c-\tfrac{\nu+d}{2}\log\big(1+E/\nu\big), \tag{7}
$$

   and the segment's score is (7) divided by $d$, plus the initial term of (6) per sample. In estimation, segment $r$ has weight $(\nu+d)/(\nu+d\,\bar e_r)$, where $\bar e_r$ is its mean training innovation energy relative to the channel medians. We estimate these weights before fitting either stimulus model. This reduces the influence of high-energy segments during estimation while scoring their complete responses.
3. *Independent* (`independent`). No filter is applied, which recovers (3).

Every post-calibration assessment sample enters the likelihood, including amplitudes beyond the bound used in estimating the spatial matrix.

### Listener adaptation and parser gain

We compare two ways to modify the pooled prediction: one adapts it to a listener's training stories, and the other shrinks the parser-associated change toward the baseline. These two comparisons fit separate models.

In the MEG comparison, each assessment listener contributes earlier stories to fitting. With `--listener-effects`, we estimate a listener's coefficients from those stories with a penalty toward the pooled source coefficients, and the development stories determine the strength of that penalty, including no adaptation.

With `--tune-parser-gain`, we interpolate from the matched baseline's mean to the augmented mean while holding the baseline's residual scale fixed:

$$
\hat\mu_g=\hat\mu_{\mathrm{base}}+g\,\big(\hat\mu_{\mathrm{parser}}-\hat\mu_{\mathrm{base}}\big),\qquad g\in\{0,\ 0.0625,\ 0.125,\ 0.25,\ 0.5,\ 0.75,\ 1\}. \tag{8}
$$

Development chooses $g$. A choice of zero returns the baseline, and its difference from the baseline is then exactly zero.

### Innovation scale

A parser measure could predict how variable the signal is and leave its mean unchanged. The `--variance-only` comparison holds the matched baseline's source mean fixed: one model uses the controls to estimate an innovation scale multiplier shared by all sensors at each sample, and the other adds parser measures to the scale model. We average each predictor's columns over the seven lags, estimate a regression for log innovation energy, and calibrate its scale on the training recordings. Log variance changes are bounded to the interval from −6 to 6. The assessment evaluates the resulting time-varying likelihood for every sample.

### Acoustic controls

With `--acoustic`, the baseline also includes the broadband envelope and positive envelope changes from the aligned audio. We tune the acoustic block and the GPT-2 lexical block separately before fitting any parser weights. Both models receive the same aligned audio, and the lexical comparison also gives both models GPT-2 surprisal and its availability indicator.

Prepare the acoustic sidecars with the [acoustic control script](acoustic_controls.py). EEG uses the synchronous auxiliary tracks and reconstructs the two silent tracks from the released WAVs using matched word annotations, whereas MEG uses the released WAVs and their acquisition onset events.

```sh
python -m examples.recordings.neural.acoustic_controls work/recordings/decoded/eeg-* work/recordings/decoded/meg-* \
  --cache work/recordings/cache
```

This acoustic representation has fewer dimensions than the spectral envelope and onset features used in some continuous-speech MEG studies ([Brodbeck et al., 2018](https://doi.org/10.1016/j.cub.2018.10.042), Fig. 1 and STAR Methods). A parser gain over it is thus measured against a weaker acoustic baseline than those studies use.

### Run a follow-up comparison

These commands reproduce the history comparison with independent and AR(1) residuals, which passes six penalties from 0.01 to 1,000.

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

For the combined comparison, use `--panel both --acoustic --smooth-lags --observation ar2 ar2_student` and the default penalty grid in both commands. Select the corresponding array of decoded acquisition directories and the same flags for each command. The assessment command reads the development report, checks the pool and feature digests, and reuses the selected penalties, and it fits the coefficients again using the training and development recordings. The [replay driver](../reproduce.py) issues each of these comparisons with the options of the original fits.

### Follow-up assessment

All comparisons use the full pools and the assessment partitions of the first assessments, which had thus already been scored when the follow-up models were chosen. The EEG assessment contains 116,653 sample times from eight listeners, and the MEG assessment contains 1,432,579 sample times across task-3 story segments from 27 listeners.

The table gives the gain from adding parser measures to the matched GPT-2 comparator, in nats per sensor sample. Rows marked “with audio” include the acoustic controls in both fits. The AR(2) rows use the smooth-lag prior. For the innovation-scale row, the comparator also predicts the scale from word, acoustic, and GPT-2 features. The interval is a paired listener [bootstrap](https://en.wikipedia.org/wiki/Bootstrapping_(statistics)): listeners are resampled with replacement 2,000 times, each draw keeps a listener's runs under both models, and the interval spans the 2.5th to the 97.5th percentile of the resampled mean difference.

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

We note four aspects of this table. First, the positive EEG averages under Gaussian AR(2) come from one of eight listeners. With audio and native readouts, the AR(2) Student model improves five listeners and slightly lowers the pooled mean. Second, development selects a gain of zero for the Gaussian model and 0.5 for the Student model. The former reproduces the baseline score, and the latter reduces the size of the Student model's loss. Third, the innovation-scale comparison improves the EEG development score and lowers the assessment score, and the MEG innovation-scale model also scores lower with parser measures despite a gain on development. Finally, for MEG, the waveform and native panel changes the aggregate mean by less than 0.0000004 nats per sample with either Gaussian or Student AR(2). The Gaussian model's development fit selects the pooled solution over listener-specific coefficients, whereas the Student model selects listener effects and lowers the pooled assessment score when the parser measures are added.

Changing the observation model had a larger effect than adding parser measures. With waveform and GPT-2 controls, the mean log density increases from −2.22581 to 0.57619 in EEG and from −1.01166 to −0.87175 in MEG when we replace Gaussian AR(2) with Student AR(2). These differences compare the same scored observations under the two noise models. The added parser measures then lower the Student EEG score and make a change of about 0.000000017 nats per sample in Student MEG. No follow-up model thus yields an interval that excludes zero in favor of the parser measures.

On a replay of the EEG and MEG fits in this guide from a fresh import, the [comparison step](../REPRODUCE.md#what-the-replay-has-shown) reports that every numeric value in the replayed reports matches the original reports.

## fMRI pool

The regional archive contains 362 retained BOLD frames for each of six regions at each of two sphere radii, 6 mm and 10 mm. The primary analysis uses the 10 mm left anterior temporal lobe (LATL) series, and the comparison across regions and radii uses the same listener assignments for every fit. We use the same chapter to estimate the group effects and to predict new listeners' recordings. Subject 33 has constant series at both radii, leaving 27 listeners in each comparison. We use the first 20 retained volumes in each series to calibrate the remaining 342.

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

The [fMRI fitter](fit_fmri_pool.py) builds one design column per predictor with the [fitted kernel](neural_models.qvr.md#the-vascular-model-for-fmri) $h$ of the first-order balloon model ([Friston et al., 2000](https://doi.org/10.1006/nimg.2000.0630)) and its running integral $H$. For a volume at time $t$, an offset-anchored predictor contributes $\sum_w a_w\,h(t-\tau^{\mathrm{off}}_w)$, and a held predictor contributes $\sum_w a_w\,[H(t-\tau^{\mathrm s}_w)-H(t-\tau^{\mathrm e}_w)]$. The columns are standardized over the $n$ training volumes, and the coefficients for a region solve a ridge problem on the centered calibrated response,

$$
\hat\beta=\big(X^\top X+n\,\operatorname{diag}(\lambda_j)\big)^{-1}X^\top(\tilde y-\bar y), \tag{9}
$$

with $\hat\sigma$ the root mean squared training residual. Development selects the penalties from six powers of ten between 0.0001 and 10. The score averages the Gaussian log density over the volumes of each held-out listener and then over listeners.

The primary 10 mm LATL fit uses 7,524 observations across 22 listeners, and we assess 1,710 volumes across five other listeners. The table gives the held-out mean log density per standardized volume. The first-order balloon response is shared by all models in the comparison.

| Model | Held-out mean log density |
| --- | ---: |
| Word covariates and parser search controls | −2.12370 |
| Baseline plus Merge and Move | −2.12386 |
| Baseline plus the full parser-state panel | −2.12146 |
| Lexical baseline with GPT-2 surprisal | −2.12329 |
| Lexical baseline plus the full parser-state panel | −2.12122 |

The full panel increases the score by 0.00224 nats per volume over the first baseline and by 0.00207 over the lexical baseline, whereas the count-only fit scores slightly below its baseline. This comparison concerns new listeners to the same chapter, and with five assessment listeners it does not show whether the gain is reliable across listeners.

We evaluate the same model at both radii for every region in the release. The table gives the change in held-out log density after adding the full parser-state panel, in nats per standardized volume. For each radius, the lexical comparator adds GPT-2 surprisal to the word covariates and search controls.

| Region | 10 mm, word controls | 10 mm, lexical controls | 6 mm, word controls | 6 mm, lexical controls |
| --- | ---: | ---: | ---: | ---: |
| LATL | +0.002241 | +0.002065 | +0.003633 | +0.003732 |
| RATL | +0.000083 | +0.000088 | +0.000155 | +0.000156 |
| LPTL | −0.000722 | −0.000674 | −0.001353 | −0.001269 |
| LIPL | +0.000559 | +0.000666 | +0.000370 | +0.000093 |
| LPreM | +0.000039 | +0.000213 | +0.000075 | +0.000080 |
| LIFG | −0.000537 | −0.000514 | −0.002554 | −0.002507 |

The change is positive in four regions and negative in two at both radii, and LATL shows the largest positive change under every comparator. The replay driver reruns these fits and reproduces this table, though the predictor archive holds no original fMRI reports and the [comparison step](../REPRODUCE.md#what-the-replay-has-shown) does not cover them.

## Single-recording pilots

A pilot fits one channel of one recording and holds out the end of that recording. These commands use the [shared pilot setup](../README.md#obtain-parser-measures-for-the-pilots), including the `parse_words` shell function. [Inspect a pilot fit](../README.md#inspect-a-pilot-fit) describes the fields in the output, and the [pilot likelihoods](../shared/recording_models.qvr.md#lag-kernels) state the lag kernels.

### EEG

The Alice in Wonderland EEG recording contains word annotations on the acquisition clock. We use a 90-second window of subject 001 and resample channel `27` to 20 Hz. The temporal response function (TRF) uses triangular basis functions whose peaks range from 0.1 to 0.7 seconds after the predictor's anchor. The response is expressed in microvolts.

```sh
python -m examples.recordings.shared.import_recordings eeg work/recordings/eeg --cache work/recordings/cache
parse_words work/recordings/eeg
python -m examples.recordings.shared.fit_recording work/recordings/eeg \
  --outcome amplitude --channel 27 --output work/recordings/eeg/fit
```

The [EEG repository](https://github.com/nemarDatasets/nm000180) gives the source data and BIDS metadata.

### MEG

MEG-MASC provides word onsets aligned to the listening recording. We use subject 01, session 0, and task 0, and fit the TRF to one axial gradiometer (`MEG 001`). We retain up to 90 seconds from the first continuous story stretch, resample it to 20 Hz, and express it in femtotesla. When a gap in the word annotations interrupts the parser input, parsing resumes from the first word with evidence after that gap.

```sh
python -m examples.recordings.shared.import_recordings meg work/recordings/meg --cache work/recordings/cache
parse_words work/recordings/meg
python -m examples.recordings.shared.fit_recording work/recordings/meg \
  --outcome amplitude --channel 'MEG 001' --output work/recordings/meg/fit
```

The [MEG-MASC project](https://osf.io/ag3kj/) gives the source data and license, and the [MEG repository](https://github.com/nemarDatasets/nm000229) gives the BIDS metadata.

### fMRI

The Alice in Wonderland fMRI example uses subject 18 and the 10 mm left anterior temporal lobe region of interest (`LATL`). The published region series contains one observation per 2-second repetition interval, and its first ten volumes were discarded, which places the first retained value 20 seconds after the start of acquisition. We use word times from the accompanying stimulus annotations and convolve each word predictor with the double-gamma hemodynamic response function. An untimed transcript word remains in the parser input, though its measures do not become time-locked predictors. A valid onset with a missing offset enters the onset baseline.

```sh
python -m examples.recordings.shared.import_recordings fmri work/recordings/fmri --cache work/recordings/cache
parse_words work/recordings/fmri
python -m examples.recordings.shared.fit_recording work/recordings/fmri \
  --outcome amplitude --channel LATL --output work/recordings/fmri/fit
```

The [region-of-interest archive](https://sites.lsa.umich.edu/cnllab/2016/06/11/data-sharing-fmri-timecourses-story-listening/) gives the regional time courses and license, and the [OpenNeuro release](https://openneuro.org/datasets/ds002322/versions/1.0.4) gives the stimulus annotations and BIDS metadata.

### Pilot results

The table reports fits from the causal feature-based parser, using the default split, channels, and penalty. The last column subtracts the baseline's mean held-out log density from that of the model with Merge and Move counts, in nats per observation.

| Outcome | Training observations | Held-out observations | Difference |
| --- | ---: | ---: | ---: |
| Alice EEG amplitude | 1,440 | 360 | −0.00075 |
| MEG-MASC amplitude | 643 | 161 | −0.00024 |
| Alice fMRI left anterior temporal lobe amplitude | 290 | 72 | −0.00747 |

We obtain a lower held-out score with the count predictors in each run. Each pilot uses one channel and one held-out stretch of one recording, and the pooled assessments above are the comparisons that bear on new listeners and stories.

## References

- Bhattasali, S., Brennan, J., Luh, W.-M., Franzluebbers, B., & Hale, J. (2020). The Alice datasets: fMRI & EEG observations of natural language comprehension. *Proceedings of the Twelfth Language Resources and Evaluation Conference*, 120–125. [aclanthology.org/2020.lrec-1.15](https://aclanthology.org/2020.lrec-1.15/)
- Brodbeck, C., Hong, L. E., & Simon, J. Z. (2018). Rapid transformation from auditory to linguistic representations of continuous speech. *Current Biology*, 28(24), 3976–3983.e5. [doi:10.1016/j.cub.2018.10.042](https://doi.org/10.1016/j.cub.2018.10.042)
- Dupré la Tour, T., Eickenberg, M., Nunez-Elizalde, A. O., & Gallant, J. L. (2022). Feature-space selection with banded ridge regression. *NeuroImage*, 264, 119728. [doi:10.1016/j.neuroimage.2022.119728](https://doi.org/10.1016/j.neuroimage.2022.119728)
- Friston, K. J., Mechelli, A., Turner, R., & Price, C. J. (2000). Nonlinear responses in fMRI: The balloon model, Volterra kernels, and other hemodynamics. *NeuroImage*, 12(4), 466–477. [doi:10.1006/nimg.2000.0630](https://doi.org/10.1006/nimg.2000.0630)
- Gwilliams, L., Flick, G., Marantz, A., Pylkkänen, L., Poeppel, D., & King, J.-R. (2023). Introducing MEG-MASC a high-quality magneto-encephalography dataset for evaluating natural speech processing. *Scientific Data*, 10, 862. [doi:10.1038/s41597-023-02752-5](https://doi.org/10.1038/s41597-023-02752-5)
