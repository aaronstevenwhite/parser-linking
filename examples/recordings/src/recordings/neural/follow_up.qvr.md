---
title: "Follow-up models for EEG and MEG"
description: "Variations of the choices in the first EEG and MEG fits that could hide a contribution of the parser measures."
---

## Follow-up models for EEG and MEG

Some choices of the first EEG and MEG fits could hide a contribution of the parser measures, and the follow-up models vary each of them. The first fits estimate source coefficients by the ridge criterion in (4) of [EEG and MEG pools](../neural.qvr.md#eeg-and-meg-pools) and score them by the Gaussian log density in (3) of [Calibration and score](../neural.qvr.md#calibration-and-score). They make three choices that can be varied.

First, they use one penalty for every parser predictor, which might suppress a useful measure along with the others. Second, they use one set of summaries of the parser state. Third, they assume independent Gaussian residuals, which describe a continuous recording poorly and could hide a small change in the mean.

The [comparison driver](../../../benchmarks/neural/compare_meeg_models.py), whose comparison is defined in its [library module](../../../benchmarks/neural/meeg_comparison.py), and the [observation fitter](../../../benchmarks/neural/observation_fit.py) address each in turn. All follow-up fits keep the predictors' anchors, the source-to-sensor map, and the partitions of the first assessments.

### Penalties by group

Following banded ridge regression ([Dupré la Tour et al., 2022](https://doi.org/10.1016/j.neuroimage.2022.119728)), the penalty can vary across groups of measures while every standardized measure, lag, and source mode keeps a coefficient. In (4), $\lambda_j=\lambda_{b(j)}$ for the band $b(j)$ of column $j$, and the coefficients are estimated jointly.

In the shared fit, a single penalty is chosen for all parser predictors. The banded fit starts from that shared penalty and varies one group at a time on the development set.

The default grid has nine powers of ten from 0.0001 to 10,000, and `--penalties` replaces it. The report retains the candidate grid and marks the bands whose penalties reach a grid boundary. The baseline's penalties are selected first and are reused in the models with parser measures.

With `--smooth-lags`, each predictor's seven lag coefficients in each source mode, $w\in\mathbb R^7$, are also penalized for roughness. In both members of a comparison, the penalty on that predictor becomes

$$
N\lambda_j\big(\lVert w\rVert^2+\lVert D_2w\rVert^2\big),\qquad (D_2w)_k=w_k-2w_{k+1}+w_{k+2}, \tag{5}
$$

where $D_2$ is the second difference along the lags.

For each standardized measure, the report gives the Euclidean norm of its coefficients across lags and source modes. Correlated predictors can exchange weight, so their norms need not measure their individual predictive contributions.

### Parser panels

The parser measures of the first assessments form three bands. The first contains expected Merge and Move counts, the second contains the two quantities computed from the prefix beam, and the third contains the change in retained probability mass, tag entropy, and scan depth. Two further panels, defined in the [readout module](../../../benchmarks/neural/state_readouts.py), add measures of how the state has changed over preceding words.

The `history` panel (`--panel history`) adds the decayed sum of preceding operations (with a half-life of two words), the decrease in expected scan depth, and the difference between the current update cost and its running average. A FeatureMG restart can depend on the word that triggered it, so the follow-up fits place both prefix measures at that word's offset. The decayed operation count uses a within-word interval after the preceding scan, whereas depth retreat and update innovation enter at the current word's offset.

The `native` panel adds the accumulated ages of pending predictions and movers, the change in beam entropy, the revision to the previous word's attachment distribution, and expected word distances for head and argument retrievals. The age measures use the preceding successful scan, whereas the other native measures enter at the current word's offset.

In a fit of the native panel, parser restart and attachment-revision availability enter both sets of predictors as controls. Obtain the native columns with `parser_features --backend trf --rich` in each fitted pool. The `both` panel includes the history and native measures.

### Observation models

The `--observation` option selects the residual model, and the mean coefficients are re-estimated under each. Let $e_t$ be the residual of one sensor at sample $t$ of a segment. The `ar1` model is the first-order [autoregression](https://en.wikipedia.org/wiki/Autoregressive_model) whose score the [neural models](meeg_models.qvr.md#sensor-noise-in-continuous-recordings) derive. The `ar2` model has innovations

$$
\nu_t=e_t-\phi_1e_{t-1}-\phi_2e_{t-2}\quad(t>2),\qquad
\begin{pmatrix}\nu_1\\\nu_2\end{pmatrix}=L^{-1}\begin{pmatrix}e_1\\e_2\end{pmatrix}, \tag{6}
$$

where $LL^\top$ is the stationary covariance of two successive residuals under unit innovation variance, which solves a discrete [Lyapunov equation](https://en.wikipedia.org/wiki/Lyapunov_equation). The log density includes $-\log\det L$ for the initial pair, so that it is a joint predictive density of the recorded sequence, and the process restarts at each segment.

The residual parameters are estimated on the training signals before either stimulus model is fitted. For `ar1`, $\rho$ is the median over training runs and channels of the lag-one autocorrelation, bounded to $\pm0.98$. For `ar2`, with $r_1$ and $r_2$ the corresponding medians at lags one and two ($r_1$ bounded to $\pm0.995$), the coefficients are $\phi_2=\kappa$ and $\phi_1=r_1(1-\kappa)$, where the reflection coefficient $\kappa=(r_2-r_1^2)/(1-r_1^2)$ is bounded to $\pm0.97$. Channels are weighted in the estimator by the inverse of their median training innovation variance, relative to the median channel and bounded to a factor of 20 either way.

The filter in (6) is linear, so the fitter applies it to the designs and the responses and solves the estimator in (4) on the filtered arrays. Two variants use the filter, and a third option omits it.

The spatial variant (`ar2_spatial`) also estimates a common sensor correlation matrix from the training innovations. For that estimate, values are bounded at six estimated innovation scales, and the matrix is mixed with 20% identity. Both the lead field and the innovations are transformed into the resulting coordinates, and the log density includes the determinant of the sensor transformation.

The Student variant (`ar2_student`) gives a segment's innovations a joint [Student distribution](https://en.wikipedia.org/wiki/Multivariate_t-distribution) with $\nu=8$ degrees of freedom and a common latent scale. For a segment with $d=n_rC$ innovations and energy $E=\sum_{t,c}\nu_{tc}^2/\hat\sigma_c^2$, the log density is

$$
\log\Gamma\big(\tfrac{\nu+d}{2}\big)-\log\Gamma\big(\tfrac{\nu}{2}\big)-\tfrac d2\log(\nu\pi)-n_r\sum_c\log\hat\sigma_c-\tfrac{\nu+d}{2}\log\big(1+E/\nu\big), \tag{7}
$$

and the segment's score is (7) divided by $d$, plus the initial term of (6) per sample. In estimation, segment $r$ has weight $(\nu+d)/(\nu+d\,\bar e_r)$, where $\bar e_r$ is its mean training innovation energy relative to the channel medians. These weights are estimated before either stimulus model is fitted. They reduce the influence of high-energy segments during estimation, though the score of such a segment still includes its complete response.

The `independent` option applies no filter, which recovers (3).

Every post-calibration assessment sample enters the likelihood, including amplitudes beyond the bound used in estimating the spatial matrix.

### Listener adaptation and parser gain

The pooled prediction can be modified in two ways. One adapts it to a listener's training stories, and the other shrinks the parser-associated change toward the baseline. The two comparisons fit separate models.

In the MEG comparison, each assessment listener contributes earlier stories to fitting. With `--listener-effects`, a listener's coefficients are estimated from those stories with a penalty toward the pooled source coefficients. The development stories determine the strength of that penalty, and the candidates include no adaptation.

With `--tune-parser-gain`, the prediction interpolates from the matched baseline's mean to the augmented mean while the baseline's residual scale is held fixed:

$$
\hat\mu_g=\hat\mu_{\mathrm{base}}+g\,\big(\hat\mu_{\mathrm{parser}}-\hat\mu_{\mathrm{base}}\big),\qquad g\in\{0,\ 0.0625,\ 0.125,\ 0.25,\ 0.5,\ 0.75,\ 1\}. \tag{8}
$$

Development chooses $g$. A choice of zero returns the baseline, and its difference from the baseline is then exactly zero.

### Innovation scale

A parser measure could predict how variable the signal is and leave its mean unchanged. The `--variance-only` comparison holds the matched baseline's source mean fixed: one model uses the controls to estimate an innovation scale multiplier shared by all sensors at each sample, and the other adds parser measures to the scale model.

The scale model averages each predictor's columns over the seven lags, estimates a regression for log innovation energy, and calibrates its scale on the training recordings. Log variance changes are bounded to the interval from −6 to 6. The assessment evaluates the resulting time-varying likelihood for every sample.

### Acoustic controls

With `--acoustic`, the baseline also includes the broadband envelope and positive envelope changes from the aligned audio. The penalties of the acoustic block and of the GPT-2 lexical block are tuned separately before any parser weights are fitted. Both models receive the same aligned audio, and the lexical comparison also gives both models GPT-2 surprisal and its availability indicator.

Prepare the acoustic sidecars with the [acoustic control script](../../../benchmarks/neural/acoustic_controls.py), as in the command below. EEG uses the synchronous auxiliary tracks and reconstructs the two silent tracks from the released WAVs using matched word annotations, whereas MEG uses the released WAVs and their acquisition onset events. The alignment and the two features are computed by the script's [feature module](../../../benchmarks/neural/acoustic_features.py).

```sh
python -m examples.recordings.benchmarks.neural.acoustic_controls work/recordings/decoded/eeg-* work/recordings/decoded/meg-* \
  --cache work/recordings/cache
```

This acoustic representation has fewer dimensions than the spectral envelope and onset features used in some continuous-speech MEG studies ([Brodbeck et al., 2018](https://doi.org/10.1016/j.cub.2018.10.042), Fig. 1 and STAR Methods). Any parser gain is thus measured against a weaker acoustic baseline than those studies use.

### Run a follow-up comparison

The two commands below run the history comparison with independent and AR(1) residuals on the development and then the assessment recordings, passing six penalties from 0.01 to 1,000.

```sh
python -m examples.recordings.benchmarks.neural.compare_meeg_models work/recordings/decoded/eeg-* \
  --modality eeg --pool work/recordings/inventory/pool.json --panel history \
  --penalties 0.01 0.1 1 10 100 1000 \
  --output work/recordings/eeg-model-comparison-development.json
python -m examples.recordings.benchmarks.neural.compare_meeg_models work/recordings/decoded/eeg-* \
  --modality eeg --pool work/recordings/inventory/pool.json --panel history --assessment \
  --penalties 0.01 0.1 1 10 100 1000 \
  --development-report work/recordings/eeg-model-comparison-development.json \
  --output work/recordings/eeg-model-comparison-assessment.json
```

For the combined comparison, use `--panel both --acoustic --smooth-lags --observation ar2 ar2_student` and the default penalty grid in both commands. Select the corresponding array of decoded acquisition directories and the same flags for each command. The assessment command reads the development report, checks the pool and feature digests, and reuses the selected penalties, and it fits the coefficients again using the training and development recordings. The [replay driver](../../../benchmarks/reproduce.py) issues each of these comparisons with the options of the benchmark fits.

### Follow-up assessment

All comparisons use the full pools and the assessment partitions of the first assessments, which had thus already been scored when the follow-up models were chosen. The EEG assessment contains 116,653 sample times from eight listeners, and the MEG assessment contains 1,432,579 sample times across task-3 story segments from 27 listeners.

The table below gives the output of the example, as an illustration of the form of an assessment report. Each row is the gain from adding parser measures to the matched GPT-2 comparator, in nats per calibrated coordinate and sample time.

Rows marked "with audio" include the acoustic controls in both fits. The AR(2) rows use the smooth-lag prior. For the innovation-scale row, the comparator also predicts the scale from word, acoustic, and GPT-2 features. The interval is a paired listener [bootstrap](https://en.wikipedia.org/wiki/Bootstrapping_(statistics)): listeners are resampled with replacement 2,000 times, each draw keeps a listener's runs under both models, and the interval spans the 2.5th to the 97.5th percentile of the resampled mean difference.

| Data | Parser panel | Observation model | Mean difference | 95% listener bootstrap interval | Listeners with gains |
| --- | --- | --- | ---: | ---: | ---: |
| EEG | History | Independent | −5.86e−07 | [−1.16e−05, +8.44e−06] | 5/8 |
| EEG | History | AR(1) | +7.24e−10 | [−6.15e−09, +5.46e−09] | 6/8 |
| EEG | History | AR(2), smooth lags | −5.89e−05 | [−9.98e−05, −2.15e−05] | 1/8 |
| EEG | History | Spatial AR(2), smooth lags | −0.000529 | [−0.00096, −0.000165] | 0/8 |
| EEG | Native and history, with audio | AR(2) | −0.000942 | [−0.00152, −0.000359] | 1/8 |
| EEG | Native and history, with audio | Student AR(2) | −7.71e−05 | [−0.000223, +4.99e−05] | 4/8 |
| EEG | Native and history, with audio | AR(2), tuned parser gain | 0 | [0, 0] | 0/8 |
| EEG | Native and history, with audio | Student AR(2), tuned parser gain | −1.51e−05 | [−3.4e−05, +8.03e−07] | 4/8 |
| EEG | Native and history, with audio | Student AR(2), innovation scale | +3.48e−07 | [−8.88e−08, +1.09e−06] | 3/8 |
| MEG | History | Independent | +8.75e−08 | [−3.13e−09, +1.62e−07] | 22/27 |
| MEG | History | AR(1) | −5.37e−09 | [−3.57e−08, +1.54e−08] | 16/27 |
| MEG | History | AR(2), smooth lags | −4.07e−06 | [−1.11e−05, +3.16e−07] | 12/27 |
| MEG | Native and history, with audio | AR(2) | −3.87e−07 | [−1.12e−06, +6.46e−08] | 12/27 |
| MEG | Native and history, with audio | Student AR(2) | +1.7e−08 | [−9.15e−10, +3.58e−08] | 19/27 |
| MEG | Native and history, with audio | AR(2), listener effects | −3.87e−07 | [−1.12e−06, +6.46e−08] | 12/27 |
| MEG | Native and history, with audio | Student AR(2), listener effects | −8.65e−06 | [−2.55e−05, +3.29e−06] | 18/27 |
| MEG | Native and history, with audio | Student AR(2), innovation scale | −1.81e−05 | [−3.28e−05, −2.99e−06] | 9/27 |

Two features of the table are consequences of the development selection. A difference of exactly zero, as in the Gaussian EEG row with a tuned parser gain, means that development selected $g=0$ in (8) and the two models are the same. The two MEG rows for AR(2) with and without listener effects are equal because development selected the pooled coefficients. The intervals are computed separately for each row and are not adjusted for the number of comparisons.

The score depends on the observation model as well as on the predictors, so the two members of a comparison must share the observation model. With waveform and GPT-2 controls, the reports give a mean log density of −0.56725 under Gaussian AR(2) and 0.41069 under Student AR(2) in EEG, and of −1.01166 and −0.87175 in MEG. In this output, these differences between observation models are several orders of magnitude larger than the differences between predictor sets in the table.

The EEG rows score the average-reference range, and the MEG rows match the MEG reference reports in the predictor archive. The [replication guide](../reproduce.qvr.md#replays-of-the-reported-fits) describes how both were checked against a replay.

## References

- Brodbeck, C., Hong, L. E., & Simon, J. Z. (2018). Rapid transformation from auditory to linguistic representations of continuous speech. *Current Biology*, 28(24), 3976–3983.e5. [doi:10.1016/j.cub.2018.10.042](https://doi.org/10.1016/j.cub.2018.10.042)
- Dupré la Tour, T., Eickenberg, M., Nunez-Elizalde, A. O., & Gallant, J. L. (2022). Feature-space selection with banded ridge regression. *NeuroImage*, 264, 119728. [doi:10.1016/j.neuroimage.2022.119728](https://doi.org/10.1016/j.neuroimage.2022.119728)
