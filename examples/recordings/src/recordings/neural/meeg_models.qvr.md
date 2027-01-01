---
title: "EEG and MEG response models"
description: "Predict EEG and MEG sensor waveforms from word-locked predictors through a lag basis, a lead field and ridge-estimated coefficients, and score them under a model of sensor noise."
---

## The source model for EEG and MEG

A word-locked predictor has to become a predicted waveform at each EEG electrode or MEG gradiometer. The model that does this has three parts: a lag basis that turns timed predictors into a design matrix, a lead field that maps source currents to sensors, and a ridge estimator for the coefficients that relate the two.

### Lag basis and design matrix

Each predictor has a temporal response function (TRF; [Crosse et al., 2016](https://doi.org/10.3389/fnhum.2016.00604)). Its coefficients weight seven triangular functions of the lag $u$ in seconds,

$$
b_k(u)=\max\big\{0,\ 1-|u-0.1k|/0.1\big\},\qquad k=1,\dots,7, \tag{6}
$$

with running integrals $B_k(u)=\int_0^u b_k$. Each word $w$ has an onset $\tau^{\mathrm{on}}_w$ and an offset $\tau^{\mathrm{off}}_w$ on the acquisition clock, and predictor $j$ has amplitude $a_{wj}$ at that word. A predictor that becomes available at an anchor $\tau_{wj}$ enters as an impulse, and a predictor held over an interval $[\tau^{\mathrm s}_{wj},\tau^{\mathrm e}_{wj}]$ integrates the same basis over that interval. For a sample at time $t$, the two kinds of design entry are

$$
Z_{t,(j,k)}=\sum_w a_{wj}\,b_k(t-\tau_{wj})
\qquad\text{and}\qquad
Z_{t,(j,k)}=\sum_w a_{wj}\,\big[B_k(t-\tau^{\mathrm s}_{wj})-B_k(t-\tau^{\mathrm e}_{wj})\big]. \tag{7}
$$

The anchor encodes the evidence that a predictor requires. A unit impulse is anchored at each word onset, whereas word length, word duration, the parser search indicators, operation counts, and the measures computed from the scan of $w$ are anchored at the offset of $w$. A measure of the beam before the scan of $w$ is available earlier, and the [first pooled fits](../neural.qvr.md#eeg-and-meg-pools) hold it from $\max(\tau^{\mathrm{on}}_w,\tau^{\mathrm{off}}_{w-1})$ to $\tau^{\mathrm{off}}_w$ within a sentence. With $p$ predictors, $Z$ has $7p$ columns, and the fitters center and scale each column by its mean and standard deviation over the training samples.

### Currents, lead fields, and sensors

The standardized design drives signed currents in $m$ source modes shared across the runs of a modality. With coefficients $W\in\mathbb R^{7p\times m}$ and $z(t)$ the row of the design at sample $t$, the current is $j(t)=W^\top z(t)$.

A [lead field](https://en.wikipedia.org/wiki/Magnetoencephalography#The_forward_problem) maps currents to channels ([Baillet, 2017](https://doi.org/10.1038/nn.4504)). Let $G_r\in\mathbb R^{C\times S}$ be the lead field of run $r$ for $C$ channels and $S$ source components in head coordinates, and let $\Phi\in\mathbb R^{S\times m}$ hold the source modes. The predicted sensor values are

$$
\hat y_r(t)=R\,G_r\,\Phi\,j(t),\qquad
R=\begin{cases} U^\top & \text{EEG},\\ I_C & \text{MEG}.\end{cases} \tag{8}
$$

For EEG, $G_r$ gives a scalp potential at each electrode and the columns of $U$ are orthonormal Helmert contrasts with $U^\top\mathbf 1=0$. The prediction and the recording are both expressed in these $C-1$ coordinates. The scores are thus densities on the average-reference range, whose projector is $UU^\top=I_C-\mathbf 1\mathbf 1^\top/C$. For MEG, the direction of each current and the geometry of the coils determine the field at each axial gradiometer, and no reference is applied.

The `eeg_prediction` and `meg_prediction` programs compute (8) for $n$ samples at once, with one sample per row. They take the currents as an $n\times m$ array and the mode fields as the $m\times C$ array $(G_r\Phi)^\top$, and `eeg_prediction` also takes the reference as the $C\times(C-1)$ array $R^\top=U$. The type checker establishes that these dimensions agree, and neither program checks that the reference has orthonormal columns.

The fitters compute $G_r$ with a spherical head model centered 4 cm above the head origin, from the published EEG montage or from the coil positions, orientations, and device-to-head transform of the KIT recording ([recording geometry](../mapping.qvr.md#signal-arrays-and-geometry)). The sources lie on a 30 mm grid within a sphere of radius 7.5 cm, with three orthogonal components per position.

The modes come from the calibrated training lead fields. With $D_r$ the diagonal matrix of calibration scales for run $r$, the columns of $\Phi$ are the $m$ leading eigenvectors of the average of $(D_r^{-1}RG_r)^\top(D_r^{-1}RG_r)$ over training runs, divided by the square root of the largest eigenvalue. The default is $m=12$.

[Das et al. (2020)](https://doi.org/10.1016/j.neuroimage.2020.116528) estimate temporal response functions for currents by fitting their lead-field projections to continuous-speech MEG. The model here has the same form but differs in what the sources mean. Its modes are combinations of currents under a spherical model, which defines how source predictions reach the sensors, whereas inferring the cortical locations of a particular listener would require individual anatomical models and a spatial prior.

The block below defines the two projections and exports the programs. `eeg_samples` calls `project` of [`electrophysiology.forward`](https://github.com/quivers-dev/timeseries/blob/v0.1.0/packages/electrophysiology/src/electrophysiology/forward.qvr.md) on the mode field and the reference, and `meg_samples` calls its `raw_project` on the mode field alone.

```qvr
import electrophysiology.forward as F
import observation.series as L

object Input : FinSet 1
object ElectromagneticSamples : Real 1

define eeg_samples[n : Nat, p : Nat, e : Nat, c : Nat](
    currents : Real[Fin n, Fin p], field : Real[Fin p, Fin e], reference : Real[Fin e, Fin c],
) : Real[Fin n, Fin c] !{} =
    F.project[n, p, e, c](currents, F.Field[p, e, c](field, reference))

define meg_samples[n : Nat, p : Nat, c : Nat](
    currents : Real[Fin n, Fin p], field : Real[Fin p, Fin c],
) : Real[Fin n, Fin c] !{} =
    F.raw_project[n, p, c](currents, field)

program eeg_prediction[n : Nat, p : Nat, e : Nat, c : Nat](
    currents : Real[Fin n, Fin p], field : Real[Fin p, Fin e], reference : Real[Fin e, Fin c],
) : Input -> ElectromagneticSamples
    let samples <- eeg_samples(currents, field, reference)
    return samples

program meg_prediction[n : Nat, p : Nat, c : Nat](
    currents : Real[Fin n, Fin p], field : Real[Fin p, Fin c],
) : Input -> ElectromagneticSamples
    let samples <- meg_samples(currents, field)
    return samples

export eeg_prediction
export meg_prediction
```

### The estimator in sensor coordinates

The fitters score calibrated responses. Let $\tilde Y_r=(Y_r-\mathbf 1 c_r^\top)D_r^{-1}$ be the response of run $r$ after subtracting the calibration mean $c_r$ and dividing each retained coordinate by its calibration scale, and let $A_r=D_r^{-1}RG_r\Phi$ be the calibrated field. The model for the $n_r$ samples of the run is $\tilde Y_r=Z_rWA_r^\top+E_r$, with independent normal residuals of standard deviation $\sigma_c$ on channel $c$. The coefficients minimize a [ridge](https://en.wikipedia.org/wiki/Ridge_regression) criterion over the $N=\sum_r n_r$ training samples,

$$
\hat W=\arg\min_W\ \sum_r\big\lVert\tilde Y_r-Z_rWA_r^\top\big\rVert_F^2+N\sum_{j}\lambda_j\lVert W_{j\cdot}\rVert^2, \tag{9}
$$

where $\lambda_j$ is the penalty of the group to which design column $j$ belongs. Setting the gradient of (9) to zero gives the normal equations in sensor coordinates,

$$
\sum_r Z_r^\top Z_r\,W\,A_r^\top A_r+N\Lambda W=\sum_r Z_r^\top\tilde Y_r\,A_r,\qquad \Lambda=\operatorname{diag}(\lambda_j). \tag{10}
$$

With the rows of $W$ stacked into a vector, (10) is the ordinary ridge system for the design $\big[Z_r\otimes A_r\big]_r$ with penalty $N(\Lambda\otimes I_m)$. The [recording checks](../../../checks/test_recording_models.py) build that [Kronecker](https://en.wikipedia.org/wiki/Kronecker_product) system explicitly for two runs with different fields and require the fitter's solution to match it.

The fitter keeps $Z_r^\top Z_r$, $Z_r^\top\tilde Y_r$, and the channel sums of squares for each run, and it solves (10) by preconditioned conjugate gradients without forming the expanded design. The residual scale $\hat\sigma_c$ is the root mean squared training residual on channel $c$, and the score of a held-out run is its mean Gaussian log density over channels and samples.

## Sensor noise in continuous recordings

Successive samples of a continuous EEG or MEG recording are correlated. Independent residuals describe such a recording poorly, and a misspecified noise model can hide or mimic a small predictive gain. The follow-up comparisons of the [neural guide](follow_up.qvr.md#follow-up-models-for-eeg-and-meg) thus keep the map from source currents to sensors in (8) of [Currents, lead fields, and sensors](#currents-lead-fields-and-sensors) and give each sensor an autoregressive residual.

Let $y_t$ be the recorded value of one sensor at sample $t$ within a segment, $\mu_t$ its predicted value, and $e_t=y_t-\mu_t$ the residual. Under a stationary first-order [autoregression](https://en.wikipedia.org/wiki/Autoregressive_model) with coefficient $\rho$ and innovation standard deviation $\sigma$, the innovations are

$$
\nu_1=\sqrt{1-\rho^2}\;e_1,\qquad \nu_t=e_t-\rho\,e_{t-1}\quad(t>1), \tag{11}
$$

and the score of sample $t$ is

$$
\ell_t=-\tfrac12\log2\pi-\log\sigma-\frac{\nu_t^2}{2\sigma^2}+\mathbb 1[t=1]\,\tfrac12\log(1-\rho^2). \tag{12}
$$

The first sample uses the stationary residual distribution, whose variance is $\sigma^2/(1-\rho^2)$. Summing (12) over a segment gives the joint normal log density of the residual sequence with covariance $\sigma^2\rho^{|s-t|}/(1-\rho^2)$.

The `sensor_ar1` program evaluates (12) with [`observation.series`](https://github.com/quivers-dev/timeseries/blob/v0.1.0/packages/observation/src/observation/series.qvr.md). Its inputs are the recorded and predicted values of one sensor, the index `predecessor` of each sample's preceding sample inside the array, the flags `first` that mark the samples at which a segment restarts the process, and the two parameters $\sigma$ (`scale`) and $\rho$ (`rho`). It returns one score per sample.

Both members of a comparison, with and without the parser readouts, use the same observation model.

The [observation fitter](../../../benchmarks/neural/observation_fit.py) applies the same filter to designs and responses, so that it can evaluate candidate weights from cross-products of the filtered arrays through (10). It extends (11) to second order, to a joint Student density over the innovations of a segment, and to a shared sensor correlation. The GPT-2 and OLMo 2 [factorial fits](factorial_crossing.qvr.md#matched-fits-on-the-full-eeg-and-meg-assemblies) use the second-order Student model, and the [follow-up page](follow_up.qvr.md#follow-up-models-for-eeg-and-meg) states those densities.

A parser measure could also predict the size of the residual and leave its mean unchanged. Tree depth and constituent closure have been associated with MEG phase-amplitude coupling during story listening ([Weissbart & Martin, 2024](https://doi.org/10.1038/s41467-024-53128-1)). At the 20 Hz sampling rate used here, the fits can address only a narrower question, namely whether parser measures predict changes in the mean squared standardized innovation across sensors. Such changes can also arise when the fitted mean misses a stimulus-locked response.

The block below defines and exports the first-order score.

```qvr
program sensor_ar1[n : Nat](
    sensor : Real[Fin n], predicted : Real[Fin n],
    predecessor : Int[Fin n], first : Bool[Fin n], scale : Real, rho : Real,
) : Input -> ElectromagneticSamples
    let scores <- L.gaussian_ar1_log_scores(sensor, predicted, predecessor, first, scale, rho)
    return scores

export sensor_ar1
```

### Tests

The two tests below check the reference and the first-order score at fixed inputs. The first applies (8) to one sample with two unit mode fields. For the reference it passes the two-electrode average-reference projector $I_2-\mathbf 1\mathbf 1^\top/2$, which keeps both electrode coordinates, in place of the single Helmert contrast. Currents 3 and 5 then give the referenced potentials −1 and 1, and the same currents without a reference give 3 and 5.

A second case has three electrodes, the mode field $\begin{pmatrix} 1 & -2 & 0 \\ 0.5 & 1 & 3 \end{pmatrix}$, which is not symmetric, and the Helmert basis with columns $(1, -1, 0)/\sqrt 2$ and $(1, 1, -2)/\sqrt 6$. The same currents give the raw potentials $(5.5, -1, 15)$, which are also the MEG values, and the referenced coordinates $(6.5/\sqrt 2, -25.5/\sqrt 6)$. The case is run through `eeg_samples` and `meg_samples` and through the exported `eeg_prediction` and `meg_prediction`.

The second test evaluates (12) for residuals 1 and 2 with $\rho=0.5$ and $\sigma=1$. The innovations are $\sqrt{0.75}$ and 1.5, and the test requires the two scores to agree with −1.437780 and −2.043939 to within $10^{-12}$. Their sum, −3.481718, is the bivariate normal log density with variances $4/3$ and covariance $2/3$, which the test evaluates separately and requires the sum to equal.

The test then scores four samples that interleave two segments, with residuals $(1, -1, 2, 0.5)$, so that the predecessor of a row is not the row before it. The two scores of each segment sum to the joint density of its pair of residuals, −3.481718 and −2.856718, and the exported `sensor_ar1` program returns the four values of (12) to within $10^{-12}$.

```qvr
define reference_fixture() : Bool !{} =
    let eeg <- eeg_samples[1, 2, 2, 2]([[3.0, 5.0]], [[1.0, 0.0], [0.0, 1.0]], [[0.5, -0.5], [-0.5, 0.5]])
    let meg <- meg_samples[1, 2, 2]([[3.0, 5.0]], [[1.0, 0.0], [0.0, 1.0]])
    return eeg[0, 0] == -1.0 && eeg[0, 1] == 1.0 && meg[0, 0] == 3.0 && meg[0, 1] == 5.0

define ar1_fixture() : Bool !{} =
    let scores <- L.gaussian_ar1_log_scores[2]([1.0, 2.0], [0.0, 0.0], [0, 0], [true, false], 1.0, 0.5)
    return abs(scores[0] + 1.437779569430563) < 1e-12 && abs(scores[1] + 2.0439385332046727) < 1e-12

define helmert_reference() : Real[Fin 3, Fin 2] !{} =
    let a = sqrt(2.0)
    let b = sqrt(6.0)
    return [[1.0 / a, 1.0 / b], [-1.0 / a, 1.0 / b], [0.0, -2.0 / b]]

define helmert_potentials() : Real[Fin 1, Fin 2] !{} =
    return [[(5.5 + 1.0) / sqrt(2.0), (5.5 - 1.0 - 2.0 * 15.0) / sqrt(6.0)]]

define helmert_fixture() : Bool !{} =
    let field = [[1.0, -2.0, 0.0], [0.5, 1.0, 3.0]]
    let reference <- helmert_reference()
    let eeg <- eeg_samples[1, 2, 3, 2]([[3.0, 5.0]], field, reference)
    let meg <- meg_samples[1, 2, 3]([[3.0, 5.0]], field)
    let expected <- helmert_potentials()
    return max(max(abs(eeg - expected))) < 1e-12 && meg[0, 0] == 5.5 && meg[0, 1] == -1.0 && meg[0, 2] == 15.0

define stationary_pair(a : Real, b : Real) : Real !{} =
    let rho = 0.5
    let variance = 1.0 / (1.0 - rho * rho)
    let covariance = rho * variance
    let determinant = variance * variance - covariance * covariance
    let quadratic = (variance * a * a - 2.0 * covariance * a * b + variance * b * b) / determinant
    return -2.0 * 0.9189385332046727 - 0.5 * log(determinant) - 0.5 * quadratic

define ar1_joint_fixture() : Bool !{} =
    let pair <- L.gaussian_ar1_log_scores[2]([1.0, 2.0], [0.0, 0.0], [0, 0], [true, false], 1.0, 0.5)
    let joint <- stationary_pair(1.0, 2.0)
    let scores <- L.gaussian_ar1_log_scores[4]([1.5, -0.5, 2.25, 1.0], [0.5, 0.5, 0.25, 0.5], [0, 1, 0, 1], [true, true, false, false], 1.0, 0.5)
    let first_segment <- stationary_pair(1.0, 2.0)
    let second_segment <- stationary_pair(-1.0, 0.5)
    return abs(pair[0] + pair[1] - joint) < 1e-12 && abs(scores[0] + scores[2] - first_segment) < 1e-12 && abs(scores[1] + scores[3] - second_segment) < 1e-12

define interleaved_scores() : Real[Fin 4] !{} =
    let constant = 0.9189385332046727
    let restart = -constant - 0.5 * (1.0 - 0.5 * 0.5) + 0.5 * log(1.0 - 0.5 * 0.5)
    return [restart, restart, -constant - 0.5 * 1.5 * 1.5, -constant - 0.5 * 1.0 * 1.0]

test "the average reference enters the EEG prediction only" [numbers=float64] =
    expect reference_fixture()
    expect helmert_fixture()
    expect eeg_prediction(currents=[[3.0, 5.0]], field=[[1.0, -2.0, 0.0], [0.5, 1.0, 3.0]], reference=helmert_reference()) == helmert_potentials() within 1e-12
    expect meg_prediction(currents=[[3.0, 5.0]], field=[[1.0, -2.0, 0.0], [0.5, 1.0, 3.0]]) == [[5.5, -1.0, 15.0]] within 1e-12

test "first-order scores sum to the stationary joint density" [numbers=float64] =
    expect ar1_fixture()
    expect ar1_joint_fixture()
    expect sensor_ar1(sensor=[1.5, -0.5, 2.25, 1.0], predicted=[0.5, 0.5, 0.25, 0.5], predecessor=[0, 1, 0, 1], first=[true, true, false, false], scale=1.0, rho=0.5) == interleaved_scores() within 1e-12
```

## References

- Baillet, S. (2017). Magnetoencephalography for brain electrophysiology and imaging. *Nature Neuroscience*, 20(3), 327–339. [doi:10.1038/nn.4504](https://doi.org/10.1038/nn.4504)
- Crosse, M. J., Di Liberto, G. M., Bednar, A., & Lalor, E. C. (2016). The multivariate temporal response function (mTRF) toolbox: A MATLAB toolbox for relating neural signals to continuous stimuli. *Frontiers in Human Neuroscience*, 10, 604. [doi:10.3389/fnhum.2016.00604](https://doi.org/10.3389/fnhum.2016.00604)
- Das, P., Brodbeck, C., Simon, J. Z., & Babadi, B. (2020). Neuro-current response functions: A unified approach to MEG source analysis under the continuous stimuli paradigm. *NeuroImage*, 211, 116528. [doi:10.1016/j.neuroimage.2020.116528](https://doi.org/10.1016/j.neuroimage.2020.116528)
- Weissbart, H., & Martin, A. E. (2024). The structure and statistics of language jointly shape cross-frequency neural dynamics during spoken language comprehension. *Nature Communications*, 15, 8850. [doi:10.1038/s41467-024-53128-1](https://doi.org/10.1038/s41467-024-53128-1)
