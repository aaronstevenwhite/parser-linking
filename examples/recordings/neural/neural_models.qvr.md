# Generators and measurements in the neural recordings

A parser yields timed measures, such as the expected number of outstanding predictions before a scan and the change in retained probability mass after it, whereas a recording yields sensor or regional values on an acquisition clock. Comparing the two requires a statement of what the measures drive and how that quantity reaches the instrument, since a regression of raw sensor values on word-locked predictors leaves both implicit. We separate the *generator*, the neural or vascular quantity that a measure perturbs, from the *measurement*, the map from that quantity to recorded values. For fMRI, the generator is a vascular state whose response to a brief input is slow and has a fixed shape, whereas for EEG and MEG, the generator is a set of source currents whose sensor pattern is fixed by the recording geometry. This module states both models, exports the programs that the [pooled fitters](README.md) call, and gives the Gaussian autoregressive score used for correlated sensor noise.

## The vascular model for fMRI

We use the hemodynamic model of [Friston et al. (2000)](https://doi.org/10.1006/nimg.2000.0630), which couples a flow-inducing signal to the balloon model of [Buxton et al. (1998)](https://doi.org/10.1002/mrm.1910390602). An input $u(t)$ drives a signal $s$, which changes normalized inflow $f$, which in turn changes normalized venous volume $v$ and deoxyhemoglobin content $q$:

$$
\begin{aligned}
\dot s&=\epsilon\,u-\frac{s}{\tau_s}-\frac{f-1}{\tau_f}, &
\dot f&=s,\\
\tau_0\,\dot v&=f-v^{1/\alpha}, &
\tau_0\,\dot q&=f\,\frac{E(f)}{E_0}-v^{1/\alpha}\,\frac{q}{v},
\end{aligned}\qquad E(f)=1-(1-E_0)^{1/f}. \tag{1}
$$

The blood oxygenation level dependent (BOLD) signal reads out the last two states,

$$
y=V_0\big[k_1(1-q)+k_2(1-q/v)+k_3(1-v)\big],\qquad k_1=7E_0,\quad k_2=2,\quad k_3=2E_0-0.2. \tag{2}
$$

At rest, $s=0$ and $f=v=q=1$, and $y=0$. The [`response_models.hemodynamics`](../../../packages/response_models/response_models/hemodynamics.qvr.md) module implements (1) and (2) and their first derivatives at rest. Writing $x=(s,\,f-1,\,v-1,\,q-1)$ for the deviation from rest, the first-order system is $\dot x=Ax+b\,u$ with readout $y\approx c^\top x$, where

$$
A=\begin{pmatrix}
-1/\tau_s & -1/\tau_f & 0 & 0\\
1 & 0 & 0 & 0\\
0 & 1/\tau_0 & -1/(\alpha\tau_0) & 0\\
0 & \gamma/\tau_0 & (1-1/\alpha)/\tau_0 & -1/\tau_0
\end{pmatrix},\qquad
b=\begin{pmatrix}\epsilon\\0\\0\\0\end{pmatrix},\qquad
c=V_0\begin{pmatrix}0\\0\\2-k_3\\-(k_1+2)\end{pmatrix}, \tag{3}
$$

and $\gamma=1+(1-E_0)\log(1-E_0)/E_0$ is the derivative of $f\,E(f)/E_0$ at $f=1$. The response of this system to a unit impulse at time zero is the *fitted kernel*

$$
g(t)=c^\top e^{At}\,b,\qquad t\ge0. \tag{4}
$$

The kernel is fitted in the sense that its shape follows from the vascular parameters and is the same for every listener, region, and predictor, with the encoding model estimating one amplitude per predictor. We set $\tau_s=1.54$, $\tau_f=2.46$, $\tau_0=0.98$, $\alpha=0.33$, and $E_0=0.34$, the rounded values described in Friston et al.'s discussion, with resting blood volume fraction $V_0=0.02$. We fix the efficacy at $\epsilon=1$, which sets the unit of the drive rather than estimating it, since the encoding model's amplitude for each predictor absorbs any common scale.

A potential worry about (3) is that the model in (1) is nonlinear, and a first-order response cannot express the nonlinear effects that Friston et al. characterize. While this is a real restriction, the linear form is what allows the contributions of all words that precede a frame to be summed in one design matrix for an entire chapter. This approximation holds for small perturbations about rest, and it cannot settle whether a nonlinear vascular response would change a comparison.

```qvr
import response_models.electromagnetic as M
import response_models.likelihood as L
import response_models.hemodynamics as H
import std.data as D

object Input : FinSet 1
object VascularCoefficients : Real 24

define vascular_coefficients() : Real[Fin 6, Fin 4] !{} =
    let p : H.Parameters = {efficacy = 1.0, signal_decay = 1.54, feedback = 2.46, transit = 0.98, stiffness = 0.33, extraction = 0.34, resting_volume = 0.02}
    let result <- H.linearize(p)
    case result
        D.Ok(model) =>
            return [model.dynamics[0], model.dynamics[1], model.dynamics[2], model.dynamics[3], model.drive, model.readout]
        D.Err(_) =>
            return [[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]

program vascular() : Input -> VascularCoefficients
    let coefficients <- vascular_coefficients()
    return coefficients

export vascular
```

The `vascular` program returns the four rows of $A$, then $b$, then $c$. Invalid parameters would yield zeros, which the driver rejects because the resulting trace has no positive value.

### Sampling the impulse response

The [fMRI fitter](fit_fmri_pool.py) evaluates (4) on the grid $t_i=0.02\,i$ seconds for $0\le t_i\le32$. It starts from $x(t_0)=b$, the state immediately after the impulse, and advances with the [matrix exponential](https://en.wikipedia.org/wiki/Matrix_exponential), $x(t_i)=e^{0.02A}\,x(t_{i-1})$. The `vascular_samples` definition then computes three rows from those states: the raw trace $g_i=c^\top x(t_i)$, the peak-scaled kernel $h_i=g_i/\max_m g_m$, and its running integral by the trapezoidal rule,

$$
H_i=\sum_{m=1}^{i}(t_m-t_{m-1})\,\frac{h_{m-1}+h_m}{2},\qquad H_0=0. \tag{5}
$$

A predictor that occurs at a word anchor $\tau$ with amplitude $a$ contributes $a\,h(t-\tau)$ to the frame at time $t$. A predictor held from $\tau^{\mathrm s}$ to $\tau^{\mathrm e}$ contributes $a\,[H(t-\tau^{\mathrm s})-H(t-\tau^{\mathrm e})]$, the integral of the kernel over the lags at which the predictor was present. The fitter interpolates $h$ and $H$ linearly between grid points, taking $h$ to be zero outside the grid, and $H$ to be zero before it and constant after it.

```qvr
object VascularKernel : Real 1

define vascular_samples[n : Nat](
    states : Real[Fin n, Fin 4], readout : Real[Fin 4],
    widths : Real[Fin n], predecessors : Real[Fin n],
) : Real[Fin 3, Fin n] !{} =
    let raw = matmul(states, readout)
    let peak = max(raw)
    if peak > 0.0 then
        let response = raw / peak
        let previous = response[int(predecessors)]
        let integral = cumsum(widths * (previous + response) / 2.0)
        return [raw, response, integral]
    else
        let zero = 0.0 * widths
        return [raw, zero, zero]

program vascular_kernel[n : Nat](
    states : Real[Fin n, Fin 4], readout : Real[Fin 4],
    widths : Real[Fin n], predecessors : Real[Fin n],
) : Input -> VascularKernel
    let kernel <- vascular_samples(states, readout, widths, predecessors)
    return kernel

export vascular_kernel
```

### Tests

The first test checks entries of (3) at the parameter values above: $-1/\tau_s$, $\gamma/\tau_0$ with $\gamma\approx0.193411$, and the readout $c=(0,0,0.0304,-0.0876)$. The second reads volume from three states spaced 0.5 and 1.5 seconds apart, where the readout yields 0, 2, and −1. After scaling by the peak, (5) gives a signed area of 0.25 over the first interval and 0.625 after the second.

```qvr
define linearization_fixture() : Bool !{} =
    let c <- vascular_coefficients()
    let dynamics = abs(c[0, 0] + 0.6493506493506493) + abs(c[3, 1] - 0.1973583643016223) + abs(c[2, 2] + 3.0921459492888066)
    let ends = abs(c[4, 0] - 1.0) + abs(c[5, 2] - 0.0304) + abs(c[5, 3] + 0.0876)
    return dynamics + ends < 1e-12

define vascular_fixture() : Bool !{} =
    let states = [[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 2.0, 0.0], [0.0, 0.0, -1.0, 0.0]]
    let kernel <- vascular_samples[3](states, [0.0, 0.0, 1.0, 0.0], [0.0, 0.5, 1.5], [0.0, 0.0, 1.0])
    let expected = [[0.0, 2.0, -1.0], [0.0, 1.0, -0.5], [0.0, 0.25, 0.625]]
    return max(max(abs(kernel - expected))) < 1e-12

test "the first-order vascular system has the stated coefficients" [numbers=float64] =
    expect linearization_fixture()

test "integrating the peak-scaled BOLD trace uses each interval width" [numbers=float64] =
    expect vascular_fixture()
```

## The source model for EEG and MEG

### Lag basis and design matrix

We fit a temporal response function (TRF) to each predictor ([Crosse et al., 2016](https://doi.org/10.3389/fnhum.2016.00604)). Its coefficients weight seven triangular functions of the lag $u$ in seconds,

$$
b_k(u)=\max\big\{0,\ 1-|u-0.1k|/0.1\big\},\qquad k=1,\dots,7, \tag{6}
$$

with running integrals $B_k(u)=\int_0^u b_k$. Each word $w$ has an onset $\tau^{\mathrm{on}}_w$ and an offset $\tau^{\mathrm{off}}_w$ on the acquisition clock. A predictor $j$ that becomes available at an anchor $\tau_{wj}$ enters as an impulse, and a predictor held over an interval $[\tau^{\mathrm s}_{wj},\tau^{\mathrm e}_{wj}]$ integrates the same basis over that interval. For a sample at time $t$, the two kinds of design entry are

$$
Z_{t,(j,k)}=\sum_w a_{wj}\,b_k(t-\tau_{wj})
\qquad\text{and}\qquad
Z_{t,(j,k)}=\sum_w a_{wj}\,\big[B_k(t-\tau^{\mathrm s}_{wj})-B_k(t-\tau^{\mathrm e}_{wj})\big]. \tag{7}
$$

The anchor encodes the evidence a predictor requires: a unit impulse sits at each word onset, whereas word length, word duration, the parser search indicators, operation counts, and the measures computed from the scan of $w$ sit at the offset of $w$. A measure of the beam before the scan of $w$ is available earlier, and the first pooled fits hold it from $\max(\tau^{\mathrm{on}}_w,\tau^{\mathrm{off}}_{w-1})$ to $\tau^{\mathrm{off}}_w$ within a sentence. With $p$ predictors, $Z$ has $7p$ columns, and the fitters center and scale each column by its mean and standard deviation over the training samples.

### Currents, lead fields, and sensors

The standardized design drives signed currents in $m$ source modes shared across the runs of a modality. With coefficients $W\in\mathbb R^{7p\times m}$, the current at sample $t$ is $j(t)=W^\top z(t)$. A [lead field](https://en.wikipedia.org/wiki/Magnetoencephalography#The_forward_problem) maps currents to channels ([Baillet, 2017](https://doi.org/10.1038/nn.4504)). Let $G_r\in\mathbb R^{C\times S}$ be the lead field of run $r$ for $S$ source components in head coordinates, and let $\Phi\in\mathbb R^{S\times m}$ hold the source modes. The predicted sensor values are

$$
\hat y_r(t)=R\,G_r\,\Phi\,j(t),\qquad
R=\begin{cases} I_C-\tfrac1C\mathbf 1\mathbf 1^\top & \text{EEG},\\ I_C & \text{MEG}.\end{cases} \tag{8}
$$

For EEG, $G_r$ gives a scalp potential at each electrode and $R$ applies the average reference to the prediction, as the fitter applies it to the recording. For MEG, the direction of each current and the geometry of the coils determine the field at each axial gradiometer, and no reference is applied. The `eeg_prediction` and `meg_prediction` programs compute (8) from the currents, the mode fields $(G_r\Phi)^\top$, and $R$.

We compute $G_r$ with a spherical head model centered 4 cm above the head origin, from the published EEG montage or from the coil positions, orientations, and device-to-head transform of the KIT recording ([recording geometry](../MAPPING.md#signal-arrays-and-geometry)). The sources lie on a 30 mm grid within a sphere of radius 7.5 cm, with three orthogonal components per position. The modes come from the calibrated training lead fields. With $D_r$ the diagonal matrix of calibration scales for run $r$, the columns of $\Phi$ are the $m$ leading eigenvectors of the average of $(D_r^{-1}RG_r)^\top(D_r^{-1}RG_r)$ over training runs, divided by the square root of the largest eigenvalue. The default is $m=12$.

[Das et al. (2020)](https://doi.org/10.1016/j.neuroimage.2020.116528) estimate temporal response functions for currents by fitting their lead-field projections to continuous-speech MEG, and our model has the same form but differs in what the sources mean. Our modes are combinations of currents under a spherical model, which defines how source predictions reach the sensors, whereas inferring the cortical locations of a particular listener would require individual anatomical models and a spatial prior.

```qvr
object ElectromagneticSamples : Real 1

define eeg_samples[n : Nat, p : Nat, c : Nat](
    currents : Real[Fin n, Fin p], field : Real[Fin p, Fin c], reference : Real[Fin c, Fin c],
) : Real[Fin n, Fin c] !{} =
    M.predict[n, p, c, M.EEG](currents, M.Electrode(field, reference))

define meg_samples[n : Nat, p : Nat, c : Nat](
    currents : Real[Fin n, Fin p], field : Real[Fin p, Fin c],
) : Real[Fin n, Fin c] !{} =
    M.predict[n, p, c, M.MEG](currents, M.Magnetic(field))

program eeg_prediction[n : Nat, p : Nat, c : Nat](
    currents : Real[Fin n, Fin p], field : Real[Fin p, Fin c], reference : Real[Fin c, Fin c],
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

The fitters score calibrated responses. Let $\tilde Y_r=(Y_r-\mathbf 1 c_r^\top)D_r^{-1}$ be the response of run $r$ after subtracting the calibration mean $c_r$ and dividing each channel by its calibration scale, and let $A_r=D_r^{-1}RG_r\Phi\in\mathbb R^{C\times m}$ be the calibrated field. The model for the $n_r$ samples of the run is $\tilde Y_r=Z_rWA_r^\top+E_r$, with independent normal residuals of standard deviation $\sigma_c$ on channel $c$. The coefficients minimize a [ridge](https://en.wikipedia.org/wiki/Ridge_regression) criterion over the $N=\sum_r n_r$ training samples,

$$
\hat W=\arg\min_W\ \sum_r\big\lVert\tilde Y_r-Z_rWA_r^\top\big\rVert_F^2+N\sum_{j}\lambda_j\lVert W_{j\cdot}\rVert^2, \tag{9}
$$

where $\lambda_j$ is the penalty of the group to which design column $j$ belongs. Setting the gradient of (9) to zero gives the *sensor-level normal equations*

$$
\sum_r Z_r^\top Z_r\,W\,A_r^\top A_r+N\Lambda W=\sum_r Z_r^\top\tilde Y_r\,A_r,\qquad \Lambda=\operatorname{diag}(\lambda_j). \tag{10}
$$

Stacking rows of $W$ into a vector, (10) is the ordinary ridge system for the design $\big[Z_r\otimes A_r\big]_r$ with penalty $N(\Lambda\otimes I_m)$. The [recording checks](../../../checks/test_recording_models.py) build that [Kronecker](https://en.wikipedia.org/wiki/Kronecker_product) system explicitly for two runs with different fields and require the fitter's solution to match it. The fitter itself never forms the expanded design: it keeps $Z_r^\top Z_r$, $Z_r^\top\tilde Y_r$, and the channel sums of squares for each run, and solves (10) by preconditioned conjugate gradients. The residual scale $\hat\sigma_c$ is the root mean squared training residual on channel $c$, and the score of a held-out run is its mean Gaussian log density over channels and samples.

## Sensor noise in continuous recordings

Independent residuals are a poor description of a continuous recording, and a misspecified noise model can hide or mimic a small predictive gain. The follow-up comparisons thus keep the source-to-sensor map in (8) and give each sensor an autoregressive residual. Let $e_t=y_t-\mu_t$ be the residual of one sensor at sample $t$ within a segment. Under a stationary first-order [autoregression](https://en.wikipedia.org/wiki/Autoregressive_model) with coefficient $\rho$ and innovation standard deviation $\sigma$, the innovations are

$$
\nu_1=\sqrt{1-\rho^2}\;e_1,\qquad \nu_t=e_t-\rho\,e_{t-1}\quad(t>1), \tag{11}
$$

and the score of sample $t$ is

$$
\ell_t=-\tfrac12\log2\pi-\log\sigma-\frac{\nu_t^2}{2\sigma^2}+\mathbb 1[t=1]\,\tfrac12\log(1-\rho^2). \tag{12}
$$

The first sample uses the stationary residual distribution, whose variance is $\sigma^2/(1-\rho^2)$. Summing (12) over a segment gives the joint normal log density of the residual sequence with covariance $\sigma^2\rho^{|s-t|}/(1-\rho^2)$. The `sensor_ar1` program evaluates (12) with [`response_models.likelihood`](../../../packages/response_models/response_models/likelihood.qvr.md): `predecessor` indexes the preceding sample inside the array, and `first` marks the samples at which a segment restarts the process. We fit the same observation model with and without the parser readouts.

The [observation fitter](observation_fit.py) applies the same filter to designs and responses, so that it can evaluate candidate weights from cross-products of the filtered arrays through (10). It extends (11) to second order, to a joint Student density over the innovations of a segment, and to a shared sensor correlation. The GPT-2 and OLMo 2 [factorial fits](FACTORIAL.md#matched-fits-on-the-full-eeg-and-meg-assemblies) use the second-order Student model, and the [neural guide](README.md#follow-up-models-for-eeg-and-meg) states those densities.

A parser measure could also predict the size of the residual and leave its mean unchanged. Tree depth and constituent closure have been associated with MEG phase-amplitude coupling during story listening ([Weissbart & Martin, 2024](https://doi.org/10.1038/s41467-024-53128-1)). At the 20 Hz sampling rate used here, we ask the narrower question of whether parser measures predict changes in the mean squared standardized innovation across sensors. Such changes can also arise when the fitted mean misses a stimulus-locked response.

```qvr
program sensor_ar1[n : Nat](
    sensor : Real[Fin n], predicted : Real[Fin n],
    predecessor : Real[Fin n], first : Bool[Fin n], scale : Real, rho : Real,
) : Input -> ElectromagneticSamples
    let scores <- L.gaussian_ar1_log_scores(sensor, predicted, predecessor, first, scale, rho)
    return scores

export sensor_ar1
```

### Tests

The first test applies (8) to one sample with two unit mode fields and the two-electrode average reference: currents 3 and 5 give the referenced potentials −1 and 1, and the same currents without a reference give 3 and 5. The second evaluates (12) for residuals 1 and 2 with $\rho=0.5$ and $\sigma=1$. The innovations are $\sqrt{0.75}$ and 1.5, the scores are approximately −1.437780 and −2.043939, and their sum is the bivariate normal log density with variances $4/3$ and covariance $2/3$.

```qvr
define reference_fixture() : Bool !{} =
    let eeg <- eeg_samples[1, 2, 2]([[3.0, 5.0]], [[1.0, 0.0], [0.0, 1.0]], [[0.5, -0.5], [-0.5, 0.5]])
    let meg <- meg_samples[1, 2, 2]([[3.0, 5.0]], [[1.0, 0.0], [0.0, 1.0]])
    return eeg[0, 0] == -1.0 && eeg[0, 1] == 1.0 && meg[0, 0] == 3.0 && meg[0, 1] == 5.0

define ar1_fixture() : Bool !{} =
    let scores <- L.gaussian_ar1_log_scores[2]([1.0, 2.0], [0.0, 0.0], [0.0, 0.0], [true, false], 1.0, 0.5)
    return abs(scores[0] + 1.437779569430563) < 1e-12 && abs(scores[1] + 2.0439385332046727) < 1e-12

test "the average reference enters the EEG prediction only" [numbers=float64] =
    expect reference_fixture()

test "first-order scores sum to the stationary joint density" [numbers=float64] =
    expect ar1_fixture()
```

The [neural guide](README.md) reports the fits that use these models, and the [pilot likelihoods](../shared/recording_models.qvr.md) give the single-channel versions without a source or vascular model.

## References

- Baillet, S. (2017). Magnetoencephalography for brain electrophysiology and imaging. *Nature Neuroscience*, 20(3), 327–339. [doi:10.1038/nn.4504](https://doi.org/10.1038/nn.4504)
- Buxton, R. B., Wong, E. C., & Frank, L. R. (1998). Dynamics of blood flow and oxygenation changes during brain activation: The balloon model. *Magnetic Resonance in Medicine*, 39(6), 855–864. [doi:10.1002/mrm.1910390602](https://doi.org/10.1002/mrm.1910390602)
- Crosse, M. J., Di Liberto, G. M., Bednar, A., & Lalor, E. C. (2016). The multivariate temporal response function (mTRF) toolbox: A MATLAB toolbox for relating neural signals to continuous stimuli. *Frontiers in Human Neuroscience*, 10, 604. [doi:10.3389/fnhum.2016.00604](https://doi.org/10.3389/fnhum.2016.00604)
- Das, P., Brodbeck, C., Simon, J. Z., & Babadi, B. (2020). Neuro-current response functions: A unified approach to MEG source analysis under the continuous stimuli paradigm. *NeuroImage*, 211, 116528. [doi:10.1016/j.neuroimage.2020.116528](https://doi.org/10.1016/j.neuroimage.2020.116528)
- Friston, K. J., Mechelli, A., Turner, R., & Price, C. J. (2000). Nonlinear responses in fMRI: The balloon model, Volterra kernels, and other hemodynamics. *NeuroImage*, 12(4), 466–477. [doi:10.1006/nimg.2000.0630](https://doi.org/10.1006/nimg.2000.0630)
- Weissbart, H., & Martin, A. E. (2024). The structure and statistics of language jointly shape cross-frequency neural dynamics during spoken language comprehension. *Nature Communications*, 15, 8850. [doi:10.1038/s41467-024-53128-1](https://doi.org/10.1038/s41467-024-53128-1)
