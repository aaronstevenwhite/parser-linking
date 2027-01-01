---
title: "Generators and measurements in the neural recordings"
description: "A linearized hemodynamic kernel for fMRI, lead-field source predictions for EEG and MEG, and autoregressive sensor noise scores."
---

A measure of a parser's state must be mapped to a sensor or a voxel before it can be compared with a recording. A parser yields timed measures, such as the expected number of outstanding predictions before a scan and the change in retained probability mass after it, whereas a recording yields sensor or regional values on an acquisition clock. Comparing the two requires a statement of what the measures drive and how that quantity reaches the instrument, since a regression of raw sensor values on word-locked predictors leaves both implicit.

This module separates two parts of that statement. We refer to the neural or vascular quantity that a measure perturbs as the *generator* and to the map from that quantity to recorded values as the *measurement*. For fMRI, the generator is a vascular state whose response to a brief input is slow and has a fixed shape. For EEG and MEG, the generator is a set of source currents whose sensor pattern is fixed by the recording geometry.

[The vascular model for fMRI](#the-vascular-model-for-fmri) and [The source model for EEG and MEG](meeg_models.qvr.md#the-source-model-for-eeg-and-meg) state the two models and export the programs that the [pooled fitters](../neural.qvr.md) call. [Sensor noise in continuous recordings](meeg_models.qvr.md#sensor-noise-in-continuous-recordings) gives the Gaussian autoregressive score used for correlated sensor noise.

## The vascular model for fMRI

A brief input at a word contributes to a regional BOLD value several seconds later. The fMRI fits describe that contribution with one kernel, the first-order impulse response of a vascular model.

The model is the hemodynamic model of [Friston et al. (2000)](https://doi.org/10.1006/nimg.2000.0630), which couples a flow-inducing signal to the balloon model of [Buxton et al. (1998)](https://doi.org/10.1002/mrm.1910390602). An input $u(t)$ drives a signal $s$, which changes normalized inflow $f$, which in turn changes normalized venous volume $v$ and deoxyhemoglobin content $q$. With signal decay $\tau_s$, feedback $\tau_f$, transit time $\tau_0$, stiffness $\alpha$, efficacy $\epsilon$, and resting oxygen extraction $E_0$, the states follow

$$
\begin{aligned}
\dot s&=\epsilon\,u-\frac{s}{\tau_s}-\frac{f-1}{\tau_f}, &
\dot f&=s,\\
\tau_0\,\dot v&=f-v^{1/\alpha}, &
\tau_0\,\dot q&=f\,\frac{E(f)}{E_0}-v^{1/\alpha}\,\frac{q}{v},
\end{aligned}\qquad E(f)=1-(1-E_0)^{1/f}. \tag{1}
$$

The blood oxygenation level dependent (BOLD) signal reads out the last two states, with resting blood volume fraction $V_0$:

$$
y=V_0\big[k_1(1-q)+k_2(1-q/v)+k_3(1-v)\big],\qquad k_1=7E_0,\quad k_2=2,\quad k_3=2E_0-0.2. \tag{2}
$$

At rest, $s=0$ and $f=v=q=1$, and thus $y=0$. The [`fmri.vascular`](https://github.com/quivers-dev/timeseries/blob/v0.1.0/packages/fmri/src/fmri/vascular.qvr.md) module composes the operators in (1) and (2) and their first derivatives at rest. With $x=(s,\,f-1,\,v-1,\,q-1)$ the deviation from rest, the first-order system is $\dot x=Ax+b\,u$ with readout $y\approx c^\top x$, where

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

and $\gamma=1+(1-E_0)\log(1-E_0)/E_0$ is the derivative of $f\,E(f)/E_0$ at $f=1$. We refer to the response of this system to a unit impulse at time zero as the *fitted kernel*,

$$
g(t)=c^\top e^{At}\,b,\qquad t\ge0. \tag{4}
$$

The label is shorthand for the kernel used in the fits. No fit estimates its shape, which follows from the vascular parameters and is the same for every listener, region, and predictor, and the encoding model estimates one amplitude per predictor.

The parameters are $\tau_s=1.54$, $\tau_f=2.46$, $\tau_0=0.98$, $\alpha=0.33$, and $E_0=0.34$, the rounded values described in Friston et al.'s discussion, with $V_0=0.02$. The efficacy is fixed at $\epsilon=1$, which sets the unit of the drive, since the encoding model's amplitude for each predictor absorbs any common scale.

The model in (1) is nonlinear, and the first-order response in (3) cannot express the nonlinear effects that Friston et al. characterize. The linear form allows the contributions of all words that precede a frame to be summed in one design matrix for an entire chapter. The approximation holds for small perturbations about rest, and it cannot settle whether a nonlinear vascular response would change a comparison.

The block below imports the Time Series packages that the module uses, instantiates the composed model at these parameters, and exports `vascular`.

```qvr
import fmri.vascular as H
import std.data as D
import std.math as Math
import fmri.vascular.coupling as Coupling
import fmri.vascular.balloon as Balloon
import fmri.vascular.readout as Readout
export import recordings.neural.meeg_models
open recordings.neural.meeg_models

object Input : FinSet 1
family VascularCoefficients : Type = Real[Fin 6, Fin 4]

module Classic = H.Compose(Coupling.FlowInducing, Balloon.Windkessel, Readout.ClassicReadout)

define vascular_coefficients() : Real[Fin 6, Fin 4] !{} =
    let baseline : H.Baseline = {extraction = 0.34, resting_volume = 0.02}
    let coupling : Coupling.FlowInducing.Parameters = {efficacy = 1.0, signal_decay = 1.54, feedback = 2.46}
    let balloon : Balloon.Windkessel.Parameters = {transit = 0.98, stiffness = 0.33}
    let p : Classic.Parameters = {baseline = baseline, coupling = coupling, balloon = balloon, readout = unit}
    let model <- Classic.linearization(p)
    let order : Int[Fin 4] = [0, 1, 2, 3]
    let row_order : Int[Fin 4, Fin 4] = [[0, 0, 0, 0], [1, 1, 1, 1], [2, 2, 2, 2], [3, 3, 3, 3]]
    let col_order : Int[Classic.Component, Fin 4] = [[0, 1, 2, 3], [0, 1, 2, 3], [0, 1, 2, 3], [0, 1, 2, 3]]
    let columns = gather(model.dynamics, col_order, axis=1)
    let dynamics = gather(columns, row_order, axis=0)
    let drive = gather(model.drive, order, axis=0)
    let readout = gather(model.readout, order, axis=0)
    return [dynamics[0], dynamics[1], dynamics[2], dynamics[3], drive, readout]

program vascular() : Input -> VascularCoefficients
    let coefficients <- vascular_coefficients()
    return coefficients

export vascular
```

The `vascular` program takes no arguments, has no effects, and returns a $6\times4$ array: the four rows of $A$, then $b$, then $c$. Its codomain `VascularCoefficients` is the type of that array, `Real[Fin 6, Fin 4]`. The rows and columns are in the order of $x$, that is, signal, inflow, volume, and deoxyhemoglobin.

### Sampling the impulse response

The [fMRI fitter](../../../benchmarks/neural/fit_fmri_pool.py) evaluates (4) on the grid $t_i=0.02\,i$ seconds for $0\le t_i\le32$. It starts from $x(t_0)=b$, the state immediately after the impulse, and advances with the [matrix exponential](https://en.wikipedia.org/wiki/Matrix_exponential), $x(t_i)=e^{0.02A}\,x(t_{i-1})$. The `vascular_samples` definition then computes three rows from those states: (i) the raw trace $g_i=c^\top x(t_i)$; (ii) the peak-scaled kernel $h_i=g_i/\max_m g_m$; and (iii) the running integral of $h$ by the trapezoidal rule,

$$
H_i=\sum_{m=1}^{i}(t_m-t_{m-1})\,\frac{h_{m-1}+h_m}{2},\qquad H_0=0. \tag{5}
$$

A predictor that occurs at a word anchor $\tau$ with amplitude $a$ contributes $a\,h(t-\tau)$ to the frame at time $t$. A predictor held from $\tau^{\mathrm s}$ to $\tau^{\mathrm e}$ contributes $a\,[H(t-\tau^{\mathrm s})-H(t-\tau^{\mathrm e})]$, the integral of the kernel over the lags at which the predictor was present. The fitter interpolates $h$ and $H$ linearly between grid points, taking $h$ to be zero outside the grid, and $H$ to be zero before it and constant after it.

The `vascular_kernel` program, defined in the block below, takes the $n$ states, the readout $c$, the interval widths $t_i-t_{i-1}$ (with zero for the first sample), and the index of each sample's predecessor (with the first sample as its own). It returns a `D.Result`, whose type is the codomain `VascularKernel[n]` of the program: when the raw trace is finite and has a positive value, `D.Ok` of the three rows above as a $3\times n$ array.

The program refuses two kinds of trace. A trace with a value that is not finite gives `D.Err(NonfiniteResponse)`, which is checked first, and a finite trace with no positive value gives `D.Err(NoPositiveResponse)`, since (ii) divides by the largest value. The fitter raises an error that gives the name of the problem in either case.

```qvr
export family KernelProblem : Type deriving (Eq)
    constructor NonfiniteResponse : KernelProblem
    constructor NoPositiveResponse : KernelProblem

family VascularKernel[n : Nat] : Type = D.Result[KernelProblem, Real[Fin 3, Fin n]]

define vascular_samples[n : Nat](
    states : Real[Fin n, Fin 4], readout : Real[Fin 4],
    widths : Real[Fin n], predecessors : Int[Fin n],
) : D.Result[KernelProblem, Real[Fin 3, Fin n]] !{} =
    let raw = matmul(states, readout)
    let finite <- Math.finite(max(abs(raw)))
    let peak = max(raw)
    if not finite then
        return D.Err(NonfiniteResponse)
    else
        if peak > 0.0 then
            let response = raw / peak
            let previous = response[predecessors]
            let integral = cumsum(widths * (previous + response) / 2.0)
            return D.Ok([raw, response, integral])
        else
            return D.Err(NoPositiveResponse)

program vascular_kernel[n : Nat](
    states : Real[Fin n, Fin 4], readout : Real[Fin 4],
    widths : Real[Fin n], predecessors : Int[Fin n],
) : Input -> VascularKernel[n]
    let kernel <- vascular_samples(states, readout, widths, predecessors)
    return kernel

export vascular_kernel
```

### Tests

The four tests below check the coefficients, the integration, the scaling, and the two refusals at fixed inputs.

The first checks six entries of (3) at the parameter values above: $-1/\tau_s$, $\gamma/\tau_0$ with $\gamma\approx0.193411$, $-1/(\alpha\tau_0)$, the drive $\epsilon=1$, and the two nonzero entries of the readout $c=(0,0,0.0304,-0.0876)$. It requires their summed absolute error to be below $10^{-12}$. It then compares all 24 entries of the returned array with (3), each written from the parameters, to within $10^{-12}$, both through `vascular_coefficients` and through the exported `vascular` program.

The second test reads volume from three states spaced 0.5 and 1.5 seconds apart, where the readout yields 0, 2, and −1. After scaling by the peak, (5) gives a signed area of 0.25 over the first interval and 0.625 after the second.

The third test distinguishes the largest value from the largest magnitude. With readouts 0, 1, and −3 at the same spacing, the kernel is the raw trace divided by 1, and (5) gives 0.25 and then −1.25, where division by the magnitude 3 would give other values. The fourth requires `NoPositiveResponse` for a trace that is zero throughout and for one whose values are −1 and −2, and `NonfiniteResponse` for a trace that contains positive or negative infinity.

```qvr
define linearization_fixture() : Bool !{} =
    let c <- vascular_coefficients()
    let dynamics = abs(c[0, 0] + 0.6493506493506493) + abs(c[3, 1] - 0.1973583643016223) + abs(c[2, 2] + 3.0921459492888066)
    let ends = abs(c[4, 0] - 1.0) + abs(c[5, 2] - 0.0304) + abs(c[5, 3] + 0.0876)
    return dynamics + ends < 1e-12

define stated_linearization() : Real[Fin 6, Fin 4] !{} =
    let signal_decay = 1.54
    let feedback = 2.46
    let transit = 0.98
    let stiffness = 0.33
    let extraction = 0.34
    let resting_volume = 0.02
    let gamma = 1.0 + (1.0 - extraction) * log(1.0 - extraction) / extraction
    let k1 = 7.0 * extraction
    let k3 = 2.0 * extraction - 0.2
    let signal = [-1.0 / signal_decay, -1.0 / feedback, 0.0, 0.0]
    let inflow = [1.0, 0.0, 0.0, 0.0]
    let volume = [0.0, 1.0 / transit, -1.0 / (stiffness * transit), 0.0]
    let content = [0.0, gamma / transit, (1.0 - 1.0 / stiffness) / transit, -1.0 / transit]
    let drive = [1.0, 0.0, 0.0, 0.0]
    let readout = [0.0, 0.0, resting_volume * (2.0 - k3), -resting_volume * (k1 + 2.0)]
    return [signal, inflow, volume, content, drive, readout]

define full_linearization_fixture() : Bool !{} =
    let c <- vascular_coefficients()
    let expected <- stated_linearization()
    return max(max(abs(c - expected))) < 1e-12

define vascular_fixture() : Bool !{} =
    let states = [[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 2.0, 0.0], [0.0, 0.0, -1.0, 0.0]]
    let samples <- vascular_samples[3](states, [0.0, 0.0, 1.0, 0.0], [0.0, 0.5, 1.5], [0, 0, 1])
    let expected = [[0.0, 2.0, -1.0], [0.0, 1.0, -0.5], [0.0, 0.25, 0.625]]
    case samples
        D.Ok(kernel) =>
            return max(max(abs(kernel - expected))) < 1e-12
        D.Err(_) =>
            return false

define negative_peak_fixture() : Bool !{} =
    let states = [[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, -3.0, 0.0]]
    let samples <- vascular_samples[3](states, [0.0, 0.0, 1.0, 0.0], [0.0, 0.5, 1.5], [0, 0, 1])
    let expected = [[0.0, 1.0, -3.0], [0.0, 1.0, -3.0], [0.0, 0.25, -1.25]]
    case samples
        D.Ok(kernel) =>
            return max(max(abs(kernel - expected))) < 1e-12
        D.Err(_) =>
            return false

define refusal(states : Real[Fin 2, Fin 4], expected : KernelProblem) : Bool !{} =
    let samples <- vascular_samples[2](states, [0.0, 0.0, 1.0, 0.0], [0.0, 1.0], [0, 0])
    case samples
        D.Err(problem) =>
            return problem == expected
        D.Ok(_) =>
            return false

define refusals() : Bool !{} =
    let inf <- Math.inf()
    let silent <- refusal([[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]], NoPositiveResponse)
    let negative <- refusal([[0.0, 0.0, -1.0, 0.0], [0.0, 0.0, -2.0, 0.0]], NoPositiveResponse)
    let unbounded <- refusal([[0.0, 0.0, 1.0, 0.0], [0.0, 0.0, inf, 0.0]], NonfiniteResponse)
    let undefined <- refusal([[0.0, 0.0, 1.0, 0.0], [0.0, 0.0, -inf, 0.0]], NonfiniteResponse)
    return silent && negative && unbounded && undefined

test "the first-order vascular system has the stated coefficients" [numbers=float64] =
    expect linearization_fixture()
    expect full_linearization_fixture()
    expect vascular() == stated_linearization() within 1e-12

test "integrating the peak-scaled BOLD trace uses each interval width" [numbers=float64] =
    expect vascular_fixture()

test "the kernel is scaled by its largest value, not its largest magnitude" [numbers=float64] =
    expect negative_peak_fixture()

test "a response with no positive or no finite value is refused" [numbers=float64] =
    expect refusals()
```

The [neural guide](../neural.qvr.md) describes the fits that use these models, and the [pilot likelihoods](../shared/recording_models.qvr.md) give the single-channel versions without a source or vascular model.

## References

- Buxton, R. B., Wong, E. C., & Frank, L. R. (1998). Dynamics of blood flow and oxygenation changes during brain activation: The balloon model. *Magnetic Resonance in Medicine*, 39(6), 855–864. [doi:10.1002/mrm.1910390602](https://doi.org/10.1002/mrm.1910390602)
- Friston, K. J., Mechelli, A., Turner, R., & Price, C. J. (2000). Nonlinear responses in fMRI: The balloon model, Volterra kernels, and other hemodynamics. *NeuroImage*, 12(4), 466–477. [doi:10.1006/nimg.2000.0630](https://doi.org/10.1006/nimg.2000.0630)
