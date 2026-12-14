# Vascular dynamics and the BOLD signal

Functional magnetic resonance imaging does not record neural activity: it records [blood oxygenation level dependent](https://en.wikipedia.org/wiki/Blood-oxygen-level-dependent_imaging) (BOLD) contrast, which depends on how much deoxygenated hemoglobin a volume of tissue contains, and that quantity changes only after neural activity has changed blood flow. A linking hypothesis for BOLD recordings must thus say how a parser measure, taken as a neural drive, moves through the vasculature before it reaches the signal. The [double-gamma kernel](encoding.qvr.md#the-double-gamma-hemodynamic-response-function) answers with a fixed curve, whereas the model in this module answers with a mechanism whose parameters have physiological interpretations.

That mechanism is the *balloon model* of [Buxton et al. (1998)](https://doi.org/10.1002/mrm.1910390602), in which a venous compartment inflates when inflow exceeds outflow, with the outflow given by the [Windkessel](https://en.wikipedia.org/wiki/Windkessel_effect) relation of [Mandeville et al. (1999)](https://doi.org/10.1097/00004647-199906000-00012) and the coupling from neural activity to inflow added by [Friston et al. (2000)](https://doi.org/10.1006/nimg.2000.0630) (equations 1 to 7 and the Appendix). We provide (i) the four state variables and the time derivative of each; (ii) the BOLD readout as a function of the state; and (iii) the [linearization](https://en.wikipedia.org/wiki/Linearization) of both at rest, from which a caller obtains a hemodynamic response function. The module defines the differential equations and leaves their integration to the caller.

## State and parameters

The state at time $t$ consists of four quantities: the *flow-inducing signal* $s$; the *inflow* $f$ of blood to the venous compartment; the *venous volume* $v$; and the *deoxyhemoglobin content* $q$. The last three are normalized by their resting values, and so the resting state is

$$(s, f, v, q) = (0, 1, 1, 1). \tag{1}$$

The seven parameters are listed below with the field of `Parameters` that holds each.

| Symbol | Field | Meaning | Constraint |
|---|---|---|---|
| $\epsilon$ | `efficacy` | change in the signal per unit of drive per second | $0 < \epsilon < \infty$ |
| $\tau_s$ | `signal_decay` | time constant of signal decay, in seconds | $0 < \tau_s < \infty$ |
| $\tau_f$ | `feedback` | time constant of autoregulatory feedback from inflow | $0 < \tau_f < \infty$ |
| $\tau_0$ | `transit` | mean transit time through the compartment at rest, in seconds | $0 < \tau_0 < \infty$ |
| $\alpha$ | `stiffness` | exponent relating steady-state volume to flow | $0 < \alpha < \infty$ |
| $E_0$ | `extraction` | fraction of oxygen extracted at rest | $0 < E_0 < 1$ |
| $V_0$ | `resting_volume` | venous fraction of the tissue volume at rest | $0 < V_0 < 1$ |

A state is *physical* when $s$ is finite and $f$, $v$, and $q$ are positive and finite. Every operation that takes parameters or a state checks these constraints and returns `InvalidParameters` when one fails, since the powers and logarithms below are undefined otherwise.

```qvr
import response_models as R
import std.data as D
import std.math as Math

export record Parameters {efficacy : Real, signal_decay : Real, feedback : Real, transit : Real, stiffness : Real, extraction : Real, resting_volume : Real}

export record State {signal : Real, inflow : Real, volume : Real, deoxy : Real}
export record Linearization {dynamics : Real[Fin 4, Fin 4], drive : Real[Fin 4], readout : Real[Fin 4]}

export define rest() : State !{} =
    return {signal = 0.0, inflow = 1.0, volume = 1.0, deoxy = 1.0}

define valid_parameters(p : Parameters) : Bool !{} =
    let bound <- Math.inf()
    let time_ok = p.signal_decay > 0.0 && p.signal_decay < bound && p.feedback > 0.0 && p.feedback < bound && p.transit > 0.0 && p.transit < bound
    let other_ok = p.stiffness > 0.0 && p.stiffness < bound && p.extraction > 0.0 && p.extraction < 1.0 && p.resting_volume > 0.0 && p.resting_volume < 1.0
    return time_ok && other_ok && p.efficacy > 0.0 && p.efficacy < bound

define valid_state(s : State) : Bool !{} =
    let bound <- Math.inf()
    return -bound < s.signal && s.signal < bound && s.inflow > 0.0 && s.inflow < bound && s.volume > 0.0 && s.volume < bound && s.deoxy > 0.0 && s.deoxy < bound
```

## The state equations

Let $u(t)$ be the neural drive. `rates` returns the right-hand sides of four coupled differential equations. The first two describe the coupling from drive to inflow:

$$\dot{s} = \epsilon u - \frac{s}{\tau_s} - \frac{f - 1}{\tau_f}, \qquad \dot{f} = s. \tag{2}$$

The drive raises the signal, the signal decays at rate $1/\tau_s$, and inflow above its resting value pushes the signal back down. Together these make inflow a damped oscillator driven by $u$. The other two equations are the balloon itself:

$$\tau_0 \, \dot{v} = f - f_{\mathrm{out}}(v), \qquad \tau_0 \, \dot{q} = f \, \frac{E(f)}{E_0} - f_{\mathrm{out}}(v) \, \frac{q}{v}. \tag{3}$$

Volume grows when inflow exceeds outflow, while deoxyhemoglobin enters with the inflow, in proportion to the fraction of oxygen extracted from it, and leaves with the outflow at its current concentration $q / v$. The outflow and the extraction fraction are

$$f_{\mathrm{out}}(v) = v^{1/\alpha}, \qquad E(f) = 1 - (1 - E_0)^{1/f}. \tag{4}$$

The first is the Windkessel relation: at steady state $f = f_{\mathrm{out}}(v)$, and so $v = f^{\alpha}$, the power law between blood volume and flow that [Grubb et al. (1974)](https://doi.org/10.1161/01.STR.5.5.630) measured. The second says that faster flow leaves less time for extraction. The code computes both through logarithms, as $\exp(\log v / \alpha)$ and $1 - \exp(\log(1 - E_0) / f)$.

These equations have one steady state for each constant drive $u$. Setting the derivatives in (2) and (3) to zero gives

$$s = 0, \qquad f = 1 + \epsilon \tau_f u, \qquad v = f^{\alpha}, \qquad q = v \, \frac{E(f)}{E_0}, \tag{5}$$

which reduces to the resting state (1) at $u = 0$. Note that the inflow in (5) is positive, and thus the state physical, only when $u > -1 / (\epsilon \tau_f)$.

```qvr
export define rates(p : Parameters, s : State, drive : Real) : D.Result[R.Problem, State] !{} =
    let valid <- valid_parameters(p)
    let physical <- valid_state(s)
    let bound <- Math.inf()
    if valid && physical && -bound < drive && drive < bound then
        let outflow = exp(log(s.volume) / p.stiffness)
        let extraction = 1.0 - exp(log(1.0 - p.extraction) / s.inflow)
        let signal = p.efficacy * drive - s.signal / p.signal_decay - (s.inflow - 1.0) / p.feedback
        let volume = (s.inflow - outflow) / p.transit
        let deoxy = (s.inflow * extraction / p.extraction - outflow * s.deoxy / s.volume) / p.transit
        return D.Ok({signal = signal, inflow = s.signal, volume = volume, deoxy = deoxy})
    else
        return D.Err(R.InvalidParameters)
```

## The BOLD readout

The signal is a static function of volume and deoxyhemoglobin. `bold` computes the fractional change in signal relative to rest as

$$y(v, q) = V_0 \left[ k_1 (1 - q) + k_2 \left(1 - \frac{q}{v}\right) + k_3 (1 - v) \right], \tag{6}$$

$$k_1 = 7 E_0, \qquad k_2 = 2, \qquad k_3 = 2 E_0 - 0.2. \tag{7}$$

At rest every term vanishes, and so $y = 0$. The coefficients in (7) are those that Buxton et al. (1998) derive for a field strength of 1.5 tesla and that Friston et al. (2000) adopt. [Stephan et al. (2007)](https://doi.org/10.1016/j.neuroimage.2007.07.040) compare variants of the model and give coefficients that depend on the echo time and the field strength. The module implements the fixed coefficients (7), and so a caller who needs the revised readout must compute it from the state.

```qvr
export define bold(p : Parameters, s : State) : D.Result[R.Problem, Real] !{} =
    let valid <- valid_parameters(p)
    let physical <- valid_state(s)
    if valid && physical then
        let k1 = 7.0 * p.extraction
        let k3 = 2.0 * p.extraction - 0.2
        return D.Ok(p.resting_volume * (k1 * (1.0 - s.deoxy) + 2.0 * (1.0 - s.deoxy / s.volume) + k3 * (1.0 - s.volume)))
    else
        return D.Err(R.InvalidParameters)
```

## First-order response

Fitting an encoding model to a long recording by integrating (2) and (3) for every candidate predictor is costly, and for small drives it is unnecessary. Let $x = (s, f - 1, v - 1, q - 1)^{\top}$ collect the deviations from rest. To first order,

$$\dot{x} = A x + b u, \qquad y \approx c^{\top} x, \tag{8}$$

where $A$ is the [Jacobian](https://en.wikipedia.org/wiki/Jacobian_matrix_and_determinant) of the state equations at rest, $b$ is their derivative with respect to the drive, and $c$ is the gradient of the readout (6) at rest. Differentiating (2) through (4) gives

$$A = \begin{pmatrix} -1/\tau_s & -1/\tau_f & 0 & 0 \\ 1 & 0 & 0 & 0 \\ 0 & 1/\tau_0 & -1/(\alpha \tau_0) & 0 \\ 0 & \gamma/\tau_0 & (1 - 1/\alpha)/\tau_0 & -1/\tau_0 \end{pmatrix}, \qquad b = \begin{pmatrix} \epsilon \\ 0 \\ 0 \\ 0 \end{pmatrix}, \tag{9}$$

$$\gamma = \left. \frac{d}{df} \, \frac{f E(f)}{E_0} \right|_{f = 1} = 1 + \frac{(1 - E_0) \log(1 - E_0)}{E_0}, \tag{10}$$

$$c = V_0 \left( 0,\ 0,\ k_2 - k_3,\ -(k_1 + k_2) \right)^{\top}. \tag{11}$$

`linearize` returns $A$, $b$, and $c$ as the fields `dynamics`, `drive`, and `readout`. The entry $(1 - 1/\alpha)/\tau_0$ comes from differentiating $v^{1/\alpha} q / v = v^{1/\alpha - 1} q$ with respect to $v$, and the readout gradient from $\partial y / \partial v = V_0 (k_2 q / v^2 - k_3)$ and $\partial y / \partial q = -V_0 (k_1 + k_2 / v)$ at $v = q = 1$.

The linear system (8) has the [impulse response](https://en.wikipedia.org/wiki/Impulse_response)

$$h(t) = c^{\top} e^{A t} \, b \quad \text{for } t \ge 0, \tag{12}$$

and its response to any drive is the [convolution](https://en.wikipedia.org/wiki/Convolution) of $h$ with $u$. This $h$ is a hemodynamic response function derived from the parameters, and it can serve as the kernel of a [point or interval encoding](encoding.qvr.md). The module does not compute the matrix exponential in (12), though the [neural recording models](https://github.com/aaronstevenwhite/parser-linking/blob/main/examples/recordings/neural/neural_models.qvr.md) of this workspace show one discretization, which propagates the impulse on a regular grid.

A potential worry about (8) is that the balloon model was introduced to capture nonlinearities of the BOLD response, which a linearization discards by construction. While this is a real loss for long or closely spaced stimulation, the approximation error is of second order in the deviation from rest, and `rates` and `bold` remain available to a caller who integrates the full system. The linearization cannot itself tell a caller, though, whether a given drive is small enough for it to hold.

```qvr
export define linearize(p : Parameters) : D.Result[R.Problem, Linearization] !{} =
    let valid <- valid_parameters(p)
    if valid then
        let inverse_stiffness = 1.0 / p.stiffness
        let extraction_slope = 1.0 + (1.0 - p.extraction) * log(1.0 - p.extraction) / p.extraction
        let k1 = 7.0 * p.extraction
        let k3 = 2.0 * p.extraction - 0.2
        let signal_rate = [-1.0 / p.signal_decay, -1.0 / p.feedback, 0.0, 0.0]
        let inflow_rate = [1.0, 0.0, 0.0, 0.0]
        let volume_rate = [0.0, 1.0 / p.transit, -inverse_stiffness / p.transit, 0.0]
        let deoxy_rate = [0.0, extraction_slope / p.transit, (1.0 - inverse_stiffness) / p.transit, -1.0 / p.transit]
        let dynamics = [signal_rate, inflow_rate, volume_rate, deoxy_rate]
        let drive = [p.efficacy, 0.0, 0.0, 0.0]
        let readout = [0.0, 0.0, p.resting_volume * (2.0 - k3), -p.resting_volume * (k1 + 2.0)]
        return D.Ok({dynamics = dynamics, drive = drive, readout = readout})
    else
        return D.Err(R.InvalidParameters)
```

## Tests

The first test evaluates the model at rest with no drive: every rate in (2) and (3) is zero and the readout (6) is zero. It also checks one entry of (11), by raising the deoxyhemoglobin content alone by 0.01. Since (6) is affine in $q$ when $v = 1$, the readout changes by exactly 0.01 times the fourth entry of $c$.

```qvr
define resting_example() : Bool !{} =
    let p : Parameters = {efficacy = 1.0, signal_decay = 1.54, feedback = 2.46, transit = 0.98, stiffness = 0.33, extraction = 0.34, resting_volume = 0.02}
    let state <- rest()
    let slopes <- rates(p, state, 0.0)
    let contrast <- bold(p, state)
    let local <- linearize(p)
    let perturbed <- bold(p, {signal = 0.0, inflow = 1.0, volume = 1.0, deoxy = 1.01})
    case (slopes, contrast, local, perturbed)
        (D.Ok(a), D.Ok(b), D.Ok(c), D.Ok(d)) =>
            return abs(a.signal) + abs(a.inflow) + abs(a.volume) + abs(a.deoxy) < 1e-12 && b == 0.0 && abs(d - 0.01 * c.readout[3]) < 1e-12
        _ =>
            return false

test "the resting derivatives and contrast agree with the state equations" [numbers=float64] =
    expect resting_example()
```

The remaining tests check (5), (9), and (10) against the state equations. The second test computes the steady state (5) for a constant drive of 0.1 and checks that `rates` vanishes there. The third perturbs the resting inflow and the resting volume in turn by $\delta = 10^{-6}$ and compares each resulting rate with $\delta$ times the corresponding entry of $A$. The discrepancy is of order $\delta^2$, so a tolerance of $10^{-9}$ distinguishes the stated Jacobian from one with a wrong entry. It also checks that a unit drive at rest changes the signal at rate $\epsilon$.

```qvr
define example_parameters() : Parameters !{} =
    return {efficacy = 1.0, signal_decay = 1.54, feedback = 2.46, transit = 0.98, stiffness = 0.33, extraction = 0.34, resting_volume = 0.02}

define steady_state_example() : Bool !{} =
    let p <- example_parameters()
    let inflow = 1.0 + p.efficacy * p.feedback * 0.1
    let volume = exp(p.stiffness * log(inflow))
    let extraction = 1.0 - exp(log(1.0 - p.extraction) / inflow)
    let slopes <- rates(p, {signal = 0.0, inflow = inflow, volume = volume, deoxy = volume * extraction / p.extraction}, 0.1)
    case slopes
        D.Ok(a) =>
            return abs(a.signal) + abs(a.inflow) + abs(a.volume) + abs(a.deoxy) < 1e-12
        D.Err(_) =>
            return false

test "a constant drive has the stated steady state" [numbers=float64] =
    expect steady_state_example()

define jacobian_example() : Bool !{} =
    let p <- example_parameters()
    let delta = 1e-6
    let local <- linearize(p)
    let by_inflow <- rates(p, {signal = 0.0, inflow = 1.0 + delta, volume = 1.0, deoxy = 1.0}, 0.0)
    let by_volume <- rates(p, {signal = 0.0, inflow = 1.0, volume = 1.0 + delta, deoxy = 1.0}, 0.0)
    let driven <- rates(p, {signal = 0.0, inflow = 1.0, volume = 1.0, deoxy = 1.0}, 1.0)
    case (local, by_inflow, by_volume, driven)
        (D.Ok(m), D.Ok(a), D.Ok(b), D.Ok(c)) =>
            let inflow_ok = abs(a.signal - delta * m.dynamics[0, 1]) < 1e-9 && abs(a.volume - delta * m.dynamics[2, 1]) < 1e-9 && abs(a.deoxy - delta * m.dynamics[3, 1]) < 1e-9
            let volume_ok = abs(b.volume - delta * m.dynamics[2, 2]) < 1e-9 && abs(b.deoxy - delta * m.dynamics[3, 2]) < 1e-9
            return inflow_ok && volume_ok && abs(c.signal - m.drive[0]) < 1e-12
        _ =>
            return false

test "the linearization is the derivative of the state equations at rest" [numbers=float64] =
    expect jacobian_example()
```

The [encoding operations](encoding.qvr.md) evaluate a kernel such as (12) at the acquisition times of a recording, and the [Gaussian series likelihoods](likelihood.qvr.md#gaussian-series) score the recording against the result. Invalid parameters and states are reported through the `Problem` type of the [root module](../response_models.qvr.md).

## References

- Buxton, R. B., Wong, E. C., & Frank, L. R. (1998). Dynamics of blood flow and oxygenation changes during brain activation: The balloon model. *Magnetic Resonance in Medicine*, 39(6), 855–864. [doi:10.1002/mrm.1910390602](https://doi.org/10.1002/mrm.1910390602)
- Friston, K. J., Mechelli, A., Turner, R., & Price, C. J. (2000). Nonlinear responses in fMRI: The balloon model, Volterra kernels, and other hemodynamics. *NeuroImage*, 12(4), 466–477. [doi:10.1006/nimg.2000.0630](https://doi.org/10.1006/nimg.2000.0630)
- Grubb, R. L., Jr., Raichle, M. E., Eichling, J. O., & Ter-Pogossian, M. M. (1974). The effects of changes in PaCO2 on cerebral blood volume, blood flow, and vascular mean transit time. *Stroke*, 5(5), 630–639. [doi:10.1161/01.STR.5.5.630](https://doi.org/10.1161/01.STR.5.5.630)
- Mandeville, J. B., Marota, J. J. A., Ayata, C., Zaharchuk, G., Moskowitz, M. A., Rosen, B. R., & Weisskoff, R. M. (1999). Evidence of a cerebrovascular postarteriole windkessel with delayed compliance. *Journal of Cerebral Blood Flow & Metabolism*, 19(6), 679–689. [doi:10.1097/00004647-199906000-00012](https://doi.org/10.1097/00004647-199906000-00012)
- Stephan, K. E., Weiskopf, N., Drysdale, P. M., Robinson, P. A., & Friston, K. J. (2007). Comparing hemodynamic models with DCM. *NeuroImage*, 38(3), 387–401. [doi:10.1016/j.neuroimage.2007.07.040](https://doi.org/10.1016/j.neuroimage.2007.07.040)
