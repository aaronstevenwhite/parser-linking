# Vascular dynamics and the BOLD signal

A model of blood oxygenation level dependent (BOLD) contrast distinguishes the neural drive from the changes in blood flow that it elicits. Following Friston et al. (2000), we represent the flow-inducing signal, normalized inflow, normalized venous volume, and normalized deoxyhemoglobin content as separate state variables. At rest the signal is zero and the other three variables are one. [Friston et al. (2000), equations 1–7 and Appendix](https://doi.org/10.1006/nimg.2000.0630)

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

When the input perturbs the resting state by a small amount, we can approximate both the vascular dynamics and the BOLD readout by their first derivatives at rest. The resulting response to a unit impulse is a hemodynamic response function. A caller can integrate the four-state system or use the linearization to construct a convolution kernel. The linearization describes deviations from rest in the order signal, inflow, volume, and deoxyhemoglobin.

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

The resting state yields zero flow and volume changes and zero BOLD contrast when the drive is zero. To check the sign and scale of the readout derivative, we increase only the normalized deoxyhemoglobin content. The exact contrast changes by the derivative times that increment.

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
