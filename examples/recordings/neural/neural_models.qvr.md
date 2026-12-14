# Generators and measurements in the neural recordings

The parser gives us timed measures, such as the beam-weighted expected number of outstanding predictions before a scan and the change in probability mass after it. We model effects of those measures on a neural response and then specify how that response would be observed. The electromagnetic and vascular models make different assumptions about the quantity that carries the effect to the acquisition.

## fMRI

We use a model in which the input changes a flow-inducing signal, followed by changes in inflow, venous volume, and deoxyhemoglobin. The BOLD readout depends on the latter two quantities. To fit the linear encoding model to an entire chapter, we take the first derivative of the state and readout equations at rest and compute its impulse response. This allows the contribution of several words to a frame to be evaluated together. It is a local approximation for small perturbations about rest. [Friston et al. (2000), equations 1–7 and Appendix](https://doi.org/10.1006/nimg.2000.0630)

We use the rounded transit, stiffness, and oxygen-extraction values described in Friston et al.'s discussion. The example fixes these values across listeners and fits the magnitude of the response to each predictor. Each regional fit uses the published region average at one value per frame.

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

### Sampling the impulse response

The driver uses the matrix exponential to propagate the impulse on a grid
spaced 0.02 seconds apart. The first state gives the change in the vascular
variables immediately after the impulse. At each grid time, `vascular_samples`
evaluates the linear BOLD readout and normalizes traces with a positive peak.
The driver validates the raw trace before using the resulting kernel.

To integrate over each interval, we multiply its width by the mean of the
samples at its ends. The difference between two cumulative integral values
gives the response to a predictor that persists throughout a word.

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

The test reads volume from three states spaced 0.5 and 1.5 seconds apart.
The readout yields 0, 2, and −1. After scaling by the peak, the signed area
in the first interval is 0.25 and the second interval brings the cumulative
area to 0.625.

```qvr
define vascular_fixture() : Bool !{} =
    let states = [[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 2.0, 0.0], [0.0, 0.0, -1.0, 0.0]]
    let kernel <- vascular_samples[3](states, [0.0, 0.0, 1.0, 0.0], [0.0, 0.5, 1.5], [0.0, 0.0, 1.0])
    let expected = [[0.0, 2.0, -1.0], [0.0, 1.0, -0.5], [0.0, 0.25, 0.625]]
    return max(max(abs(kernel - expected))) < 1e-12

test "integrating the peak-scaled BOLD trace uses each interval width" [numbers=float64] =
    expect vascular_fixture()
```

## EEG and MEG

We fit a temporal response function (TRF) to each predictor. Its coefficients weight seven triangular functions of lag. An update available at a word's offset enters as an impulse. A measure of the state before the scan can persist during the word, so its contribution integrates the same basis over that interval. We estimate the response functions using regularized regression on the training recordings. [Crosse et al. (2016), forward TRFs and regularization](https://doi.org/10.3389/fnhum.2016.00604)

The predictors drive signed currents in a source basis shared across runs within each modality. For EEG, the conductivity model gives a scalp potential at each electrode. We apply the same average reference to the predicted and observed potentials. For MEG, the direction of the current and the geometry of the coils determine the effect on each magnetic channel. [Baillet (2017), measurement principles and forward models](https://doi.org/10.1038/nn.4504)

The MEG-MASC recordings use axial gradiometers. We use device-to-head transforms estimated from the KIT marker and digitizer files, together with the coil orientations in the acquisition metadata. [Recording geometry](../MAPPING.md)

We use a spherical head model with sensor positions from the published EEG montage and KIT recordings. We estimate coefficients for modes of that forward model, which are combinations of currents in head coordinates. Das et al. estimate temporal response functions for currents by fitting their lead-field projections to continuous-speech MEG. [Das et al. (2020), equations 3–5 and 9](https://doi.org/10.1016/j.neuroimage.2020.116528) This defines how the source predictions reach the sensors. Inferring a particular person's cortical locations would require individual anatomical models and a spatial prior.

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

## Sensor noise in continuous recordings

The Gaussian AR(1) comparison preserves the source-to-sensor map and gives
each sensor an autoregressive residual. The residual at sample `t` is the observed value
minus the predicted mean. Each innovation subtracts `rho` times the preceding
residual. At each segment's first sample, the likelihood uses the stationary
residual distribution, whose variance is the innovation variance divided by
`1 - rho^2`. We fit the same observation model with and without the parser
readouts.

Tree depth and constituent closure have been associated with MEG phase–amplitude
coupling during story listening. [Weissbart and Martin (2024), Fig. 5 and Supplementary Methods](https://doi.org/10.1038/s41467-024-53128-1)

At the 20 Hz sampling rate used here, we ask whether parser measures
predict changes in the mean squared standardized innovation across sensors.
Such changes can also arise when the fitted mean misses a stimulus-locked
response.

The companion fitter can evaluate candidate weights from the cross-products
of the transformed designs and responses. The QVR program evaluates the
Gaussian AR(1) likelihood one sample at a time. `predecessor` indexes the preceding sample
inside the array, and `first` identifies the samples at which to restart the
residual process. The GPT-2 and OLMo 2 factorial fits use Student AR(2) with
segment-level innovation scales, as implemented in the [observation fitter](observation_fit.py).
[Factorial analysis](FACTORIAL.md#matched-fits-on-the-full-eeg-and-meg-assemblies)

```qvr
program sensor_ar1[n : Nat](
    sensor : Real[Fin n], predicted : Real[Fin n],
    predecessor : Real[Fin n], first : Bool[Fin n], scale : Real, rho : Real,
) : Input -> ElectromagneticSamples
    let scores <- L.gaussian_ar1_log_scores(sensor, predicted, predecessor, first, scale, rho)
    return scores

export sensor_ar1
```
