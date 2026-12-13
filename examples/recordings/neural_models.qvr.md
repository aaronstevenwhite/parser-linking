# Generators and measurements in the neural recordings

The parser gives us timed measures, such as the number of continuations available before a word and the change in probability mass after it. We model effects of those measures on a neural response and then specify how that response would be observed. The electromagnetic and vascular models make different assumptions about the quantity that carries the effect to the acquisition.

## fMRI

We use a model in which the input changes a flow-inducing signal, followed by changes in inflow, venous volume, and deoxyhemoglobin. The BOLD readout depends on the latter two quantities. To fit the linear encoding model to an entire chapter, we take the first derivative of the state and readout equations at rest and compute its impulse response. This allows the contribution of several words to a frame to be evaluated together. It is a local approximation for small perturbations about rest. [Friston et al. (2000), equations 1–7 and Appendix](https://doi.org/10.1006/nimg.2000.0630)

We use the rounded transit, stiffness, and oxygen-extraction values described in Friston et al.'s discussion. The example fixes these values across listeners and fits the magnitude of the response to each predictor. The observation is a regional time course from a published release, with one value at each frame.

```qvr
import response_models.electromagnetic as M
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

## EEG and MEG

We fit a temporal response function (TRF) to each predictor. Its coefficients weight seven triangular functions of lag. An update available at a word's offset enters as an impulse. A measure of the state before the scan can persist during the word, so its contribution integrates the same basis over that interval. We estimate the response functions using regularized regression on the training recordings. [Crosse et al. (2016), forward TRFs and regularization](https://doi.org/10.3389/fnhum.2016.00604)

The predictors drive signed currents in a source basis shared across runs within each modality. For EEG, the conductivity model gives a scalp potential at each electrode. We apply the same average reference to the predicted and observed potentials. For MEG, the direction of the current and the geometry of the coils determine the effect on each magnetic channel. [Baillet (2017), measurement principles and forward models](https://doi.org/10.1038/nn.4504)

The MEG-MASC recordings use axial gradiometers. We use device-to-head transforms estimated from the KIT marker and digitizer files, together with the coil orientations in the acquisition metadata. [Recording geometry](MAPPING.md)

We use a spherical head model with the measured sensor coordinates. We estimate coefficients for modes of that forward model, which are combinations of currents in head coordinates. This defines how the source predictions reach the sensors. Inferring a particular person's cortical locations would require individual anatomical models and a spatial prior.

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
