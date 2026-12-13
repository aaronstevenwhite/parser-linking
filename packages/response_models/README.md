# Behavioral and neural response models

The predictor available when a reader sees a word can enter a duration likelihood at that word. When the response is a neural recording, we may instead want the word to contribute to several later samples. In that case, we specify the contribution at each lag before evaluating the likelihood of the signal.

## Add to a QVR project

Install Quivers with its `layers` extra using Python 3.14 or later. Run
`qvr add` from the directory containing your project's `qvr.toml`.

```sh
python -m pip install 'quivers[layers]>=0.88'
qvr add @aaronstevenwhite.io/response_models@0.1.0
```

## Predict the recording

Use the [encoding operations](response_models/encoding.qvr.md) to evaluate a kernel at the acquisition times and to map source values to recording channels. The [likelihoods](response_models/likelihood.qvr.md) handle reading durations, fixation choices, and Gaussian series. If there are several possible parses of the same stimulus, each parse can give a separate likelihood for the complete series, which we then weight by its probability.

## From neural activity to a signal

The [electromagnetic observation model](response_models/electromagnetic.qvr.md) maps currents to electrode potentials or magnetic channels. In the [hemodynamic model](response_models/hemodynamics.qvr.md), the drive affects inflow, venous volume, and deoxyhemoglobin before these quantities enter the BOLD readout. These operations can follow any parser measure that has been aligned to the acquisition.

## Run the examples and tests

Run `python .github/qvr-ci.py source` from the workspace root. The *Tests* sections of the literate modules state the expected values for the kernels, censored durations, and other cases that distinguish the likelihoods.
