# Behavioral and neural response models

`response_models` associates timed predictors with distributions over reading durations, fixation choices, and sampled signals. A study can use the same parser report in several likelihoods by defining how each experiment observes it.

## Add to a QVR project

Install Quivers with the `layers` extra using Python 3.14 or later. Run
`qvr add` from the directory containing your project's `qvr.toml`.

```sh
python -m pip install 'quivers[layers]>=0.88'
qvr add @aaronstevenwhite.io/response_models@0.1.0
```

## Predicting an observation

Use [the encoding operations](response_models/encoding.qvr.md) to apply a kernel at acquisition times or mix source values into observation channels. [The likelihoods](response_models/likelihood.qvr.md) score durations, fixation choices, and Gaussian recordings. A finite mixture can combine the likelihoods for competing parser trajectories after scoring each complete recording.

## Run the examples and tests

The package's examples and tests are part of its literate modules. Run
`python .github/qvr-ci.py source` from the workspace root to check them
against the reviewed dependency commits.
