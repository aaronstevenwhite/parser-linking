# Behavioral and neural response models

A parser assigns measures to words: how surprising each word is, how much structure it requires the comprehender to hold, how much probability mass it moves between analyses. Reading times, fixations, electromagnetic recordings, and hemodynamic recordings each register those measures differently. A reading time responds at the word itself, whereas a neural recording responds over the samples that follow, through a sensor that mixes sources or a vasculature that delays and smooths them. To test a parser measure against a recording, we thus need a model of the response as well as a model of the parse.

`response_models` provides that model for [QVR](https://quivers.dev/reference/qvr/) in two parts: *encodings*, which map timed measures to predicted values at the acquisition times and channels of a recording, and *likelihoods*, which score the observed values against the prediction. Each module is a [literate program](https://quivers.dev/reference/qvr/literate-modules/) that states the mathematics of one part, gives the code that realizes it, and [tests](https://quivers.dev/reference/qvr/testing/) the code against hand-computed values.

## Add to a QVR project

Install Quivers with its `layers` extra using Python 3.14 or later. Run `qvr add` from the directory containing your project's `qvr.toml`.

```sh
python -m pip install 'quivers[layers]>=0.89'
qvr add @aaronstevenwhite.io/response_models@0.1.0
```

The package depends on [`timecourse`](https://github.com/aaronstevenwhite/parser-linking/blob/main/packages/timecourse/README.md), which supplies the clocks and timed streams that the encodings consume. Quivers resolves it with the package. See the [package guide](https://quivers.dev/reference/qvr/packages/) for version constraints and lockfiles.

## What the package provides

| Module | Provides | Mathematical content |
|---|---|---|
| [`response_models`](response_models.qvr.md) | the `Problem` type shared by the checked operations | the four ways an evaluation can fail |
| [`response_models.encoding`](response_models/encoding.qvr.md) | lag kernels; point and interval encodings; projection to channels | the sampled convolution $\hat{y}(t_k) = \sum_i x_i h(t_k - \tau_i)$ and its interval analogue through the kernel's antiderivative; the triangular and double-gamma kernels; $y = W z$ |
| [`response_models.electromagnetic`](response_models/electromagnetic.qvr.md) | EEG and MEG forward operators; history-dependent amplitude | the lead-field model $y_t = L j_t + \varepsilon_t$; the reference as a matrix; divisive attenuation by weighted past drive |
| [`response_models.hemodynamics`](response_models/hemodynamics.qvr.md) | vascular state equations, BOLD readout, and their linearization | the balloon model with Windkessel outflow as four differential equations; the readout coefficients; the Jacobian at rest and the impulse response $c^{\top} e^{At} b$ |
| [`response_models.likelihood`](response_models/likelihood.qvr.md) | scores for durations, binary outcomes, Gaussian series, fixations, and mixtures | the log-normal density with its Jacobian and its survival function; the Bernoulli score in overflow-free form; the autoregressive likelihood with missing samples; $\log \sum_a p(a) \, p(y \mid a)$ |

## Encode a measure

Start from a stream of timed values on the recording's clock, as [`timecourse`](https://github.com/aaronstevenwhite/parser-linking/blob/main/packages/timecourse/README.md) produces. In [`response_models.encoding`](response_models/encoding.qvr.md), `points` evaluates a kernel at the lag between each acquisition time and each event and sums the results, and `intervals` does the same for a value held over a span, using the kernel's antiderivative. Choose `triangle` for a response with finite support on any clock, `double_gamma` for a hemodynamic response with lags in seconds, or pass a kernel of your own. `points` and `intervals` return a `Problem` from the [root module](response_models.qvr.md) when the clocks do not match or a value is not finite.

When a model predicts activity at sources that the instrument does not record directly, map the sources to channels. `project` applies a mixing matrix at one time point. For EEG and MEG, [`response_models.electromagnetic`](response_models/electromagnetic.qvr.md) applies a lead field to a whole series, and its EEG operator requires the reference of the recording.

For BOLD recordings, [`response_models.hemodynamics`](response_models/hemodynamics.qvr.md) is an alternative to the fixed double-gamma kernel. Its `rates` and `bold` give the state equations and the readout for a caller who integrates them, and `linearize` gives the matrices from which a hemodynamic response function follows.

## Score a response

Use [`response_models.likelihood`](response_models/likelihood.qvr.md) to score what was observed. `lognormal` scores a duration that was observed, censored at a deadline, or missing; `bernoulli_logit` scores binary outcomes; `fixation` scores a choice among the positions offered on a trial together with its duration; and `gaussian_iid`, `gaussian_ar1`, and `gaussian_ar1_log_scores` score a real-valued series with independent or autoregressive residuals.

When a stimulus has several analyses, compute the log-likelihood of the complete response under each and combine them with `mixture`, weighting each by its probability. The mixture is taken over complete responses so that one analysis accounts for every sample of a recording, which a mixture at each sample would not guarantee.

## Run the examples and tests

The package is a member of the [parser-linking workspace](https://github.com/aaronstevenwhite/parser-linking/blob/main/README.md), and its tests run with the workspace check. From the workspace root, run

```sh
python .github/qvr-ci.py source
```

The *Tests* section of each module states the expected value of every check, e.g. the triangular kernel at its peak, the double-gamma kernel at five seconds, a censored duration at its threshold, and the Jacobian of the vascular equations at rest. The [neural recording models](https://github.com/aaronstevenwhite/parser-linking/blob/main/examples/recordings/neural/neural_models.qvr.md) and the [behavioral scores](https://github.com/aaronstevenwhite/parser-linking/blob/main/examples/recordings/behavioral/behavior_scores.qvr.md) of the workspace show the operations applied to recordings.

## References

The works cited across the modules are collected in [REFERENCES.md](REFERENCES.md), each with the modules that cite it.

## License

[MIT](https://github.com/aaronstevenwhite/parser-linking/blob/main/LICENSE)
