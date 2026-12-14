# Changelog

## 0.1.0

- [`response_models.encoding`](response_models/encoding.qvr.md) evaluates lag kernels at acquisition times as a sampled convolution over timed events, or through a kernel's antiderivative over held intervals, with a triangular kernel and a double-gamma hemodynamic response function. It also projects source values to channels with a mixing matrix.
- [`response_models.electromagnetic`](response_models/electromagnetic.qvr.md) predicts EEG and MEG series from source currents with a lead field and, for EEG, a reference, and it attenuates a source's amplitude by its weighted past drive.
- [`response_models.hemodynamics`](response_models/hemodynamics.qvr.md) gives the balloon model's state equations, its BOLD readout, and their linearization at rest.
- [`response_models.likelihood`](response_models/likelihood.qvr.md) scores observed, right-censored, and missing durations under a log-normal model, binary outcomes under a Bernoulli model with a logit predictor, and fixations as a choice among offered positions with a duration. It scores Gaussian series with independent or first-order autoregressive residuals, integrating over missing samples, and it combines the log-likelihoods that alternative analyses assign to a complete response into a mixture, in log space.
- [`response_models`](response_models.qvr.md) reports clock mismatches, invalid parameters, invalid observations, and empty sets of alternatives through one `Problem` type.
