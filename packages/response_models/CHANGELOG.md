# Changelog

## 0.1.0

- Evaluate lag kernels at acquisition times as a sampled convolution over timed events, or through a kernel's antiderivative over held intervals, with a triangular kernel and a double-gamma hemodynamic response function.
- Project source values to channels with a mixing matrix, and predict EEG and MEG series from source currents with a lead field and, for EEG, a reference.
- Attenuate a source's amplitude by its weighted past drive.
- Give the balloon model's state equations, its BOLD readout, and their linearization at rest.
- Score observed, right-censored, and missing durations under a log-normal model, binary outcomes under a Bernoulli model with a logit predictor, and fixations as a choice among offered positions with a duration.
- Score Gaussian series with independent or first-order autoregressive residuals, integrating over missing samples.
- Combine the log-likelihoods that alternative analyses assign to a complete response into a mixture, in log space.
- Report clock mismatches, invalid parameters, invalid observations, and empty sets of alternatives through one `Problem` type.
