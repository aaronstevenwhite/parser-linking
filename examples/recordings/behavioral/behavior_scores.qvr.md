# Batched scores for reading and fixation

The [behavioral benchmark](README.md) compares a baseline with a parser model on readers and texts that neither model saw during fitting. The comparison needs one log density per held-out response, computed in the same way for both models and for both the validation and the assessment observations. This module provides those scores: a duration program for self-paced reading times and gaze durations, and a fixation program for first-pass fixation outcomes. Both apply the indexed likelihoods of [`response_models.likelihood`](../../../packages/response_models/response_models/likelihood.qvr.md) to predictions that the [benchmark driver](behavior_benchmark.py) has already integrated over the intercept of a reader it has not seen.

## The predictive distribution for a reader outside the fit

Let $x_i$ be the standardized predictor row of the word that response $i$ refers to and $r(i)$ the reader who produced it. For a positive duration $y_i$ in seconds, the fitted model is linear on the log scale with a reader intercept,

$$
\log y_i = x_i^\top\beta + u_{r(i)} + \varepsilon_i,\qquad
u_r \sim \mathcal N(0,\tau^2),\qquad \varepsilon_i \sim \mathcal N(0,\sigma^2). \tag{1}
$$

An assessment reader contributes no observations to the fit, so the intercept $u_r$ of that reader is unknown and the prediction integrates over it. The sum of two independent normal variables is normal, and thus the predictive law of $\log y_i$ is $\mathcal N(x_i^\top\beta,\ \sigma^2+\tau^2)$. The driver passes the center $m_i = x_i^\top\beta$ and the scale $s=\sqrt{\hat\sigma^2+\hat\tau^2}$ to the duration program, where $\hat\sigma^2$ is the mean squared training residual and $\hat\tau^2$ the mean squared fitted reader intercept.

For a first-pass fixation outcome $y_i\in\{0,1\}$, the reader intercept enters the [log odds](https://en.wikipedia.org/wiki/Logit), and the integral over it has no closed form. The driver approximates it with nine-node [Gauss-Hermite quadrature](https://en.wikipedia.org/wiki/Gauss%E2%80%93Hermite_quadrature), with nodes $z_k$ and weights $w_k$ for the weight function $e^{-z^2}$:

$$
\bar p_i=\int \operatorname{expit}(x_i^\top\beta+u)\,\mathcal N(u;0,\tau^2)\,du
\;\approx\; \frac{1}{\sqrt\pi}\sum_{k=1}^{9} w_k\,
\operatorname{expit}\big(x_i^\top\beta+\sqrt{2}\,\hat\tau\,z_k\big). \tag{2}
$$

The driver bounds $\bar p_i$ to $[10^{-10},\,1-10^{-10}]$ and passes the center $c_i=\log\bar p_i-\log(1-\bar p_i)$ to the fixation program.

## The two scores

The duration score is the [log-normal](https://en.wikipedia.org/wiki/Log-normal_distribution) log density of the measured duration. With $z_i=(\log y_i-m_i)/s$,

$$
\ell^{\mathrm{dur}}_i=-\tfrac12\log 2\pi-\log s-\tfrac12 z_i^2-\log y_i. \tag{3}
$$

The last term is the Jacobian of the logarithm, which makes (3) a density over seconds, so two models that predict the same log-scale center are compared on the scale on which the duration was measured.

The fixation score is the [Bernoulli](https://en.wikipedia.org/wiki/Bernoulli_distribution) log mass of the observed outcome at the averaged probability,

$$
\ell^{\mathrm{fix}}_i = y_i\log\bar p_i+(1-y_i)\log(1-\bar p_i)
= -\log\big(1+e^{a_i}\big),\qquad
a_i=\begin{cases}-c_i & y_i=1,\\ \phantom{-}c_i & y_i=0.\end{cases} \tag{4}
$$

The library evaluates the right-hand side as $-\max(a_i,0)-\log\big(1+e^{-|a_i|}\big)$, which is the same quantity without overflow for large $|c_i|$.

Each program returns the vector of scores, and the driver averages that vector over the scored observations, which gives the mean held-out log density in nats per observation that selects a model on the validation fold and that the assessment tables report.

```qvr
import response_models.likelihood as L

object Inputs : FinSet 1
object Output : Real 1

program duration[n : Nat](y : Real[Fin n], center : Real[Fin n], scale : Real) : Inputs -> Output
    let values <- L.observed_lognormal(y, center, scale)
    return values

program fixation[n : Nat](y : Bool[Fin n], center : Real[Fin n]) : Inputs -> Output
    let values <- L.bernoulli_logit(y, center)
    return values

export duration
export fixation
```

## Tests

The first test evaluates (3) at a duration of $e$ seconds with center 0 and scale 2. Then $z=1/2$ and the score is $-\tfrac12\log2\pi-\log2-\tfrac18-1\approx-2.737086$. The second evaluates (4) at a center of $\log 3$, where the averaged fixation probability is $3/4$: a fixation scores $\log\tfrac34$ and a skip scores $\log\tfrac14$.

```qvr
define duration_example() : Bool !{} =
    let values <- L.observed_lognormal[1]([2.718281828459045], [0.0], 2.0)
    return abs(values[0] + 2.737085713764618) < 1e-12

define fixation_example() : Bool !{} =
    let values <- L.bernoulli_logit[2]([true, false], [1.0986122886681098, 1.0986122886681098])
    return abs(values[0] + 0.2876820724517809) < 1e-12 && abs(values[1] + 1.3862943611198906) < 1e-12

test "the duration score is a density over seconds" [numbers=float64] =
    expect duration_example()

test "the fixation score is the log mass of the observed outcome" [numbers=float64] =
    expect fixation_example()
```

The [benchmark guide](README.md#fit-and-assess) gives the estimator behind $\beta$, $\hat\sigma^2$, and $\hat\tau^2$ and the folds over which these scores are averaged. The [pilot likelihoods](../shared/recording_models.qvr.md) score single-reader fits, which need no integral over readers.
