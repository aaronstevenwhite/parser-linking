---
title: "Batched scores for reading and fixation"
description: "Score held-out durations and first-pass fixations with log-normal and Bernoulli densities, integrating over the intercept of an unseen reader."
---

A reading time or a fixation must be scored for a reader who contributed nothing to the fit. The [behavioral guide](../behavioral.qvr.md) compares a baseline with a parser model on readers and texts that neither model saw during fitting. That comparison needs one log density per held-out response, computed in the same way for both models and for both the validation and the assessment observations.

This module exports the four programs that the [benchmark driver](../../../benchmarks/behavioral/behavior_benchmark.py) calls. The `duration` program scores self-paced reading times and gaze durations with [`chronometry.events`](https://github.com/quivers-dev/timeseries/blob/v0.1.0/packages/chronometry/src/chronometry/events.qvr.md), and the `fixation` program scores first-pass fixation outcomes with [`chronometry.choice`](https://github.com/quivers-dev/timeseries/blob/v0.1.0/packages/chronometry/src/chronometry/choice.qvr.md). The `spillover` and `new_reader` programs give the driver its lagged predictors and its fixation probabilities averaged over readers, both from [`reading.links`](https://github.com/aaronstevenwhite/process-models/blob/v0.1.0/packages/reading/src/reading/links.qvr.md).

## The predictive distribution for a reader outside the fit

A fitted model with reader intercepts has no estimated intercept for a reader it has not seen, and a held-out score for that reader must average over the intercept. The average has a closed form for a duration and requires quadrature for a fixation.

Let $x_i$ be the standardized predictor row of the word that response $i$ refers to, $\beta$ the coefficients, and $r(i)$ the reader who produced the response. For a positive duration $y_i$ in seconds, the fitted model is linear on the log scale with a reader intercept $u_r$ and an error $\varepsilon_i$,

$$
\log y_i = x_i^\top\beta + u_{r(i)} + \varepsilon_i,\qquad
u_r \sim \mathcal N(0,\tau^2),\qquad \varepsilon_i \sim \mathcal N(0,\sigma^2). \tag{1}
$$

An assessment reader contributes no observations to the fit, so the intercept $u_r$ of that reader is unknown and the prediction integrates over it. Since $u_r$ and $\varepsilon_i$ are independent and normal, the predictive distribution of $\log y_i$ is $\mathcal N(x_i^\top\beta,\ \sigma^2+\tau^2)$. The driver passes the center $m_i = x_i^\top\beta$ and the scale $s=\sqrt{\hat\sigma^2+\hat\tau^2}$ to `duration`, where $\hat\sigma^2$ is the mean squared training residual and $\hat\tau^2$ the mean squared fitted reader intercept.

For a first-pass fixation outcome $y_i\in\{0,1\}$, the reader intercept enters the [log odds](https://en.wikipedia.org/wiki/Logit), and the integral over it has no closed form. The `new_reader` program approximates it with the nine-node [Gauss-Hermite](https://en.wikipedia.org/wiki/Gauss%E2%80%93Hermite_quadrature) rule of `reading.links`. With nodes $z_k$ and weights $w_k$ for the weight function $e^{-z^2}$, the averaged probability is

$$
\bar p_i=\int \operatorname{expit}(x_i^\top\beta+u)\,\mathcal N(u;0,\tau^2)\,du
\;\approx\; \frac{1}{\sqrt\pi}\sum_{k=1}^{9} w_k\,
\operatorname{expit}\big(x_i^\top\beta+\sqrt{2}\,\hat\tau\,z_k\big). \tag{2}
$$

The driver passes $x_i^\top\hat\beta$ and $\hat\tau$ to `new_reader`, bounds the returned $\bar p_i$ to $[10^{-10},\,1-10^{-10}]$, and passes the center $c_i=\log\bar p_i-\log(1-\bar p_i)$ to `fixation`.

## The two scores

Each program evaluates one density at a held-out response. A duration $y_i$ in seconds has a log-scale center $m_i$ and a common log-scale standard deviation $s$, and a fixation outcome $y_i\in\{0,1\}$ has an averaged probability $\bar p_i$ with log odds $c_i$, as [the preceding section](#the-predictive-distribution-for-a-reader-outside-the-fit) defines them.

The duration score is the [log-normal](https://en.wikipedia.org/wiki/Log-normal_distribution) log density of the measured duration. With $z_i=(\log y_i-m_i)/s$,

$$
\ell^{\mathrm{dur}}_i=-\tfrac12\log 2\pi-\log s-\tfrac12 z_i^2-\log y_i. \tag{3}
$$

The last term is the Jacobian of the logarithm. With it, (3) is a density over seconds, and thus two models that predict on the log scale are compared on the scale on which the duration was measured.

The fixation score is the [Bernoulli](https://en.wikipedia.org/wiki/Bernoulli_distribution) log mass of the observed outcome at the averaged probability,

$$
\ell^{\mathrm{fix}}_i = y_i\log\bar p_i+(1-y_i)\log(1-\bar p_i)
= -\log\big(1+e^{a_i}\big),\qquad
a_i=\begin{cases}-c_i & y_i=1,\\ \phantom{-}c_i & y_i=0.\end{cases} \tag{4}
$$

`chronometry.choice` evaluates the right-hand side as $-\max(a_i,0)-\log\big(1+e^{-|a_i|}\big)$, which is the same quantity and never exponentiates a positive number, so it does not overflow for large $|c_i|$.

## The exported programs

Each of the four programs takes its arrays as data, has no sample sites, and returns one deterministic value, which for `duration` is a result. The list gives the contract of each, and the block after it defines them.

- `duration[n](y, center, scale)` returns the $n$ log-normal log densities of [The two scores](#the-two-scores) for durations `y` in seconds, log-scale centers `center`, and a common log-scale standard deviation `scale`. It returns a result, and its codomain `DurationScores[n]` is the type of that result, `D.Result[O.Problem, Real[Fin n]]`. The error is `InvalidParameters` when the scale is not finite and positive or a center is not finite, which is checked first, and `InvalidObservation` when a duration is not finite and positive. Both are errors of `observation.Problem`, the type that `chronometry.events.score` uses.
- `fixation[n](y, center)` returns the $n$ Bernoulli log masses of the same section for Boolean outcomes `y` and log odds `center`.
- `spillover[n](values, segment)` returns an $n\times3$ matrix whose column $k\in\{0,1,2\}$ holds the predictor of the word $k$ positions earlier when that word has the same `segment` identifier, and zero otherwise. The driver uses one identifier per sentence of a text, so no predictor crosses a sentence boundary.
- `new_reader[n](means, deviation)` returns the $n$ fixation probabilities averaged over a normal reader intercept by nine-node Gauss-Hermite quadrature, as in (2), for log odds `means` and a reader standard deviation `deviation`.

The driver averages the scores of `duration` or `fixation` over the scored observations. This average is the mean held-out log density, in nats per observation, that selects a model on the validation fold and that the assessment tables report.

```qvr
import chronometry as C
import chronometry.events as Duration
import chronometry.choice as Choice
import observation as O
import reading.links as Link
import std.data as D
import std.math as M

object Inputs : FinSet 1
object Output : Real 1
family DurationScores[n : Nat] : Type = D.Result[O.Problem, Real[Fin n]]

define duration_scores[n : Nat](y : Real[Fin n], center : Real[Fin n], scale : Real) : D.Result[O.Problem, Real[Fin n]] !{} =
    let spread <- C.positive(scale)
    let location <- M.finite(max(abs(center)))
    let finite <- M.finite(max(y))
    if spread && location then
        if finite && min(y) > 0.0 then
            let values <- Duration.observed_lognormal(y, center, scale)
            return D.Ok(values)
        else
            return D.Err(O.InvalidObservation)
    else
        return D.Err(O.InvalidParameters)

program duration[n : Nat](y : Real[Fin n], center : Real[Fin n], scale : Real) : Inputs -> DurationScores[n]
    let values <- duration_scores(y, center, scale)
    return values

program fixation[n : Nat](y : Bool[Fin n], center : Real[Fin n]) : Inputs -> Output
    let values <- Choice.bernoulli_logit(y, center)
    return values

define three_lags[n : Nat](values : Real[Fin n], segment : Int[Fin n]) : Real[Fin n, Fin 3] !{} =
    Link.lagged[n, 3](values, segment)

program spillover[n : Nat](values : Real[Fin n], segment : Int[Fin n]) : Inputs -> Output
    let design <- three_lags(values, segment)
    return design

program new_reader[n : Nat](means : Real[Fin n], deviation : Real) : Inputs -> Output
    let probabilities <- Link.reader_probabilities(means, deviation)
    return probabilities

export duration
export fixation
export spillover
export new_reader
```

## Tests

The first two tests in the block below evaluate the library definitions behind `duration` and `fixation` at one point each and require agreement with the closed form to within $10^{-12}$ in double precision.

The first evaluates the log-normal log density in (3) at a duration of $e$ seconds with center 0 and scale 2, where $z=1/2$ and the score is $-\tfrac12\log2\pi-\log2-\tfrac18-1\approx-2.737086$. The second evaluates the Bernoulli log mass in (4) at a center of $\log 3$, where the averaged fixation probability is $3/4$, so that a fixation scores $\log\tfrac34$ and a skip scores $\log\tfrac14$.

Six further tests exercise the exported programs. The first checks a duration score at the durations $e$ and 1 against (3), and it requires `InvalidObservation` for a duration of 0 or −2 and `InvalidParameters` for a scale of 0 or −1, including when the duration is also invalid. The second requires `fixation` to return $\log 3/4$ and $\log 1/4$ for the two outcomes. The third passes four values in two segments to `spillover` and expects a lag matrix in which no lag crosses the segment boundary.

The fourth checks that `new_reader` with a deviation of zero returns the logistic function of the means 0, $\log 3$, and −2. The fifth evaluates `new_reader` at a deviation of 1.25 and the means −2, 0, and 3, and compares the result with values of the nine-node rule in (2) that are pinned in the test, to within $10^{-12}$. The sixth requires `InvalidParameters` when a center is positive infinity, negative infinity, or NaN.

The [benchmark checks](../../../checks/test_behavior_benchmark.py) run all four programs through the driver and compare `spillover` with a hand-computed lag matrix and `new_reader` with a NumPy nine-node rule at the same means and deviation as the fifth test. They also require the driver to raise an error for each refusal of `duration`, so a refused score cannot enter an average. `reading.links` tests the definitions `lagged` and `reader_probabilities` themselves.

```qvr
define duration_example() : Bool !{} =
    let values <- Duration.observed_lognormal[1]([2.718281828459045], [0.0], 2.0)
    return abs(values[0] + 2.737085713764618) < 1e-12

define fixation_example() : Bool !{} =
    let values <- Choice.bernoulli_logit[2]([true, false], [1.0986122886681098, 1.0986122886681098])
    return abs(values[0] + 0.2876820724517809) < 1e-12 && abs(values[1] + 1.3862943611198906) < 1e-12

test "the duration score is a density over seconds" [numbers=float64] =
    expect duration_example()

test "the fixation score is the log mass of the observed outcome" [numbers=float64] =
    expect fixation_example()

define checked_duration_example() : Bool !{} =
    let values <- duration_scores[2]([2.718281828459045, 1.0], [0.0, 0.0], 2.0)
    let z = 1.0 / 2.0
    let expected_first = -0.9189385332046727 - log(2.0) - 0.5 * z * z - 1.0
    let expected_second = -0.9189385332046727 - log(2.0)
    case values
        D.Ok(scores) =>
            return abs(scores[0] - expected_first) < 1e-12 && abs(scores[1] - expected_second) < 1e-12
        D.Err(_) =>
            return false

define fixation_masses() : Real[Fin 2] !{} =
    return [log(0.75), log(0.25)]

define lag_example() : Bool !{} =
    let design <- three_lags[4]([2.0, 3.0, 5.0, 7.0], [0, 0, 1, 1])
    let expected = [[2.0, 0.0, 0.0], [3.0, 2.0, 0.0], [5.0, 0.0, 0.0], [7.0, 5.0, 0.0]]
    return max(max(abs(design - expected))) == 0.0

define logistic_means() : Real[Fin 3] !{} =
    return [1.0 / (1.0 + exp(-0.0)), 1.0 / (1.0 + exp(-1.0986122886681098)), 1.0 / (1.0 + exp(2.0))]

test "a duration score is defined only for positive durations and a positive scale" [numbers=float64] =
    expect checked_duration_example()
    expect duration(y=[1.0, 0.0], center=[0.0, 0.0], scale=1.0) == D.Err(O.InvalidObservation)
    expect duration(y=[1.0, -2.0], center=[0.0, 0.0], scale=1.0) == D.Err(O.InvalidObservation)
    expect duration(y=[1.0], center=[0.0], scale=0.0) == D.Err(O.InvalidParameters)
    expect duration(y=[1.0], center=[0.0], scale=-1.0) == D.Err(O.InvalidParameters)
    expect duration(y=[-1.0], center=[0.0], scale=-1.0) == D.Err(O.InvalidParameters)

test "the exported fixation program returns one log mass per outcome" [numbers=float64] =
    expect fixation(y=[true, false], center=[1.0986122886681098, 1.0986122886681098]) == fixation_masses() within 1e-12

test "spillover lags stay within a segment" [numbers=float64] =
    expect lag_example()
    expect spillover(values=[2.0, 3.0, 5.0, 7.0], segment=[0, 0, 1, 1]) == [[2.0, 0.0, 0.0], [3.0, 2.0, 0.0], [5.0, 0.0, 0.0], [7.0, 5.0, 0.0]] within 1e-12

test "a reader deviation of zero leaves the logistic probability unchanged" [numbers=float64] =
    expect new_reader(means=[0.0, 1.0986122886681098, -2.0], deviation=0.0) == logistic_means() within 1e-12

test "a nonzero reader deviation averages the logistic over nine Gauss-Hermite nodes" [numbers=float64] =
    expect new_reader(means=[-2.0, 0.0, 3.0], deviation=1.25) == [0.17233344825943364, 0.5, 0.91811493129005517] within 1e-12

define nonfinite_centers() : Bool !{} =
    let inf <- M.inf()
    let nan <- M.nan()
    let high <- duration_scores[2]([1.0, 2.0], [0.0, inf], 1.0)
    let low <- duration_scores[2]([1.0, 2.0], [-inf, 0.0], 1.0)
    let undefined <- duration_scores[2]([1.0, 2.0], [nan, 0.0], 1.0)
    let first <- invalid_parameters(high)
    let second <- invalid_parameters(low)
    let third <- invalid_parameters(undefined)
    return first && second && third

define invalid_parameters(result : D.Result[O.Problem, Real[Fin 2]]) : Bool !{} =
    case result
        D.Err(problem) =>
            return problem == O.InvalidParameters
        D.Ok(_) =>
            return false

test "a duration score refuses a center that is not finite" [numbers=float64] =
    expect nonfinite_centers()
```

The [benchmark guide](../behavioral.qvr.md#fit-and-assess) gives the estimator of $\beta$, $\hat\sigma^2$, and $\hat\tau^2$ and the folds over which these scores are averaged. The [pilot likelihoods](../shared/recording_models.qvr.md) score fits to a single reader, which need no integral over readers.
