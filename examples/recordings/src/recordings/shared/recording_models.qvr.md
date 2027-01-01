---
title: "Likelihoods for the worked recordings"
description: "One linear predictor with log-normal, Bernoulli and Gaussian likelihoods, plus triangular and double-gamma lag kernels, for the single-recording pilot fits."
---

The single-recording pilots compare, for every recording, the density that a model with parser measures assigns to held-out observations with the density that a model without them assigns. The recordings differ in kind: a reading duration refers to one word, whereas a sample of an EEG, MEG, or fMRI signal can reflect the delayed contributions of several words. This module defines the form of the comparison that the pilots share. It defines one linear predictor, three likelihoods over it (for durations, first-pass fixations, and sampled amplitudes), and the lag kernels that turn word-level measures into predictors of a sampled signal.

The [pilot fitter](../../../benchmarks/shared/fit_recording.py) estimates the coefficients and calls the exported programs to score the held-out observations. The sections below define the likelihoods, then the estimation and the held-out comparison that the fitter carries out, then the lag kernels, and then the tests.

## One linear predictor, three likelihoods

Each analysis has a design matrix $X\in\mathbb R^{n\times p}$ whose rows are observations and whose columns are predictors. With weights $w\in\mathbb R^{p}$ and intercept $\alpha$, the *linear predictor* of observation $i$ is

$$
\eta_i=\alpha+\sum_{j=1}^{p}X_{ij}\,w_j. \tag{1}
$$

The three likelihoods differ in the parameter that $\eta_i$ supplies. For a positive duration $y_i$ in seconds, $\eta_i$ is the mean of $\log y_i$, and the observation is [log-normal](https://en.wikipedia.org/wiki/Log-normal_distribution) with log-scale standard deviation $\sigma$:

$$
\log p(y_i)=-\tfrac12\log2\pi-\log\sigma-\frac{(\log y_i-\eta_i)^2}{2\sigma^2}-\log y_i. \tag{2}
$$

For a first-pass fixation outcome $y_i\in\{0,1\}$, $\eta_i$ is the log odds of a fixation, so that $\log p(y_i)=y_i\eta_i-\log(1+e^{\eta_i})$. For a sampled amplitude, $\eta_i$ is the conditional mean of the standardized signal $\tilde y_i=(y_i-c)/u$, where $c$ and $u$ are the mean and standard deviation of the training samples, and

$$
\log p(y_i)=-\tfrac12\log2\pi-\log\sigma-\frac{(\tilde y_i-\eta_i)^2}{2\sigma^2}-\log u. \tag{3}
$$

The module defines the linear predictor in (1) as `location` and exports the three programs `duration`, `fixation`, and `amplitude`. Each program takes a design matrix `x` of $n$ rows and $p$ columns, $n$ observations `y`, $p$ weights, and an intercept, and `duration` and `amplitude` also take the scale $\sigma$.

Each conditions on `y` under its likelihood, so that the log joint density of a run of the program is the sum of $\log p(y_i)$ over its rows, and each returns the centers $\eta$. The type checker establishes that the row count of `x` equals the length of `y` and that its column count equals the length of `weights`, and that `fixation` receives Boolean outcomes. It does not establish that a duration or a scale is positive.

The fitter rejects a nonpositive duration and a nonpositive or nonfinite residual scale before it calls a program.

The `amplitude` program evaluates the normal density of $\tilde y_i$, so its log joint density omits the term $-\log u$ of (3). The fitter subtracts $\log u$ per held-out sample afterward, which is the change of variables that makes (3) a density over the recorded units. The fitter also compares the centers that each program returns with its own linear predictions, to an absolute and a relative tolerance of $10^{-8}$, before it accepts a score.

The following block defines `location` and the three programs. It opens with `canonical_double_gamma`, which evaluates the one component of `GammaDifference` in `fmri.response` at the parameters of the hemodynamic kernel defined [below](#lag-kernels).

```qvr
import convolution as Convolution
import fmri.response as Hemodynamic
import std.weights as W

define canonical_double_gamma(lag : Real) : Real !{} =
    let parameters : Hemodynamic.GammaDifference.Parameters = {peak_delay = 6.0, undershoot_delay = 16.0, peak_dispersion = 1.0, undershoot_dispersion = 1.0, ratio = 6.0, onset = 0.0}
    let response <- Hemodynamic.GammaDifference.values(parameters, lag)
    return sum(response)

object Inputs : FinSet 1
object Output : Real 1

define location[n : Nat, p : Nat](
    x : Real[Fin n, Fin p], weights : Real[Fin p], intercept : Real,
) : Real[Fin n] !{} =
    return map(x, row -> fold(row * weights, intercept, sum -> value -> sum + value))

program duration[n : Nat, p : Nat](
    x : Real[Fin n, Fin p], y : Real[Fin n],
    weights : Real[Fin p], intercept : Real, scale : Real,
) : Inputs -> Output
    let center <- location(x, weights, intercept)
    observe y <- LogNormal(loc=center, scale=scale)
    return center

program fixation[n : Nat, p : Nat](
    x : Real[Fin n, Fin p], y : Bool[Fin n],
    weights : Real[Fin p], intercept : Real,
) : Inputs -> Output
    let center <- location(x, weights, intercept)
    observe y <- Bernoulli(logits=center)
    return center

program amplitude[n : Nat, p : Nat](
    x : Real[Fin n, Fin p], y : Real[Fin n],
    weights : Real[Fin p], intercept : Real, scale : Real,
) : Inputs -> Output
    let center <- location(x, weights, intercept)
    observe y <- Normal(loc=center, scale=scale)
    return center

export duration
export fixation
export amplitude
```

## Estimation and the held-out comparison

The fitter in Python carries out the estimation, and the programs enter only when the held-out observations are scored.

The fitter orders the $n$ observations of a run by word position or by sample time and reserves the last $h=\max(1,\operatorname{round}(0.2\,n))$ of them, where the fraction is the `--holdout` option. The remaining observations form the training portion $T$. Every column of $X$ is centered and scaled by its mean and standard deviation over $T$, and a column that is constant on $T$ is set to zero.

For durations and amplitudes, the coefficients minimize a [ridge](https://en.wikipedia.org/wiki/Ridge_regression) criterion ([Hoerl & Kennard, 1970](https://doi.org/10.1080/00401706.1970.10488634)) with response $r_i=\log y_i$ or $r_i=\tilde y_i$ and an unpenalized intercept:

$$
(\hat\alpha,\hat w)=\arg\min_{\alpha,w}\ \sum_{i\in T}\big(r_i-\alpha-x_i^\top w\big)^2+\lambda\lVert w\rVert^2. \tag{4}
$$

The penalty $\lambda$ is the `--penalty` option and defaults to 10. The scale is the root mean squared training residual, $\hat\sigma^2=|T|^{-1}\sum_{i\in T}(r_i-\hat\alpha-x_i^\top\hat w)^2$. For fixations, the fitter numerically minimizes the penalized negative log likelihood $\sum_{i\in T}\big[\log(1+e^{\eta_i})-y_i\eta_i\big]+\tfrac{\lambda}{2}\lVert w\rVert^2$, again with an unpenalized intercept, and it requires both outcomes to occur in $T$.

Let $H$ be the held-out observations. Each model receives the *mean held-out log density*

$$
\bar\ell=\frac{1}{|H|}\sum_{i\in H}\log p(y_i\mid\hat\alpha,\hat w,\hat\sigma), \tag{5}
$$

in nats per observation. The fitter computes (5) once for the baseline columns and once for the baseline plus the Merge and Move counts, and it reports $\Delta=\bar\ell_{\mathrm{parser}}-\bar\ell_{\mathrm{base}}$. A positive $\Delta$ favors the parser model on the held-out portion of that run.

Both models share the split, the standardization rule, and $\lambda$, so $\Delta$ reflects the two added predictors and the coefficients re-estimated alongside them.

## Lag kernels

A sampled signal does not respond to a word at one instant. We thus follow the temporal response function approach ([Crosse et al., 2016](https://doi.org/10.3389/fnhum.2016.00604)), in which each predictor acts through a kernel of the lag $u=t-\tau$ between a sample time $t$ and the anchor $\tau$ of a word, both in seconds on the recording clock. For EEG and MEG, the kernel is a weighted sum of seven triangular basis functions. With $\Lambda(v)=\max\{0,\min(v/0.1,\ (0.2-v)/0.1)\}$,

$$
b_k(u)=\Lambda(u-d_k),\qquad d_k\in\{0,0.1,\dots,0.6\}, \tag{6}
$$

so that $b_k$ peaks at $d_k+0.1$ seconds, between 0.1 and 0.7 seconds after the anchor. Adjacent triangles overlap by half, and $\sum_k b_k(u)=1$ for $0.1\le u\le 0.7$. A coefficient vector over the seven functions thus describes a piecewise linear response on that range.

Suppose word $v$ has amplitude $a_{vj}$ on predictor $j$ and anchor $\tau_{vj}$. The design entry for sample $t$, predictor $j$, and basis function $k$ is the [convolution](https://en.wikipedia.org/wiki/Convolution) of the kernel with the train of anchored amplitudes, evaluated at $t$:

$$
X_{t,(j,k)}=\sum_{v:\ 0\le t-\tau_{vj}\le 0.8} a_{vj}\,b_k(t-\tau_{vj}). \tag{7}
$$

The anchor depends on the predictor. A unit impulse marks each word onset, whereas the word-length predictor $\log(1+\text{length in characters})$, spoken duration, the parser failure and truncation indicators, and the Merge and Move counts are anchored at the word offset, because the parser has received the whole word only then. With seven predictors, (7) gives 49 columns for EEG and MEG.

For fMRI, each predictor has one column and the kernel is the double-gamma [hemodynamic response](https://en.wikipedia.org/wiki/Haemodynamic_response) function of [`fmri.response`](https://github.com/quivers-dev/timeseries/blob/v0.1.0/packages/fmri/src/fmri/response.qvr.md),

$$
h(u)=\frac{u^{5}e^{-u}}{5!}-\frac16\,\frac{u^{15}e^{-u}}{15!},\qquad u>0, \tag{8}
$$

a difference of gamma densities with shapes 6 and 16 whose integral is $1-\tfrac16$. The sum in (7) then runs over the anchors with $0\le t-\tau_{vj}\le 32$, which gives seven columns. The fitter tabulates (6) on $[0,0.8]$ and (8) on $[0,32]$ seconds in steps of 0.01 and reads each lag from the nearest table entry.

The following block exports the two programs that produce those tables. `triangle` takes $n$ lags, a peak, and an end, and returns the value at each lag of the triangle that rises linearly from zero at lag zero to one at `peak` and falls to zero at `end`. The fitter obtains $b_k$ by passing the shifted lags $u-d_k$ with `peak` 0.1 and `end` 0.2.

`triangle` does not validate its parameters, and its value is defined only for $0<\texttt{peak}<\texttt{end}$. `hemodynamic` takes $n$ lags and returns $h$ at each. Both programs are deterministic and condition on no observations.

```qvr
define triangle_grid[n : Nat](lags : Real[Fin n], peak : Real, end : Real) : Real[Fin n] !{} =
    traverse(lags, lag -> Convolution.triangle_value(peak, end, lag))

define hrf_grid[n : Nat](lags : Real[Fin n]) : Real[Fin n] !{} =
    traverse(lags, canonical_double_gamma)

program triangle[n : Nat](lags : Real[Fin n], peak : Real, end : Real) : Inputs -> Output
    let values <- triangle_grid(lags, peak, end)
    return values

program hemodynamic[n : Nat](lags : Real[Fin n]) : Inputs -> Output
    let values <- hrf_grid(lags)
    return values

export triangle
export hemodynamic
```

## Tests

The module has four tests, each to a tolerance of $10^{-12}$ in double precision. The first compares `location` with (1) evaluated by hand for two rows. The second compares the triangle with $\Lambda$ at six lags and checks that two adjacent basis functions sum to one at the lag midway between their peaks. The third checks that $h(0)=0$ and that (8) holds at the mode of its first gamma density, $u=5$, where $h(5)\approx0.175441$.

These three tests cover the tabulated points only. The identity $\sum_k b_k(u)=1$ on the whole range and the integral of $h$ follow from (6) and (8) and are not tested.

The fourth test compares the log joint density of each program with its closed form. It runs `duration`, `fixation`, and `amplitude` on two rows under the handler `weigh` of `std.weights`, which returns the score that a program accumulates, and it requires the centers 0.75 and 1.25 from all three. The scores must equal the sum over the two rows of (2), of the Bernoulli log mass at those log odds, and of (3) without the term $-\log u$. The duration and amplitude runs use the scales 2 and 1.5, so a program that ignored its scale would fail the comparison. The following block states the four tests.

```qvr
define location_example() : Bool !{} =
    let centers <- location[2, 2]([[1.0, 2.0], [3.0, 4.0]], [0.5, -1.0], 0.25)
    return abs(centers[0] + 1.25) < 1e-12 && abs(centers[1] + 2.25) < 1e-12

define triangle_example() : Bool !{} =
    let values <- triangle_grid[6]([0.0, 0.05, 0.1, 0.15, 0.2, 0.25], 0.1, 0.2)
    let expected = [0.0, 0.5, 1.0, 0.5, 0.0, 0.0]
    let overlap <- triangle_grid[2]([0.35 - 0.2, 0.35 - 0.3], 0.1, 0.2)
    return max(abs(values - expected)) < 1e-12 && abs(overlap[0] + overlap[1] - 1.0) < 1e-12

define hrf_example() : Bool !{} =
    let values <- hrf_grid[2]([0.0, 5.0])
    return values[0] == 0.0 && abs(values[1] - 0.17544116219546385) < 1e-12

test "the linear predictor adds the intercept to each weighted row" [numbers=float64] =
    expect location_example()

test "adjacent triangular basis functions sum to one between their peaks" [numbers=float64] =
    expect triangle_example()

test "the double-gamma kernel matches its closed form at five seconds" [numbers=float64] =
    expect hrf_example()

define duration_run() : Real[Fin 2] !{score} =
    duration[2, 1]([[1.0], [2.0]], [1.0, 2.718281828459045], [0.5], 0.25, 2.0)

define fixation_run() : Real[Fin 2] !{score} =
    fixation[2, 1]([[1.0], [2.0]], [true, false], [0.5], 0.25)

define amplitude_run() : Real[Fin 2] !{score} =
    amplitude[2, 1]([[1.0], [2.0]], [0.0, 1.0], [0.5], 0.25, 1.5)

define duration_weighed() : Real[Fin 2] * LogWeight !{} =
    handle score with W.weigh in
        duration_run()

define fixation_weighed() : Real[Fin 2] * LogWeight !{} =
    handle score with W.weigh in
        fixation_run()

define amplitude_weighed() : Real[Fin 2] * LogWeight !{} =
    handle score with W.weigh in
        amplitude_run()

# The centers are 0.25 + 0.5 x, that is 0.75 and 1.25. The expected log
# densities are those of (2), the Bernoulli log mass with these log odds, and
# (3) without the change of units, summed over the two rows. The duration and
# amplitude runs use the scales 2 and 1.5, so a program that ignored its scale
# argument would score at least one of them wrongly.
define scores_match() : Bool !{} =
    let durations <- duration_weighed()
    let fixations <- fixation_weighed()
    let amplitudes <- amplitude_weighed()
    let (duration_centers, duration_score) = durations
    let (fixation_centers, fixation_score) = fixations
    let (amplitude_centers, amplitude_score) = amplitudes
    let centers = [0.75, 1.25]
    let same_centers = max(abs(duration_centers - centers)) < 1e-12 && max(abs(fixation_centers - centers)) < 1e-12 && max(abs(amplitude_centers - centers)) < 1e-12
    let duration_ok = abs(weight_value(duration_score) + 4.302296427529236) < 1e-12
    let fixation_ok = abs(weight_value(fixation_score) + 1.8888000874602728) < 1e-12
    let amplitude_ok = abs(weight_value(amplitude_score) + 2.787696171514563) < 1e-12
    return same_centers && duration_ok && fixation_ok && amplitude_ok

test "each program scores its rows by the closed-form log density" [numbers=float64] =
    expect scores_match()
```

The [recording checks](../../../checks/test_recording_models.py) fit each likelihood on synthetic data. In each fit, the fitter compares the centers returned by the program with its own predictions, and the check requires a finite held-out score. The check also evaluates (2) for durations, the Bernoulli log mass for fixations, and (3) for amplitudes in NumPy, from the reported intercept, the reported coefficients, and the root mean squared training residual, and it requires the fitter's mean held-out log density to agree with that value to a relative tolerance of $10^{-10}$.

The checks also cover the anchoring in (7): for a word with onset at 0 seconds and offset at 0.3 seconds, the sample at 0.1 seconds receives only the onset impulse in the earliest lag column, and the sample at 0.4 seconds receives the parser measure there.

The pooled analyses replace these single-channel likelihoods with reader intercepts ([behavioral scores](../behavioral/behavior_scores.qvr.md)) and with source and vascular models ([neural models](../neural/neural_models.qvr.md)). The [recording guide](../../recordings.qvr.md#inspect-a-pilot-fit) describes the files that a pilot fit writes.

## References

- Crosse, M. J., Di Liberto, G. M., Bednar, A., & Lalor, E. C. (2016). The multivariate temporal response function (mTRF) toolbox: A MATLAB toolbox for relating neural signals to continuous stimuli. *Frontiers in Human Neuroscience*, 10, 604. [doi:10.3389/fnhum.2016.00604](https://doi.org/10.3389/fnhum.2016.00604)
- Hoerl, A. E., & Kennard, R. W. (1970). Ridge regression: Biased estimation for nonorthogonal problems. *Technometrics*, 12(1), 55–67. [doi:10.1080/00401706.1970.10488634](https://doi.org/10.1080/00401706.1970.10488634)
