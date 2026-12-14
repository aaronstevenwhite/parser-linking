# Kernels and observation times

A parser measure is attached to a word, but a recording rarely responds to a word at a single instant. A blood oxygenation level dependent (BOLD) signal rises for several seconds after the event that elicits it, and an electrophysiological response to a word unfolds over hundreds of milliseconds. A linking hypothesis for such a recording must thus say how much of each word's measure reaches each acquisition time. Under the assumption that responses to separate words add ([Boynton et al., 1996](https://doi.org/10.1523/JNEUROSCI.16-13-04207.1996)), this is a [convolution](https://en.wikipedia.org/wiki/Convolution) of the measure with a function of elapsed time, evaluated only at the times the recording was sampled.

This module provides that evaluation. We define (i) the *lag kernel*, a function from elapsed time to a weight, with a triangular kernel and a double-gamma hemodynamic response function (HRF) as instances; (ii) the *point encoding*, which sums a kernel over a train of timed events; (iii) the *interval encoding*, which integrates a kernel over the span during which a value is held; and (iv) the *projection* of source values to observation channels by a mixing matrix. The streams and clocks that these operations consume are those of [`timecourse`](https://github.com/aaronstevenwhite/parser-linking/blob/main/packages/timecourse/timecourse.qvr.md).

## Lag kernels

A lag kernel is a function $h : \mathbb{R} \to \mathbb{R}$ whose argument is the *lag* $\ell = t - \tau$ between an acquisition time $t$ and an event time $\tau$, both read on the same clock. It is the [impulse response](https://en.wikipedia.org/wiki/Impulse_response) of the linking hypothesis: the predicted series for a single event of unit amplitude at time zero. We call a kernel *causal* when $h(\ell) = 0$ for every $\ell \le 0$, so that an event contributes nothing to acquisitions at or before its own time. Both kernels defined here are causal, though the encodings below do not enforce causality, since a caller may want a kernel that reaches backward in time, for instance to model anticipation.

```qvr
import response_models as R
import std.data as D
import std.math as Math
import timecourse as T

export family Kernel : Type = Real -> Real !{}
```

### The triangular kernel

The triangular kernel rises linearly from zero at lag zero to one at lag $p$ and falls linearly back to zero at lag $e$, for $0 < p < e$:

$$h_{p,e}(\ell) = \max\left(0,\ \min\left(\frac{\ell}{p},\ \frac{e - \ell}{e - p}\right)\right). \tag{1}$$

It has unit height, not unit area: its integral is $e / 2$. A coefficient fit to a triangular encoding is thus the predicted response at the peak lag, in the units of the recording per unit of the measure. `triangle` checks that both parameters are finite and satisfy $0 < p < e$ and returns the kernel as a closure. `triangle_value` computes (1) directly for a caller that has already checked the parameters.

```qvr
# Unit-height causal triangle. Both parameters are expressed in the signal's clock units.
export define triangle(peak : Real, end : Real) : D.Result[R.Problem, Kernel] !{} =
    let peak_ok <- T.finite(peak)
    let end_ok <- T.finite(end)
    if peak_ok && end_ok && peak > 0.0 && peak < end then
        return D.Ok(at_lag)
    else
        return D.Err(R.InvalidParameters)
where
    define at_lag(lag : Real) : Real !{} =
        triangle_value(peak, end, lag)

# Use after validating 0 < peak < end. This form can be specialized inside a program.
export define triangle_value(peak : Real, end : Real, lag : Real) : Real !{} =
    return max(0.0, min(lag / peak, (end - lag) / (end - peak)))
```

### The double-gamma hemodynamic response function

For BOLD recordings, a difference of two [gamma densities](https://en.wikipedia.org/wiki/Gamma_distribution) is a common parametric form for the [hemodynamic response](https://en.wikipedia.org/wiki/Haemodynamic_response) ([Glover, 1999](https://doi.org/10.1006/nimg.1998.0419)): the first density models the positive response and the second, scaled down and delayed, models the undershoot that follows it. `double_gamma` fixes the shapes at 6 and 16, both scales at one second, and the ratio of the two terms at 6. Writing $\ell$ for the lag in seconds,

$$h(\ell) = \frac{\ell^{5} e^{-\ell}}{5!} - \frac{1}{6} \cdot \frac{\ell^{15} e^{-\ell}}{15!} \quad \text{for } \ell > 0, \qquad h(\ell) = 0 \quad \text{for } \ell \le 0. \tag{2}$$

The code evaluates each term in log space, as $\exp(5 \log \ell - \ell - \log 5!)$ and $\exp(15 \log \ell - \ell - \log 15!)$ with $5! = 120$ and $15! = 1307674368000$, so that the large powers and factorials never appear as intermediate values.

We note three properties of (2). First, each gamma density integrates to one, and so the kernel integrates to $1 - 1/6 = 5/6$. Second, it attains its maximum near $\ell = 5.0$ seconds, where $h(5) \approx 0.1754$. Third, the two terms cancel where $\ell^{10} = 6 \cdot 15! / 5!$, that is at $\ell \approx 12.07$ seconds. The kernel is positive before this lag and negative after it, with its minimum near 15.7 seconds, and this negative lobe is the late undershoot.

These shapes, scales, and ratio are the default parameters of the canonical response in the SPM software ([`spm_hrf`](https://github.com/spm/spm/blob/main/spm_hrf.m)). The two functions differ in normalization: SPM samples the kernel on a grid and rescales the samples to sum to one, whereas `double_gamma` returns the value of (2) at any real lag without rescaling. An amplitude fit with one thus differs from an amplitude fit with the other by a constant factor that depends on the sampling grid.

A potential worry about a fixed kernel is that the hemodynamic response varies across regions and participants. While a response with free shape would accommodate that variation, it would also add parameters to every comparison between parser measures. The encodings below take the kernel as an argument, and so a study-specific response can replace (2) without any other change. A fixed kernel nonetheless cannot separate a misspecified response shape from a poor predictor.

```qvr
# Difference of gamma densities with shapes 6 and 16, unit scale, and an undershoot of 1/6.
# Its lag is in seconds. Fit an amplitude separately or pass a study-specific HRF.
export define double_gamma(lag : Real) : Real !{} =
    if lag > 0.0 then
        let ln = log(lag)
        let peak = exp(5.0 * ln - lag - log(120.0))
        let undershoot = exp(15.0 * ln - lag - log(1307674368000.0))
        return peak - undershoot / 6.0
    else
        return 0.0
```

## Event trains

A stream with point support is a finite list of events, each with a time $\tau_i$ and a real value $x_i$. For a kernel $h$ and acquisition times $t_1, \ldots, t_n$, the point encoding is the series

$$\hat{y}(t_k) = \sum_{i} x_i \, h(t_k - \tau_i), \qquad k = 1, \ldots, n. \tag{3}$$

This is the convolution of $h$ with the train of weighted impulses $\sum_i x_i \, \delta(\tau - \tau_i)$, sampled at the acquisition times. The sum ranges over every event in the stream, including events later than $t_k$: for a causal kernel those terms vanish, and for any other kernel they contribute.

The encoding is linear in the values. A regression coefficient $\beta$ on the encoded series is thus equivalent to scaling every event, $\beta \, \hat{y}(t_k) = \sum_i \beta x_i \, h(t_k - \tau_i)$, and the encodings of two measures on the same events add. This linearity is what allows a model to encode each parser measure once and fit its coefficient afterward.

`points` computes (3) after three checks: (i) the stream's clock is the clock on which the acquisition times are expressed; (ii) the stream is valid in the sense of [`timecourse`](https://github.com/aaronstevenwhite/parser-linking/blob/main/packages/timecourse/timecourse.qvr.md); and (iii) every acquisition time is finite. A failure of any of the three is reported as a `ClockProblem`, carrying `WrongClock` for (i), the stream's own problem for (ii), and `InvalidTime` for (iii), since a lag computed across two clocks or from an undefined time has no meaning. A non-finite result is reported as `InvalidParameters`. `sample_points` computes the same sum without the checks, for use inside a model whose design has already been aligned.

```qvr
export define points[n : Nat](
    source : T.Stream[Real, T.Point], clock : T.Clock, times : Real[Fin n], kernel : Kernel,
) : D.Result[R.Problem, Real[Fin n]] !{} =
    let same <- T.same_clock(source.clock, clock)
    if same then
        let valid <- T.validate[Real, T.Point](source)
        case valid
            D.Err(problem) =>
                return D.Err(R.ClockProblem(problem))
            D.Ok(_) =>
                let valid_times <- finite_samples[n](times)
                if valid_times then
                    let values <- sample_points[n](source.entries, times, kernel)
                    check_values[n](values)
                else
                    return D.Err(R.ClockProblem(T.InvalidTime))
    else
        return D.Err(R.ClockProblem(T.WrongClock))

# Evaluate an already aligned design inside a model. Use points for the checked clock boundary.
export define sample_points[n : Nat](
    entries : D.List[T.Timed[Real](T.Point)], times : Real[Fin n], kernel : Kernel,
) : Real[Fin n] !{} =
    let values <- traverse(times, at -> point_at(entries, kernel, at, 0.0))
    return values

define finite_samples[n : Nat](values : Real[Fin n]) : Bool !{} =
    let bound <- Math.inf()
    return fold(values, true, valid -> value -> valid && -bound < value && value < bound)

define check_values[n : Nat](values : Real[Fin n]) : D.Result[R.Problem, Real[Fin n]] !{} =
    let valid <- finite_samples[n](values)
    if valid then
        return D.Ok(values)
    else
        return D.Err(R.InvalidParameters)

define point_at(entries : D.List[T.Timed[Real](T.Point)], kernel : Kernel, output : Real, total : Real) : Real !{} =
    case entries
        D.Nil =>
            return total
        D.Cons(T.Event(at, mark), rest) =>
            let value <- kernel(output - at)
            point_at(rest, kernel, output, total + mark.value * value)
```

## Held intervals

Some measures describe a state that persists, e.g. the number of items a parser holds in memory between one word and the next. A stream with interval support records such a measure as a list of half-open spans $[a_i, b_i)$, as in [`timecourse`](https://github.com/aaronstevenwhite/parser-linking/blob/main/packages/timecourse/timecourse.qvr.md), each with a value $x_i$. The interval encoding treats the value as present at every instant of its span:

$$\hat{y}(t_k) = \sum_{i} x_i \int_{a_i}^{b_i} h(t_k - s) \, ds. \tag{4}$$

No quadrature is needed to compute (4). Let $H(\ell) = \int_{-\infty}^{\ell} h(u) \, du$ be the [antiderivative](https://en.wikipedia.org/wiki/Antiderivative) of the kernel that vanishes at $-\infty$. Substituting $u = t_k - s$ gives

$$\hat{y}(t_k) = \sum_{i} x_i \left[ H(t_k - a_i) - H(t_k - b_i) \right]. \tag{5}$$

`intervals` computes (5), and so its last argument is the antiderivative $H$, not the kernel $h$. For instance, the unit box kernel on $[0, 1]$ has $H(\ell) = \min(1, \max(0, \ell))$, and the triangular kernel (1) has an antiderivative that rises from zero to $e / 2$.

Two consequences of (5) are useful as checks. First, a span that has not begun by $t_k$ contributes nothing when the kernel is causal, since both lags are then nonpositive. Second, a span that covers the kernel's whole support as seen from $t_k$ (that is, $t_k - b_i \le 0$ for a causal kernel, with $t_k - a_i$ at or beyond the end of the support) contributes $x_i$ times the kernel's total integral.

Passing $H$ makes the result exact, but the code cannot check that the function it receives is the antiderivative of the kernel the caller intends. A caller who passes $h$ itself obtains differences of kernel values, which is a different linking hypothesis. The same three checks apply as for `points`.

```qvr
# The primitive gives the integral of the kernel through its lag argument.
export define intervals[n : Nat](
    source : T.Stream[Real, T.Interval], clock : T.Clock, times : Real[Fin n], primitive : Kernel,
) : D.Result[R.Problem, Real[Fin n]] !{} =
    let same <- T.same_clock(source.clock, clock)
    if same then
        let valid <- T.validate[Real, T.Interval](source)
        case valid
            D.Err(problem) =>
                return D.Err(R.ClockProblem(problem))
            D.Ok(_) =>
                let valid_times <- finite_samples[n](times)
                if valid_times then
                    let values <- traverse(times, at -> interval_at(source.entries, primitive, at, 0.0))
                    check_values[n](values)
                else
                    return D.Err(R.ClockProblem(T.InvalidTime))
    else
        return D.Err(R.ClockProblem(T.WrongClock))

define interval_at(entries : D.List[T.Timed[Real](T.Interval)], primitive : Kernel, output : Real, total : Real) : Real !{} =
    case entries
        D.Nil =>
            return total
        D.Cons(T.Held(start, stop, mark), rest) =>
            let before <- primitive(output - start)
            let after <- primitive(output - stop)
            interval_at(rest, primitive, output, total + mark.value * (before - after))
```

## Projection to channels

A model may predict activity at several latent sources, e.g. cortical regions, when the instrument records a different set of channels. If each channel records a fixed linear combination of the sources, the prediction for the channels at one time is

$$y = W z, \qquad y_c = \sum_{s} W_{cs} \, z_s, \tag{6}$$

where $z \in \mathbb{R}^{S}$ holds the source values and $W \in \mathbb{R}^{C \times S}$ is the *mixing matrix*, with one row per channel. `project` computes (6) for one time point. For electroencephalography and magnetoencephalography, $W$ is a [lead field](https://doi.org/10.1109/79.962275), and the [electromagnetic observation model](electromagnetic.qvr.md) applies it to a whole series and adds the electrode reference. Note that the electromagnetic module stores its field with one row per source, the transpose of the layout used here.

```qvr
# A common linear observation operator for EEG/MEG sources or regional signals.
export define project[sources : Nat, channels : Nat](
    weights : Real[Fin channels, Fin sources], signal : Real[Fin sources],
) : Real[Fin channels] !{} =
    return map(weights, row -> fold(row * signal, 0.0, sum -> entry -> sum + entry))
```

## Tests

The first test places one event and one held span on the same clock and compares the two encodings at three acquisition times. The event has value 2 at time 1 and is encoded with $h_{0.5,1}$; by (3) it contributes $2 h(0.5) = 2$ at time 1.5 and nothing at times 0.5 and 2.25. The span has the same value on $[1, 2]$ and is encoded with the unit box; by (5) it contributes $2 (0.5 - 0) = 1$ at time 1.5 and $2 (1 - 0.25) = 1.5$ at time 2.25. The second test checks (6) on a two-source matrix, and the third checks the sign of (2) before the event, near the peak, and in the undershoot.

```qvr
define box_integral(lag : Real) : Real !{} =
    return min(1.0, max(0.0, lag))

define rendering() : Bool !{} =
    let clock : T.Clock = {run = "1", name = "recording", unit = "s"}
    let mark : T.Mark[Real] = {occurrence = "terminal", available = 1, value = 2.0}
    let impulse = D.Cons(T.Event[Real](1.0, mark), D.Nil)
    let held = D.Cons(T.Held[Real](1.0, 2.0, mark), D.Nil)
    let kernel <- triangle(0.5, 1.0)
    case kernel
        D.Err(_) =>
            return false
        D.Ok(response) =>
            let event <- points[3]({clock = clock, entries = impulse}, clock, [0.5, 1.5, 2.25], response)
            let load <- intervals[3]({clock = clock, entries = held}, clock, [0.5, 1.5, 2.25], box_integral)
            case (event, load)
                (D.Ok(a), D.Ok(b)) =>
                    return a[0] == 0.0 && a[1] == 2.0 && a[2] == 0.0 && b[0] == 0.0 && b[1] == 1.0 && b[2] == 1.5
                _ =>
                    return false

test "point mass and maintained load use distinct integrations" [numbers=float64] =
    expect rendering()

define projection_example() : Bool !{} =
    let observed <- project[2, 2]([[1.0, 0.0], [0.5, 2.0]], [4.0, 2.0])
    return observed[0] == 4.0 && observed[1] == 6.0

test "an observation channel can mix multiple latent sources" =
    expect projection_example()

test "the hemodynamic kernel is causal and has a late undershoot" [numbers=float64] =
    expect double_gamma(-1.0) == 0.0 within 0.0
    expect double_gamma(5.0) > 0.0
    expect double_gamma(16.0) < 0.0
```

The remaining tests check the stated formulas against hand-computed values. The triangular kernel is evaluated at its peak, at the midpoints of both slopes, and at and beyond the ends of its support. The double-gamma kernel is compared with the value of (2) at five seconds, and its sign is checked on either side of the zero crossing near 12.07 seconds. Two events of values 2 and 4 at times 1 and 1.25, encoded with $h_{0.5,1}$ and read at time 1.5, sum to $2 \cdot 1 + 4 \cdot 0.5 = 4$ by (3). For the last test, the antiderivative of $h_{0.5,1}$ is $\ell^2$ on $[0, 0.5]$ and $2\ell - \ell^2 - 0.5$ on $[0.5, 1]$. A span of value 2 on $[1, 2]$ thus contributes $2 \cdot 0.25 = 0.5$ at time 1.5, the kernel's whole integral times its value, $2 \cdot 0.5 = 1$, at time 2, and nothing at time 3.

```qvr
define triangle_shape() : Bool !{} =
    let peak <- triangle_value(0.5, 1.0, 0.5)
    let rising <- triangle_value(0.5, 1.0, 0.25)
    let falling <- triangle_value(0.5, 1.0, 0.75)
    let onset <- triangle_value(0.5, 1.0, 0.0)
    let offset <- triangle_value(0.5, 1.0, 1.0)
    let before <- triangle_value(0.5, 1.0, -1.0)
    let after <- triangle_value(0.5, 1.0, 2.0)
    return peak == 1.0 && rising == 0.5 && falling == 0.5 && onset == 0.0 && offset == 0.0 && before == 0.0 && after == 0.0

test "the triangular kernel has unit height at its peak and finite support" [numbers=float64] =
    expect triangle_shape()

define double_gamma_values() : Bool !{} =
    let peak <- double_gamma(5.0)
    let positive <- double_gamma(12.0)
    let negative <- double_gamma(12.1)
    return abs(peak - 0.17544116219546388) < 1e-12 && positive > 0.0 && negative < 0.0

test "the hemodynamic kernel matches its closed form and changes sign once the undershoot begins" [numbers=float64] =
    expect double_gamma_values()

define superposition() : Bool !{} =
    let first : T.Mark[Real] = {occurrence = "a", available = 1, value = 2.0}
    let second : T.Mark[Real] = {occurrence = "b", available = 2, value = 4.0}
    let events = D.Cons(T.Event[Real](1.0, first), D.Cons(T.Event[Real](1.25, second), D.Nil))
    let values <- sample_points[1](events, [1.5], lag -> triangle_value(0.5, 1.0, lag))
    return abs(values[0] - 4.0) < 1e-12

test "the contributions of two events add" [numbers=float64] =
    expect superposition()

define triangle_integral(lag : Real) : Real !{} =
    let inside = min(1.0, max(0.0, lag))
    if inside < 0.5 then
        return inside * inside
    else
        return 2.0 * inside - inside * inside - 0.5

define held_triangle() : Bool !{} =
    let clock : T.Clock = {run = "1", name = "recording", unit = "s"}
    let mark : T.Mark[Real] = {occurrence = "terminal", available = 1, value = 2.0}
    let held = D.Cons(T.Held[Real](1.0, 2.0, mark), D.Nil)
    let load <- intervals[3]({clock = clock, entries = held}, clock, [1.5, 2.0, 3.0], triangle_integral)
    case load
        D.Ok(values) =>
            return abs(values[0] - 0.5) < 1e-12 && abs(values[1] - 1.0) < 1e-12 && abs(values[2]) < 1e-12
        D.Err(_) =>
            return false

test "a held value integrates the kernel over its span" [numbers=float64] =
    expect held_triangle()
```

The [likelihoods](likelihood.qvr.md) score an observed series against a series predicted by these encodings. The [hemodynamic model](hemodynamics.qvr.md) derives a response to a unit impulse from vascular state equations, as an alternative to the fixed form (2). The [electromagnetic observation model](electromagnetic.qvr.md) extends the projection (6) to electrode references and magnetic channels.

## References

- Baillet, S., Mosher, J. C., & Leahy, R. M. (2001). Electromagnetic brain mapping. *IEEE Signal Processing Magazine*, 18(6), 14–30. [doi:10.1109/79.962275](https://doi.org/10.1109/79.962275)
- Boynton, G. M., Engel, S. A., Glover, G. H., & Heeger, D. J. (1996). Linear systems analysis of functional magnetic resonance imaging in human V1. *The Journal of Neuroscience*, 16(13), 4207–4221. [doi:10.1523/JNEUROSCI.16-13-04207.1996](https://doi.org/10.1523/JNEUROSCI.16-13-04207.1996)
- Glover, G. H. (1999). Deconvolution of impulse response in event-related BOLD fMRI. *NeuroImage*, 9(4), 416–429. [doi:10.1006/nimg.1998.0419](https://doi.org/10.1006/nimg.1998.0419)
