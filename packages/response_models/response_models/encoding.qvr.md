# Kernels and observation times

To predict the value at an acquisition time, we evaluate the kernel at the elapsed time since each word onset and weight that value by the onset's amplitude. A measure held over an interval contributes at every point during that interval. We compute that contribution from the difference between two values of the kernel's antiderivative.

The triangular kernel has finite support. The double-gamma hemodynamic response function (HRF) defines the lag in seconds and includes an undershoot. When a model predicts activity at several sources, a projection matrix specifies which linear combination of their values enters each observed channel.

```qvr
import response_models as R
import std.data as D
import std.math as Math
import timecourse as T

export family Kernel : Type = Real -> Real !{}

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

# A common linear observation operator for EEG/MEG sources or regional signals.
export define project[sources : Nat, channels : Nat](
    weights : Real[Fin channels, Fin sources], signal : Real[Fin sources],
) : Real[Fin channels] !{} =
    return map(weights, row -> fold(row * signal, 0.0, sum -> entry -> sum + entry))
```

## Tests

We compare the contribution of one impulse with that of one interval at three observation times. The remaining tests check a two-source projection with known coefficients and evaluate the HRF before the event, near the positive peak, and during the undershoot.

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
