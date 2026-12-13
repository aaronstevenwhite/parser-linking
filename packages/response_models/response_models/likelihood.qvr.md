# Likelihoods for behavioral and neural responses

In a duration task, the trial may end while the participant is still reading. The likelihood of such a trial is the probability that its duration exceeds the deadline. A fixation outcome uses a categorical likelihood whose support comes from the positions offered on that trial. For a regularly sampled recording, we can model residual correlation using an autoregression of order one. If a sample is absent, we propagate the residual distribution through its time step.

When the parser has several analyses of a stimulus, each analysis specifies an entire recording's conditional likelihood. We weight those likelihoods by the corresponding analysis probabilities, so a single analysis accounts for all samples in a given recording.

The indexed scoring functions return one score per observation. Pass strictly positive finite durations and a strictly positive finite log-scale standard deviation to `observed_lognormal`, with finite log-duration centers. Pass Boolean outcomes and finite logits to `bernoulli_logit`. The duration score includes the Jacobian for the original measurement scale. The Bernoulli score computes the log probability of the observed outcome using `exp(-abs(logit))` to avoid overflow.

```qvr
import response_models as R
import std.data as D
import std.math as Math
import timecourse as T

export family Duration : Type
    constructor Time : Real -> Duration
    constructor AtLeast : Real -> Duration
    constructor Missing : Duration

define normal(value : Real, mean : Real, sd : Real) : Real !{} =
    let z = (value - mean) / sd
    return -0.9189385332046727 - log(sd) - 0.5 * z * z

define positive_sd(sd : Real) : Bool !{} =
    let valid <- T.finite(sd)
    return valid && sd > 0.0

export define lognormal(
    response : Duration, log_mean : Real, log_sd : Real,
) : D.Result[R.Problem, Real] !{} =
    let valid_mean <- T.finite(log_mean)
    let valid_sd <- positive_sd(log_sd)
    if valid_mean && valid_sd then
        case response
            Missing =>
                return D.Ok(0.0)
            Time(value) =>
                let valid <- positive_sd(value)
                if valid then
                    let log_time = log(value)
                    let density <- normal(log_time, log_mean, log_sd)
                    return D.Ok(density - log_time)
                else
                    return D.Err(R.InvalidObservation)
            AtLeast(value) =>
                let valid <- positive_sd(value)
                if valid then
                    return D.Ok(log_ndtr((log_mean - log(value)) / log_sd))
                else
                    return D.Err(R.InvalidObservation)
    else
        return D.Err(R.InvalidParameters)


export define observed_lognormal[n : Nat](
    y : Real[Fin n], center : Real[Fin n], scale : Real,
) : Real[Fin n] !{} =
    let log_time = log(y)
    let z = (log_time - center) / scale
    return -0.9189385332046727 - log(scale) - 0.5 * z * z - log_time

export define bernoulli_logit[n : Nat](
    y : Bool[Fin n], center : Real[Fin n],
) : Real[Fin n] !{} =
    let signed = select(y, 0.0 - center, center)
    let positive = select(signed > 0.0, signed, 0.0)
    return 0.0 - positive - log1p(exp(0.0 - abs(signed)))

# Vector form for observed samples. The predecessor of a segment's first
# element can name that element itself. Supply a positive innovation scale
# and a coefficient strictly within (-1, 1).
export define gaussian_ar1_log_scores[n : Nat](
    response : Real[Fin n], mean : Real[Fin n],
    predecessor : Real[Fin n], first : Bool[Fin n], innovation_sd : Real, rho : Real,
) : Real[Fin n] !{} =
    let residual = response - mean
    let initial = sqrt(1.0 - rho * rho)
    let delta = residual - rho * residual[int(predecessor)]
    let innovation = select(first, initial * residual, delta)
    let z = innovation / innovation_sd
    return -0.9189385332046727 - log(innovation_sd) - 0.5 * z * z + select(first, log(initial), 0.0)

export record GaussianRow {mean : Real, value : D.Option[Real]}

# Regularly sampled residuals. Start each run separately. A missing row advances
# the process and integrates over that sample, retaining the later correlation.
export define gaussian_ar1(
    rows : D.List[GaussianRow], innovation_sd : Real, rho : Real,
) : D.Result[R.Problem, Real] !{} =
    let valid <- positive_sd(innovation_sd)
    if valid && abs(rho) < 1.0 then
        let innovation = innovation_sd * innovation_sd
        let stationary = innovation / (1.0 - rho * rho)
        let valid_variance <- positive_sd(stationary)
        if valid_variance && innovation > 0.0 then
            gaussian_steps(rows, innovation, rho, 0.0, stationary, 0.0)
        else
            return D.Err(R.InvalidParameters)
    else
        return D.Err(R.InvalidParameters)

define gaussian_steps(
    rows : D.List[GaussianRow], innovation : Real, rho : Real,
    predicted_residual : Real, variance : Real, total : Real,
) : D.Result[R.Problem, Real] !{} =
    case rows
        D.Nil =>
            return D.Ok(total)
        D.Cons(row, rest) =>
            case row.value
                D.None =>
                    gaussian_steps(rest, innovation, rho, rho * predicted_residual, innovation + rho * rho * variance, total)
                D.Some(value) =>
                    let valid_value <- T.finite(value)
                    let valid_mean <- T.finite(row.mean)
                    if valid_value && valid_mean then
                        let residual = value - row.mean
                        let density <- normal(residual, predicted_residual, sqrt(variance))
                        gaussian_steps(rest, innovation, rho, rho * residual, innovation, total + density)
                    else
                        return D.Err(R.InvalidObservation)

export define gaussian_iid(rows : D.List[GaussianRow], sd : Real) : D.Result[R.Problem, Real] !{} =
    gaussian_ar1(rows, sd, 0.0)

export record Alternative {log_weight : Real, log_likelihood : Real}

define log_term(value : Real) : Bool !{} =
    let bound <- Math.inf()
    return value < bound

define log_add(a : Real, b : Real) : Real !{} =
    let upper = max(a, b)
    let finite <- T.finite(upper)
    if finite then
        return upper + log1p(exp(min(a, b) - upper))
    else
        return upper

# Each row contains a coherent alternative's complete response log likelihood.
export define mixture(alternatives : D.List[Alternative]) : D.Result[R.Problem, Real] !{} =
    let zero <- Math.inf()
    mixture_terms(alternatives, -zero, -zero)

define mixture_terms(
    alternatives : D.List[Alternative], numerator : Real, denominator : Real,
) : D.Result[R.Problem, Real] !{} =
    case alternatives
        D.Nil =>
            let found <- T.finite(denominator)
            if found then
                return D.Ok(numerator - denominator)
            else
                return D.Err(R.NoAlternatives)
        D.Cons(alternative, tail) =>
            let valid_weight <- log_term(alternative.log_weight)
            let valid_likelihood <- log_term(alternative.log_likelihood)
            if valid_weight && valid_likelihood then
                let sum <- log_add(numerator, alternative.log_weight + alternative.log_likelihood)
                let mass <- log_add(denominator, alternative.log_weight)
                mixture_terms(tail, sum, mass)
            else
                return D.Err(R.InvalidParameters)

# Positions in logits index the offered targets. A stop action can be one of them.
export define fixation(
    logits : D.List[Real], selected : Int, duration : Duration, log_mean : Real, log_sd : Real,
) : D.Result[R.Problem, Real] !{} =
    let duration_score <- lognormal(duration, log_mean, log_sd)
    let chosen <- D.nth[Real](logits, selected)
    case (chosen, duration_score)
        (D.Some(weight), D.Ok(density)) =>
            let zero <- Math.inf()
            let normalization <- log_total(logits, -zero)
            case normalization
                D.Err(problem) =>
                    return D.Err(problem)
                D.Ok(total) =>
                    return D.Ok(weight - total + density)
        (_, D.Err(problem)) =>
            return D.Err(problem)
        (D.None, _) =>
            return D.Err(R.InvalidObservation)

define log_total(values : D.List[Real], total : Real) : D.Result[R.Problem, Real] !{} =
    case values
        D.Nil =>
            let found <- T.finite(total)
            if found then
                return D.Ok(total)
            else
                return D.Err(R.NoAlternatives)
        D.Cons(value, rest) =>
            let valid <- log_term(value)
            if valid then
                let sum <- log_add(total, value)
                log_total(rest, sum)
            else
                return D.Err(R.InvalidParameters)
```

## Tests

The duration fixture checks the likelihood at a censoring threshold, and the fixation fixture scores a choice from two offered positions. A separate test checks a two-trajectory mixture. In the autoregressive fixture, we compare the score of a series with an unobserved middle sample against a calculation that integrates over it.

The indexed duration fixture uses two measurements at their predicted log-scale centers, so the difference in log density comes from the measurement scale. The indexed Bernoulli fixture includes an even-odds observation and confident predictions on both sides of the observed outcome.

```qvr
define reading_and_gaze() : Bool !{} =
    let reading <- lognormal(AtLeast(1.0), 0.0, 0.4)
    let gaze <- fixation(D.Cons(0.0, D.Cons(0.0, D.Nil)), 1, Missing, 0.0, 0.4)
    case (reading, gaze)
        (D.Ok(duration), D.Ok(landing)) =>
            return abs(duration - log(0.5)) < 1e-12 && abs(landing - log(0.5)) < 1e-12
        _ =>
            return false

define pooled() : Bool !{} =
    let terms : D.List[Alternative] = D.Cons({log_weight = log(3.0), log_likelihood = log(0.2)}, D.Cons({log_weight = 0.0, log_likelihood = log(0.8)}, D.Nil))
    let result <- mixture(terms)
    case result
        D.Ok(value) =>
            return abs(exp(value) - 0.35) < 1e-12
        D.Err(_) =>
            return false

define ar_mask() : Bool !{} =
    let first : GaussianRow = {mean = 0.0, value = D.Some(2.0)}
    let missing : GaussianRow = {mean = 0.0, value = D.None}
    let last : GaussianRow = {mean = 0.0, value = D.Some(0.5)}
    let values = D.Cons(first, D.Cons(missing, D.Cons(last, D.Nil)))
    let result <- gaussian_ar1(values, 1.0, 0.5)
    let a <- normal(2.0, 0.0, sqrt(4.0 / 3.0))
    let b <- normal(0.5, 0.5, sqrt(1.25))
    case result
        D.Ok(value) =>
            return abs(value - a - b) < 1e-12
        D.Err(_) =>
            return false


define observed_lognormal_example() : Bool !{} =
    let values <- observed_lognormal[2]([1.0, 2.0], [0.0, 0.6931471805599453], 1.0)
    return abs(values[0] + 0.9189385332046727) < 1e-12 && abs(values[1] + 1.612085713764618) < 1e-12

define bernoulli_logit_example() : Bool !{} =
    let values <- bernoulli_logit[4]([true, false, true, false], [0.0, 800.0, -800.0, -800.0])
    return abs(values[0] + 0.6931471805599453) < 1e-12 && values[1] == -800.0 && values[2] == -800.0 && values[3] == 0.0

test "observed lognormal density includes the change of scale" [numbers=float64] =
    expect observed_lognormal_example()

test "Bernoulli logits use the observed outcome without overflow" [numbers=float64] =
    expect bernoulli_logit_example()

test "right censoring and a selected fixation have their own likelihoods" [numbers=float64] =
    expect reading_and_gaze()

test "mixture normalizes the weights on complete trajectories" [numbers=float64] =
    expect pooled()

define vector_ar_example() : Bool !{} =
    let values <- gaussian_ar1_log_scores[3](
        [0.0, 1.0, 1.0], [0.0, 0.0, 0.0], [0.0, 0.0, 2.0], [true, false, true], 1.0, 0.5,
    )
    return abs(values[0] + 1.062779569430563) < 1e-12 && abs(values[1] + 1.4189385332046727) < 1e-12 && abs(values[2] + 1.437779569430563) < 1e-12

test "vector AR scores reset their stationary term at each segment" [numbers=float64] =
    expect vector_ar_example()

test "a missing sample is marginalized during AR propagation" [numbers=float64] =
    expect ar_mask()
```
