# Likelihoods for behavioral and neural responses

A linking hypothesis predicts a response, and a likelihood says how probable the observed response is given that prediction. The form of the likelihood depends on what was measured: a reading time is positive and right-skewed, and a trial may end before the reader does; a fixation is a choice among the positions available on that trial; and a neural recording is a real-valued series whose residuals are correlated from one sample to the next and in which some samples are missing. Each of these calls for its own density, and comparing parser measures on held-out data requires that each density be computed exactly, on the scale on which the response was measured.

This module provides those densities as log scores. We define (i) the [log-normal](https://en.wikipedia.org/wiki/Log-normal_distribution) score for an observed, [right-censored](https://en.wikipedia.org/wiki/Censoring_%28statistics%29), or missing duration; (ii) the [Bernoulli](https://en.wikipedia.org/wiki/Bernoulli_distribution) score for a binary outcome with a logit predictor; (iii) the Gaussian score for a series with independent or first-order [autoregressive](https://en.wikipedia.org/wiki/Autoregressive_model) residuals, with and without missing samples; (iv) the *mixture over analyses*, which combines the scores that several parses assign to one complete response; and (v) the score for a fixation as a choice among offered positions together with its duration. Throughout, $\phi$ and $\Phi$ are the standard normal density and distribution function, and

$$\log \mathcal{N}(x; m, s^2) = -\tfrac{1}{2} \log 2\pi - \log s - \frac{(x - m)^2}{2 s^2}, \tag{1}$$

with the constant $\tfrac{1}{2} \log 2\pi = 0.9189385332046727$ as it appears in the code.

## Durations

We model a duration $Y > 0$ as log-normal: $\log Y \sim \mathcal{N}(\mu, \sigma^2)$, where the *log-scale center* $\mu$ is the prediction and $\sigma > 0$ is the log-scale standard deviation. A trial yields one of three kinds of observation, and the type `Duration` has a constructor for each.

First, `Time(y)` is a duration observed to be $y$. Its score is the density of $Y$ at $y$, which is the normal density of $\log y$ times the Jacobian $1/y$ of the logarithm:

$$\log p(y \mid \mu, \sigma) = \log \mathcal{N}(\log y; \mu, \sigma^2) - \log y. \tag{2}$$

Second, `AtLeast(c)` is a duration known only to exceed $c$, for instance because the trial reached a deadline while the participant was still reading. Its score is the log of the [survival function](https://en.wikipedia.org/wiki/Survival_function) at $c$:

$$\log P(Y \ge c \mid \mu, \sigma) = \log \Phi\left( \frac{\mu - \log c}{\sigma} \right). \tag{3}$$

Third, `Missing` is a trial with no duration at all. Its score is zero, the log of a factor of one, and so the trial drops out of a summed log-likelihood.

The term $-\log y$ in (2) matters for model comparison. Without it the score is a density over log durations, and a log-normal model could not be compared with a model whose density is defined over durations in milliseconds. With it, every duration score in a comparison is a density on the measurement scale. A censored trial scored by (3) is a probability, not a density, and so it carries no Jacobian.

`lognormal` returns `InvalidParameters` unless $\mu$ is finite and $\sigma$ is positive and finite, and `InvalidObservation` unless the observed duration or the censoring threshold is positive and finite. `observed_lognormal` computes (2) for a vector of observed durations with a shared $\sigma$ and performs no checks: the caller passes strictly positive finite durations, finite centers, and a strictly positive finite scale.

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
```

## Binary outcomes

For a binary outcome $y$, e.g. whether a word was fixated or skipped, the prediction is a logit $\eta$ and the probability of a positive outcome is the [logistic function](https://en.wikipedia.org/wiki/Logistic_function) $\sigma(\eta) = 1 / (1 + e^{-\eta})$. Let $m = -\eta$ when $y$ is true and $m = \eta$ when it is false. Then

$$\log p(y \mid \eta) = -\log(1 + e^{m}) = -\max(m, 0) - \log\left(1 + e^{-\lvert m \rvert}\right). \tag{4}$$

`bernoulli_logit` computes the right-hand form of (4), which is equal to the left-hand form for every finite $m$ and never exponentiates a positive number. For a confident wrong prediction such as $\eta = 800$ with a false outcome, the left-hand form overflows, whereas the right-hand form returns $-800$. The function takes Boolean outcomes and finite logits and performs no checks.

```qvr
export define bernoulli_logit[n : Nat](
    y : Bool[Fin n], center : Real[Fin n],
) : Real[Fin n] !{} =
    let signed = select(y, 0.0 - center, center)
    let positive = select(signed > 0.0, signed, 0.0)
    return 0.0 - positive - log1p(exp(0.0 - abs(signed)))
```

## Gaussian series

Let $y_1, \ldots, y_T$ be the samples of one channel in one run, $\mu_1, \ldots, \mu_T$ the predicted series, and $r_t = y_t - \mu_t$ the residuals. If the residuals are independent with standard deviation $\sigma$, the log-likelihood is $\sum_t \log \mathcal{N}(y_t; \mu_t, \sigma^2)$. Residuals of neural recordings are rarely independent, though, and treating correlated samples as independent overstates how much evidence a recording provides. The simplest model of that correlation is autoregressive of order one,

$$r_t = \rho \, r_{t-1} + e_t, \qquad e_t \sim \mathcal{N}(0, \sigma^2), \qquad \lvert \rho \rvert < 1, \tag{5}$$

where $\sigma$ is the *innovation* standard deviation. Under (5) the residual process is [stationary](https://en.wikipedia.org/wiki/Stationary_process) with variance $\sigma^2 / (1 - \rho^2)$, and the log-likelihood of a run factors as

$$\log p(y_{1:T}) = \log \mathcal{N}\left(r_1; 0, \frac{\sigma^2}{1 - \rho^2}\right) + \sum_{t=2}^{T} \log \mathcal{N}(r_t; \rho \, r_{t-1}, \sigma^2). \tag{6}$$

The module computes (6) in two forms.

### Fully observed samples

`gaussian_ar1_log_scores` returns the $T$ terms of (6) as a vector, for use where every sample is observed and the series is stored as an array. A Boolean vector marks the first sample of each run, and an index vector gives each sample's predecessor. For a sample that is not first, the score is $\log \mathcal{N}(r_t - \rho \, r_{\mathrm{pred}(t)}; 0, \sigma^2)$. For a first sample, the code scales the residual by $\sqrt{1 - \rho^2}$ and adds the log of that factor:

$$\log \mathcal{N}\left(\sqrt{1 - \rho^2} \, r_1; 0, \sigma^2\right) + \tfrac{1}{2} \log(1 - \rho^2) = \log \mathcal{N}\left(r_1; 0, \frac{\sigma^2}{1 - \rho^2}\right). \tag{7}$$

This is the stationary term of (6) written so that both kinds of sample share one expression. Since the predecessor of a first sample is never used, it can be any valid index, including the sample's own. The function performs no checks: the caller supplies $\sigma > 0$ and $\lvert \rho \rvert < 1$.

```qvr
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
```

### Missing samples

A recording may lack samples, e.g. where an artifact was removed. Dropping a missing sample and treating its neighbors as adjacent would misstate their correlation, since two samples separated by a gap are less correlated than two adjacent ones. `gaussian_ar1` instead integrates over each missing residual. It carries the mean $m_t$ and variance $V_t$ of the predictive distribution of $r_t$ given the earlier observed samples, starting from the stationary distribution, $m_1 = 0$ and $V_1 = \sigma^2 / (1 - \rho^2)$. Each row then updates the pair:

$$\text{observed:} \quad \text{add } \log \mathcal{N}(r_t; m_t, V_t), \qquad m_{t+1} = \rho \, r_t, \qquad V_{t+1} = \sigma^2; \tag{8}$$

$$\text{missing:} \quad \text{add nothing}, \qquad m_{t+1} = \rho \, m_t, \qquad V_{t+1} = \sigma^2 + \rho^2 V_t. \tag{9}$$

This recursion is the [Kalman filter](https://en.wikipedia.org/wiki/Kalman_filter) for a scalar state that is observed without noise when it is observed at all. After an observed residual $r$ and $k$ missing samples, it gives the next sample the predictive mean $\rho^{k+1} r$ and variance $\sigma^2 \sum_{i=0}^{k} \rho^{2i}$, and so a long gap returns the process to its stationary distribution. With no missing rows, the sum of (8) is (6).

`gaussian_ar1` takes the samples of a single run as a list of rows, each a predicted mean with an optional value, and returns the summed log-likelihood. Each run is scored by a separate call, since the recursion starts from the stationary distribution. The function returns `InvalidParameters` unless $\sigma$ is positive and finite, $\lvert \rho \rvert < 1$, and the stationary variance is finite, and `InvalidObservation` when an observed value or its mean is not finite. `gaussian_iid` is the case $\rho = 0$, in which (8) and (9) reduce to the independent score and a missing row is skipped.

```qvr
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
```

## Mixtures over analyses

A parser may leave a stimulus with several analyses, each with a probability and each predicting a different response. Let $a$ range over the analyses, with $p(a)$ the probability of each and $p(y \mid a)$ the likelihood that the linking hypothesis assigns to the complete response $y$ under it. The marginal likelihood of the response is the [mixture](https://en.wikipedia.org/wiki/Mixture_model)

$$p(y) = \sum_{a} p(a) \, p(y \mid a). \tag{10}$$

`mixture` computes (10) in log space. Each `Alternative` holds a log weight $\omega_a$ and a log-likelihood $\ell_a = \log p(y \mid a)$. The weights need not be normalized, and so $p(a) = e^{\omega_a} / \sum_{a'} e^{\omega_{a'}}$ and

$$\log p(y) = \log \sum_{a} e^{\omega_a + \ell_a} - \log \sum_{a} e^{\omega_a}. \tag{11}$$

Both sums are accumulated with the pairwise [log-sum-exp](https://en.wikipedia.org/wiki/LogSumExp) $\log(e^{x} + e^{y}) = \max(x, y) + \log(1 + e^{\min(x, y) - \max(x, y)})$, starting from $-\infty$. A log weight or log-likelihood of $-\infty$ is permitted and removes its alternative from the corresponding sum. A value of $+\infty$ or a value that is not a number is reported as `InvalidParameters`, and a list whose total weight is zero, including the empty list, is reported as `NoAlternatives`.

### Why the mixture is taken over complete responses

For a series $y = (y_1, \ldots, y_T)$ whose samples are conditionally independent given the analysis, $\ell_a = \sum_t \log p(y_t \mid a)$, and (10) becomes

$$p(y) = \sum_{a} p(a) \prod_{t=1}^{T} p(y_t \mid a). \tag{12}$$

One might instead mix at every sample and multiply the results:

$$\tilde{p}(y) = \prod_{t=1}^{T} \sum_{a} p(a) \, p(y_t \mid a) = \sum_{a_1, \ldots, a_T} \prod_{t=1}^{T} p(a_t) \, p(y_t \mid a_t). \tag{13}$$

The expansion on the right of (13) shows what this *per-sample mixture* assumes: a separate analysis $a_t$ is drawn independently for every sample, and so the comprehender may hold one parse at one sample and another at the next. Under (12), a single analysis accounts for every sample of the response. The two are different models, and neither bounds the other. For two equally probable analyses and two samples, per-sample likelihoods of $(0.9, 0.1)$ under the first analysis and $(0.1, 0.9)$ under the second give $p(y) = 0.09$ and $\tilde{p}(y) = 0.25$, whereas likelihoods of $(0.9, 0.9)$ and $(0.1, 0.1)$ give $p(y) = 0.41$ and $\tilde{p}(y) = 0.25$. The per-sample mixture discards exactly the information that distinguishes these cases, namely which samples a single analysis explains together.

A potential worry is that (12) attributes one analysis to an entire response when a comprehender might reanalyze partway through. While that is a real limit of a fixed set of alternatives, it is a limit on what counts as an alternative and not on the mixture: an alternative can be any coherent trajectory, including one that switches analyses at a particular word, so long as its log-likelihood is that of the complete response. What (11) cannot express is uncertainty that is resolved independently at each sample, which is the model (13).

```qvr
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
```

## Fixation choices

In an eye-movement record, a fixation has a location and a duration. The location is a choice among the $K$ positions offered on that trial, which may include an action that ends the trial. Given logits $\eta_1, \ldots, \eta_K$ for the offered positions, the probability of the selected position $k$ is the [softmax](https://en.wikipedia.org/wiki/Softmax_function), and `fixation` adds the score of the fixation's duration:

$$\log p(k, d) = \eta_k - \log \sum_{j=1}^{K} e^{\eta_j} + \log p(d \mid \mu, \sigma), \tag{14}$$

where $d$ is a `Duration` scored by (2) or (3), or contributing zero when it is `Missing`. The support of the choice is the list of logits itself, so two trials that offer different numbers of positions are normalized separately. With $K = 2$, (14) is the Bernoulli score (4) for the outcome that the second position was selected, with logit $\eta_2 - \eta_1$. In the code, the selected position is a zero-based index into the list.

`fixation` reports a problem with the duration first. Otherwise it returns `InvalidObservation` when the selected index is outside the list, `InvalidParameters` when a logit is $+\infty$ or not a number, and `NoAlternatives` when every logit is $-\infty$.

```qvr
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

The tests state the expected value of each score. We describe them in the order of the sections above.

For durations, a threshold of 1 with $\mu = 0$ gives $\log \Phi(0) = \log 0.5$ by (3). The vector form is checked on two durations, 1 and 2, each at its own center, so that the normal term is $-\tfrac{1}{2} \log 2\pi$ for both and the scores differ only by the Jacobian term $-\log 2$ of (2). For binary outcomes, an even-odds logit gives $\log 0.5$, and logits of magnitude 800 give $-800$ when the prediction is wrong and 0 when it is right, with no overflow.

For Gaussian series, the vector fixture has residuals $(0, 1, 1)$ with $\rho = 0.5$ and $\sigma = 1$, where the first and third samples each begin a run. By (7), the first scores $\log \mathcal{N}(0; 0, 4/3)$ and the third $\log \mathcal{N}(1; 0, 4/3)$, and the second scores $\log \mathcal{N}(1; 0, 1)$. The missing-sample fixture has residuals 2 and 0.5 around one missing sample. By (8) and (9), the first scores under variance $4/3$, and the last has predictive mean $0.5^2 \cdot 2 = 0.5$ and variance $1 + 0.25 = 1.25$.

For the mixture, weights of 3 and 1 on likelihoods of 0.2 and 0.8 give $(0.6 + 0.8) / 4 = 0.35$ by (11). For fixations, two positions with equal logits and no duration give $\log 0.5$ by (14).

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

The remaining tests check identities stated in the text. First, the scalar and vector duration scores agree: a duration of 2 with $\mu = \log 2$ and $\sigma = 1$ scores $-\tfrac{1}{2} \log 2\pi - \log 2$ in both, and a threshold of 2 with $\mu = 0$ and $\sigma = 0.4$ scores $\log \Phi(-\log 2 / 0.4) \approx -3.1806$. Second, the independent score of two observed samples around a missing one, with $\sigma = 2$ and residuals 1 and 0, is $2 (-\tfrac{1}{2} \log 2\pi - \log 2) - \tfrac{1}{8}$. Third, a two-position fixation with logits 0 and 1.2 scores the same as a Bernoulli outcome with logit 1.2. Finally, the two numerical cases given under (13) are computed both ways, with (12) evaluated by `mixture` and (13) as a product of per-sample mixtures.

```qvr
define duration_forms() : Bool !{} =
    let scalar <- lognormal(Time(2.0), 0.6931471805599453, 1.0)
    let vector <- observed_lognormal[1]([2.0], [0.6931471805599453], 1.0)
    let censored <- lognormal(AtLeast(2.0), 0.0, 0.4)
    case (scalar, censored)
        (D.Ok(observed), D.Ok(survival)) =>
            return abs(observed + 1.612085713764618) < 1e-12 && abs(observed - vector[0]) < 1e-12 && abs(survival + 3.180627438348007) < 1e-9
        _ =>
            return false

test "the scalar and vector duration scores agree, and a censored trial scores its survival probability" [numbers=float64] =
    expect duration_forms()

define independent_rows() : Bool !{} =
    let first : GaussianRow = {mean = 0.0, value = D.Some(1.0)}
    let missing : GaussianRow = {mean = 5.0, value = D.None}
    let last : GaussianRow = {mean = 1.0, value = D.Some(1.0)}
    let result <- gaussian_iid(D.Cons(first, D.Cons(missing, D.Cons(last, D.Nil))), 2.0)
    case result
        D.Ok(value) =>
            return abs(value + 3.349171427529236) < 1e-12
        D.Err(_) =>
            return false

test "independent residuals sum their normal scores and skip a missing sample" [numbers=float64] =
    expect independent_rows()

define binary_choice() : Bool !{} =
    let gaze <- fixation(D.Cons(0.0, D.Cons(1.2, D.Nil)), 1, Missing, 0.0, 0.4)
    let outcome <- bernoulli_logit[1]([true], [1.2])
    case gaze
        D.Ok(landing) =>
            return abs(landing - outcome[0]) < 1e-12 && abs(landing + 0.26328246733803135) < 1e-12
        D.Err(_) =>
            return false

test "a choice between two positions is a Bernoulli outcome" [numbers=float64] =
    expect binary_choice()

define series_mixture(first : Real, second : Real) : D.Result[R.Problem, Real] !{} =
    let terms : D.List[Alternative] = D.Cons({log_weight = 0.0, log_likelihood = first}, D.Cons({log_weight = 0.0, log_likelihood = second}, D.Nil))
    mixture(terms)

define complete_and_per_sample() : Bool !{} =
    let disagreeing <- series_mixture(log(0.9) + log(0.1), log(0.1) + log(0.9))
    let agreeing <- series_mixture(log(0.9) + log(0.9), log(0.1) + log(0.1))
    let per_sample = (0.5 * 0.9 + 0.5 * 0.1) * (0.5 * 0.1 + 0.5 * 0.9)
    case (disagreeing, agreeing)
        (D.Ok(a), D.Ok(b)) =>
            return abs(exp(a) - 0.09) < 1e-12 && abs(exp(b) - 0.41) < 1e-12 && abs(per_sample - 0.25) < 1e-12
        _ =>
            return false

test "a mixture over complete series differs from a product of per-sample mixtures" [numbers=float64] =
    expect complete_and_per_sample()
```

The predicted series that these likelihoods score come from the [encoding operations](encoding.qvr.md), from the [electromagnetic observation model](electromagnetic.qvr.md), or from the [hemodynamic model](hemodynamics.qvr.md). The `Problem` values that the checked functions return are defined in the [root module](../response_models.qvr.md).
