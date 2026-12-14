# Likelihoods for the worked recordings

A reading duration refers to one word, whereas a sample of an EEG, MEG, or fMRI signal can carry the delayed contributions of several words. The single-recording pilots nonetheless ask the same question of every recording: does a model with parser measures assign higher density to held-out observations than a model without them? This module gives the pilots a common form for that comparison: it defines one linear predictor, three likelihoods over it (durations, first-pass fixations, and sampled amplitudes), and the lag kernels that turn word-level measures into predictors of a sampled signal. The [pilot fitter](fit_recording.py) estimates the coefficients and calls these programs to score the held-out observations.

## One linear predictor, three likelihoods

Each analysis has a design matrix $X\in\mathbb R^{n\times p}$ whose rows are observations and whose columns are predictors. With weights $w\in\mathbb R^{p}$ and intercept $\alpha$, the *linear predictor* of observation $i$ is

$$
\eta_i=\alpha+\sum_{j=1}^{p}X_{ij}\,w_j. \tag{1}
$$

The three programs differ only in what $\eta_i$ locates. For a positive duration $y_i$ in seconds, $\eta_i$ is the mean of $\log y_i$, and the observation is [log-normal](https://en.wikipedia.org/wiki/Log-normal_distribution) with log-scale standard deviation $\sigma$:

$$
\log p(y_i)=-\tfrac12\log2\pi-\log\sigma-\frac{(\log y_i-\eta_i)^2}{2\sigma^2}-\log y_i. \tag{2}
$$

For a first-pass fixation outcome $y_i\in\{0,1\}$, $\eta_i$ is the log odds of a fixation, so that $\log p(y_i)=y_i\eta_i-\log(1+e^{\eta_i})$. For a sampled amplitude, $\eta_i$ is the conditional mean of the standardized signal $\tilde y_i=(y_i-c)/u$, where $c$ and $u$ are the mean and standard deviation of the training samples, and

$$
\log p(y_i)=-\tfrac12\log2\pi-\log\sigma-\frac{(\tilde y_i-\eta_i)^2}{2\sigma^2}-\log u. \tag{3}
$$

The amplitude program evaluates the normal density of $\tilde y_i$, and the fitter subtracts $\log u$ per held-out sample afterward, which is the change of variables that makes (3) a density over the recorded units. Each program conditions on its observations and returns the centers $\eta$, which the fitter compares with its own linear predictions before it accepts a score.

```qvr
import response_models.encoding as E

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

The fitter orders the $n$ observations of a run by word position or by sample time and reserves the last $h=\max(1,\operatorname{round}(0.2\,n))$ of them, where the fraction is the `--holdout` option. The remaining observations form the training portion $T$. Every column of $X$ is centered and scaled by its mean and standard deviation over $T$, and a column that is constant on $T$ is set to zero.

For durations and amplitudes, the coefficients minimize a [ridge](https://en.wikipedia.org/wiki/Ridge_regression) criterion ([Hoerl & Kennard, 1970](https://doi.org/10.1080/00401706.1970.10488634)) with response $r_i=\log y_i$ or $r_i=\tilde y_i$ and an unpenalized intercept:

$$
(\hat\alpha,\hat w)=\arg\min_{\alpha,w}\ \sum_{i\in T}\big(r_i-\alpha-x_i^\top w\big)^2+\lambda\lVert w\rVert^2. \tag{4}
$$

The penalty $\lambda$ is the `--penalty` option and defaults to 10. The scale is the root mean squared training residual, $\hat\sigma^2=|T|^{-1}\sum_{i\in T}(r_i-\hat\alpha-x_i^\top\hat w)^2$. For fixations, the fitter minimizes the penalized negative log likelihood $\sum_{i\in T}\big[\log(1+e^{\eta_i})-y_i\eta_i\big]+\tfrac{\lambda}{2}\lVert w\rVert^2$ numerically.

Let $H$ be the held-out observations. Each model receives the *mean held-out log density*

$$
\bar\ell=\frac{1}{|H|}\sum_{i\in H}\log p(y_i\mid\hat\alpha,\hat w,\hat\sigma), \tag{5}
$$

in nats per observation. The fitter computes (5) once for the baseline columns and once for the baseline plus the expected Merge and Move counts, and reports $\Delta=\bar\ell_{\mathrm{parser}}-\bar\ell_{\mathrm{base}}$. A positive $\Delta$ favors the parser model on the held-out portion of that run. Both models share the split, the standardization rule, and $\lambda$, so $\Delta$ reflects the two added predictors and the coefficients re-estimated alongside them.

## Lag kernels

A sampled signal does not respond to a word at one instant. Thus, following the temporal response function approach ([Crosse et al., 2016](https://doi.org/10.3389/fnhum.2016.00604)), we let each predictor act through a kernel of the lag $u=t-\tau$ between a sample time $t$ and the anchor $\tau$ of a word, both in seconds on the recording clock. For EEG and MEG, the kernel is a weighted sum of seven triangular basis functions. With $\Lambda(v)=\max\{0,\min(v/0.1,\ (0.2-v)/0.1)\}$,

$$
b_k(u)=\Lambda(u-d_k),\qquad d_k\in\{0,0.1,\dots,0.6\}, \tag{6}
$$

so that $b_k$ peaks at $d_k+0.1$ seconds, between 0.1 and 0.7 seconds after the anchor. Adjacent triangles overlap by half, and $\sum_k b_k(u)=1$ for $0.1\le u\le 0.7$. A coefficient vector over the seven functions thus describes a piecewise linear response on that range.

Suppose word $v$ has amplitude $a_{vj}$ on predictor $j$ and anchor $\tau_{vj}$. The design entry for sample $t$, predictor $j$, and basis function $k$ is the [convolution](https://en.wikipedia.org/wiki/Convolution) of the kernel with the train of anchored amplitudes, evaluated at $t$:

$$
X_{t,(j,k)}=\sum_{v:\ 0\le t-\tau_{vj}\le 0.8} a_{vj}\,b_k(t-\tau_{vj}). \tag{7}
$$

The anchor depends on the predictor: a unit impulse marks each word onset, whereas log word length, spoken duration, the parser failure and truncation indicators, and the Merge and Move counts are anchored at the word offset, because the parser has received the whole word only then. With seven predictors, (7) gives 49 columns for EEG and MEG.

For fMRI, each predictor has one column and the kernel is the double-gamma [hemodynamic response](https://en.wikipedia.org/wiki/Haemodynamic_response) function of [`response_models.encoding`](../../../packages/response_models/response_models/encoding.qvr.md),

$$
h(u)=\frac{u^{5}e^{-u}}{5!}-\frac16\,\frac{u^{15}e^{-u}}{15!},\qquad u>0, \tag{8}
$$

a difference of gamma densities with shapes 6 and 16 whose integral is $1-\tfrac16$. The fitter tabulates (6) on $[0,0.8]$ and (8) on $[0,32]$ seconds in steps of 0.01 and reads each lag from the nearest table entry.

```qvr
define triangle_grid[n : Nat](lags : Real[Fin n], peak : Real, end : Real) : Real[Fin n] !{} =
    traverse(lags, lag -> E.triangle_value(peak, end, lag))

define hrf_grid[n : Nat](lags : Real[Fin n]) : Real[Fin n] !{} =
    traverse(lags, E.double_gamma)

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

The first test evaluates (1) by hand for two rows. The second tabulates $\Lambda$ at six lags and checks that two adjacent basis functions sum to one between their peaks. The third checks (8) at the peak of its first gamma density, $u=5$, where $h(5)\approx0.175441$.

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
```

The [recording checks](../../../checks/test_recording_models.py) fit each likelihood on synthetic data and compare the centers returned by these programs with the predictions used during fitting. They also check the anchoring in (7): for a word with onset at 0 seconds and offset at 0.3 seconds, the sample at 0.1 seconds receives only the onset impulse in the earliest lag column, and the sample at 0.4 seconds receives the parser measure there.

The pooled analyses replace these single-channel likelihoods with reader intercepts ([behavioral scores](../behavioral/behavior_scores.qvr.md)) and with source and vascular models ([neural models](../neural/neural_models.qvr.md)). The [recording guide](../README.md#inspect-a-pilot-fit) describes the files a pilot fit writes.

## References

- Crosse, M. J., Di Liberto, G. M., Bednar, A., & Lalor, E. C. (2016). The multivariate temporal response function (mTRF) toolbox: A MATLAB toolbox for relating neural signals to continuous stimuli. *Frontiers in Human Neuroscience*, 10, 604. [doi:10.3389/fnhum.2016.00604](https://doi.org/10.3389/fnhum.2016.00604)
- Hoerl, A. E., & Kennard, R. W. (1970). Ridge regression: Biased estimation for nonorthogonal problems. *Technometrics*, 12(1), 55–67. [doi:10.1080/00401706.1970.10488634](https://doi.org/10.1080/00401706.1970.10488634)
