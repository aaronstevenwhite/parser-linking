# Likelihoods for the worked recordings

For each analysis, we construct a matrix whose rows are the observations and whose columns are the predictors. A row for a reading duration describes one word. A row for an EEG sample may depend on several words, because each preceding onset can contribute to the signal at the sample time. The coefficient of a column multiplies its contribution to every corresponding observation.

The three scoring programs use the same linear predictor. It gives the mean log duration, the log odds of a first-pass fixation, or the conditional mean of a sampled amplitude. The fitter estimates the coefficients on the training portion of each run and calls these programs with the fitted coefficients and held-out observations.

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

## Evaluating kernels

We tabulate each kernel on a lag grid, using seconds for the grid and for the recording timestamps. For EEG and MEG, we fit one coefficient per predictor and triangular basis function. For fMRI, we use the double-gamma response and fit one coefficient per predictor. The driver evaluates the tables once and combines the kernel values with the word-level measures at each sample.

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

The [recording checks](../../../checks/test_recording_models.py) fit each likelihood and compare the linear predictions returned by QVR with the predictions used during fitting. A word with onset at zero seconds and offset at 0.3 seconds also distinguishes the onset impulse from the measure available after the word. At 0.1 seconds only the onset contributes to the earliest lag column. At 0.4 seconds that column receives the parser measure.
