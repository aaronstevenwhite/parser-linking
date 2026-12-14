# Response models

A *response model* turns a timed parser measure into a prediction about a recording and says how probable the recording is under that prediction. It has two parts: an *encoding*, which maps the measure to the times and channels at which the response was observed, e.g. by [convolving](https://en.wikipedia.org/wiki/Convolution) word-level values with a kernel and projecting sources to sensors; and a *likelihood*, which specifies how the observed values vary around the encoded prediction.

The modules of this package provide both parts: [kernels and their evaluation at acquisition times](response_models/encoding.qvr.md), the [electromagnetic](response_models/electromagnetic.qvr.md) and [hemodynamic](response_models/hemodynamics.qvr.md) observation models, and the [likelihoods](response_models/likelihood.qvr.md) for durations, fixations, and Gaussian series. This root module defines the one type that they share, which describes why a response model could not be evaluated.

## Problems

An operation that checks its input returns either a value or a `Problem`. There are four kinds, distinguished by what the caller would have to change.

1. `ClockProblem` wraps a problem reported by [`timecourse`](https://github.com/aaronstevenwhite/parser-linking/blob/main/packages/timecourse/timecourse.qvr.md): a stream on the wrong clock, an invalid stream, or a non-finite acquisition time. The predictor and the recording are not on a common time axis, and the remedy lies in the alignment.
2. `InvalidParameters` reports a parameter outside its domain, e.g. a standard deviation that is not positive, a kernel whose peak does not precede its end, or a vascular state that is not physical. It also reports an encoded value that is not finite.
3. `InvalidObservation` reports a datum that the likelihood cannot score, e.g. a duration that is not positive or a selected position that was not offered.
4. `NoAlternatives` reports a mixture or a choice with no alternative of positive weight, for which no normalized probability exists.

The type derives equality, and so a test can compare a returned problem with an expected one. No checked operation in the package replaces a problem with a default value: a response model that cannot be evaluated returns its problem to the caller.

```qvr
import timecourse as T

export family Problem : Type deriving (Eq)
    constructor ClockProblem : T.Problem -> Problem
    constructor InvalidParameters : Problem
    constructor InvalidObservation : Problem
    constructor NoAlternatives : Problem
```
