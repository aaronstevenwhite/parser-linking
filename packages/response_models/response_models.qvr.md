# Response models

An encoding maps aligned predictors to the times at which a response is observed. A response likelihood specifies how the observed values vary around those predictions. Import [encoding](response_models/encoding.qvr.md) to evaluate a kernel or mix sources, and [likelihoods](response_models/likelihood.qvr.md) to score an observation or combine scores over complete analyses.

```qvr
import timecourse as T

export family Problem : Type deriving (Eq)
    constructor ClockProblem : T.Problem -> Problem
    constructor InvalidParameters : Problem
    constructor InvalidObservation : Problem
    constructor NoAlternatives : Problem
```
