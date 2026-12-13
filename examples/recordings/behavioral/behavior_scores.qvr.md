# Batched scores for reading and fixation

The reader model predicts a log-duration center or a fixation probability at each word. The fixation program takes the logit of the probability averaged over the new reader's intercept. These two programs apply the indexed likelihoods from `response_models.likelihood` to those predictions. The resulting scores enter the validation mean and the assessment comparisons by text.

```qvr
import response_models.likelihood as L

object Inputs : FinSet 1
object Output : Real 1

program duration[n : Nat](y : Real[Fin n], center : Real[Fin n], scale : Real) : Inputs -> Output
    let values <- L.observed_lognormal(y, center, scale)
    return values

program fixation[n : Nat](y : Bool[Fin n], center : Real[Fin n]) : Inputs -> Output
    let values <- L.bernoulli_logit(y, center)
    return values

export duration
export fixation
```
