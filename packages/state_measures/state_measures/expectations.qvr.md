# Formal belief update and lexical surprisal

An observed word changes the distribution over the formal outcomes licensed by
an incremental parser. When the word and the outcomes have a joint probability
law, the difference between the posterior and prior log probabilities of an
outcome gives its contribution to this update. Averaging the differences under
the posterior yields the Kullback–Leibler divergence. Adding the expected
surprisal of the word given each outcome recovers the word's surprisal.

The input arrays share a finite index over the positive support of the
posterior. The prior log probabilities refer to the original normalized law,
including outcomes outside that support. This convention keeps the arrays
finite and preserves the contribution of the prior mass outside the
posterior support. The caller computes the two laws using the same projection.

```qvr
export record ExpectationScores {formal : Real, lexical : Real}

export define decompose[n : Nat](
    word : Real,
    posterior : Real[Fin n],
    log_prior : Real[Fin n],
    log_posterior : Real[Fin n],
) : ExpectationScores !{} =
    let ratio = log_posterior - log_prior
    let formal = sum(posterior * ratio)
    let lexical = sum(posterior * (word - ratio))
    return {formal = formal, lexical = lexical}
```

## Tests

The observed word has one possible category in the first test. Its prior
category surprisal adds to its within-category surprisal. In the second test,
the word leaves the distribution over categories unchanged.

```qvr
define deterministic() : Real * Real !{} =
    let result <- decompose(3.0, [1.0], [-1.0], [0.0])
    return (result.formal, result.lexical)

define unchanged() : Real * Real !{} =
    let result <- decompose(4.0, [0.5, 0.5], [-0.6931471805599453, -0.6931471805599453], [-0.6931471805599453, -0.6931471805599453])
    return (result.formal, result.lexical)

test "the category and lexical scores add to word surprisal" =
    expect deterministic() == (1.0, 2.0) exactly

test "an unchanged formal distribution assigns all surprisal to the word" =
    expect unchanged() == (0.0, 4.0) exactly
```
