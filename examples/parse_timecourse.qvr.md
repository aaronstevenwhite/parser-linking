# Estimating attachment and completion weights

The toy grammar assigns two bracketings to *we saw them*. The first combines
*we* and *saw* at the second word. The second combines *saw* and *them* at the
third. Both proofs finish at the third word, so a response there can reflect
both attachment and completion.

```qvr
import std.semiring as SR
import std.data as D
import timecourse as T
import response_models.encoding as E

object Word : FinSet 3
object Anchor : FinSet 2
object Path : FinSet 2
object Tick : FinSet 4
object Trial : FinSet 3
object Forecast : Real 4
object Recording : Real 12

deduction Attachment[S = SR.LogProb] : Word -> Word [start=S, normalize=lhs]
    atoms span, X, Y, Z, Left, Right, S, lex
    rule left_pair : span(I, K, X), span(K, J, Y) |- span(I, J, Left)
    rule right_pair : span(I, K, Y), span(K, J, Z) |- span(I, J, Right)
    rule finish_early : span(I, K, Left), span(K, J, Z) |- span(I, J, S)
    rule finish_late : span(I, K, X), span(K, J, Right) |- span(I, J, S)
    lexicon
        "we" : X = lex
        "saw" : Y = lex
        "them" : Z = lex
```

## From proofs to response means

`structural_events` records the number of attachments at words two and three
and the number of completions at word three. We multiply the two attachment
counts by the same coefficient and give completion its own coefficient. The
resulting amplitudes scale the response to each word onset.

`proof_responses` computes a separate vector of response means for each
bracketing, with one entry per acquisition time. For the early bracketing,
the onset of word two contributes an attachment response and the onset of word
three contributes a completion response. For the late bracketing, both
amplitudes contribute at word three.

```qvr
# Attachment counts at words 2 and 3, and a completion count at word 3.
interpret structural_events : Attachment -> Real[Fin 3]
    axiom span = no_events
    rule left_pair = early_attachment
    rule right_pair = late_attachment
    rule finish_early = completion
    rule finish_late = completion

define no_events(word : String) : Real[Fin 3] !{} =
    return [0.0, 0.0, 0.0]

define early_attachment(left : Real[Fin 3], right : Real[Fin 3]) : Real[Fin 3] !{} =
    return [1.0, 0.0, 0.0]

define late_attachment(left : Real[Fin 3], right : Real[Fin 3]) : Real[Fin 3] !{} =
    return [0.0, 1.0, 0.0]

define completion(left : Real[Fin 3], right : Real[Fin 3]) : Real[Fin 3] !{} =
    return [left[0] + right[0], left[1] + right[1], 1.0]

record Alternatives {early : Real[Fin 3], late : Real[Fin 3], probabilities : Real[Fin Path]}

define alternatives(proofs : Attachment.Proofs) : Alternatives !{} =
    case proofs motive => Alternatives
        Attachment.proof_end =>
            return {early = [0.0, 0.0, 0.0], late = [0.0, 0.0, 0.0], probabilities = [0.0, 0.0]}
        Attachment.proof_entry[i, j, category](proof, weight, tail) =>
            let events <- structural_events[i, j, category](proof)
            let rest <- alternatives(tail)
            if events[0] > 0.0 then
                return {early = events, late = rest.late, probabilities = [exp(weight), rest.probabilities[1]]}
            else
                return {early = rest.early, late = events, probabilities = [rest.probabilities[0], exp(weight)]}

define response_mean(
    events : Real[Fin 3], weights : Real[Fin 2],
    anchors : Real[Fin Anchor], times : Real[Fin Tick],
) : Real[Fin Tick] !{} =
    let early = weights[0] * events[0]
    let late = weights[0] * events[1] + weights[1] * events[2]
    let left = T.Event[Real](anchors[0], {occurrence = "word-2", available = 3, value = early})
    let right = T.Event[Real](anchors[1], {occurrence = "word-3", available = 3, value = late})
    E.sample_points[Tick](D.Cons(left, D.Cons(right, D.Nil)), times, pulse)
where
    define pulse(lag : Real) : Real !{} =
        let height <- E.triangle_value(1.0 / 3.0, 1.0, lag)
        return 4.0 * height / 3.0

record ResponseLaw {means : Real[Fin Path, Fin Tick], probabilities : Real[Fin Path]}

define response_law(early : Real[Fin Tick], late : Real[Fin Tick], probabilities : Real[Fin Path]) : ResponseLaw !{} =
    return {means = [early, late], probabilities = probabilities}

define proof_responses(
    proofs : Attachment.Proofs, anchors : Real[Fin Anchor], times : Real[Fin Tick], weights : Real[Fin 2],
) : ResponseLaw !{} =
    let readings <- alternatives(proofs)
    let early <- response_mean(readings.early, weights, anchors, times)
    let late <- response_mean(readings.late, weights, anchors, times)
    let law <- response_law(early, late, readings.probabilities)
    return law
```

## Trial likelihood and simulation

The parse probabilities weight the two Gaussian components of the trial
likelihood. Because `path` is indexed by trial, all acquisition times from
one trial use the same latent bracketing. `simulate_response` draws a proof
index per trial and samples a recording at the given parameters.

```qvr
program parse_response(
    sentence : String[Fin Word], anchors : Real[Fin Anchor], times : Real[Fin Tick],
    recording : Real[Fin Trial, Fin Tick], noise : Real[Fin Tick, Fin Tick],
) : Trial -> Forecast
    let preference <- sample Dirichlet(concentration=[1.0, 1.0])
    let weights <- sample MultivariateNormal(loc=[0.0, 0.0], scale_tril=[[2.0, 0.0], [0.0, 2.0]])
    let proofs = parse_normalized_proofs(Attachment, sentence, 2, ("S", preference))
    let law <- proof_responses(proofs, anchors, times, weights)
    let means = law.means
    let probabilities = law.probabilities
    let expected = probabilities[0] * means[0] + probabilities[1] * means[1]
    marginalize path : Path <- Categorical(probs=probabilities) [over=Trial]
        let center = means[path]
        observe recording : Trial <- MultivariateNormal(loc=center, scale_tril=noise) [over=Tick, via=trial_index]
    return expected

program simulate_response(
    sentence : String[Fin Word], anchors : Real[Fin Anchor], times : Real[Fin Tick],
    preference : Real[Fin Path], weights : Real[Fin 2], noise : Real[Fin Tick, Fin Tick],
) : Trial -> Recording
    let proofs = parse_normalized_proofs(Attachment, sentence, 2, ("S", preference))
    let law <- proof_responses(proofs, anchors, times, weights)
    let means = law.means
    let probabilities = law.probabilities
    let path : Trial <- sample Categorical(probs=probabilities)
    let center = means[path]
    let recording : Trial <- sample MultivariateNormal(loc=center, scale_tril=noise) [over=Tick]
    return recording

export parse_response
export simulate_response
```

## Tests

The Python driver constructs three synthetic trials, two from the early
bracketing and one from the late bracketing, using attachment and completion
weights of 1.2 and 0.7. It compares the QVR log joint and its gradients with a
direct calculation of the mixture before fitting the parameters. It then checks
the fitted coefficients, the fitted probabilities of about 2/3 and 1/3, and
the shape and finiteness of a simulated recording. [Python driver](fit_parse_timecourse.py)
