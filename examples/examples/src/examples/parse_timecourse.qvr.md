---
title: "Estimating attachment and completion weights"
description: "Fit the distribution over two bracketings jointly with attachment and completion coefficients, recovering planted values from three synthetic trials."
---

The weights of two parser operations must sometimes be estimated when both may contribute to the response at one word. A response recorded at a word can reflect more than one operation, and which operations occurred there depends on an analysis that the experimenter does not observe. In *we saw them*, a parser that combines *we* with *saw* attaches at the second word and completes the sentence at the third, while a parser that combines *saw* with *them* does both at the third. Under the second analysis, attachment and completion contribute to the same response, and so no recording of that analysis alone can separate their weights.

This example states the problem as a single generative model and fits it. The analysis of each trial is a latent variable drawn from a distribution over parses, attachment and completion have one coefficient each, and the distribution and the coefficients are estimated jointly from the recordings. The model is a [QVR](https://quivers.dev/reference/qvr/) [probabilistic program](https://quivers.dev/reference/qvr/probabilistic-programs/) over a [weighted deduction](https://quivers.dev/guides/deduction/). The deduction enumerates the parses, an interpretation of its proofs counts the two operations, [`timecourse`](https://github.com/quivers-dev/timeseries/blob/v0.1.0/packages/timecourse/src/timecourse.qvr.md) represents the counts as events on the trial clock, and [`convolution.encode`](https://github.com/quivers-dev/timeseries/blob/v0.1.0/packages/convolution/src/convolution/encode.qvr.md) evaluates their contribution to the mean at each acquisition time.

A [Python driver](../../benchmarks/fit_parse_timecourse.py) checks the program's log joint density against a direct calculation and then recovers planted parameters from three synthetic trials. The trials are constructed from the model, so the fitted values show that the program and the optimizer behave as specified and say nothing about human responses.

## A grammar with two bracketings

The deduction `Attachment` assigns the words $w_1 w_2 w_3$ = *we saw them* the categories `X`, `Y`, and `Z` and derives the start category `S` in two ways. In what we refer to as the *early bracketing* $d_E$, `left_pair` combines *we* and *saw* over the span $(0, 2)$ and `finish_early` adds *them*. In the *late bracketing* $d_L$, `right_pair` combines *saw* and *them* over the span $(1, 3)$ and `finish_late` adds *we*. Both proofs reach the goal `span(0, 3, S)` only at the third word.

The option `normalize=lhs` makes the rules that share a conclusion category a probability distribution, as in a [probabilistic context-free grammar](https://en.wikipedia.org/wiki/Probabilistic_context-free_grammar) (see [production probabilities per left-hand side](https://quivers.dev/guides/deduction/#production-probabilities-per-left-hand-side)). Only `S` is the conclusion of more than one rule, so the grammar has one free probability vector $\theta = (\theta_E, \theta_L)$ over `finish_early` and `finish_late`, and every other rule and lexical entry has probability one. The probability of a proof is the product of the probabilities of its rules, which gives

$$
P(d_E \mid \theta) = \theta_E, \qquad P(d_L \mid \theta) = \theta_L, \qquad \theta_E + \theta_L = 1. \tag{1}
$$

The block below imports the Time Series packages, declares the finite index sets of the example (three words, two onsets, two bracketings, four acquisition times, and three trials), and defines the deduction.

```qvr
import std.semiring as SR
import std.data as D
import timecourse as T
import convolution as Convolution
import convolution.encode as E

export object Word : FinSet 3
export object Anchor : FinSet 2
export object Path : FinSet 2
export object Tick : FinSet 4
object Trial : FinSet 3
object Forecast : Real 4
object Recording : Real 4

export deduction Attachment[S = SR.LogProb] : Word -> Word [start=S, normalize=lhs]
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

A proof yields two kinds of event: an *attachment*, in which a rule combines two adjacent words, and a *completion*, in which a rule derives `S`. The interpretation `structural_events` computes the vector

$$
e(d) = \bigl(a_2(d), a_3(d), c_3(d)\bigr), \tag{2}
$$

where $a_i(d)$ is the number of attachments in $d$ whose right edge is word $i$ and $c_3(d)$ is the number of completions at word three. It is defined by structural recursion on the proof (see [interpreting a proof](https://quivers.dev/guides/deduction/#interpreting-a-proof)): a lexical axiom contributes $(0, 0, 0)$, `left_pair` returns $(1, 0, 0)$, `right_pair` returns $(0, 1, 0)$, and either finishing rule adds the first two coordinates of its premises and sets the third to one. Thus

$$
e(d_E) = (1, 0, 1), \qquad e(d_L) = (0, 1, 1). \tag{3}
$$

The coefficients $\beta = (\beta_a, \beta_c)$ weight an attachment and a completion. Both attachment counts share $\beta_a$, so the model holds that an attachment has the same effect at either word, and the amplitude of the event at each word is

$$
A_2(d) = \beta_a a_2(d), \qquad A_3(d) = \beta_a a_3(d) + \beta_c c_3(d). \tag{4}
$$

`response_mean` places $A_2$ at the onset $s_2$ of word two and $A_3$ at the onset $s_3$ of word three, as point events on the trial clock. The readout uses a completed proof, so both amplitudes become available at word three even when an event's onset is earlier. The mean at acquisition time $t_j$ is the [convolution](https://en.wikipedia.org/wiki/Convolution) of this event train with a lag kernel $h$, evaluated at $t_j$ by `convolution.encode.sample_points`:

$$
\mu_j(d; \beta) = A_2(d) h(t_j - s_2) + A_3(d) h(t_j - s_3). \tag{5}
$$

The kernel `pulse` is the unit-height triangle of `convolution.triangle_value` with its peak at a lag of $1/3$ and its end at a lag of $1$, scaled by $4/3$:

$$
h(\tau) = \tfrac{4}{3} \max\Bigl(0, \min\bigl(3\tau, \tfrac{3}{2}(1 - \tau)\bigr)\Bigr) = \max\bigl(0, \min(4\tau, 2 - 2\tau)\bigr). \tag{6}
$$

It is zero for $\tau \leq 0$ and $\tau \geq 1$, rises to $4/3$ at $\tau = 1/3$, and has area $2/3$.

The parser returns a list of weighted proofs, and three functions read it. `readings` evaluates (2) on each proof, classifies the proof with a second interpretation, `bracketing`, and exponentiates its weight, which the `LogProb` semiring holds as a log probability. `bracketing` records which pairing rule a proof used: a proof that used `left_pair` once is an `EarlyAttachment`, a proof that used `right_pair` once is a `LateAttachment`, and a proof with no pairing rule or with two is `Unattached` or `DoubleAttachment`.

`readings` is the [derived fold](https://quivers.dev/reference/qvr/meta-and-deriving/) of the [proof listing](https://quivers.dev/guides/deduction/#returning-weighted-proofs). Each entry of the listing holds a proof whose type is indexed by its own span and category, which may differ from those of the entries beside it. The function that the fold applies to an entry thus binds the three indices in its pattern and passes them to both interpretations, which receive the proof at one type.

`alternatives` passes the readings to `collect`, which requires exactly one proof of each bracketing. It returns the two event vectors and the two probabilities, in the order early, late, and it refuses a list with `MissingBracketing` when either bracketing has no proof, with `RepeatedBracketing` when either has two, and with `UnclassifiedProof` when a proof is `Unattached` or `DoubleAttachment`. `bracketing_mass` sums the probability of each bracketing over the proofs that a list contains, so that a bracketing with no listed proof has mass zero, and it refuses only an unclassified proof.

`proof_responses` takes two listings of the proofs of one sentence. From the first, `structure`, `alternatives` reads the event vector of each bracketing, and from the second, `weighted`, `bracketing_mass` reads the probability of each. The two are separate because the parser lists only proofs of positive weight.

The event vectors depend on the rules a proof uses and not on $\theta$, so the programs read `structure` at the uniform preference $(0.5, 0.5)$, under which both proofs of this grammar have positive weight, and `weighted` at the preference $\theta$ of the model. The response law is thus defined on the closed simplex: at the vertex $(1, 0)$ or $(0, 1)$ the parser lists only the proof of probability one, and the other bracketing keeps its events from `structure` and has probability zero.

`proof_responses` then applies (5) to each bracketing. Writing $B_{ij} = h(t_j - s_i)$ for the kernel evaluated at every pair of onset and acquisition time, the two mean vectors are

$$
\mu_E(\beta) = \beta_a B_{2\cdot} + \beta_c B_{3\cdot}, \qquad \mu_L(\beta) = (\beta_a + \beta_c) B_{3\cdot}. \tag{7}
$$

By (7), the late bracketing depends on $\beta$ only through $\beta_a + \beta_c$, and the two coefficients are separated by the early bracketing, in which attachment has its own onset.

The two means in (7) require an event vector for each bracketing, and `alternatives` refuses a structural listing that does not supply exactly one. `proof_responses` thus returns a `D.Result`, which holds either the response law or the `Problem` found in constructing it. `bracketed_law`, which the programs call, returns the law in the first case and performs `reject.abort` with the problem in the second, where `reject` is an instance of the effect `Abort` at `Problem`.

A program in which no handler answers that request [discards the rest of the run](https://quivers.dev/reference/qvr/probabilistic-programs/#step-reference), and the aborted trace has density zero. With the grammar above and `structure` read at the uniform preference, the listing holds exactly one proof of each bracketing and no run aborts. A run aborts when the structural listing lacks a bracketing or repeats one, or when either listing holds an unclassified proof, as could happen after a change to the grammar.

A sentence with no proof of the goal does not reach `bracketed_law`, because `parse_normalized_proofs` requires the proofs of the goal to have positive total mass. The block below defines the two interpretations and these functions. Only `bracketed_law` has an effect. The block exports the definitions that the tests in [`examples.parse_timecourse_checks`](parse_timecourse_checks.qvr.md) import, and it does not export the two interpretations or `proof_responses`.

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

export family Bracketing : Type deriving (Eq)
    constructor Unattached : Bracketing
    constructor EarlyAttachment : Bracketing
    constructor LateAttachment : Bracketing
    constructor DoubleAttachment : Bracketing

# Which attachment rule a proof used: the axioms attach nothing, each pairing
# rule attaches once, and a completion keeps the attachment of its premises.
interpret bracketing : Attachment -> Bracketing
    axiom span = unattached
    rule left_pair = attach_early
    rule right_pair = attach_late
    rule finish_early = carry
    rule finish_late = carry

define unattached(word : String) : Bracketing !{} =
    return Unattached

define attach(kind : Bracketing, left : Bracketing, right : Bracketing) : Bracketing !{} =
    case (left, right)
        (Unattached, Unattached) =>
            return kind
        (Unattached, EarlyAttachment | LateAttachment | DoubleAttachment) =>
            return DoubleAttachment
        (EarlyAttachment | LateAttachment | DoubleAttachment, _) =>
            return DoubleAttachment

export define attach_early(left : Bracketing, right : Bracketing) : Bracketing !{} =
    attach(EarlyAttachment, left, right)

export define attach_late(left : Bracketing, right : Bracketing) : Bracketing !{} =
    attach(LateAttachment, left, right)

export define carry(left : Bracketing, right : Bracketing) : Bracketing !{} =
    case (left, right)
        (Unattached, _) =>
            return right
        (EarlyAttachment | LateAttachment, Unattached) =>
            return left
        (EarlyAttachment | LateAttachment, EarlyAttachment | LateAttachment | DoubleAttachment) =>
            return DoubleAttachment
        (DoubleAttachment, _) =>
            return DoubleAttachment

export family Problem : Type deriving (Eq)
    constructor MissingBracketing : Problem
    constructor RepeatedBracketing : Problem
    constructor UnclassifiedProof : Problem

export instance reject : Abort[Problem]

export record Reading {bracketing : Bracketing, events : Real[Fin 3], probability : Real}

record Alternatives {early : Real[Fin 3], late : Real[Fin 3], probabilities : Real[Fin Path]}

deriving (Fold) for Attachment.Proofs

export define readings(proofs : Attachment.Proofs) : D.List[Reading] !{} =
    Attachment.Proofs.fold[D.List[Reading]](empty, step, proofs)
where
    define empty(u : Unit) : D.List[Reading] !{} =
        return D.Nil
    define step(row : Attachment.proof_entry.Fields[D.List[Reading]]) : D.List[Reading] !{} =
        let Attachment.proof_entry.fields[i, j, category](proof, weight, rest) = row
        let events <- structural_events[i, j, category](proof)
        let kind <- bracketing[i, j, category](proof)
        let reading : Reading = {bracketing = kind, events = events, probability = exp(weight)}
        return D.Cons(reading, rest)

export define collect(found : D.List[Reading]) : D.Result[Problem, Alternatives] !{} =
    let none : D.Option[Real[Fin 3] * Real] = D.None
    let start : D.Result[Problem, D.Option[Real[Fin 3] * Real] * D.Option[Real[Fin 3] * Real]] = D.Ok((none, none))
    let gathered <- D.fold_left[Reading, D.Result[Problem, D.Option[Real[Fin 3] * Real] * D.Option[Real[Fin 3] * Real]]](place, start, found)
    case gathered
        D.Err(problem) =>
            return D.Err(problem)
        D.Ok((D.Some((early, p)), D.Some((late, q)))) =>
            return D.Ok({early = early, late = late, probabilities = [p, q]})
        D.Ok((D.None, _)) =>
            return D.Err(MissingBracketing)
        D.Ok((D.Some(_), D.None)) =>
            return D.Err(MissingBracketing)
where
    define place(sofar : D.Result[Problem, D.Option[Real[Fin 3] * Real] * D.Option[Real[Fin 3] * Real]], reading : Reading) : D.Result[Problem, D.Option[Real[Fin 3] * Real] * D.Option[Real[Fin 3] * Real]] !{} =
        case sofar
            D.Err(problem) =>
                return D.Err(problem)
            D.Ok((early, late)) =>
                let entry : D.Option[Real[Fin 3] * Real] = D.Some((reading.events, reading.probability))
                case (reading.bracketing, early, late)
                    (EarlyAttachment, D.None, _) =>
                        return D.Ok((entry, late))
                    (EarlyAttachment, D.Some(_), _) =>
                        return D.Err(RepeatedBracketing)
                    (LateAttachment, _, D.None) =>
                        return D.Ok((early, entry))
                    (LateAttachment, _, D.Some(_)) =>
                        return D.Err(RepeatedBracketing)
                    (Unattached | DoubleAttachment, _, _) =>
                        return D.Err(UnclassifiedProof)

export define alternatives(proofs : Attachment.Proofs) : D.Result[Problem, Alternatives] !{} =
    let found <- readings(proofs)
    collect(found)

export define response_mean(
    events : Real[Fin 3], weights : Real[Fin 2],
    anchors : Real[Fin Anchor], times : Real[Fin Tick],
) : Real[Fin Tick] !{} =
    let early = weights[0] * events[0]
    let late = weights[0] * events[1] + weights[1] * events[2]
    let left = T.Event[Real](anchors[0], early)
    let right = T.Event[Real](anchors[1], late)
    E.sample_points[Tick](D.Cons(left, D.Cons(right, D.Nil)), times, pulse)
where
    define pulse(lag : Real) : Real !{} =
        let height <- Convolution.triangle_value(1.0 / 3.0, 1.0, lag)
        return 4.0 * height / 3.0

export record ResponseLaw {means : Real[Fin Path, Fin Tick], probabilities : Real[Fin Path]}

define response_law(early : Real[Fin Tick], late : Real[Fin Tick], probabilities : Real[Fin Path]) : ResponseLaw !{} =
    return {means = [early, late], probabilities = probabilities}

# The probability of each bracketing: the summed probabilities of its listed
# proofs. The parser lists only proofs of positive weight, so a bracketing of
# probability zero has no entry here and keeps the mass zero.
export define bracketing_mass(found : D.List[Reading]) : D.Result[Problem, Real[Fin Path]] !{} =
    D.fold_left[Reading, D.Result[Problem, Real[Fin Path]]](add, D.Ok([0.0, 0.0]), found)
where
    define add(total : D.Result[Problem, Real[Fin Path]], reading : Reading) : D.Result[Problem, Real[Fin Path]] !{} =
        case total
            D.Err(problem) =>
                return D.Err(problem)
            D.Ok(sofar) =>
                case reading.bracketing
                    EarlyAttachment =>
                        return D.Ok(sofar + [reading.probability, 0.0])
                    LateAttachment =>
                        return D.Ok(sofar + [0.0, reading.probability])
                    Unattached | DoubleAttachment =>
                        return D.Err(UnclassifiedProof)

# The law on the closed simplex. The events of each bracketing depend on the
# rules its proof uses and not on the preference, so they are read from the
# listing `structure` of every structural proof. The probabilities are read
# from the listing `weighted` at the preference, in which a bracketing of
# probability zero has no proof and thus mass zero.
define proof_responses(
    structure : Attachment.Proofs, weighted : Attachment.Proofs,
    anchors : Real[Fin Anchor], times : Real[Fin Tick], weights : Real[Fin 2],
) : D.Result[Problem, ResponseLaw] !{} =
    let shapes <- alternatives(structure)
    let listed <- readings(weighted)
    let masses <- bracketing_mass(listed)
    case (shapes, masses)
        (D.Ok(found), D.Ok(probabilities)) =>
            let early <- response_mean(found.early, weights, anchors, times)
            let late <- response_mean(found.late, weights, anchors, times)
            let law <- response_law(early, late, probabilities)
            return D.Ok(law)
        (D.Err(problem), _) =>
            return D.Err(problem)
        (D.Ok(_), D.Err(problem)) =>
            return D.Err(problem)

export define bracketed_law(
    structure : Attachment.Proofs, weighted : Attachment.Proofs,
    anchors : Real[Fin Anchor], times : Real[Fin Tick], weights : Real[Fin 2],
) : ResponseLaw !{reject} =
    let found <- proof_responses(structure, weighted, anchors, times, weights)
    case found
        D.Ok(law) =>
            return law
        D.Err(problem) =>
            perform reject.abort[ResponseLaw](problem)
```

## The generative model

`parse_response` defines a joint distribution over the rule probabilities, the coefficients, a latent bracketing for each trial, and the recordings. For trials $r = 1, \ldots, R$, each a vector $y_r$ of $J$ acquisitions, the model is

$$
\begin{aligned}
\theta &\sim \mathrm{Dirichlet}(1, 1), \\
\beta &\sim \mathcal{N}\bigl(0, 4 I_2\bigr), \\
z_r \mid \theta &\sim \mathrm{Categorical}(\pi(\theta)), \qquad z_r \in \lbrace E, L \rbrace, \\
y_r \mid z_r, \beta &\sim \mathcal{N}\bigl(\mu_{z_r}(\beta), \Lambda \Lambda^\top\bigr).
\end{aligned} \tag{8}
$$

The prior on $\beta$ is written in the program as a [multivariate normal](https://en.wikipedia.org/wiki/Multivariate_normal_distribution) with `scale_tril` equal to $2 I_2$, that is, two independent normal coefficients with standard deviation 2. The noise argument $\Lambda$ is likewise a lower-triangular factor, so the covariance of a trial is $\Lambda \Lambda^\top$ and noise correlated across acquisitions needs no change to the program.

The third line uses $\pi(\theta)$, which is the distribution over proofs that [`parse_normalized_proofs`](https://quivers.dev/guides/deduction/#returning-weighted-proofs) returns when $\theta$ is bound to the productions of `S`: each proof's weight divided by the total weight of the proofs of the goal, in the order early, late. By (1) the total is one for this grammar, and so $\pi(\theta) = \theta$.

Each program calls `parse_normalized_proofs` twice, once at the uniform preference for the structural listing and once at $\theta$ for the probabilities, and passes both listings to `bracketed_law`. At a vertex of the simplex the second listing holds one proof, $\pi(\theta)$ assigns the other bracketing probability zero, and the mixture (9) below is the density of the one bracketing.

The [Dirichlet](https://en.wikipedia.org/wiki/Dirichlet_distribution) prior with unit concentrations is uniform on the simplex, with density 1.

The program does not sample $z_r$, since the `marginalize` block sums it out of each trial's likelihood (see [exact marginalization](https://quivers.dev/reference/qvr/probabilistic-programs/#exact-marginalization)), which leaves a two-component [mixture](https://en.wikipedia.org/wiki/Mixture_model) over parses,

$$
p(y_r \mid \theta, \beta) = \sum_{k \in \lbrace E, L \rbrace} \pi_k(\theta) \mathcal{N}\bigl(y_r; \mu_k(\beta), \Lambda \Lambda^\top\bigr), \tag{9}
$$

and the log joint density that the program scores is

$$
\log p(\theta, \beta, y_{1:R}) = \log p(\theta) + \log p(\beta) + \sum_{r=1}^{R} \log p(y_r \mid \theta, \beta). \tag{10}
$$

Because the latent `path` is declared `over=Trial` and the observation is multivariate over `Tick`, the sum in (9) is taken once per trial and outside the product over acquisitions. All acquisitions of a trial thus share one bracketing. A model that mixed separately at each acquisition time would instead let a single response follow the early bracketing at one sample and the late bracketing at the next, which no parse licenses.

The program returns the forecast $\hat{y}(\theta, \beta) = \pi_E \mu_E + \pi_L \mu_L$, the mean of (9).

`simulate_response` is the same model run forward at given parameters. It takes $\theta$, $\beta$, and $\Lambda$ as inputs in place of the two priors, draws $z_r$ from $\mathrm{Categorical}(\pi(\theta))$ for each trial, and draws $y_r$ from the last line of (8). Its codomain `Trial -> Recording` gives each of the three trials a recording of four acquisitions.

The block below defines and exports the two programs. The type checker does not establish that the program's density equals (10). The driver described in the [fitting module](parse_timecourse_fit.qvr.md) checks the equality at a point in the interior of the simplex and at both vertices, and the test of `vertex_density` in [`examples.parse_timecourse_checks`](parse_timecourse_checks.qvr.md) checks (9) at a vertex.

```qvr
program parse_response(
    sentence : String[Fin Word], anchors : Real[Fin Anchor], times : Real[Fin Tick],
    recording : Real[Fin Trial, Fin Tick], noise : Real[Fin Tick, Fin Tick],
) : Trial -> Forecast
    let preference <- sample Dirichlet(concentration=[1.0, 1.0])
    let weights <- sample MultivariateNormal(loc=[0.0, 0.0], scale_tril=[[2.0, 0.0], [0.0, 2.0]])
    let structure = parse_normalized_proofs(Attachment, sentence, 2, ("S", [0.5, 0.5]))
    let weighted = parse_normalized_proofs(Attachment, sentence, 2, ("S", preference))
    let law <- bracketed_law(structure, weighted, anchors, times, weights)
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
    let structure = parse_normalized_proofs(Attachment, sentence, 2, ("S", [0.5, 0.5]))
    let weighted = parse_normalized_proofs(Attachment, sentence, 2, ("S", preference))
    let law <- bracketed_law(structure, weighted, anchors, times, weights)
    let means = law.means
    let probabilities = law.probabilities
    let path : Trial <- sample Categorical(probs=probabilities)
    let center = means[path]
    let recording : Trial <- sample MultivariateNormal(loc=center, scale_tril=noise) [over=Tick]
    return recording

export parse_response
export simulate_response
```

The mixture in (9) lets each parse predict a complete response and weights the predictions. An analysis can instead average the predictors over parses before any response is computed. [The semiring example](../../benchmarks/semiring_example.py) does so: it evaluates a chart in the [expectation semiring](../../../../packages/state_measures/src/state_measures/weighted.qvr.md) to obtain expected rule counts, fits a linear readout to them, and then changes the distribution over analyses without rebuilding the chart.

The two methods agree in their mean response whenever the response is linear in the counts, as it is in (5). But they differ as distributions over recordings, since (9) places each trial near one of two means, whereas a response to expected counts places every trial near $\hat{y}$. For a likelihood that weights the complete response of each alternative analysis outside a program, use the mixtures of [`observation`](https://github.com/quivers-dev/timeseries/blob/v0.1.0/packages/observation/src/observation.qvr.md). The [recording examples](../../../recordings/src/recordings.qvr.md) apply the same pipeline to data.
