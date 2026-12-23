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
import std.math as Math
import std.weights as W
import timecourse as T
import convolution as Convolution
import convolution.encode as E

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

The parser returns a list of weighted proofs, and three functions read it. `readings` evaluates (2) on each proof, classifies the proof with a second interpretation, `bracketing`, and exponentiates its weight, which the `LogProb` semiring holds as a log probability. `bracketing` records which pairing rule a proof used: a proof that used `left_pair` once is an `EarlyAttachment`, a proof that used `right_pair` once is a `LateAttachment`, and a proof with no pairing rule or with two is `Unattached` or `DoubleAttachment`. `readings` is a recursion on the list because the type `Attachment.Proofs` that a deduction generates has no derived fold, and so the list can only be consumed by `case` with a motive, as in the [deduction guide](https://quivers.dev/guides/deduction/#returning-weighted-proofs).

`alternatives` passes the readings to `collect`, which requires exactly one proof of each bracketing. It returns the two event vectors and the two probabilities, in the order early, late, and it refuses a list with `MissingBracketing` when either bracketing has no proof, with `RepeatedBracketing` when either has two, and with `UnclassifiedProof` when a proof is `Unattached` or `DoubleAttachment`. `bracketing_mass` sums the probability of each bracketing over the proofs that a list contains, so that a bracketing with no listed proof has mass zero, and it refuses only an unclassified proof.

`proof_responses` takes two listings of the proofs of one sentence. From the first, `structure`, `alternatives` reads the event vector of each bracketing, and from the second, `weighted`, `bracketing_mass` reads the probability of each. The two are separate because the parser lists only proofs of positive weight.

The event vectors depend on the rules a proof uses and not on $\theta$, so the programs read `structure` at the uniform preference $(0.5, 0.5)$, under which both proofs of this grammar have positive weight, and `weighted` at the preference $\theta$ of the model. The response law is thus defined on the closed simplex: at the vertex $(1, 0)$ or $(0, 1)$ the parser lists only the proof of probability one, and the other bracketing keeps its events from `structure` and has probability zero.

`proof_responses` then applies (5) to each bracketing. Writing $B_{ij} = h(t_j - s_i)$ for the kernel evaluated at every pair of onset and acquisition time, the two mean vectors are

$$
\mu_E(\beta) = \beta_a B_{2\cdot} + \beta_c B_{3\cdot}, \qquad \mu_L(\beta) = (\beta_a + \beta_c) B_{3\cdot}. \tag{7}
$$

By (7), the late bracketing depends on $\beta$ only through $\beta_a + \beta_c$, and the two coefficients are separated by the early bracketing, in which attachment has its own onset.

`proof_responses` returns a `D.Result`, and the programs need a `ResponseLaw`. A program cannot refuse a run on a value that it computes, and the compiler rejects each of three ways of stating such a refusal: a definition that the program calls cannot bind only the `D.Ok` case of a result, since the pattern of a `let` must match every value; the body of a program accepts no `case` step; and a definition that performs an `Abort` effect cannot be called from a program, whose effect row cannot carry that effect. `bracketed_law` thus returns the law of `proof_responses` when there is one, and otherwise a law whose every entry is NaN, which the first distribution that reads it refuses.

With the grammar above and `structure` read at the uniform preference, the NaN law does not arise, since that listing holds exactly one proof of each bracketing. It arises when the structural listing lacks a bracketing, repeats one, or holds an unclassified proof, as it would after a change to the grammar. A sentence with no proof of the goal does not reach `bracketed_law`, because `parse_normalized_proofs` raises an error when the goal has no positive mass.

The block below defines the two interpretations and these functions. None has an effect, and none is exported.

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

family Bracketing : Type deriving (Eq)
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

define attach_early(left : Bracketing, right : Bracketing) : Bracketing !{} =
    attach(EarlyAttachment, left, right)

define attach_late(left : Bracketing, right : Bracketing) : Bracketing !{} =
    attach(LateAttachment, left, right)

define carry(left : Bracketing, right : Bracketing) : Bracketing !{} =
    case (left, right)
        (Unattached, _) =>
            return right
        (EarlyAttachment | LateAttachment, Unattached) =>
            return left
        (EarlyAttachment | LateAttachment, EarlyAttachment | LateAttachment | DoubleAttachment) =>
            return DoubleAttachment
        (DoubleAttachment, _) =>
            return DoubleAttachment

family Problem : Type deriving (Eq)
    constructor MissingBracketing : Problem
    constructor RepeatedBracketing : Problem
    constructor UnclassifiedProof : Problem

record Reading {bracketing : Bracketing, events : Real[Fin 3], probability : Real}

record Alternatives {early : Real[Fin 3], late : Real[Fin 3], probabilities : Real[Fin Path]}

define readings(proofs : Attachment.Proofs) : D.List[Reading] !{} =
    case proofs motive => D.List[Reading]
        Attachment.proof_end =>
            return D.Nil
        Attachment.proof_entry[i, j, category](proof, weight, tail) =>
            let events <- structural_events[i, j, category](proof)
            let kind <- bracketing[i, j, category](proof)
            let rest <- readings(tail)
            let reading : Reading = {bracketing = kind, events = events, probability = exp(weight)}
            return D.Cons(reading, rest)

define collect(found : D.List[Reading]) : D.Result[Problem, Alternatives] !{} =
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

define alternatives(proofs : Attachment.Proofs) : D.Result[Problem, Alternatives] !{} =
    let found <- readings(proofs)
    collect(found)

define response_mean(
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

record ResponseLaw {means : Real[Fin Path, Fin Tick], probabilities : Real[Fin Path]}

define response_law(early : Real[Fin Tick], late : Real[Fin Tick], probabilities : Real[Fin Path]) : ResponseLaw !{} =
    return {means = [early, late], probabilities = probabilities}

# The probability of each bracketing: the summed probabilities of its listed
# proofs. The parser lists only proofs of positive weight, so a bracketing of
# probability zero has no entry here and keeps the mass zero.
define bracketing_mass(found : D.List[Reading]) : D.Result[Problem, Real[Fin Path]] !{} =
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

# The deduction refuses a sentence with no proof of the goal before this
# definition runs. A program has no step that branches on a result and no
# effect that ends a run, so a structural listing without exactly one proof
# of each bracketing, or a listed proof with no attachment or two, gives a law
# whose every entry is NaN, and the first distribution that reads the law
# refuses the run. The programs read `structure` at the uniform preference,
# under which every proof of this grammar has positive weight and is listed.
define bracketed_law(
    structure : Attachment.Proofs, weighted : Attachment.Proofs,
    anchors : Real[Fin Anchor], times : Real[Fin Tick], weights : Real[Fin 2],
) : ResponseLaw !{} =
    let found <- proof_responses(structure, weighted, anchors, times, weights)
    case found
        D.Ok(law) =>
            return law
        D.Err(_) =>
            let undefined <- Math.nan()
            let means = undefined * [0.0 * times, 0.0 * times]
            return {means = means, probabilities = [undefined, undefined]}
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

`simulate_response` is the same model run forward at given parameters. It takes $\theta$, $\beta$, and $\Lambda$ as inputs in place of the two priors, draws $z_r$ from $\mathrm{Categorical}(\pi(\theta))$ for each trial, and draws $y_r$ from the last line of (8).

The block below defines the two programs, which are the module's exports. The type checker does not establish that the program's density equals (10). The driver described in the [fitting module](parse_timecourse_fit.qvr.md) checks the equality at a point in the interior of the simplex and at both vertices, and the test of `vertex_density` in the next section checks (9) at a vertex.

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

## Tests

The tests use the onsets, acquisition times, and planted coefficients of the [fitting module](parse_timecourse_fit.qvr.md), and all compare in 64-bit arithmetic. The first evaluates `response_mean` on the event vectors in (3) and compares the result with the means derived from (7) and the matrix (11) of that module to within $10^{-9}$ at each acquisition time. Its third expectation requires the comparison to fail when the late event vector is paired with the early mean. This test covers (5) through (7) at these values.

The second test runs the deduction on *we saw them* at $\theta = (0.25, 0.75)$ and at $\theta = (0.6, 0.4)$ and passes its proofs through `alternatives`. It requires the early bracketing to have the events $(1, 0, 1)$, the late one to have $(0, 1, 1)$, and their probabilities to equal $\theta$ to within $10^{-12}$, as (1) and (3) state. The third test applies `collect` to hand-built readings: it accepts one early and one late reading in either order, and it requires `MissingBracketing` for an empty list and for a list with one bracketing, `RepeatedBracketing` for a second early or late reading, and `UnclassifiedProof` for a reading with no attachment or with two.

The next three tests run the program `law_definedness`, which builds the law of `bracketed_law` from a structural preference and a preference and reports whether the early probability and one late mean are finite, with the probability itself. With the structural listing at $(0.5, 0.5)$, the law is defined at the preferences $(0.25, 0.75)$ and $(0.999, 0.001)$ and at both vertices, where the early probability is 1 at $(1, 0)$ and 0 at $(0, 1)$. With the structural listing read at a vertex, `collect` refuses the listing and every reported entry of the law is undefined, which is the one way these tests reach the NaN law.

Two tests check the listings and their masses. The program `listing` counts the proofs that the parser lists and sums their masses: two proofs with masses $(0.25, 0.75)$ at that preference, and one proof with masses $(1, 0)$ or $(0, 1)$ at a vertex. The test of `bracketing_mass` on hand-built readings requires the mass of a bracketing to be the sum over its listed proofs, to be zero when none is listed, and an unclassified reading to be refused.

The test of `logistic_law` forms the preference from a log odds $\ell$ as $(\sigma(\ell), \sigma(-\ell))$, with $\sigma$ the [logistic function](https://en.wikipedia.org/wiki/Logistic_function), as the driver does, and compares the probabilities and the eight means of the law at $\ell = 0$, $800$, and $-800$ to within $10^{-12}$. In 64-bit arithmetic $\sigma(800) = 1$ and $\sigma(-800) = 0$, so the last two cases are the vertices, and the means there equal those at $\ell = 0$. The test of `vertex_density` scores one four-sample window under the mixture (9) with noise scale 0.08, by running the program under `std.weights.weigh`. At a vertex and the mean of its own bracketing it requires the log density $-4 \log(0.08 \sqrt{2\pi})$ to within $10^{-9}$, and at $(0, 1)$ and the early mean it requires that value minus $d / (2 \cdot 0.08^2)$, with $d = 1.56^2 + 0.36^2 + 1.08^2$ the squared distance between the two means, to within $10^{-6}$.

The last test checks the rules of `bracketing` on five pairs: a completion keeps the attachment of whichever premise has one, and a second attachment gives `DoubleAttachment`. No test in this module runs `parse_response` or `simulate_response`, which the Python driver runs. The following block declares the tests.

```qvr
define near(observed : Real, expected : Real) : Bool !{} =
    return abs(observed - expected) < 1e-9

define planted_mean(events : Real[Fin 3], expected : Real[Fin Tick]) : Bool !{} =
    let mean <- response_mean(events, [1.2, 0.7], [0.2, 0.9], [0.2, 0.55, 1.05, 1.45])
    let first <- near(mean[0], expected[0])
    let second <- near(mean[1], expected[1])
    let third <- near(mean[2], expected[2])
    let fourth <- near(mean[3], expected[3])
    return first && second && third && fourth

test "the planted weights give the stated early and late means" [numbers=float64] =
    expect planted_mean([1.0, 0.0, 1.0], [0.0, 1.56, 0.78, 0.63])
    expect planted_mean([0.0, 1.0, 1.0], [0.0, 0.0, 1.14, 1.71])
    expect not planted_mean([0.0, 1.0, 1.0], [0.0, 1.56, 0.78, 0.63])

object Bracketings : Real 8

define flatten(found : D.Result[Problem, Alternatives]) : Real[Fin 8] !{} =
    case found
        D.Ok(readings) =>
            let early = readings.early
            let late = readings.late
            let probabilities = readings.probabilities
            return [early[0], early[1], early[2], late[0], late[1], late[2], probabilities[0], probabilities[1]]
        D.Err(_) =>
            let undefined <- Math.nan()
            return undefined * [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]

program bracketings(sentence : String[Fin Word], preference : Real[Fin Path]) : Word -> Bracketings
    let proofs = parse_normalized_proofs(Attachment, sentence, 2, ("S", preference))
    let readings <- alternatives(proofs)
    let summary <- flatten(readings)
    return summary

test "each proof is assigned to its bracketing with the rule probability" [numbers=float64] =
    expect bracketings(["we", "saw", "them"], [0.25, 0.75]) == [1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.25, 0.75] within 1e-12
    expect bracketings(["we", "saw", "them"], [0.6, 0.4]) == [1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.6, 0.4] within 1e-12

define reading_of(kind : Bracketing, mark : Real) : Reading !{} =
    return {bracketing = kind, events = [mark, 0.0, 1.0], probability = mark}

define refused(found : D.List[Reading], expected : Problem) : Bool !{} =
    let result <- collect(found)
    case result
        D.Err(problem) =>
            return problem == expected
        D.Ok(_) =>
            return false

define collected(found : D.List[Reading]) : Bool !{} =
    let result <- collect(found)
    case result
        D.Ok(readings) =>
            let probabilities = readings.probabilities
            return readings.early[0] == 0.25 && readings.late[0] == 0.75 && probabilities[0] == 0.25 && probabilities[1] == 0.75
        D.Err(_) =>
            return false

define collection_cases() : Bool !{} =
    let early <- reading_of(EarlyAttachment, 0.25)
    let late <- reading_of(LateAttachment, 0.75)
    let unattached <- reading_of(Unattached, 0.5)
    let double <- reading_of(DoubleAttachment, 0.5)
    let either_order <- collected(D.Cons(late, D.Cons(early, D.Nil)))
    let in_order <- collected(D.Cons(early, D.Cons(late, D.Nil)))
    let no_proofs <- refused(D.Nil, MissingBracketing)
    let no_late <- refused(D.Cons(early, D.Nil), MissingBracketing)
    let no_early <- refused(D.Cons(late, D.Nil), MissingBracketing)
    let two_early <- refused(D.Cons(early, D.Cons(late, D.Cons(early, D.Nil))), RepeatedBracketing)
    let two_late <- refused(D.Cons(late, D.Cons(early, D.Cons(late, D.Nil))), RepeatedBracketing)
    let no_attachment <- refused(D.Cons(early, D.Cons(unattached, D.Cons(late, D.Nil))), UnclassifiedProof)
    let two_attachments <- refused(D.Cons(double, D.Nil), UnclassifiedProof)
    return either_order && in_order && no_proofs && no_late && no_early && two_early && two_late && no_attachment && two_attachments

test "collecting readings needs exactly one proof of each bracketing" =
    expect collection_cases()

object Definedness : Real 3

# Whether the probability of the early parse and one late mean are finite, and
# the probability itself where it is, -1 where it is not.
define definedness(law : ResponseLaw) : Real[Fin 3] !{} =
    let probability = law.probabilities[0]
    let means = law.means
    let probability_finite <- Math.finite(probability)
    let mean_finite <- Math.finite(means[1, 2])
    return [select(probability_finite, 1.0, 0.0), select(mean_finite, 1.0, 0.0), select(probability_finite, probability, -1.0)]

# The structural listing is read at `structural`, which the programs fix at
# the uniform preference; the tests also pass a vertex there.
program law_definedness(
    sentence : String[Fin Word], structural : Real[Fin Path], preference : Real[Fin Path],
) : Word -> Definedness
    let structure = parse_normalized_proofs(Attachment, sentence, 2, ("S", structural))
    let weighted = parse_normalized_proofs(Attachment, sentence, 2, ("S", preference))
    let law <- bracketed_law(structure, weighted, [0.2, 0.9], [0.2, 0.55, 1.05, 1.45], [1.2, 0.7])
    let summary <- definedness(law)
    return summary

test "the proofs of a grammatical sentence give a defined law" [numbers=float64] =
    expect law_definedness(["we", "saw", "them"], [0.5, 0.5], [0.25, 0.75]) == [1.0, 1.0, 0.25] within 1e-12
    expect law_definedness(["we", "saw", "them"], [0.5, 0.5], [0.999, 0.001]) == [1.0, 1.0, 0.999] within 1e-12

test "the law is defined at both vertices of the simplex" [numbers=float64] =
    expect law_definedness(["we", "saw", "them"], [0.5, 0.5], [1.0, 0.0]) == [1.0, 1.0, 1.0] within 1e-12
    expect law_definedness(["we", "saw", "them"], [0.5, 0.5], [0.0, 1.0]) == [1.0, 1.0, 0.0] within 1e-12

# Read at a vertex, the structural listing lacks the bracketing of probability
# zero, `collect` refuses with `MissingBracketing`, and the law is undefined.
test "a structural listing without both bracketings gives an undefined law" [numbers=float64] =
    expect law_definedness(["we", "saw", "them"], [1.0, 0.0], [0.25, 0.75]) == [0.0, 0.0, -1.0] within 1e-12
    expect law_definedness(["we", "saw", "them"], [0.0, 1.0], [0.25, 0.75]) == [0.0, 0.0, -1.0] within 1e-12

object Listing : Real 3

# The number of listed proofs and the mass of each bracketing among them, or
# -1 in every entry when a listed proof is unclassified.
define listing_summary(found : D.List[Reading]) : Real[Fin 3] !{} =
    let count <- D.fold_left[Reading, Real](tally, 0.0, found)
    let masses <- bracketing_mass(found)
    case masses
        D.Ok(probabilities) =>
            return [count, probabilities[0], probabilities[1]]
        D.Err(_) =>
            return [-1.0, -1.0, -1.0]
where
    define tally(sofar : Real, reading : Reading) : Real !{} =
        return sofar + 1.0

program listing(sentence : String[Fin Word], preference : Real[Fin Path]) : Word -> Listing
    let weighted = parse_normalized_proofs(Attachment, sentence, 2, ("S", preference))
    let found <- readings(weighted)
    let summary <- listing_summary(found)
    return summary

test "at a vertex the parser lists only the proof of positive weight" [numbers=float64] =
    expect listing(["we", "saw", "them"], [0.25, 0.75]) == [2.0, 0.25, 0.75] within 1e-12
    expect listing(["we", "saw", "them"], [1.0, 0.0]) == [1.0, 1.0, 0.0] within 1e-12
    expect listing(["we", "saw", "them"], [0.0, 1.0]) == [1.0, 0.0, 1.0] within 1e-12

define mass_cases() : Bool !{} =
    let early <- reading_of(EarlyAttachment, 0.25)
    let late <- reading_of(LateAttachment, 0.75)
    let double <- reading_of(DoubleAttachment, 0.5)
    let both <- listing_summary(D.Cons(late, D.Cons(early, D.Nil)))
    let only_early <- listing_summary(D.Cons(early, D.Nil))
    let none <- listing_summary(D.Nil)
    let repeated <- listing_summary(D.Cons(early, D.Cons(early, D.Nil)))
    let unclassified <- listing_summary(D.Cons(early, D.Cons(double, D.Nil)))
    let first <- same_listing(both, [2.0, 0.25, 0.75])
    let second <- same_listing(only_early, [1.0, 0.25, 0.0])
    let third <- same_listing(none, [0.0, 0.0, 0.0])
    let fourth <- same_listing(repeated, [2.0, 0.5, 0.0])
    let fifth <- same_listing(unclassified, [-1.0, -1.0, -1.0])
    return first && second && third && fourth && fifth
where
    define same_listing(observed : Real[Fin 3], expected : Real[Fin 3]) : Bool !{} =
        return observed[0] == expected[0] && observed[1] == expected[1] && observed[2] == expected[2]

test "a bracketing's mass sums its listed proofs and is zero when none is listed" =
    expect mass_cases()

object Law : Real 10

define law_summary(law : ResponseLaw) : Real[Fin 10] !{} =
    let p = law.probabilities
    let m = law.means
    return [p[0], p[1], m[0, 0], m[0, 1], m[0, 2], m[0, 3], m[1, 0], m[1, 1], m[1, 2], m[1, 3]]

# The preference that the driver forms from a log odds, as the logistic
# function of it and of its negation.
program logistic_law(sentence : String[Fin Word], log_odds : Real) : Word -> Law
    let preference = [sigmoid(log_odds), sigmoid(0.0 - log_odds)]
    let structure = parse_normalized_proofs(Attachment, sentence, 2, ("S", [0.5, 0.5]))
    let weighted = parse_normalized_proofs(Attachment, sentence, 2, ("S", preference))
    let law <- bracketed_law(structure, weighted, [0.2, 0.9], [0.2, 0.55, 1.05, 1.45], [1.2, 0.7])
    let summary <- law_summary(law)
    return summary

# In float64 the logistic function of 800 is 1 and that of -800 is 0, so a
# fitted log odds of that size reaches a vertex of the simplex.
test "a log odds whose logistic value reaches a vertex gives the law of one bracketing" [numbers=float64] =
    expect logistic_law(["we", "saw", "them"], 0.0) == [0.5, 0.5, 0.0, 1.56, 0.78, 0.63, 0.0, 0.0, 1.14, 1.71] within 1e-12
    expect logistic_law(["we", "saw", "them"], 800.0) == [1.0, 0.0, 0.0, 1.56, 0.78, 0.63, 0.0, 0.0, 1.14, 1.71] within 1e-12
    expect logistic_law(["we", "saw", "them"], -800.0) == [0.0, 1.0, 0.0, 1.56, 0.78, 0.63, 0.0, 0.0, 1.14, 1.71] within 1e-12

object Window : Real 2

program vertex_density(sentence : String[Fin Word], preference : Real[Fin Path], window : Real[Fin Tick]) : Word -> Window
    let structure = parse_normalized_proofs(Attachment, sentence, 2, ("S", [0.5, 0.5]))
    let weighted = parse_normalized_proofs(Attachment, sentence, 2, ("S", preference))
    let law <- bracketed_law(structure, weighted, [0.2, 0.9], [0.2, 0.55, 1.05, 1.45], [1.2, 0.7])
    let means = law.means
    let probabilities = law.probabilities
    marginalize path : Path <- Categorical(probs=probabilities)
        let center = means[path]
        observe window <- MultivariateNormal(loc=center, scale_tril=[[0.08, 0.0, 0.0, 0.0], [0.0, 0.08, 0.0, 0.0], [0.0, 0.0, 0.08, 0.0], [0.0, 0.0, 0.0, 0.08]])
    return probabilities

define window_weight(preference : Real[Fin Path], window : Real[Fin Tick]) : Real[Fin Path] * LogWeight !{} =
    handle score with W.weigh in
        vertex_density(["we", "saw", "them"], preference, window)

define window_log_density(preference : Real[Fin Path], window : Real[Fin Tick]) : Real !{} =
    let weighed <- window_weight(preference, window)
    let (_, log_mass) = weighed
    return weight_value(log_mass)

# At a vertex the mixture (9) has one component, so a window equal to that
# bracketing's mean has the density of a four-dimensional normal at its
# center, -4 log(0.08 sqrt(2 pi)), and a window equal to the other mean has
# that density times exp(-d / (2 0.08^2)), d the squared distance of the means.
define vertex_log_densities() : Bool !{} =
    let center = 0.0 - 4.0 * log(0.08 * sqrt(2.0 * 3.141592653589793))
    let early_at_early <- window_log_density([1.0, 0.0], [0.0, 1.56, 0.78, 0.63])
    let late_at_late <- window_log_density([0.0, 1.0], [0.0, 0.0, 1.14, 1.71])
    let late_at_early <- window_log_density([0.0, 1.0], [0.0, 1.56, 0.78, 0.63])
    let distance = 1.56 * 1.56 + 0.36 * 0.36 + 1.08 * 1.08
    let off = center - distance / (2.0 * 0.08 * 0.08)
    return abs(early_at_early - center) < 1e-9 && abs(late_at_late - center) < 1e-9 && abs(late_at_early - off) < 1e-6

test "the mixture at a vertex is the density of its one bracketing" [numbers=float64] =
    expect vertex_log_densities()

test "a completion keeps the attachment of its premises and a second attachment is refused" =
    expect carry(Unattached, EarlyAttachment) == EarlyAttachment
    expect carry(LateAttachment, Unattached) == LateAttachment
    expect carry(EarlyAttachment, LateAttachment) == DoubleAttachment
    expect attach_early(Unattached, Unattached) == EarlyAttachment
    expect attach_late(Unattached, LateAttachment) == DoubleAttachment
```

The mixture in (9) lets each parse predict a complete response and weights the predictions. An analysis can instead average the predictors over parses before any response is computed. [The semiring example](../../benchmarks/semiring_example.py) does so: it evaluates a chart in the [expectation semiring](../../../../packages/state_measures/src/state_measures/weighted.qvr.md) to obtain expected rule counts, fits a linear readout to them, and then changes the distribution over analyses without rebuilding the chart.

The two methods agree in their mean response whenever the response is linear in the counts, as it is in (5). But they differ as distributions over recordings, since (9) places each trial near one of two means, whereas a response to expected counts places every trial near $\hat{y}$. For a likelihood that weights the complete response of each alternative analysis outside a program, use the mixtures of [`observation`](https://github.com/quivers-dev/timeseries/blob/v0.1.0/packages/observation/src/observation.qvr.md). The [recording examples](../../../recordings/src/recordings.qvr.md) apply the same pipeline to data.
