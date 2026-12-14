# Estimating attachment and completion weights

A response recorded at one word can reflect more than one parser operation, and which operations occurred there depends on an analysis that the experimenter does not observe. In *we saw them*, a parser that combines *we* with *saw* attaches at the second word and completes the sentence at the third, while a parser that combines *saw* with *them* does both at the third. Under the second analysis, attachment and completion contribute to the same response, and so no recording of that analysis alone can separate their weights.

This example states the problem as a single generative model and fits it. We treat the analysis of each trial as a latent variable drawn from a distribution over parses, we give attachment and completion one coefficient each, and we estimate the distribution and the coefficients jointly from the recordings. The model is a [QVR](https://quivers.dev/reference/qvr/) [probabilistic program](https://quivers.dev/reference/qvr/probabilistic-programs/) over a [weighted deduction](https://quivers.dev/guides/deduction/): the deduction enumerates the parses, an interpretation of its proofs counts the two operations, [`timecourse`](../packages/timecourse/timecourse.qvr.md) places the counts on the trial clock, and [`response_models.encoding`](../packages/response_models/response_models/encoding.qvr.md) turns the resulting events into a mean for each acquisition time. A [Python driver](fit_parse_timecourse.py) checks the program's log joint density against a direct calculation and then recovers planted parameters from three synthetic trials.

## A grammar with two bracketings

The deduction `Attachment` assigns the words $w_1 w_2 w_3$ = *we saw them* the categories `X`, `Y`, and `Z` and derives the start category `S` in two ways. In the *early bracketing* $d_E$, `left_pair` combines *we* and *saw* over the span $(0, 2)$ and `finish_early` adds *them*. In the *late bracketing* $d_L$, `right_pair` combines *saw* and *them* over the span $(1, 3)$ and `finish_late` adds *we*. Both proofs reach the goal `span(0, 3, S)` only at the third word.

The option `normalize=lhs` makes the rules that share a conclusion category a probability distribution, as in a [probabilistic context-free grammar](https://en.wikipedia.org/wiki/Probabilistic_context-free_grammar) (see [production probabilities per left-hand side](https://quivers.dev/guides/deduction/#production-probabilities-per-left-hand-side)). Only `S` is the conclusion of more than one rule, so the grammar has one free probability vector $\theta = (\theta_E, \theta_L)$ over `finish_early` and `finish_late`, and every other rule and lexical entry has probability one. The probability of a proof is the product of the probabilities of its rules, which gives

$$
P(d_E \mid \theta) = \theta_E, \qquad P(d_L \mid \theta) = \theta_L, \qquad \theta_E + \theta_L = 1. \tag{1}
$$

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

We read two kinds of event from a proof: an *attachment*, in which a rule combines two adjacent words, and a *completion*, in which a rule derives `S`. The interpretation `structural_events` computes the vector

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

`response_mean` places $A_2$ at the onset $s_2$ of word two and $A_3$ at the onset $s_3$ of word three, as [`Event`](../packages/timecourse/timecourse.qvr.md) entries on the trial clock. Both marks carry the availability index 3, because the counts are read from a completed proof and no proof is complete before the third word. The mean at acquisition time $t_j$ is the [convolution](https://en.wikipedia.org/wiki/Convolution) of this event train with a lag kernel $h$, evaluated at $t_j$ by [`sample_points`](../packages/response_models/response_models/encoding.qvr.md):

$$
\mu_j(d; \beta) = A_2(d) h(t_j - s_2) + A_3(d) h(t_j - s_3). \tag{5}
$$

The kernel `pulse` is the unit-height triangle of [`triangle_value`](../packages/response_models/response_models/encoding.qvr.md) with its peak at a lag of $1/3$ and its end at a lag of $1$, scaled by $4/3$:

$$
h(\tau) = \tfrac{4}{3} \max\Bigl(0, \min\bigl(3\tau, \tfrac{3}{2}(1 - \tau)\bigr)\Bigr) = \max\bigl(0, \min(4\tau, 2 - 2\tau)\bigr). \tag{6}
$$

It is zero for $\tau \leq 0$ and $\tau \geq 1$, rises to $4/3$ at $\tau = 1/3$, and has area $2/3$.

`alternatives` walks the list of weighted proofs that the parser returns, evaluates (2) on each, and files the proof as early when $a_2 > 0$ and as late otherwise. `proof_responses` then applies (5) to each bracketing. Writing $B_{ij} = h(t_j - s_i)$ for the kernel evaluated at every pair of onset and acquisition time, the two mean vectors are

$$
\mu_E(\beta) = \beta_a B_{2\cdot} + \beta_c B_{3\cdot}, \qquad \mu_L(\beta) = (\beta_a + \beta_c) B_{3\cdot}. \tag{7}
$$

Equation (7) restates the identification problem. The late bracketing depends on $\beta$ only through $\beta_a + \beta_c$, and it is the early bracketing, in which attachment has its own onset, that separates the two coefficients.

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

We note three aspects of (8). First, the prior on $\beta$ is written in the program as a [multivariate normal](https://en.wikipedia.org/wiki/Multivariate_normal_distribution) with `scale_tril` equal to $2 I_2$, that is, two independent normal coefficients with standard deviation 2. Second, the noise argument $\Lambda$ is likewise a lower-triangular factor, so the covariance of a trial is $\Lambda \Lambda^\top$ and noise correlated across acquisitions needs no change to the program. Third, $\pi(\theta)$ is the distribution over proofs that [`parse_normalized_proofs`](https://quivers.dev/guides/deduction/#returning-weighted-proofs) returns when $\theta$ is bound to the productions of `S`: each proof's weight divided by the total weight of the proofs of the goal, in the order early, late. By (1) the total is one for this grammar, and so $\pi(\theta) = \theta$.

The [Dirichlet](https://en.wikipedia.org/wiki/Dirichlet_distribution) prior with unit concentrations is uniform on the simplex, with density 1.

The program does not sample $z_r$. The `marginalize` block sums it out of each trial's likelihood (see [exact marginalization](https://quivers.dev/reference/qvr/probabilistic-programs/#exact-marginalization)), which leaves a two-component [mixture](https://en.wikipedia.org/wiki/Mixture_model) over parses,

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

## Fitting three synthetic trials

The [Python driver](fit_parse_timecourse.py) loads this module, builds a small data set by hand, and fits (10). We describe the data set exactly, since the checks depend on it. The onsets are $s = (0.2, 0.9)$ and the acquisition times are $t = (0.2, 0.55, 1.05, 1.45)$, so that by (6)

$$
B = \begin{pmatrix} 0 & 1.3 & 0.3 & 0 \\ 0 & 0 & 0.6 & 0.9 \end{pmatrix}. \tag{11}
$$

The planted coefficients are $\beta^\ast = (1.2, 0.7)$, for which (7) gives $\mu_E(\beta^\ast) = (0, 1.56, 0.78, 0.63)$ and $\mu_L(\beta^\ast) = (0, 0, 1.14, 1.71)$. The recording has $R = 3$ trials: the first two are $\mu_E(\beta^\ast)$ and the third is $\mu_L(\beta^\ast)$. No noise is added to them. The noise factor $\Lambda = 0.08 I_4$ enters only the likelihood, and no value of $\theta$ is planted: the driver fixes which bracketing produced each trial.

The driver does three things with these trials.

First, it checks the density. At the starting point it computes (10) through the program and again directly in PyTorch from (7), (9), and the prior on $\beta$, and it requires the two values and their gradients to agree and neither gradient to vanish. The direct calculation omits $\log p(\theta)$, which is zero under the uniform prior.

Second, it fits the parameters. It writes $\theta = (\sigma(\ell), \sigma(-\ell))$ for an unconstrained log odds $\ell$, with $\sigma$ the [logistic function](https://en.wikipedia.org/wiki/Logistic_function), starts from $\ell = -0.3$ and $\beta = (0.55, 0.45)$, and maximizes (10) with [L-BFGS](https://en.wikipedia.org/wiki/Limited-memory_BFGS) ([Liu & Nocedal, 1989](https://doi.org/10.1007/BF01589116)) for at most 35 iterations under a strong [Wolfe](https://en.wikipedia.org/wiki/Wolfe_conditions) line search. The result is a [posterior mode](https://en.wikipedia.org/wiki/Maximum_a_posteriori_estimation) in $(\theta, \beta)$. The driver requires the fitted coefficients to lie within 0.005 of $\beta^\ast$ and the fitted probabilities to lie within 0.005 of $(2/3, 1/3)$. The second target follows from the data: the two component means differ by much more than the noise scale, each trial is thus attributed almost entirely to one bracketing, and the mode of $\theta$ under a uniform prior is then close to the proportion of trials of each kind.

Third, it runs the model forward. It checks that the forecast returned by `parse_response` equals $\hat{y}$ computed from the fitted parameters. It then sets the random seed to 12, draws one recording from `simulate_response` at those parameters, and requires the draw to have the shape of the data (three trials by four acquisitions) and finite entries.

A potential worry is that recordings without noise make this recovery uninformative. While they do make it easy, the fit is meant as a check on the program and not as an assessment of the estimator: it shows that the density QVR computes is the one in (10) and that its mode lies where (7) and (9) place it. It does not show how the estimates behave under noise comparable to the separation of the two bracketings, for which `simulate_response` supplies draws.

Run the driver from the repository root in an environment with `quivers[layers]==0.89.0`:

```sh
python examples/fit_parse_timecourse.py
```

## Tests

The test below evaluates `response_mean` on the event vectors in (3) with the driver's onsets, acquisition times, and planted coefficients, and compares the result with the means derived from (7) and (11).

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
```

The mixture in (9) lets each parse predict a complete response and weights the predictions. An analysis can instead average the predictors over parses before any response is computed. [The semiring example](semiring_example.py) takes that route: it evaluates a chart in the [expectation semiring](../packages/state_measures/state_measures/weighted.qvr.md) to obtain expected rule counts, fits a linear readout to them, and then changes the distribution over analyses without rebuilding the chart. The two routes agree in their mean response whenever the response is linear in the counts, as it is in (5). But they differ as distributions over recordings: (9) places each trial near one of two means, whereas a response to expected counts places every trial near $\hat{y}$. For a likelihood that weights the complete response of each alternative analysis outside a program, see `mixture` in [`response_models.likelihood`](../packages/response_models/response_models/likelihood.qvr.md); for the same pipeline on recorded data, see the [recording examples](recordings/README.md).

## References

- Liu, D. C., & Nocedal, J. (1989). On the limited memory BFGS method for large scale optimization. *Mathematical Programming*, 45(1–3), 503–528. [doi:10.1007/BF01589116](https://doi.org/10.1007/BF01589116)
