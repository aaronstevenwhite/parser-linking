---
title: "Two histories with the same number of dependencies"
description: "Build a detailed model over dependency identities that averages to a count-based one, and an EEG experiment that separates them."
---

A model of a brain response that distinguishes more parser histories need not make a different prediction for an experiment than a model that distinguishes fewer. A parser's history can be described by the number of dependencies open at each time or by the identities of those dependencies, and histories that agree on the first description can differ on the second. This module constructs a model of responses over dependency identities whose average over such histories is a given model over counts, together with an experiment whose recordings have different distributions under the two models.

## Histories with a common view

Let $q$ map a detailed history $f$ to the history $c = q(f)$ of counts, keeping the time of each event and the number of words available at it. Let $\rho(f \mid c)$ be a distribution over the detailed histories with $q(f) = c$. A detailed model $L_f$ of the responses is a refinement of a model $L_c$ based on counts, relative to $\rho$, if, for every set $B$ of recordings,

$$\sum_{f:\, q(f) = c} \rho(f \mid c)\, L_f(B \mid f) = L_c(B \mid c).$$

This is the finite case of the condition that the [page on observational equivalence](refinement_example/equivalence.qvr.md) states for an arbitrary view.

The types in the block below represent the two descriptions. A `Trace[h](Counts)` is a list of frames, each of which holds a time, the number of words available, and a count. A `Trace[h](Identities)` holds the list of open dependencies in place of the count, where a `Dependency` records a label and the time at which the dependency was opened. The index `h` is the [`Horizon`](../../../packages/state_measures/src/state_measures.qvr.md#horizons) of `state_measures`, which records whether a history was observed at a prefix or on a completed analysis.

`counts` implements $q$. It replaces each list of dependencies by its length and leaves the times, the available words, and `h` unchanged, so the type checker establishes that taking counts cannot turn a history of one horizon into a history of the other.

`fiber` constructs $\rho$ from a history of counts and a list of detailed histories with weights. It returns `DifferentHistory` if a listed history does not have the given counts, where two histories of counts agree only if their frames have equal times, equal numbers of available words, and equal counts. It returns `InvalidWeight` if a weight is negative or not finite, or if the sum of the weights is not finite, and `EmptyFiber` if the weights sum to zero, which includes the empty list.

The members are read in order, each for its counts and then for its weight, and the first refused member decides the problem that `fiber` returns. On success it keeps the unnormalized weights together with their sum, and $\rho$ assigns each listed history its weight divided by that sum. `fiber` does not check that the listed histories are distinct or that they exhaust the histories with the given counts.

`lift` applies a model based on counts to a detailed history by composing it with `counts`. None of these definitions has an effect.

```qvr
import std.data as D
import std.math as Math
import state_measures as M
import std.weights as W

index Detail = Counts | Identities

family Dependency : Type
    constructor Opened : String * Real -> Dependency
family Frame[A : Type] : Type
    constructor At : Real * Int * A -> Frame[A]

family Trace[h : M.Horizon](r : Detail) : Type
    constructor CountTrace : D.List[Frame[Int]] -> Trace[h](Counts)
    constructor DependencyTrace : D.List[Frame[D.List[Dependency]]] -> Trace[h](Identities)

family WeightedTrace[h : M.Horizon] : Type
    constructor Weighted : Trace[h](Identities) * Real -> WeightedTrace[h]

family Problem : Type deriving (Eq)
    constructor DifferentHistory : Problem
    constructor InvalidWeight : Problem
    constructor EmptyFiber : Problem
    constructor InvalidProbability : Problem
    constructor UnexpectedHistory : Problem

family Fiber[h : M.Horizon] : Type
    constructor Compatible : Trace[h](Counts) * D.List[WeightedTrace[h]] * Real -> Fiber[h]

define count(frame : Frame[D.List[Dependency]]) : Frame[Int] !{} =
    let At(at, available, dependencies) = frame
    let pending <- D.length[Dependency](dependencies)
    return At(at, available, pending)

define project_frames(frames : D.List[Frame[D.List[Dependency]]]) : D.List[Frame[Int]] !{} =
    D.List.map[Frame[D.List[Dependency]], Frame[Int]](count, frames)

define counts[h : M.Horizon](fine : Trace[h](Identities)) : Trace[h](Counts) !{} =
    let DependencyTrace(frames) = fine
    let history <- project_frames(frames)
    return CountTrace(history)

define same_frame(left : Frame[Int], right : Frame[Int]) : Bool !{} =
    let At(a, n, x) = left
    let At(b, m, y) = right
    return a == b && n == m && x == y

define same_frames(left : D.List[Frame[Int]], right : D.List[Frame[Int]]) : Bool !{} =
    D.List.eq[Frame[Int]](same_frame, left, right)

define same_history[h : M.Horizon](left : Trace[h](Counts), right : Trace[h](Counts)) : Bool !{} =
    let CountTrace(a) = left
    let CountTrace(b) = right
    same_frames(a, b)

define weight_sum[h : M.Horizon]( coarse : Trace[h](Counts), members : D.List[WeightedTrace[h]]) : D.Result[Problem, Real] !{} =
    let summed <- D.fold_left[WeightedTrace[h], D.Result[Problem, Real]](add, D.Ok(0.0), members)
    case summed
        D.Err(problem) =>
            return D.Err(problem)
        D.Ok(total) =>
            let finite <- Math.finite(total)
            if not finite then
                return D.Err(InvalidWeight)
            else
                if total > 0.0 then
                    return D.Ok(total)
                else
                    return D.Err(EmptyFiber)
where
    define add(partial : D.Result[Problem, Real], member : WeightedTrace[h]) : D.Result[Problem, Real] !{} =
        case partial
            D.Err(problem) =>
                return D.Err(problem)
            D.Ok(total) =>
                let Weighted(trace, weight) = member
                let candidate <- counts[h](trace)
                let matches <- same_history[h](coarse, candidate)
                let finite <- Math.finite(weight)
                if not matches then
                    return D.Err(DifferentHistory)
                else
                    if not finite || weight < 0.0 then
                        return D.Err(InvalidWeight)
                    else
                        return D.Ok(total + weight)

define fiber[h : M.Horizon]( coarse : Trace[h](Counts), weighted : D.List[WeightedTrace[h]]) : D.Result[Problem, Fiber[h]] !{} =
    let total <- weight_sum[h](coarse, weighted)
    case total
        D.Err(problem) =>
            return D.Err(problem)
        D.Ok(mass) =>
            return D.Ok(Compatible(coarse, weighted, mass))

define lift[h : M.Horizon, Law : Type]( link : Trace[h](Counts) -> Law !{}, fine : Trace[h](Identities)) : Law !{} =
    let coarse <- counts[h](fine)
    link(coarse)
```

## Refining a mixture of two responses

Suppose that each recording follows one of two distributions, an early and a late response, and that the model based on counts gives the late one probability $\pi$. Let $D(f)$ be 1 or 0 according to a property of the detailed history, and let $p = \sum_f \rho(f \mid c) D(f)$. The detailed model

$$\pi_f = \pi + \gamma\, (D(f) - p)$$

has average $\pi$ under $\rho$ for any $\gamma$, since $D(f) - p$ has mean zero. Because each recording as a whole comes from one of the two distributions, the probability of the late response determines the distribution of entire recordings, and the refinement equation above thus holds for every set $B$.

A `BinaryLaw[L]` holds the early response, the late response, and the probability of the late one, for any type `L` of responses. The indicator $D$ is a function from a detailed history to a `D.Result[Problem, Bool]`, so that an indicator defined only for histories of one form can refuse the others. `centered` constructs the detailed model from a `Fiber`, a `BinaryLaw`, the coefficient $\gamma$, and the indicator, and it computes $p$ from the fiber.

`centered` returns `InvalidProbability` unless $\pi$, $\pi - \gamma p$, and $\pi + \gamma (1 - p)$ all lie in $[0, 1]$, that is, unless $\pi$ and $\pi_f$ are probabilities for both values of $D$. The requirement applies even if one of the values has probability zero under $\rho$, so that the model can also be used with another distribution over the same histories. If the indicator refuses a history of the fiber, `centered` returns that refusal.

`fine_law` evaluates $\pi_f$ at a detailed history. It returns `DifferentHistory` if the counts of that history differ from those of the reference, and it returns the indicator's refusal if the indicator refuses the history. `marginal_law` takes a second `Fiber` over the same history of counts, which represents an experiment in which $D$ has average $p'$, and returns the model in which the late response has probability $\pi + \gamma (p' - p)$. It returns `DifferentHistory` if the two fibers have different counts.

The module does not prove, for arbitrary fibers, that the detailed model has average $\pi$ under $\rho$ or that a second fiber gives $\pi + \gamma (p' - p)$. The tests of the next section check both identities at one pair of histories, and a property there checks both for that pair under generated weights, probabilities, and coefficients. The following block defines `BinaryLaw`, `centered`, `fine_law`, and `marginal_law`.

```qvr
family BinaryLaw[L : Type] : Type
    constructor SplitLaw : L * L * Real -> BinaryLaw[L]

family Refinement[L : Type, h : M.Horizon] : Type
    constructor Centered : Trace[h](Counts) * BinaryLaw[L] * Real * Real * (Trace[h](Identities) -> D.Result[Problem, Bool] !{}) -> Refinement[L, h]

define expectation[h : M.Horizon]( terms : D.List[WeightedTrace[h]], total : Real, indicator : Trace[h](Identities) -> D.Result[Problem, Bool] !{}) : D.Result[Problem, Real] !{} =
    D.fold_left[WeightedTrace[h], D.Result[Problem, Real]](add, D.Ok(0.0), terms)
where
    define add(partial : D.Result[Problem, Real], term : WeightedTrace[h]) : D.Result[Problem, Real] !{} =
        case partial
            D.Err(problem) =>
                return D.Err(problem)
            D.Ok(acc) =>
                let Weighted(trace, weight) = term
                let read <- indicator(trace)
                case read
                    D.Err(problem) =>
                        return D.Err(problem)
                    D.Ok(active) =>
                        let contribution = select(active, weight / total, 0.0)
                        return D.Ok(acc + contribution)

define probability(p : Real) : Bool !{} =
    return 0.0 <= p && p <= 1.0

define centered[L : Type, h : M.Horizon]( reference : Fiber[h], generic : BinaryLaw[L], gamma : Real, indicator : Trace[h](Identities) -> D.Result[Problem, Bool] !{}) : D.Result[Problem, Refinement[L, h]] !{} =
    let Compatible(coarse, samples, total) = reference
    let mean <- expectation[h](samples, total, indicator)
    case mean
        D.Err(problem) =>
            return D.Err(problem)
        D.Ok(p) =>
            let SplitLaw(_, _, base) = generic
            let valid <- probability(base)
            let low <- probability(base - gamma * p)
            let high <- probability(base + gamma * (1.0 - p))
            if valid && low && high then
                return D.Ok(Centered(coarse, generic, p, gamma, indicator))
            else
                return D.Err(InvalidProbability)

define fine_law[L : Type, h : M.Horizon]( refined : Refinement[L, h], fine : Trace[h](Identities)) : D.Result[Problem, BinaryLaw[L]] !{} =
    let Centered(coarse, generic, p, gamma, indicator) = refined
    let SplitLaw(early, late, base) = generic
    let projected <- counts[h](fine)
    let matches <- same_history[h](coarse, projected)
    if matches then
        let read <- indicator(fine)
        case read
            D.Err(problem) =>
                return D.Err(problem)
            D.Ok(active) =>
                let weight = base + gamma * (select(active, 1.0, 0.0) - p)
                return D.Ok(SplitLaw(early, late, weight))
    else
        return D.Err(DifferentHistory)

define marginal_law[L : Type, h : M.Horizon]( refined : Refinement[L, h], design : Fiber[h]) : D.Result[Problem, BinaryLaw[L]] !{} =
    let Centered(reference, generic, p, gamma, indicator) = refined
    let SplitLaw(early, late, base) = generic
    let Compatible(coarse, samples, total) = design
    let matches <- same_history[h](reference, coarse)
    if matches then
        let mean <- expectation[h](samples, total, indicator)
        case mean
            D.Err(problem) =>
                return D.Err(problem)
            D.Ok(changed) =>
                return D.Ok(SplitLaw(early, late, base + gamma * (changed - p)))
    else
        return D.Err(DifferentHistory)
```

## An experiment that distinguishes the two models

Let 1, 2, and 1 dependencies be open at 0, 1, and 2 seconds, with 1, 2, and 3 words available. In one history, the older dependency remains open at the end, and in the other, the younger one does. `example_trace` builds the two histories, and `older_survives` implements $D$, which is 1 for the first: it returns true when the single dependency in the third frame was opened at time 0. It is defined only for histories of this form, and it returns `UnexpectedHistory` for a history that does not have exactly three frames or whose third frame does not hold exactly one open dependency.

With the two histories equally probable, $p = 1/2$. Let $\pi = 2/5$ and $\gamma = 1/5$. The detailed model then gives the late response probability $1/2$ in the first history and $3/10$ in the second, with average $2/5$. If an experiment makes the first history three times as probable as the second, so that $p' = 3/4$, the probability becomes

$$\tfrac25 + \tfrac15\big(\tfrac34 - \tfrac12\big) = \tfrac{9}{20},$$

while the model based on counts still predicts $2/5$.

Each response is represented by a single EEG recording of four samples, $(0, 1, 0, 0)$ for the early response and $(0, 0, 1, 0)$ for the late one. `mass` gives the probability that a `BinaryLaw` assigns to a recorded window. It is the weight of the program `window_law`, which marginalizes the response with a `Categorical` and observes the window under the declared distribution `Recorded`, whose log mass is zero at its own window and negative infinity elsewhere. `mass` reads that weight by running the program under `std.weights.weigh`.

Both recordings are zero at the first and last samples, so a recording of those samples alone would have the same distribution under the two models in any experiment. A test checks this statement for the calibration law and for the law of the changed design.

The first test evaluates `compares`, which checks four equalities to within $10^{-12}$ in double precision: (i) under the reference distribution, the detailed model gives the early and late recordings the probabilities $3/5$ and $2/5$ of the model based on counts; (ii) the late response has probability $1/2$ in the first history and $3/10$ in the second; (iii) the changed design gives $9/20$; and (iv) $\gamma = 0$ returns $\pi = 2/5$ in the first history. It also requires `centered` to reject $\gamma = 1$ with `InvalidProbability`, since that coefficient would give the second history the probability $-1/10$.

Seven tests reach the refusals of `fiber`, `fine_law`, and `marginal_law`. They use `shifted_trace`, which has the open dependencies and available words of the first history and its third frame at 2.5 seconds in place of 2. `fiber` returns `EmptyFiber` for the empty list, `InvalidWeight` for a member of weight $-1$ and for a member of infinite weight, and `DifferentHistory` when `shifted_trace` is listed with the first history. A member of infinite weight followed by `shifted_trace` gives `InvalidWeight`, since each member's weight is checked as it is added and before a later member is read.

`fine_law` applied to `shifted_trace`, and `marginal_law` applied to a fiber over the counts of `shifted_trace`, both return `DifferentHistory` for the refinement with $\gamma = 1/5$. A history that differs from the first only in having 2 words available in its third frame is likewise refused by `fiber` with `DifferentHistory`. `centered` returns `InvalidProbability` for $\pi = 4/5$ with $\gamma = 4/5$, whose refined probability exceeds one in the first history, and for a base law with $\pi = 5/4$.

One test masks the two responses to the first and last samples and evaluates `mass` under the calibration law, with $\pi = 2/5$, and under the law of the changed design, with $9/20$. Both give the all-zero recording mass 1 and the late window mass 0 on the masked samples, while on the whole window the two laws give the late recording $2/5$ and $9/20$.

Two tests reach the refusals of `older_survives`. The indicator returns `UnexpectedHistory` for a history of two frames and for a history whose third frame holds two dependencies, and `fine_law` returns `DifferentHistory` for the latter, since its counts differ from the reference. The indicator also returns `UnexpectedHistory` for a history of no, one, or four frames and for a third frame with no open dependency.

The property draws four weights, a base probability, and a coefficient, and builds a reference fiber and a changed design over the two example histories from the absolute values of the weights. The base probability $b$ lies in $(0, 1]$ and the coefficient lies strictly between $-b(1 - b)$ and $b(1 - b)$, so every draw is an admissible model. The property requires `marginal_law` at the reference fiber to return $b$ exactly, `marginal_law` at the changed design to return $b + \gamma (q - p)$, and `fine_law` to return $b + \gamma (1 - p)$ and $b - \gamma p$ at the two histories, where $p$ and $q$ are the shares of the first history in the two fibers. A fiber whose weights are both zero must be refused as `EmptyFiber`.

The property thus supports the two identities for these two histories under the generated values. It draws no inadmissible coefficient, and the refusal of such a coefficient is covered by the fixed tests above. The following block defines the two example histories, the indicator, and the program `window_law`, and it states the tests and the property.

```qvr
family EEGWindow : Type = Real[Fin 4]

define choose_pending(survives : Bool, older : D.List[Dependency], younger : D.List[Dependency]) : D.List[Dependency] !{} =
    if survives then
        return older
    else
        return younger

define example_trace(survives : Bool) : Trace[M.Prefix](Identities) !{} =
    let older : Dependency = Opened("older", 0.0)
    let younger : Dependency = Opened("younger", 1.0)
    let a : D.List[Dependency] = D.Cons(older, D.Nil)
    let b : D.List[Dependency] = D.Cons(younger, D.Nil)
    let both = D.Cons(older, b)
    let remaining <- choose_pending(survives, a, b)
    return DependencyTrace(D.Cons(At(0.0, 1, a), D.Cons(At(1.0, 2, both), D.Cons(At(2.0, 3, remaining), D.Nil))))

# The indicator reads the one dependency open in the third and last frame, and
# refuses a history of any other shape.
define older_survives(trace : Trace[M.Prefix](Identities)) : D.Result[Problem, Bool] !{} =
    let DependencyTrace(frames) = trace
    case frames
        D.Cons(_, D.Cons(_, D.Cons(At(_, _, last), D.Nil))) =>
            case last
                D.Cons(Opened(_, at), D.Nil) =>
                    return D.Ok(at == 0.0)
                D.Nil =>
                    return D.Err(UnexpectedHistory)
                D.Cons(_, D.Cons(_, _)) =>
                    return D.Err(UnexpectedHistory)
        D.Nil =>
            return D.Err(UnexpectedHistory)
        D.Cons(_, D.Nil) =>
            return D.Err(UnexpectedHistory)
        D.Cons(_, D.Cons(_, D.Nil)) =>
            return D.Err(UnexpectedHistory)
        D.Cons(_, D.Cons(_, D.Cons(_, D.Cons(_, _)))) =>
            return D.Err(UnexpectedHistory)

object Response : FinSet 2
object Sample : FinSet 4
object Mixing : Real 2

# A single recorded window: log mass zero at the window, negative infinity at
# every other one.
distribution Recorded(window : Real[Fin 4]) : Real[Fin 4]
    define log_density(y : Real[Fin 4]) : Real !{} =
        return select(sum(abs(y - window)) == 0.0, 0.0, log(0.0))

# The whole window comes from the early or the late response, and the response
# is summed out, so a run's weight is the log probability of the window.
program window_law(early : Real[Fin 4], late : Real[Fin 4], late_probability : Real, window : Real[Fin 4]) : Sample -> Mixing
    let probabilities = [1.0 - late_probability, late_probability]
    let responses = [early, late]
    marginalize response : Response <- Categorical(probs=probabilities)
        let center = responses[response]
        observe window <- Recorded(window=center)
    return probabilities

define window_weight(law : BinaryLaw[EEGWindow], window : EEGWindow) : Real[Fin 2] * LogWeight !{} =
    let SplitLaw(first, second, weight) = law
    handle score with W.weigh in
        window_law(first, second, weight, window)

define mass(law : BinaryLaw[EEGWindow], window : EEGWindow) : Real !{} =
    let weighed <- window_weight(law, window)
    let (_, log_mass) = weighed
    return exp(weight_value(log_mass))

define equal(x : Real, y : Real) : Bool !{} =
    return abs(x - y) < 1e-12

define compares() : Bool !{} =
    let older <- example_trace(true)
    let younger <- example_trace(false)
    let shared <- counts[M.Prefix](older)
    let reference <- fiber[M.Prefix](shared, D.Cons(Weighted(older, 1.0), D.Cons(Weighted(younger, 1.0), D.Nil)))
    let changed <- fiber[M.Prefix](shared, D.Cons(Weighted(older, 3.0), D.Cons(Weighted(younger, 1.0), D.Nil)))
    let early_window : EEGWindow = [0.0, 1.0, 0.0, 0.0]
    let late_window : EEGWindow = [0.0, 0.0, 1.0, 0.0]
    let base : BinaryLaw[EEGWindow] = SplitLaw(early_window, late_window, 0.4)
    case (reference, changed)
        (D.Ok(ref), D.Ok(design)) =>
            let refinement <- centered[EEGWindow, M.Prefix](ref, base, 0.2, older_survives)
            let generic <- centered[EEGWindow, M.Prefix](ref, base, 0.0, older_survives)
            let impossible <- centered[EEGWindow, M.Prefix](ref, base, 1.0, older_survives)
            case (refinement, generic, impossible)
                (D.Ok(fine), D.Ok(zero), D.Err(InvalidProbability)) =>
                    let calibration <- marginal_law[EEGWindow, M.Prefix](fine, ref)
                    let comparison <- marginal_law[EEGWindow, M.Prefix](fine, design)
                    let one <- fine_law[EEGWindow, M.Prefix](fine, older)
                    let two <- fine_law[EEGWindow, M.Prefix](fine, younger)
                    let resting <- fine_law[EEGWindow, M.Prefix](zero, older)
                    case (calibration, comparison, one, two, resting)
                        (D.Ok(cal), D.Ok(SplitLaw(_, _, shifted)), D.Ok(SplitLaw(_, _, p_a)), D.Ok(SplitLaw(_, _, p_b)), D.Ok(SplitLaw(_, _, p_zero))) =>
                            let p <- mass(cal, early_window)
                            let q <- mass(cal, late_window)
                            let early <- equal(p, 0.6)
                            let late <- equal(q, 0.4)
                            let shift <- equal(shifted, 0.45)
                            let old <- equal(p_a, 0.5)
                            let young <- equal(p_b, 0.3)
                            let at_zero <- equal(p_zero, 0.4)
                            return early && late && shift && old && young && at_zero
                        _ =>
                            return false
                _ =>
                    return false
        _ =>
            return false

test "refining a whole EEG window preserves the calibration mixture" [numbers=float64] =
    expect compares()

define shifted_trace() : Trace[M.Prefix](Identities) !{} =
    let older : Dependency = Opened("older", 0.0)
    let younger : Dependency = Opened("younger", 1.0)
    let a : D.List[Dependency] = D.Cons(older, D.Nil)
    let both = D.Cons(older, D.Cons(younger, D.Nil))
    return DependencyTrace(D.Cons(At(0.0, 1, a), D.Cons(At(1.0, 2, both), D.Cons(At(2.5, 3, a), D.Nil))))

define fiber_problem(weighted : D.List[WeightedTrace[M.Prefix]], expected : Problem) : Bool !{} =
    let older <- example_trace(true)
    let shared <- counts[M.Prefix](older)
    let built <- fiber[M.Prefix](shared, weighted)
    case built
        D.Err(problem) =>
            return problem == expected
        D.Ok(_) =>
            return false

define empty_fiber() : Bool !{} =
    fiber_problem(D.Nil, EmptyFiber)

define negative_weight() : Bool !{} =
    let older <- example_trace(true)
    fiber_problem(D.Cons(Weighted(older, -1.0), D.Nil), InvalidWeight)

define foreign_member() : Bool !{} =
    let older <- example_trace(true)
    let moved <- shifted_trace()
    fiber_problem(D.Cons(Weighted(older, 1.0), D.Cons(Weighted(moved, 1.0), D.Nil)), DifferentHistory)

define reference_refinement() : D.Result[Problem, Refinement[EEGWindow, M.Prefix]] !{} =
    let older <- example_trace(true)
    let younger <- example_trace(false)
    let shared <- counts[M.Prefix](older)
    let reference <- fiber[M.Prefix](shared, D.Cons(Weighted(older, 1.0), D.Cons(Weighted(younger, 1.0), D.Nil)))
    let base : BinaryLaw[EEGWindow] = SplitLaw([0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], 0.4)
    case reference
        D.Ok(ref) =>
            centered[EEGWindow, M.Prefix](ref, base, 0.2, older_survives)
        D.Err(problem) =>
            return D.Err(problem)

define foreign_history() : Bool !{} =
    let moved <- shifted_trace()
    let moved_counts <- counts[M.Prefix](moved)
    let design <- fiber[M.Prefix](moved_counts, D.Cons(Weighted(moved, 1.0), D.Nil))
    let refinement <- reference_refinement()
    case (refinement, design)
        (D.Ok(fine), D.Ok(other)) =>
            let detailed <- fine_law[EEGWindow, M.Prefix](fine, moved)
            let marginal <- marginal_law[EEGWindow, M.Prefix](fine, other)
            case (detailed, marginal)
                (D.Err(first), D.Err(second)) =>
                    return first == DifferentHistory && second == DifferentHistory
                _ =>
                    return false
        _ =>
            return false

define endpoints(law : BinaryLaw[EEGWindow]) : BinaryLaw[EEGWindow] !{} =
    let SplitLaw(early, late, weight) = law
    let kept : EEGWindow = [1.0, 0.0, 0.0, 1.0]
    return SplitLaw(early * kept, late * kept, weight)

define endpoint_masses() : Bool !{} =
    let older <- example_trace(true)
    let younger <- example_trace(false)
    let shared <- counts[M.Prefix](older)
    let changed <- fiber[M.Prefix](shared, D.Cons(Weighted(older, 3.0), D.Cons(Weighted(younger, 1.0), D.Nil)))
    let refinement <- reference_refinement()
    let late_window : EEGWindow = [0.0, 0.0, 1.0, 0.0]
    let silent : EEGWindow = [0.0, 0.0, 0.0, 0.0]
    let coarse : BinaryLaw[EEGWindow] = SplitLaw([0.0, 1.0, 0.0, 0.0], late_window, 0.4)
    case (refinement, changed)
        (D.Ok(fine), D.Ok(design)) =>
            let comparison <- marginal_law[EEGWindow, M.Prefix](fine, design)
            case comparison
                D.Ok(detailed) =>
                    let whole_coarse <- mass(coarse, late_window)
                    let whole_detailed <- mass(detailed, late_window)
                    let ends_coarse <- endpoints(coarse)
                    let ends_detailed <- endpoints(detailed)
                    let silent_coarse <- mass(ends_coarse, silent)
                    let silent_detailed <- mass(ends_detailed, silent)
                    let late_coarse <- mass(ends_coarse, late_window)
                    let late_detailed <- mass(ends_detailed, late_window)
                    let separated <- equal(whole_coarse, 0.4)
                    let shifted <- equal(whole_detailed, 0.45)
                    let first <- equal(silent_coarse, 1.0)
                    let second <- equal(silent_detailed, 1.0)
                    return separated && shifted && first && second && late_coarse == 0.0 && late_detailed == 0.0
                D.Err(_) =>
                    return false
        _ =>
            return false

test "a fiber with no members or no positive weight is empty" [numbers=float64] =
    expect empty_fiber()

test "a fiber refuses a negative weight" [numbers=float64] =
    expect negative_weight()

test "a fiber refuses a history with other counts" [numbers=float64] =
    expect foreign_member()

test "the detailed and marginal laws refuse a history with other counts" [numbers=float64] =
    expect foreign_history()

test "the first and last samples have one distribution under both models" [numbers=float64] =
    expect endpoint_masses()

define short_trace() : Trace[M.Prefix](Identities) !{} =
    let older : Dependency = Opened("older", 0.0)
    let a : D.List[Dependency] = D.Cons(older, D.Nil)
    return DependencyTrace(D.Cons(At(0.0, 1, a), D.Cons(At(1.0, 2, a), D.Nil)))

define crowded_trace() : Trace[M.Prefix](Identities) !{} =
    let older : Dependency = Opened("older", 0.0)
    let younger : Dependency = Opened("younger", 1.0)
    let a : D.List[Dependency] = D.Cons(older, D.Nil)
    let both = D.Cons(older, D.Cons(younger, D.Nil))
    return DependencyTrace(D.Cons(At(0.0, 1, a), D.Cons(At(1.0, 2, both), D.Cons(At(2.0, 3, both), D.Nil))))

# Each history below reaches one refusing branch of `older_survives`: no
# frames, one frame, four frames, and a third frame with no open dependency.
define other_lengths() : Bool !{} =
    let older : Dependency = Opened("older", 0.0)
    let a : D.List[Dependency] = D.Cons(older, D.Nil)
    let none : D.List[Dependency] = D.Nil
    let first = At(0.0, 1, a)
    let empty : D.List[Frame[D.List[Dependency]]] = D.Nil
    let nothing : Trace[M.Prefix](Identities) = DependencyTrace(empty)
    let one : Trace[M.Prefix](Identities) = DependencyTrace(D.Cons(first, D.Nil))
    let four : Trace[M.Prefix](Identities) = DependencyTrace(D.Cons(first, D.Cons(At(1.0, 2, a), D.Cons(At(2.0, 3, a), D.Cons(At(3.0, 4, a), D.Nil)))))
    let closed : Trace[M.Prefix](Identities) = DependencyTrace(D.Cons(first, D.Cons(At(1.0, 2, a), D.Cons(At(2.0, 3, none), D.Nil))))
    let zero <- older_survives(nothing)
    let single <- older_survives(one)
    let long <- older_survives(four)
    let vacant <- older_survives(closed)
    case (zero, single, long, vacant)
        (D.Err(UnexpectedHistory), D.Err(UnexpectedHistory), D.Err(UnexpectedHistory), D.Err(UnexpectedHistory)) =>
            return true
        _ =>
            return false

define unexpected_shapes() : Bool !{} =
    let short <- short_trace()
    let crowded <- crowded_trace()
    let few <- older_survives(short)
    let many <- older_survives(crowded)
    let refinement <- reference_refinement()
    case (few, many, refinement)
        (D.Err(UnexpectedHistory), D.Err(UnexpectedHistory), D.Ok(fine)) =>
            let detailed <- fine_law[EEGWindow, M.Prefix](fine, crowded)
            case detailed
                D.Err(problem) =>
                    return problem == DifferentHistory
                D.Ok(_) =>
                    return false
        _ =>
            return false

test "the indicator refuses a history of another shape" [numbers=float64] =
    expect unexpected_shapes()

test "the indicator refuses a history of any other length or an empty last frame" [numbers=float64] =
    expect other_lengths()

define nonfinite_weight() : Bool !{} =
    let inf <- Math.inf()
    let older <- example_trace(true)
    fiber_problem(D.Cons(Weighted(older, inf), D.Nil), InvalidWeight)

define upper_bound() : Bool !{} =
    let older <- example_trace(true)
    let younger <- example_trace(false)
    let shared <- counts[M.Prefix](older)
    let reference <- fiber[M.Prefix](shared, D.Cons(Weighted(older, 1.0), D.Cons(Weighted(younger, 1.0), D.Nil)))
    let high : BinaryLaw[EEGWindow] = SplitLaw([0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], 0.8)
    let beyond : BinaryLaw[EEGWindow] = SplitLaw([0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], 1.25)
    case reference
        D.Ok(ref) =>
            let steep <- centered[EEGWindow, M.Prefix](ref, high, 0.8, older_survives)
            let improper <- centered[EEGWindow, M.Prefix](ref, beyond, 0.0, older_survives)
            case (steep, improper)
                (D.Err(InvalidProbability), D.Err(InvalidProbability)) =>
                    return true
                _ =>
                    return false
        D.Err(_) =>
            return false

define fewer_words_trace() : Trace[M.Prefix](Identities) !{} =
    let older : Dependency = Opened("older", 0.0)
    let younger : Dependency = Opened("younger", 1.0)
    let a : D.List[Dependency] = D.Cons(older, D.Nil)
    let both = D.Cons(older, D.Cons(younger, D.Nil))
    return DependencyTrace(D.Cons(At(0.0, 1, a), D.Cons(At(1.0, 2, both), D.Cons(At(2.0, 2, a), D.Nil))))

define other_available_words() : Bool !{} =
    let fewer <- fewer_words_trace()
    let older <- example_trace(true)
    fiber_problem(D.Cons(Weighted(older, 1.0), D.Cons(Weighted(fewer, 1.0), D.Nil)), DifferentHistory)

# Each member's weight is checked as it is added, so a nonfinite weight is
# refused before a later member of another history is read.
define nonfinite_before_foreign() : Bool !{} =
    let inf <- Math.inf()
    let older <- example_trace(true)
    let moved <- shifted_trace()
    fiber_problem(D.Cons(Weighted(older, inf), D.Cons(Weighted(moved, 1.0), D.Nil)), InvalidWeight)

test "a fiber refuses a weight that is not finite" [numbers=float64] =
    expect nonfinite_weight()
    expect nonfinite_before_foreign()

test "the refined probabilities must not exceed one" [numbers=float64] =
    expect upper_bound()

test "histories that differ only in the words available have different counts" [numbers=float64] =
    expect other_available_words()

# Every draw gives an admissible model: the base probability lies in (0, 1]
# and the coefficient in (-b(1 - b), b(1 - b)), within which b - gamma p and
# b + gamma (1 - p) are probabilities whatever p is.
define refines(first : Real, second : Real, base_draw : Real, gamma_draw : Real, shifted_first : Real, shifted_second : Real) : Bool !{} =
    let older <- example_trace(true)
    let younger <- example_trace(false)
    let shared <- counts[M.Prefix](older)
    let a = abs(first)
    let b = abs(second)
    let c = abs(shifted_first)
    let d = abs(shifted_second)
    let base = 1.0 / (1.0 + abs(base_draw))
    let gamma = base * (1.0 - base) * gamma_draw / (1.0 + abs(gamma_draw))
    let reference <- fiber[M.Prefix](shared, D.Cons(Weighted(older, a), D.Cons(Weighted(younger, b), D.Nil)))
    let design <- fiber[M.Prefix](shared, D.Cons(Weighted(older, c), D.Cons(Weighted(younger, d), D.Nil)))
    let generic : BinaryLaw[EEGWindow] = SplitLaw([0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], base)
    case (reference, design)
        (D.Ok(ref), D.Ok(changed)) =>
            let p = a / (a + b)
            let q = c / (c + d)
            let refined <- centered[EEGWindow, M.Prefix](ref, generic, gamma, older_survives)
            case refined
                D.Err(_) =>
                    return false
                D.Ok(fine) =>
                    let calibration <- marginal_law[EEGWindow, M.Prefix](fine, ref)
                    let comparison <- marginal_law[EEGWindow, M.Prefix](fine, changed)
                    let one <- fine_law[EEGWindow, M.Prefix](fine, older)
                    let two <- fine_law[EEGWindow, M.Prefix](fine, younger)
                    case (calibration, comparison, one, two)
                        (D.Ok(SplitLaw(_, _, kept)), D.Ok(SplitLaw(_, _, moved)), D.Ok(SplitLaw(_, _, high)), D.Ok(SplitLaw(_, _, low))) =>
                            return kept == base && moved == base + gamma * (q - p) && high == base + gamma * (1.0 - p) && low == base - gamma * p
                        _ =>
                            return false
        (D.Err(EmptyFiber), _) =>
            return a + b == 0.0
        (_, D.Err(EmptyFiber)) =>
            return c + d == 0.0
        _ =>
            return false

property "the detailed model averages to the base probability and shifts with the design" forall (first : Real, second : Real, base_draw : Real, gamma_draw : Real, shifted_first : Real, shifted_second : Real) =
    expect refines(first, second, base_draw, gamma_draw, shifted_first, shifted_second)
```
