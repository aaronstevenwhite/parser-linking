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

`fiber` constructs $\rho$ from a history of counts and a list of detailed histories with weights. It returns `DifferentHistory` if a listed history does not have the given counts, where two histories of counts agree only if their frames have equal times, equal numbers of available words, and equal counts. It returns `InvalidWeight` if a weight is negative or not finite, or if the sum of the weights is not finite, and `EmptyFiber` if the weights sum to zero, which includes the empty list. On success it keeps the unnormalized weights together with their sum, and $\rho$ assigns each listed history its weight divided by that sum. `fiber` does not check that the listed histories are distinct or that they exhaust the histories with the given counts.

`lift` applies a model based on counts to a detailed history by composing it with `counts`. None of these definitions has an effect.

```qvr
import std.data as D
import std.math as Math
import state_measures as M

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

A `BinaryLaw[L]` holds the early response, the late response, and the probability of the late one, for any type `L` of responses. `centered` constructs the detailed model from a `Fiber`, a `BinaryLaw`, the coefficient $\gamma$, and the indicator $D$, and it computes $p$ from the fiber. It returns `InvalidProbability` unless $\pi$, $\pi - \gamma p$, and $\pi + \gamma (1 - p)$ all lie in $[0, 1]$, that is, unless $\pi$ and $\pi_f$ are probabilities for both values of $D$. The requirement applies even if one of the values has probability zero under $\rho$, so that the model can also be used with another distribution over the same histories.

`fine_law` evaluates $\pi_f$ at a detailed history, and it returns `DifferentHistory` if the counts of that history differ from those of the reference. `marginal_law` takes a second `Fiber` over the same history of counts, which represents an experiment in which $D$ has average $p'$, and returns the model in which the late response has probability $\pi + \gamma (p' - p)$. It returns `DifferentHistory` if the two fibers have different counts. The module does not prove either identity for arbitrary fibers; the test in the next section checks both at one pair of histories.

```qvr
family BinaryLaw[L : Type] : Type
    constructor SplitLaw : L * L * Real -> BinaryLaw[L]

family Refinement[L : Type, h : M.Horizon] : Type
    constructor Centered : Trace[h](Counts) * BinaryLaw[L] * Real * Real * (Trace[h](Identities) -> Bool !{}) -> Refinement[L, h]

define expectation[h : M.Horizon]( terms : D.List[WeightedTrace[h]], total : Real, indicator : Trace[h](Identities) -> Bool !{}) : Real !{} =
    D.fold_left[WeightedTrace[h], Real](add, 0.0, terms)
where
    define add(acc : Real, term : WeightedTrace[h]) : Real !{} =
        let Weighted(trace, weight) = term
        let active <- indicator(trace)
        let contribution = select(active, weight / total, 0.0)
        return acc + contribution

define probability(p : Real) : Bool !{} =
    return 0.0 <= p && p <= 1.0

define centered[L : Type, h : M.Horizon]( reference : Fiber[h], generic : BinaryLaw[L], gamma : Real, indicator : Trace[h](Identities) -> Bool !{}) : D.Result[Problem, Refinement[L, h]] !{} =
    let Compatible(coarse, samples, total) = reference
    let p <- expectation[h](samples, total, indicator)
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
        let active <- indicator(fine)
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
        let changed <- expectation[h](samples, total, indicator)
        return D.Ok(SplitLaw(early, late, base + gamma * (changed - p)))
    else
        return D.Err(DifferentHistory)
```

## An experiment that distinguishes them

Let 1, 2, and 1 dependencies be open at 0, 1, and 2 seconds, with 1, 2, and 3 words available. In one history, the older dependency remains open at the end, and in the other, the younger one does. `example_trace` builds the two histories, and `older_survives` implements $D$, which is 1 for the first: it is true when the single dependency in the third frame was opened at time 0.

With the two histories equally probable, $p = 1/2$. Let $\pi = 2/5$ and $\gamma = 1/5$. The detailed model then gives the late response probability $1/2$ in the first history and $3/10$ in the second, with average $2/5$. If an experiment makes the first history three times as probable as the second, so that $p' = 3/4$, the probability becomes

$$\tfrac25 + \tfrac15\big(\tfrac34 - \tfrac12\big) = \tfrac{9}{20},$$

while the model based on counts still predicts $2/5$.

Each response is represented by a single EEG recording of four samples, $(0, 1, 0, 0)$ for the early response and $(0, 0, 1, 0)$ for the late one. Both are zero at the first and last samples, so a recording of those samples alone would have the same distribution under the two models in any experiment. This last statement follows from the two vectors and is not among the checks.

The test evaluates `compares`, which checks four equalities to within $10^{-12}$ in double precision: (i) under the reference distribution, the detailed model gives the early and late recordings the probabilities $3/5$ and $2/5$ of the model based on counts; (ii) the late response has probability $1/2$ in the first history and $3/10$ in the second; (iii) the changed design gives $9/20$; and (iv) $\gamma = 0$ returns $\pi = 2/5$ in the first history. It also requires `centered` to reject $\gamma = 1$ with `InvalidProbability`, since that coefficient would give the second history the probability $-1/10$.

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

define older_survives(trace : Trace[M.Prefix](Identities)) : Bool !{} =
    let DependencyTrace(frames) = trace
    case frames
        D.Cons(_, D.Cons(_, D.Cons(At(_, _, last), D.Nil))) =>
            case last
                D.Cons(Opened(_, at), D.Nil) =>
                    return at == 0.0
                _ =>
                    return false
        _ =>
            return false

define mass(law : BinaryLaw[EEGWindow], window : EEGWindow) : Real !{} =
    let SplitLaw(first, second, weight) = law
    let early = select(sum(abs(first - window)) == 0.0, 1.0 - weight, 0.0)
    let late = select(sum(abs(second - window)) == 0.0, weight, 0.0)
    return early + late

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
```
