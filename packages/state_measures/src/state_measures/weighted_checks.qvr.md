---
title: "Checks of semiring aggregation"
description: "Tests of sum-product terms in the inside, Viterbi and expectation semirings, and a property that compares evaluation with a sum over enumerated analyses."
---

[`state_measures.weighted`](weighted.qvr.md) evaluates a sum-product term in a semiring, and it claims in its equation (5) that the result is the sum, over the analyses that the term stands for, of the product of the images of their generators. The type checker establishes the types of `specialize` and of the algebras, and Quivers tests the semiring laws at each algebra, but neither establishes (5), which follows from those laws by an argument that the code does not contain.

This module tests that claim and the values that it gives in the expectation semiring. Three tests evaluate fixed terms whose values can be computed by hand, and a property compares `specialize` with a sum over enumerated analyses on generated terms. The equation numbers are those of `state_measures.weighted`, and the module has no exports.

The following block imports the terms, the signature, and the algebras under test.

```qvr
import std.data as D
import state_measures.weighted (Atom, Choice, Sequence, SumProduct, WeightAlgebra, RealWeights, RealExpectation, Evaluation, Inside, Moments)
```

## Three fixed terms

The tests use the situation with which `state_measures.weighted` introduces
sum-product expressions, a prefix with two analyses, with a generator taken
to be a pair of a weight and a feature value. The first analysis is a
sequence of two steps, each of weight $0.5$, with feature values $1$ and $2$,
and the second is a single step of weight $0.75$ with feature value $4$. By
(6), the first analysis has weight $0.25$ and feature $3$, and the second has
weight $0.75$ and feature $4$.

The first test evaluates the choice between them in the expectation semiring
over the reals. By (8), the total weight is $0.25 + 0.75 = 1$ and the
unnormalized first moment is $0.25 \cdot 3 + 0.75 \cdot 4 = 3.75$. Since the
total weight is one, $3.75$ is also the expected feature value in (9).

The second test evaluates two terms of this form, each on its weights alone.
In the inside semiring, the term above has the total weight $1$. The Viterbi
semiring is the unexported module `BestScores`, whose carrier `Score` is
`Impossible` or `Finite` of a real log weight, with the larger score as the
sum, addition as the product, `Impossible` as $\bar{0}$, and `Finite(0)` as
$\bar{1}$. The term evaluated in it has log weights $-1$ and $-1$ for the
two steps of the first analysis and $-0.5$ for the second, so the first
analysis scores $-2$ and the test expects the score `Finite(-0.5)` of the
second.

The third test checks one instance of the distributive law that (5) uses.
With steps $a$, $b$, and $c$ of weights $0.5$, $0.25$, and $0.5$ and feature
values $1$, $2$, and $4$, the factored term
$\mathrm{Sequence}(\mathrm{Choice}(a, b), c)$ and the expanded term
$\mathrm{Choice}(\mathrm{Sequence}(a, c), \mathrm{Sequence}(b, c))$ stand for
the same two analyses, and both evaluate to
$(0.25 + 0.125,\ 0.25 \cdot 5 + 0.125 \cdot 6) = (0.375, 2)$ in the expectation
semiring.

The weights in all three tests are dyadic, so the floating-point results are
exact and the tests compare them with `exactly`.

## Generated terms

A property then checks (5) itself on generated terms. `grow` reads a term
from a generated list of codes, each a triple of an integer, a weight, and a
feature value: the integer chooses an atom, a choice, or a sequence and the
number of its children, and an exhausted list reads as an atom, so that every
list yields a term. `grow` is a recursive function because each child is read
from the codes that the child before it left unread.

`analyses` enumerates $\mathcal{D}(t)$ by the derived fold of `SumProduct`,
and `summed`, a member of the functor `Expansion`, computes the right side of
(5) from that enumeration.

The property requires `specialize` to equal `summed` in the
inside semiring, in `BestScores`, and in both components of the expectation
semiring. It thus supports (5) for the terms that `grow` can read and for
these three algebras. The following block defines the fixtures, the three
tests, and the property.

```qvr
define weighted_edges(edge : Real * Real) : Real * Real !{} =
    return (edge[0], edge[0] * edge[1])

define moment_example() : Real * Real !{} =
    let first = Sequence(D.Cons(Atom((0.5, 1.0)), D.Cons(Atom((0.5, 2.0)), D.Nil)))
    let second = Atom((0.75, 4.0))
    let choices = Choice(D.Cons(first, D.Cons(second, D.Nil)))
    Moments.specialize[Real * Real](weighted_edges, choices)

test "expectation algebra composes events and pools their alternatives" =
    expect moment_example() == (1.0, 3.75) exactly

define edge_weight(edge : Real * Real) : Real !{} =
    return edge[0]

family Score : Type deriving (Eq)
    constructor Impossible : Score
    constructor Finite : Real -> Score

module BestScores : WeightAlgebra
    export family K : Type = Score
    export define zero() : Score !{} =
        return Impossible
    export define one() : Score !{} =
        return Finite(0.0)
    export define plus(x : Score, y : Score) : Score !{} =
        case (x, y)
            (Impossible, _) =>
                return y
            (Finite(_), Impossible) =>
                return x
            (Finite(a), Finite(b)) =>
                if a < b then
                    return y
                else
                    return x
    export define times(x : Score, y : Score) : Score !{} =
        case (x, y)
            (Finite(a), Finite(b)) =>
                return Finite(a + b)
            (Impossible, _) =>
                return Impossible
            (Finite(_), Impossible) =>
                return Impossible

module Best = Evaluation(BestScores)

define edge_score(edge : Real * Real) : Score !{} =
    return Finite(edge[0])

define total_and_best() : Real * Score !{} =
    let first = Sequence(D.Cons(Atom((0.5, 1.0)), D.Cons(Atom((0.5, 2.0)), D.Nil)))
    let second = Atom((0.75, 4.0))
    let choices = Choice(D.Cons(first, D.Cons(second, D.Nil)))
    let total <- Inside.specialize[Real * Real](edge_weight, choices)
    let logs = Sequence(D.Cons(Atom((-1.0, 1.0)), D.Cons(Atom((-1.0, 2.0)), D.Nil)))
    let single = Atom((-0.5, 4.0))
    let log_choices = Choice(D.Cons(logs, D.Cons(single, D.Nil)))
    let best <- Best.specialize[Real * Real](edge_score, log_choices)
    return (total, best)

test "sum-product gives the total weight and max-plus the best analysis" =
    expect total_and_best() == (1.0, Finite(-0.5)) exactly

define factored_and_expanded() : Real * Real * Real * Real !{} =
    let a : SumProduct[Real * Real] = Atom((0.5, 1.0))
    let b : SumProduct[Real * Real] = Atom((0.25, 2.0))
    let c : SumProduct[Real * Real] = Atom((0.5, 4.0))
    let either = Choice(D.Cons(a, D.Cons(b, D.Nil)))
    let factored = Sequence(D.Cons(either, D.Cons(c, D.Nil)))
    let left = Sequence(D.Cons(a, D.Cons(c, D.Nil)))
    let right = Sequence(D.Cons(b, D.Cons(c, D.Nil)))
    let expanded = Choice(D.Cons(left, D.Cons(right, D.Nil)))
    let x <- Moments.specialize[Real * Real](weighted_edges, factored)
    let y <- Moments.specialize[Real * Real](weighted_edges, expanded)
    return (x[0], x[1], y[0], y[1])

test "a factored term and its expansion have the same weight and first moment" =
    expect factored_and_expanded() == (0.375, 2.0, 0.375, 2.0) exactly

define analyses[G : Type](term : SumProduct[G]) : D.List[D.List[G]] !{} =
    SumProduct.fold[G, D.List[D.List[G]]](atom, choice, sequence, term)
where
    define atom(generator : G) : D.List[D.List[G]] !{} =
        return D.Cons(D.Cons(generator, D.Nil), D.Nil)
    define choice(alternatives : D.List[D.List[D.List[G]]]) : D.List[D.List[G]] !{} =
        D.concat[D.List[G]](alternatives)
    define sequence(parts : D.List[D.List[D.List[G]]]) : D.List[D.List[G]] !{} =
        let empty : D.List[G] = D.Nil
        let none : D.List[D.List[G]] = D.Nil
        D.fold_left[D.List[D.List[G]], D.List[D.List[G]]](extend, D.Cons(empty, none), parts)
    define extend(prefixes : D.List[D.List[G]], continuations : D.List[D.List[G]]) : D.List[D.List[G]] !{} =
        joined[G](prefixes, continuations)

# Every prefix followed by every continuation, prefixes outermost.
define joined[G : Type](prefixes : D.List[D.List[G]], continuations : D.List[D.List[G]]) : D.List[D.List[G]] !{} =
    let each <- D.List.map[D.List[G], D.List[D.List[G]]](continued, prefixes)
    D.concat[D.List[G]](each)
where
    define continued(prefix : D.List[G]) : D.List[D.List[G]] !{} =
        extended[G](prefix, continuations)

# The prefix followed by each continuation.
define extended[G : Type](prefix : D.List[G], continuations : D.List[D.List[G]]) : D.List[D.List[G]] !{} =
    D.List.map[D.List[G], D.List[G]](after, continuations)
where
    define after(continuation : D.List[G]) : D.List[G] !{} =
        D.append[G](prefix, continuation)

# The sum over a list of analyses of the product of the images of their
# generators, the right side of (5).
module Expansion(A : WeightAlgebra)
    export define summed[G : Type](image : G -> A.K !{}, derivations : D.List[D.List[G]]) : A.K !{} =
        let start <- A.zero()
        D.fold_left[D.List[G], A.K](add, start, derivations)
    where
        define add(total : A.K, derivation : D.List[G]) : A.K !{} =
            let neutral <- A.one()
            let weight <- D.fold_left[G, A.K](multiply, neutral, derivation)
            A.plus(total, weight)
        define multiply(total : A.K, generator : G) : A.K !{} =
            let value <- image(generator)
            A.times(total, value)

module InsideSums = Expansion(RealWeights)
module BestSums = Expansion(BestScores)
module MomentSums = Expansion(RealExpectation)

# Reads a term off a list of codes: a code's remainder modulo 5 chooses an
# atom (0 or 1), a choice (2 or 3) or a sequence (4), its remainder modulo 3
# the number of children, and the children are read from the codes that
# follow. An exhausted list reads as an atom, so every list reads as a term.
define grow(codes : D.List[Int * Real * Real]) : SumProduct[Real * Real] * D.List[Int * Real * Real] !{} =
    case codes
        D.Nil =>
            let none : D.List[Int * Real * Real] = D.Nil
            return (Atom((1.0, 0.0)), none)
        D.Cons((code, weight, feature), rest) =>
            let shape = abs(code) % 5
            if shape < 2 then
                return (Atom((weight, feature)), rest)
            else
                let built <- children(abs(code) % 3, rest)
                if shape < 4 then
                    return (Choice(built[0]), built[1])
                else
                    return (Sequence(built[0]), built[1])
where
    define children(count : Int, remaining : D.List[Int * Real * Real]) : D.List[SumProduct[Real * Real]] * D.List[Int * Real * Real] !{} =
        if count <= 0 then
            let none : D.List[SumProduct[Real * Real]] = D.Nil
            return (none, remaining)
        else
            let first <- grow(remaining)
            let others <- children(count - 1, first[1])
            return (D.Cons(first[0], others[0]), others[1])

define sums_analyses(codes : D.List[Int * Real * Real]) : Bool !{} =
    let built <- grow(codes)
    let term = built[0]
    let derivations <- analyses[Real * Real](term)
    let inside <- Inside.specialize[Real * Real](edge_weight, term)
    let inside_sum <- InsideSums.summed[Real * Real](edge_weight, derivations)
    let best <- Best.specialize[Real * Real](edge_score, term)
    let best_sum <- BestSums.summed[Real * Real](edge_score, derivations)
    let moments <- Moments.specialize[Real * Real](weighted_edges, term)
    let moments_sum <- MomentSums.summed[Real * Real](weighted_edges, derivations)
    let same_best <- Score.eq(best, best_sum)
    return inside == inside_sum && same_best && moments[0] == moments_sum[0] && moments[1] == moments_sum[1]

property "evaluating a term in each algebra sums over the analyses it stands for" forall (codes : D.List[Int * Real * Real]) =
    expect sums_analyses(codes)
```
