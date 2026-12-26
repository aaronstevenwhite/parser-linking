---
title: "Parameters and semiring aggregation"
description: "Parameterized observations, and sum-product terms over weighted analyses evaluated in any semiring, including the expectation semiring for expected feature values."
---

A measure defined on one analysis must become a predictor even when a prefix has several. A [measure](../state_measures.qvr.md#measures) reads one parser
state, but two questions about a linking hypothesis tend to remain open after the
measure has been chosen.

First, the measure may have free parameters: a count
of unresolved dependencies, for instance, may charge a cost for each
dependency, and an inference program should be able to vary that cost while
the parser state stays fixed. Second, a prefix rarely has one analysis. Most
parsers entertain several, each with a weight, and the value of the measure
on each must be aggregated over the alternatives before it can predict
anything.

The module defines a *parameterized observation*, which is
an expression that takes its parameters as part of its input, and a
*sum-product expression*, which represents a set of weighted alternative
analyses. It then evaluates such an expression in a
[semiring](https://en.wikipedia.org/wiki/Semiring), following
[Goodman (1999, §2)](https://aclanthology.org/J99-4004/), and constructs the
expectation semiring of
[Eisner (2002, §4)](https://doi.org/10.3115/1073083.1073085), in which that
evaluation yields the total weight of the alternatives together with the
weighted total of a feature.

## Parameterized observations

A parameterized observation with parameters in $P$, input in $X$, and values in
$A$ is an [expression](expressions.qvr.md) on the product of the first two:

$$
\mathrm{Parameterized}(P, X, A) = \mathrm{Expr}(P \times X, A), \qquad \mathrm{evaluate}(t, \theta, x) = ⟦t⟧(\theta, x). \tag{1}
$$

Here $⟦t⟧$ is the [denotation](expressions.qvr.md#denotation) of $t$. For a
fixed input $x$, an inference program explores the function
$\theta \mapsto ⟦t⟧(\theta, x)$. Since a parameterized observation is an expression
like any other, its [record of
operations](expressions.qvr.md#the-record-of-operations) remains available
whatever value the parameters take.

`evaluate` is `run` applied to the pair of
parameters and input, and so it is total and pure. The following block
declares the family `Parameterized` and defines `evaluate`.

```qvr
import std.data as D
import state_measures.expressions as E

export family Parameterized[P : Type, X : Type, A : Type] : Type = E.Expr[P * X, A]

export define evaluate[P : Type, X : Type, A : Type](
    term : Parameterized[P, X, A], parameters : P, input : X,
) : A !{} =
    E.run[P * X, A](term, (parameters, input))
```

## Sum-product expressions

Consider a prefix with two analyses, one built in two steps and one in a
single step. Such a situation is represented by a term over a type $G$ of
*generators*, where a generator stands for one weighted step:

$$
t ::= \mathrm{Atom}(g) \mid \mathrm{Choice}(t_1, \ldots, t_n) \mid \mathrm{Sequence}(t_1, \ldots, t_n), \qquad g \in G,\ n \ge 0. \tag{2}
$$

A `Choice` lists alternatives and a `Sequence` lists parts that occur
together. Each term $t$ thus stands for a finite collection
$\mathcal{D}(t)$ of analyses, where an analysis is a sequence of generators:
an atom has the single analysis consisting of its generator; the analyses of
a choice are those of its alternatives, taken together; and an analysis of a
sequence concatenates one analysis of each part.

Since choices may occur
inside sequences, a term of size linear in $n$ can stand for a number of
analyses exponential in $n$. The module thus evaluates the term directly and
never enumerates its analyses.

A semiring is a set $K$ with two operations and two constants,
$(K, \oplus, \otimes, \bar{0}, \bar{1})$, such that for all $a, b, c \in K$

$$
\begin{aligned}
(a \oplus b) \oplus c &= a \oplus (b \oplus c) & a \oplus b &= b \oplus a & \bar{0} \oplus a &= a \\
(a \otimes b) \otimes c &= a \otimes (b \otimes c) & \bar{1} \otimes a &= a = a \otimes \bar{1} & \bar{0} \otimes a &= \bar{0} = a \otimes \bar{0} \\
a \otimes (b \oplus c) &= (a \otimes b) \oplus (a \otimes c) & (a \oplus b) \otimes c &= (a \otimes c) \oplus (b \otimes c).
\end{aligned}
\tag{3}
$$

Given a semiring and an *image* $\iota : G \to K$ that assigns each generator
a weight, `specialize` evaluates a term by interpreting choice as $\oplus$ and
sequence as $\otimes$:

$$
\begin{aligned}
\mathrm{specialize}_\iota(\mathrm{Atom}(g)) &= \iota(g) \\
\mathrm{specialize}_\iota(\mathrm{Choice}(t_1, \ldots, t_n)) &= \bar{0} \oplus \mathrm{specialize}_\iota(t_1) \oplus \cdots \oplus \mathrm{specialize}_\iota(t_n) \\
\mathrm{specialize}_\iota(\mathrm{Sequence}(t_1, \ldots, t_n)) &= \bar{1} \otimes \mathrm{specialize}_\iota(t_1) \otimes \cdots \otimes \mathrm{specialize}_\iota(t_n).
\end{aligned}
\tag{4}
$$

The code computes the right sides of (4) as a left
[fold](https://en.wikipedia.org/wiki/Fold_%28higher-order_function%29) that starts
from the identity element, so that an empty choice evaluates to $\bar{0}$ and
an empty sequence to $\bar{1}$. By the
[distributive](https://en.wikipedia.org/wiki/Distributive_property) laws in
the last line of (3), evaluating the term agrees with summing over the
analyses it stands for:

$$
\mathrm{specialize}_\iota(t) = \bigoplus_{d \in \mathcal{D}(t)} \ \bigotimes_{g \in d} \iota(g). \tag{5}
$$

Each axiom in (3) supports part of the claim in (5). Associativity and the
identity laws make the fold in (4) equal to the sum or product of its
arguments however it is bracketed. Commutativity of $\oplus$ makes the value of
a choice independent of the order in which its alternatives are listed.
Distributivity moves a choice out of a sequence, and the annihilation law
$\bar{0} \otimes a = \bar{0}$ ensures that a sequence with a part that has no
analyses has none itself.

The signature `WeightAlgebra` declares the carrier `K` with the four
components and states the laws as eight `equations`: associativity and
commutativity of each operation, the two left identity laws, left
distributivity, and left annihilation. Since the signature requires $\otimes$
to be commutative, the right-hand laws in (3) follow from these eight, and
every module ascribed to `WeightAlgebra` is a commutative semiring.

The type checker establishes that a module ascribed to the signature has
components of the declared types. Quivers in addition tests the eight
equations at every such module and refuses a module at which one of them
fails. A client thus cannot apply `Evaluation` to an algebra at which a
tested equation fails, though a test of an equation supports it only for the
values tried.

Two semirings in the inventory of
[Goodman (1999, Figure 5)](https://aclanthology.org/J99-4004/) give aggregates
that are commonly used as predictors. In the *inside* semiring
$(+, \times, 0, 1)$, which Goodman states on the nonnegative reals with
infinity and whose operations the module `RealWeights` provides, (5) is the
total weight of the analyses. When the weights are probabilities, this is the prefix
probability from which surprisal is computed
([Hale, 2001, §4](https://doi.org/10.3115/1073336.1073357)).

In the *Viterbi*
semiring $(\max, \times, 0, 1)$, (5) is the weight of the single best
analysis, which is the quantity that a parser pursuing one analysis at a time
would report. Goodman states the Viterbi semiring on $[0, 1]$, and $\max$
with $\times$ is not a semiring on all of the reals: $\max(0, x) = x$ fails
at $x = -1$, and the test of the equations refuses such a module.

The module
does not export a Viterbi semiring. The tests below construct one in log
space, where a positive weight is represented by its logarithm, the weight
$0$ by a separate element `Impossible`, $\oplus$ takes the larger score, and
$\otimes$ adds two scores.

The code below declares the signature `WeightAlgebra`, the module
`RealWeights`, and the family `SumProduct` of terms. The algebra in which a
term is evaluated is the parameter of the functor `Evaluation`, whose member
`specialize[G](image, term)` folds the alternatives of a choice with `A.plus`
from `A.zero` and the parts of a sequence with `A.times` from `A.one`. The
module `Inside` is `Evaluation` applied to `RealWeights`.

The algebra is a parameter of the functor and not of `specialize` because the
compiler does not accept a definition that takes a module of a signature with
equations as a parameter and passes that module on to another definition: it
stops with the error "has no run-time declarations; generic code is walked at
its instances". A client who needs `specialize` in another algebra thus
applies `Evaluation` to a module ascribed to `WeightAlgebra`. The following
block gives these declarations.

```qvr
export signature WeightAlgebra
    family K : Type
    define zero() : K !{}
    define one() : K !{}
    define plus(x : K, y : K) : K !{}
    define times(x : K, y : K) : K !{}
    equations
        plus_assoc : plus(plus(x, y), z) = plus(x, plus(y, z))
        plus_comm : plus(x, y) = plus(y, x)
        plus_unit : plus(zero(), x) = x
        times_assoc : times(times(x, y), z) = times(x, times(y, z))
        times_comm : times(x, y) = times(y, x)
        times_unit : times(one(), x) = x
        distrib : times(x, plus(y, z)) = plus(times(x, y), times(x, z))
        annihilate : times(zero(), x) = zero()

export module RealWeights : WeightAlgebra
    export family K : Type = Real
    export define zero() : Real !{} =
        return 0.0
    export define one() : Real !{} =
        return 1.0
    export define plus(x : Real, y : Real) : Real !{} =
        return x + y
    export define times(x : Real, y : Real) : Real !{} =
        return x * y

export family SumProduct[G : Type] : Type
    constructor Atom : G -> SumProduct[G]
    constructor Choice : D.List[SumProduct[G]] -> SumProduct[G]
    constructor Sequence : D.List[SumProduct[G]] -> SumProduct[G]

export module Evaluation(A : WeightAlgebra)
    export define specialize[G : Type](image : G -> A.K !{}, term : SumProduct[G]) : A.K !{} =
        case term
            Atom(generator) =>
                image(generator)
            Choice(alternatives) =>
                let start <- A.zero()
                D.fold_left[SumProduct[G], A.K](add, start, alternatives)
            Sequence(parts) =>
                let start <- A.one()
                D.fold_left[SumProduct[G], A.K](multiply, start, parts)
    where
        define add(total : A.K, alternative : SumProduct[G]) : A.K !{} =
            let value <- specialize[G](image, alternative)
            A.plus(total, value)
        define multiply(total : A.K, part : SumProduct[G]) : A.K !{} =
            let value <- specialize[G](image, part)
            A.times(total, value)

export module Inside = Evaluation(RealWeights)
```

## The expectation semiring

Neither semiring above gives the quantity that a graded linking hypothesis tends to need, namely the value of a measure on average over the analyses, each weighted by its probability. Suppose that each step $g$ has a weight $w_g$ and
a feature value $x_g$, such as the number of dependencies it opens, and that
the weight and the feature of an analysis $d$ are the product and the sum of
those of its steps:

$$
w(d) = \prod_{g \in d} w_g, \qquad x(d) = \sum_{g \in d} x_g. \tag{6}
$$

The expectation semiring of
[Eisner (2002, §4)](https://doi.org/10.3115/1073083.1073085) computes the total
weight and the weighted total of the feature in one evaluation. Eisner defines
it for nonnegative real weights and values in a vector space. The construction
here takes a commutative semiring $K$ and a
[semimodule](https://en.wikipedia.org/wiki/Semimodule) $V$ over $K$, that is,
a commutative monoid $(V, +, 0)$ with a scalar multiplication
$K \times V \to V$ that distributes over both additions and is compatible
with $\otimes$ and $\bar{1}$. The elements of the expectation semiring are
pairs $(p, r) \in K \times V$, with

$$
\begin{aligned}
(p, r) \oplus (p', r') &= (p \oplus p',\ r + r') & \bar{0} &= (\bar{0}, 0) \\
(p, r) \otimes (p', r') &= (p \otimes p',\ p' \cdot r + p \cdot r') & \bar{1} &= (\bar{1}, 0).
\end{aligned}
\tag{7}
$$

The functor `Expectation` builds the semiring in (7) from a module ascribed
to the signature `Semimodule`, which holds the weights as a nested module
`Scalars : WeightAlgebra` beside the features `V`. Its result is itself
ascribed to `WeightAlgebra`. The module `ScalarFeatures` gives the
case $K = V = \mathbb{R}$ in which the scalar multiplication is the ordinary
product, and `RealExpectation` is `Expectation` applied to it.

The second component of $\otimes$ has the form of the product rule
for derivatives: each factor's feature total is scaled by the other factor's
weight. Commutativity of $K$ is required here, since $\otimes$ in (7) is
associative only if $p' \cdot (p'' \cdot r) = p'' \cdot (p' \cdot r)$. The
equation `times_comm` of `WeightAlgebra` states that requirement for `Scalars`.

When each generator is sent to the pair of its weight and its weighted
feature, $\iota(g) = (w_g, w_g \cdot x_g)$, (5) and (7) give

$$
\mathrm{specialize}_\iota(t) = \Bigl(\sum_{d \in \mathcal{D}(t)} w(d),\ \ \sum_{d \in \mathcal{D}(t)} w(d) \cdot x(d)\Bigr) = (Z, \bar{r}). \tag{8}
$$

The first component is the total weight $Z$ of (5) in the weight semiring, and
the second is an unnormalized first moment. When $Z$ is nonzero, their ratio is
the [expected value](https://en.wikipedia.org/wiki/Expected_value) of the
feature under the distribution that assigns each analysis the probability
$w(d) / Z$:

$$
\mathbb{E}[x] = \sum_{d \in \mathcal{D}(t)} \frac{w(d)}{Z} x(d) = \frac{\bar{r}}{Z}. \tag{9}
$$

The module returns the pair in (8) and leaves the division in (9) to the
caller, since the pair, unlike the ratio, can be combined further with $\oplus$
and $\otimes$. [Li and Eisner (2009)](https://doi.org/10.3115/1699510.1699517)
extend the construction to second moments, which this module does not
implement.

The semimodule laws are the eight equations of `Semimodule`: the three laws
of the commutative monoid, the two distributive laws, compatibility with
$\otimes$ and $\bar{1}$, and the law that the zero scalar gives the zero
vector. As with `WeightAlgebra`, the type checker establishes the types of the
components, and Quivers tests the equations at each ascribed module: those of
`Semimodule` at `ScalarFeatures`, and the eight semiring laws at
`RealExpectation`, the result of the functor.

The code below declares `Semimodule`, defines `Expectation` and the two
real-valued modules, and applies `Evaluation` to `RealExpectation` to give
`Moments`, whose `specialize` returns the pair in (8).

```qvr
export signature Semimodule
    module Scalars : WeightAlgebra
    family V : Type
    define zero() : V !{}
    define plus(u : V, v : V) : V !{}
    define scale(k : Scalars.K, v : V) : V !{}
    equations
        plus_assoc : plus(plus(u, v), w) = plus(u, plus(v, w))
        plus_comm : plus(u, v) = plus(v, u)
        plus_unit : plus(zero(), v) = v
        scale_vectors : scale(k, plus(u, v)) = plus(scale(k, u), scale(k, v))
        scale_scalars : scale(Scalars.plus(k, l), v) = plus(scale(k, v), scale(l, v))
        scale_compose : scale(Scalars.times(k, l), v) = scale(k, scale(l, v))
        scale_one : scale(Scalars.one(), v) = v
        scale_zero : scale(Scalars.zero(), v) = zero()

export module Expectation(F : Semimodule) : WeightAlgebra
    export family K : Type = F.Scalars.K * F.V
    export define zero() : F.Scalars.K * F.V !{} =
        let mass <- F.Scalars.zero()
        let feature <- F.zero()
        return (mass, feature)
    export define one() : F.Scalars.K * F.V !{} =
        let mass <- F.Scalars.one()
        let feature <- F.zero()
        return (mass, feature)
    export define plus(a : F.Scalars.K * F.V, b : F.Scalars.K * F.V) : F.Scalars.K * F.V !{} =
        let mass <- F.Scalars.plus(a[0], b[0])
        let feature <- F.plus(a[1], b[1])
        return (mass, feature)
    export define times(a : F.Scalars.K * F.V, b : F.Scalars.K * F.V) : F.Scalars.K * F.V !{} =
        let mass <- F.Scalars.times(a[0], b[0])
        let left <- F.scale(b[0], a[1])
        let right <- F.scale(a[0], b[1])
        let feature <- F.plus(left, right)
        return (mass, feature)

export module ScalarFeatures : Semimodule
    export module Scalars = RealWeights
    export family V : Type = Real
    export define zero() : Real !{} =
        return 0.0
    export define plus(u : Real, v : Real) : Real !{} =
        return u + v
    export define scale(k : Real, v : Real) : Real !{} =
        return k * v

export module RealExpectation = Expectation(ScalarFeatures)

export module Moments = Evaluation(RealExpectation)
```

## Tests

The tests use the two-analysis situation described above, with a generator
taken to be a pair of a weight and a feature value. The first analysis is a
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

A property then checks (5) itself on generated terms. `grow` reads a term
from a generated list of codes, each a triple of an integer, a weight, and a
feature value: the integer chooses an atom, a choice, or a sequence and the
number of its children, and an exhausted list reads as an atom, so that every
list yields a term. `analyses` enumerates $\mathcal{D}(t)$, and `summed`, a
member of the functor `Expansion`, computes the right side of (5) from that
enumeration.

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
    case term
        Atom(generator) =>
            return D.Cons(D.Cons(generator, D.Nil), D.Nil)
        Choice(alternatives) =>
            let each <- D.List.map[SumProduct[G], D.List[D.List[G]]](alternative_analyses, alternatives)
            D.concat[D.List[G]](each)
        Sequence(parts) =>
            let empty : D.List[G] = D.Nil
            let none : D.List[D.List[G]] = D.Nil
            D.fold_left[SumProduct[G], D.List[D.List[G]]](extend, D.Cons(empty, none), parts)
where
    define alternative_analyses(alternative : SumProduct[G]) : D.List[D.List[G]] !{} =
        analyses[G](alternative)
    define extend(prefixes : D.List[D.List[G]], part : SumProduct[G]) : D.List[D.List[G]] !{} =
        let continuations <- analyses[G](part)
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

The aggregates in this module treat the alternatives as a finite, explicitly
listed collection. The [effects module](effects.qvr.md) takes the
complementary view, in which an observation requests an analysis while it runs
and a handler decides how the request is answered, and the [expectations
module](expectations.qvr.md) relates the distribution over analyses before a
word to the distribution after it.

## References

- Eisner, J. (2002). Parameter estimation for probabilistic finite-state transducers. *Proceedings of the 40th Annual Meeting of the Association for Computational Linguistics*, 1–8. [doi:10.3115/1073083.1073085](https://doi.org/10.3115/1073083.1073085)
- Goodman, J. (1999). Semiring parsing. *Computational Linguistics*, 25(4), 573–606. [aclanthology.org/J99-4004](https://aclanthology.org/J99-4004/)
- Hale, J. (2001). A probabilistic Earley parser as a psycholinguistic model. *Second Meeting of the North American Chapter of the Association for Computational Linguistics*, 1–8. [doi:10.3115/1073336.1073357](https://doi.org/10.3115/1073336.1073357)
- Li, Z., & Eisner, J. (2009). First- and second-order expectation semirings with applications to minimum-risk training on translation forests. *Proceedings of the 2009 Conference on Empirical Methods in Natural Language Processing*, 40–51. [doi:10.3115/1699510.1699517](https://doi.org/10.3115/1699510.1699517)
