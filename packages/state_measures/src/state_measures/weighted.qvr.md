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

Neither check establishes (5).
[`state_measures.weighted_checks`](weighted_checks.qvr.md) tests it on fixed
terms and, by a property over generated terms, in three semirings.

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
does not export a Viterbi semiring. The tests of (5) construct one in log
space, where a positive weight is represented by its logarithm, the weight
$0$ by a separate element `Impossible`, $\oplus$ takes the larger score, and
$\otimes$ adds two scores.

The code below declares the signature `WeightAlgebra`, the module
`RealWeights`, and the family `SumProduct` of terms. `SumProduct` derives its
[fold](https://quivers.dev/reference/qvr/meta-and-deriving/), which takes one
function for each constructor and gives the functions for `Choice` and
`Sequence` the values of the children as a list.

The algebra in which a term is evaluated is the parameter of the functor
`Evaluation`, whose member `specialize[G](image, term)` is this fold at the
carrier `A.K`. It folds the values of the alternatives of a choice with
`A.plus` from `A.zero` and those of the parts of a sequence with `A.times`
from `A.one`. The module `Inside` is `Evaluation` applied to `RealWeights`.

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

export family SumProduct[G : Type] : Type deriving (Fold)
    constructor Atom : G -> SumProduct[G]
    constructor Choice : D.List[SumProduct[G]] -> SumProduct[G]
    constructor Sequence : D.List[SumProduct[G]] -> SumProduct[G]

export module Evaluation(A : WeightAlgebra)
    export define specialize[G : Type](image : G -> A.K !{}, term : SumProduct[G]) : A.K !{} =
        SumProduct.fold[G, A.K](image, choice, sequence, term)
    where
        define choice(alternatives : D.List[A.K]) : A.K !{} =
            let start <- A.zero()
            D.fold_left[A.K, A.K](add, start, alternatives)
        define sequence(parts : D.List[A.K]) : A.K !{} =
            let start <- A.one()
            D.fold_left[A.K, A.K](multiply, start, parts)
        define add(total : A.K, value : A.K) : A.K !{} =
            A.plus(total, value)
        define multiply(total : A.K, value : A.K) : A.K !{} =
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
