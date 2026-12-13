# Parameters and semiring evaluation

An observation of unresolved dependencies can take a cost as an argument, which
lets an inference program vary that cost for the same parser state.
`Parameterized` represents such an observation as an expression on the product
of its parameters and its ordinary input.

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

`specialize` interprets each generator in a semiring, adding the weights of
alternatives and multiplying the weights in a sequence. The expectation
semiring also accumulates an unnormalized first moment. For an edge with
weight $w$ and feature value $x$, the two components are $w$ and $wx$.

```qvr
export family Algebra[K : Type] : Type = {zero : K, one : K, plus : K * K -> K !{}, times : K * K -> K !{}}
export family Semimodule[K : Type, V : Type] : Type = {zero : V, plus : V * V -> V !{}, scale : K * V -> V !{}}

export family SumProduct[G : Type] : Type
    constructor Atom : G -> SumProduct[G]
    constructor Choice : D.List[SumProduct[G]] -> SumProduct[G]
    constructor Sequence : D.List[SumProduct[G]] -> SumProduct[G]

export define specialize[G : Type, K : Type](
    algebra : Algebra[K], image : G -> K !{}, term : SumProduct[G],
) : K !{} =
    case term
        Atom(generator) =>
            image(generator)
        Choice(alternatives) =>
            reduce[G, K](algebra, image, algebra.plus, algebra.zero, alternatives)
        Sequence(parts) =>
            reduce[G, K](algebra, image, algebra.times, algebra.one, parts)

define reduce[G : Type, K : Type](
    algebra : Algebra[K], image : G -> K !{}, combine : K * K -> K !{},
    total : K, terms : D.List[SumProduct[G]],
) : K !{} =
    case terms
        D.Nil =>
            return total
        D.Cons(first, rest) =>
            let value <- specialize[G, K](algebra, image, first)
            let combined <- combine(total, value)
            reduce[G, K](algebra, image, combine, combined, rest)

# The weight algebra must be a commutative semiring and features a semimodule over it.
export define expectation[K : Type, V : Type](
    weights : Algebra[K], features : Semimodule[K, V],
) : Algebra[K * V] !{} =
    return {zero = (weights.zero, features.zero), one = (weights.one, features.zero), plus = plus_moments, times = times_moments}
where
    define plus_moments(a : K * V, b : K * V) : K * V !{} =
        let mass <- weights.plus(a[0], b[0])
        let feature <- features.plus(a[1], b[1])
        return (mass, feature)
    define times_moments(a : K * V, b : K * V) : K * V !{} =
        let mass <- weights.times(a[0], b[0])
        let left <- features.scale(b[0], a[1])
        let right <- features.scale(a[0], b[1])
        let feature <- features.plus(left, right)
        return (mass, feature)

export define real_weights() : Algebra[Real] !{} =
    return {zero = 0.0, one = 1.0, plus = D.add_real, times = D.mul_real}

export define scalar_features() : Semimodule[Real, Real] !{} =
    return {zero = 0.0, plus = D.add_real, scale = D.mul_real}
```

## Tests

The test gives one alternative two edges of weight 0.5, with feature values 1
and 2. Its mass is 0.25 and its contribution to the first moment is 0.75.
The other alternative has mass 0.75 and feature value 4. Summing the two
alternatives thus gives total mass 1 and first moment 3.75.

```qvr
define weighted_edges(edge : Real * Real) : Real * Real !{} =
    return (edge[0], edge[0] * edge[1])

define moment_example() : Real * Real !{} =
    let weights <- real_weights()
    let features <- scalar_features()
    let algebra <- expectation[Real, Real](weights, features)
    let first = Sequence(D.Cons(Atom((0.5, 1.0)), D.Cons(Atom((0.5, 2.0)), D.Nil)))
    let second = Atom((0.75, 4.0))
    let choices = Choice(D.Cons(first, D.Cons(second, D.Nil)))
    specialize[Real * Real, Real * Real](algebra, weighted_edges, choices)

test "expectation algebra composes events and pools their alternatives" =
    expect moment_example() == (1.0, 3.75) exactly
```
