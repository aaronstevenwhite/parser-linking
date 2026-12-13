# Composing observations with effects

Sequential composition runs each computation once and passes the first result to the second. The first combinator works on computations with the same effect row. The second applies a pure operation to an effectful result.

```qvr
export define sequence[A : Type, M : Type, B : Type](
    first : A -> M !{| rho}, second : M -> B !{| rho}, input : A,
) : B !{| rho} =
    let result <- first(input)
    second(result)

export define map_result[A : Type, M : Type, B : Type](
    observe : A -> M !{| rho}, project : M -> B !{}, input : A,
) : B !{| rho} =
    let result <- observe(input)
    project(result)
```

A parser with two retained analyses issues a request for the analysis used by the current prediction. In the finite marginalization below, the analyses return 0 and 1 with equal weight. In replay, the handler returns the recorded first value and a fixed value on subsequent requests. Squaring a report from one analysis reuses that analysis. Multiplying reports from two requests uses both selected analyses.

```qvr
effect Branch
    select : Unit -> Real

instance analysis : Branch

handler marginal for Branch : Real -> Real [coverage=total, forwards=none, implementation=authored]
    return result =>
        return result
    select resumes omega =>
        let zero <- resume(0.0)
        let one <- resume(1.0)
        return 0.5 * zero + 0.5 * one

handler replay for Branch : Real -> Real with (first : Real, next : Real) [coverage=total, forwards=none, implementation=authored]
    return result =>
        return result
    select resumes 1 =>
        resume(first) with (next, next)

define selected(input : Unit) : Real !{analysis} =
    perform analysis.select()

define square(x : Real) : Real !{} =
    return x * x

define product_with_fresh(x : Real) : Real !{analysis} =
    let y <- perform analysis.select()
    return x * y

define replay_shared() : Real !{} =
    handle analysis with replay(1.0, 0.0) in
        map_result[Unit, Real, Real](selected, square, unit)

define replay_fresh() : Real !{} =
    handle analysis with replay(1.0, 0.0) in
        sequence[Unit, Real, Real](selected, product_with_fresh, unit)

test "open-row composition preserves one or two requests in replay" =
    expect replay_shared() == 1.0 exactly
    expect replay_fresh() == 0.0 exactly
```

Exact enumeration copies each remaining computation so it can evaluate both choices. Statically named calls below leave only ordinary values in the continuation. The higher-order combinators above carry a function value that the current QVR runtime cannot copy in this context.

```qvr
define marginal_shared() : Real !{} =
    handle analysis with marginal in
        let x <- selected(unit)
        square(x)

define marginal_fresh() : Real !{} =
    handle analysis with marginal in
        let x <- selected(unit)
        product_with_fresh(x)

test "one shared analysis gives a second moment" =
    expect marginal_shared() == 0.5 exactly

test "two fresh analyses give the product of the means" =
    expect marginal_fresh() == 0.25 exactly
```
