# Composing observations with effects

An observation can request the choice of analysis while it runs. `sequence`
passes the first result to a second computation that can make another request
in the same effect row. `map_result` applies a pure function to the result of the
first computation, leaving the requests made by that computation as they are.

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

## Tests

### Replay

The replay handler returns 1.0 on the first request and 0.0 on each subsequent
request. Squaring the result of one request gives 1.0. Multiplying the results
of two requests gives 0.0, so the test detects whether composition repeats the
request.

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

### Marginalization

When the two choices have equal probability, two uses of one result give a
second moment of 0.5. Two independent requests give a product of means of 0.25.
The tests call the operations directly, so the continuations contain ordinary
values that QVR can copy when the handler resumes each request twice.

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
