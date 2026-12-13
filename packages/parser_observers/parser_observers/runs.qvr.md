# Observing a prefix run

A prefix observer receives the states immediately before and after each input. The report names the occurrence that triggered the transition and the evidence cut at which its value became available. The adapter defines the initial state and the transition on one input.

An observer may return a list when a single transition emits several events. The test varies the second input and checks that the report at the first cut stays the same.

```qvr
import std.data as D
import state_measures as M
import state_measures.expressions as E
import state_measures.weighted as W

export family Input[I : Type] : Type = {occurrence : String, value : I}
export family Payload[A : Type] : Type = {occurrence : String, available : Int, value : A}

export family Report[A : Type](h : M.Horizon) : Type
    constructor PrefixReport : Payload[A] -> Report[A](M.Prefix)
    constructor ReplayReport : Payload[A] -> Report[A](M.Replay)

export define report_payload[A : Type, h : M.Horizon](report : Report[A](h)) : Payload[A] !{} =
    case report
        PrefixReport(payload) =>
            return payload
        ReplayReport(payload) =>
            return payload

export family Candidate[A : Type] : Type = {id : String, log_weight : Real, value : A}

# Step receives one newly available input. The adapter owns the initial state.
export define scan[S : Type, I : Type, P : Type, A : Type](
    initial : S, step : S * I -> S !{},
    read : W.Parameterized[P, M.View[S, M.Prefix](M.Step), A],
    parameters : P, inputs : D.List[Input[I]],
) : D.List[Report[A](M.Prefix)] !{} =
    run[S, I, P, A](initial, step, read, parameters, 1, inputs)

define run[S : Type, I : Type, P : Type, A : Type](
    previous : S, step : S * I -> S !{},
    read : W.Parameterized[P, M.View[S, M.Prefix](M.Step), A],
    parameters : P, cut : Int, inputs : D.List[Input[I]],
) : D.List[Report[A](M.Prefix)] !{} =
    case inputs
        D.Nil =>
            return D.Nil
        D.Cons(input, rest) =>
            let next <- step(previous, input.value)
            let view = M.Adjacent(M.AtPrefix(previous), M.AtPrefix(next))
            let value <- W.evaluate[P, M.View[S, M.Prefix](M.Step), A](read, parameters, view)
            let remaining <- run[S, I, P, A](next, step, read, parameters, cut + 1, rest)
            return D.Cons(PrefixReport({occurrence = input.occurrence, available = cut, value = value}), remaining)

define scaled_change(scale : Int, view : M.View[Int, M.Prefix](M.Step)) : Int !{} =
    let M.Adjacent(before, after) = view
    let M.AtPrefix(old) = before
    let M.AtPrefix(new) = after
    return scale * (new - old)

define example(suffix : Int) : D.Option[Payload[Int]] !{} =
    let measure : W.Parameterized[Int, M.View[Int, M.Prefix](M.Step), Int] = E.Atom("change", scaled_change)
    let inputs = D.Cons({occurrence = "first", value = 3}, D.Cons({occurrence = "next", value = suffix}, D.Nil))
    let reports <- scan[Int, Int, Int, Int](0, D.add_int, measure, 2, inputs)
    case reports
        D.Cons(first, _) =>
            let payload <- report_payload[Int, M.Prefix](first)
            return D.Some(payload)
        D.Nil =>
            return D.None

define first_is_stable() : Bool !{} =
    let before <- example(4)
    let after <- example(-9)
    case (before, after)
        (D.Some(first), D.Some(second)) =>
            return first.occurrence == "first" && first.available == 1 && first.value == 6 && second.value == first.value
        _ =>
            return false

test "a prefix report does not depend on an unseen suffix" =
    expect first_is_stable()
```
