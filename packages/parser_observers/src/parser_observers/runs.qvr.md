---
title: "Observations of successive prefixes"
description: "Prefix reports pairing each parser observation with its occurrence and availability, so no value depends on input not yet received."
---

A linking hypothesis that relates a parser to a reading time or a
sampled signal assigns each word a quantity computed from the parser's state
([Hale, 2001, §4](https://doi.org/10.3115/1073336.1073357)). Using that
quantity as a predictor requires two further facts: which occurrence
in the input triggered the computation, and how much of the input the parser
had consumed when the value could first be computed. Without the second, a
quantity that depends on later words could be attributed to an earlier one,
and a model of the response at the earlier word would then be conditioned on
input that the comprehender had not yet received.

We treat an incremental parser as a
[transition system](https://en.wikipedia.org/wiki/Transition_system) in the
sense of
[Nivre (2008, §3, Definition 4)](https://doi.org/10.1162/coli.07-056-R1-07-027),
with one difference: where Nivre's transitions are single parser actions, a
transition here consumes exactly one input and may stand for several actions.
A *prefix report* is an observation of one transition together with the
occurrence that triggered it and the length of the prefix consumed. The module
then states the property that the length is meant to guarantee, which is that a
report at a prefix depends only on that prefix, and says which cases the
property leaves to the adapter.

## Parsing as a fold

Let $S$ be the type of parser states and $I$ the type of inputs. An adapter
for a parser defines an initial state $s_0 \in S$ and a transition function
$\delta : S \times I \to S$. For an input $w_1 \cdots w_n$, the states that the
parser passes through are

$$
s_t = \delta(s_{t-1}, w_t), \qquad t = 1, \ldots, n, \tag{1}
$$

so that $s_t$ is the left
[fold](https://en.wikipedia.org/wiki/Fold_%28higher-order_function%29) of
$\delta$ over the prefix $w_1 \cdots w_t$, starting from $s_0$. Nothing in (1)
requires $\delta$ to be a single parser action: a state can hold a stack, a
chart, a beam of weighted analyses, or the words received so far, and
$\delta$ can perform as many internal steps as the parser takes between two
inputs.

An observation reads a transition. Following
[`state_measures`](../../../state_measures/src/state_measures.qvr.md),
the pair of states on either side of an input is a *step view* at the prefix
horizon, and a
[parameterized](../../../state_measures/src/state_measures/weighted.qvr.md)
observation is a function $f : P \times (S \times S) \to A$ from parameters
and a step view to a value. An observation of a single state is the special
case in which $f$ ignores the first state of the pair.

## Reports

Each input has an occurrence identifier $o_t$, which identifies the position in
the stimulus that $w_t$ occupies, and every value computed there is stored with it.
For parameters $\theta \in P$, the report at $t$ is the triple

$$
r_t = \bigl(o_t,\ t,\ f(\theta, (s_{t-1}, s_t))\bigr), \tag{2}
$$

whose second component is the *availability* of the report: the number of
inputs consumed when its value is computed. Availability is counted from one,
and so the report for the first input has availability one.

A report is indexed by the horizon at which its value was obtained.
`PrefixReport` wraps a payload computed from a prefix, as in (2), and
`ReplayReport` wraps a payload computed from a completed analysis, such as a
[proof shape](../parser_observers.qvr.md). Since the horizon is a
[type index](https://quivers.dev/reference/qvr/types-and-indexed-families/),
a function that accepts only prefix reports cannot be given a replayed one.
`report_payload` forgets the index for code that treats the two alike.

An observation that reports on several analyses or several events at one
occurrence returns a list as its value, and the report contains the list.

The code below declares inputs, payloads, and reports.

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
```

## Scanning an input

`scan` computes the sequence $r_1, \ldots, r_n$ of (2) in one pass, as a left fold over the input. The recursion $\mathrm{run}$ in (3) specifies it. From the previous state and the current availability, it applies $\delta$ to obtain the next state, evaluates the observation on the pair, and continues with the rest of the input:

$$
\mathrm{run}(s, t, \varepsilon) = \varepsilon, \qquad
\mathrm{run}(s, t, w \cdot v) = \bigl(o,\ t,\ f(\theta, (s, \delta(s, w)))\bigr) \cdot \mathrm{run}(\delta(s, w), t + 1, v), \tag{3}
$$

where $o$ is the occurrence of $w$, $\varepsilon$ is the empty sequence, and
$\mathrm{scan}(w_1 \cdots w_n) = \mathrm{run}(s_0, 1, w_1 \cdots w_n)$. An
empty input thus yields no reports, and an input of length $n$ yields exactly
$n$.

`scan` is total and pure. The step and the functions inside the observation
have the empty
[effect row](https://quivers.dev/reference/qvr/effects-and-handlers/) `!{}`,
and the type of the result records the prefix horizon of every report.

The definition below computes (3) with `std.data.fold_left`. The accumulator
holds the current state, the availability of the next report, and the reports
so far in reverse order, and `std.data.reverse` restores the order of the
input at the end. We do not use the native `scan` construct of QVR here, since
it accepts only a tensor of inputs and refuses a `std.data.List`.

```qvr
# Step receives one newly available input. The adapter owns the initial state.
export define scan[S : Type, I : Type, P : Type, A : Type](
    initial : S, step : S * I -> S !{},
    read : W.Parameterized[P, M.View[S, M.Prefix](M.Step), A],
    parameters : P, inputs : D.List[Input[I]],
) : D.List[Report[A](M.Prefix)] !{} =
    let none : D.List[Report[A](M.Prefix)] = D.Nil
    let folded <- D.fold_left[Input[I], S * Int * D.List[Report[A](M.Prefix)]](advance, (initial, 1, none), inputs)
    D.reverse[Report[A](M.Prefix)](folded[2])
where
    define advance(
        sofar : S * Int * D.List[Report[A](M.Prefix)], input : Input[I],
    ) : S * Int * D.List[Report[A](M.Prefix)] !{} =
        let previous = sofar[0]
        let cut = sofar[1]
        let next <- step(previous, input.value)
        let view = M.Adjacent(M.AtPrefix(previous), M.AtPrefix(next))
        let value <- W.evaluate[P, M.View[S, M.Prefix](M.Step), A](read, parameters, view)
        let report : Report[A](M.Prefix) = PrefixReport({occurrence = input.occurrence, available = cut, value = value})
        return (next, cut + 1, D.Cons(report, sofar[2]))
```

## Causality

The availability index is useful only if a report cannot depend on input
beyond it. This is the property that control theory calls causality: the
output of a [causal system](https://en.wikipedia.org/wiki/Causal_system) at a
time depends only on its input up to that time. Fix $s_0$, $\delta$, $f$, and
$\theta$, and let $r_t$ and $r'_t$ be the reports of (2) for two inputs $w$
and $w'$ with occurrences $o$ and $o'$. Then for every
$t \le \min(|w|, |w'|)$,

$$
w_i = w'_i \text{ and } o_i = o'_i \text{ for all } i \le t \quad \Longrightarrow \quad r_i = r'_i \text{ for all } i \le t. \tag{4}
$$

Equivalently, the reports for a prefix of an input are a prefix of the
reports for the input.

The argument is an induction on $t$ using (1). The state $s_0$ does not depend
on the input, and if $s_{t-1}$ is a function of $w_1 \cdots w_{t-1}$, then
$s_t = \delta(s_{t-1}, w_t)$ is a function of $w_1 \cdots w_t$. The value in
(2) is a function of $\theta$, $s_{t-1}$, and $s_t$, and the other two
components are $o_t$ and $t$. This argument needs $\delta$ and $f$ to be
functions in the mathematical sense, which the type checker establishes: the
step and every function inside the observation have the empty effect row, and
so neither can read state that `scan` does not pass to it.

An adapter can satisfy (4) while still consulting the full sentence. It might
place the complete input in the initial state, or it might attach to each
$w_t$ a value computed from later words, such as a tag assigned by a model
that reads the sentence in both directions. While `scan` cannot detect either
case, (4) is stated relative to $s_0$ and to the inputs themselves, and so a
report at $t$ is free of later input just in case $s_0$ and
$w_1 \cdots w_t$ are. The property thus does not establish that an adapter is
free of later input, though checking an adapter reduces to checking what it
passes to `scan`.

Availability is an upper bound on the input that a report depends on, and it
need not be the least such bound. A report whose observation ignores its view,
for instance, has availability $t$ under (2) though its value is determined
before any input arrives.

## Tests

The tests use an accumulator as the parser state, with $s_0 = 0$ and
$\delta(s, w) = s + w$, and the observation
$f(\theta, (s, s')) = \theta\,(s' - s)$ with $\theta = 2$, so that the value
of each report is twice its input.

The first test checks one instance of (4) at $t = 1$. Both runs begin with the
input 3 at the occurrence `first`, and they differ in the second input, which
is 4 in one run and −9 in the other. The first report has occurrence `first`,
availability 1, and value 6 in both.

The property at the end of this section
checks (4) on generated inputs. The following block defines the fixtures and
states the first test.

```qvr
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

The second test checks (3) on two inputs. The run over the inputs 3 and 4
yields exactly two reports, the second with occurrence `next`, availability 2,
and value 8, and the run over the empty input yields none.

The property that follows the second test draws a scale $\theta$, a prefix, and
two continuations, each a list of pairs of an occurrence and an integer.
`causal` scans the prefix alone and the prefix followed by each continuation,
and requires that the scan of the prefix yield one report per input and that
the first reports of both longer scans equal it in occurrence, availability,
and value. The property thus supports (4) for this accumulator and this
observation on the generated lists, and the induction above is the argument
for other parsers. The following block states the second test and the
property.

```qvr
define counts_inputs() : Bool !{} =
    let measure : W.Parameterized[Int, M.View[Int, M.Prefix](M.Step), Int] = E.Atom("change", scaled_change)
    let inputs = D.Cons({occurrence = "first", value = 3}, D.Cons({occurrence = "next", value = 4}, D.Nil))
    let none : D.List[Input[Int]] = D.Nil
    let reports <- scan[Int, Int, Int, Int](0, D.add_int, measure, 2, inputs)
    let silent <- scan[Int, Int, Int, Int](0, D.add_int, measure, 2, none)
    case (reports, silent)
        (D.Cons(PrefixReport(first), D.Cons(PrefixReport(second), D.Nil)), D.Nil) =>
            return first.available == 1 && second.occurrence == "next" && second.available == 2 && second.value == 8
        _ =>
            return false

test "availability counts the inputs consumed" =
    expect counts_inputs()

define as_input(item : String * Int) : Input[Int] !{} =
    return {occurrence = item[0], value = item[1]}

define fields(report : Report[Int](M.Prefix)) : String * Int * Int !{} =
    let payload <- report_payload[Int, M.Prefix](report)
    return (payload.occurrence, payload.available, payload.value)

define same_fields(left : String * Int * Int, right : String * Int * Int) : Bool !{} =
    return left[0] == right[0] && left[1] == right[1] && left[2] == right[2]

define reports_of(scale : Int, items : D.List[String * Int]) : D.List[String * Int * Int] !{} =
    let measure : W.Parameterized[Int, M.View[Int, M.Prefix](M.Step), Int] = E.Atom("change", scaled_change)
    let inputs <- D.List.map[String * Int, Input[Int]](as_input, items)
    let reports <- scan[Int, Int, Int, Int](0, D.add_int, measure, scale, inputs)
    D.List.map[Report[Int](M.Prefix), String * Int * Int](fields, reports)

define causal(scale : Int, prefix : D.List[String * Int], left : D.List[String * Int], right : D.List[String * Int]) : Bool !{} =
    let cut <- D.length[String * Int](prefix)
    let left_input <- D.append[String * Int](prefix, left)
    let right_input <- D.append[String * Int](prefix, right)
    let alone <- reports_of(scale, prefix)
    let left_reports <- reports_of(scale, left_input)
    let right_reports <- reports_of(scale, right_input)
    let left_cut <- D.take[String * Int * Int](cut, left_reports)
    let right_cut <- D.take[String * Int * Int](cut, right_reports)
    let counted <- D.length[String * Int * Int](alone)
    let same_left <- D.List.eq[String * Int * Int](same_fields, left_cut, alone)
    let same_right <- D.List.eq[String * Int * Int](same_fields, right_cut, alone)
    return counted == cut && same_left && same_right

property "the reports up to a cut do not depend on the input after it" forall (scale : Int, prefix : D.List[String * Int], left : D.List[String * Int], right : D.List[String * Int]) =
    expect causal(scale, prefix, left, right)
```

The [prefix recognition example](https://github.com/aaronstevenwhite/parser-linking/blob/v0.2.0/examples/proof_ports/src/proof_ports/mg.qvr.md)
applies `scan` to a Minimalist Grammar recognizer, and
[`timecourse`](https://github.com/quivers-dev/timeseries/blob/v0.1.0/packages/timecourse/src/timecourse.qvr.md)
places the occurrence and availability of each report on a recording clock.

## References

- Hale, J. (2001). A probabilistic Earley parser as a psycholinguistic model. *Second Meeting of the North American Chapter of the Association for Computational Linguistics*, 1–8. [doi:10.3115/1073336.1073357](https://doi.org/10.3115/1073336.1073357)
- Nivre, J. (2008). Algorithms for deterministic incremental dependency parsing. *Computational Linguistics*, 34(4), 513–553. [doi:10.1162/coli.07-056-R1-07-027](https://doi.org/10.1162/coli.07-056-R1-07-027)
