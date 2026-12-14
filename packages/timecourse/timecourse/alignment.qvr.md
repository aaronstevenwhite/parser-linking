# Allocating events to times

A parser reports a measure at an occurrence, but an occurrence need not have
exactly one time on the recording clock. A word that the parser treats as one
token may be presented as two, each with its own onset, and a word whose
onset was never recorded has no time at all. In the first case we must decide
how much of the measure each onset receives, and in the second we must not
proceed as though the measure had been placed.

This module addresses both cases with an *allocation*: a set of *anchors*,
each of which assigns a share of the measure at one occurrence to one time,
with the shares for an occurrence constrained to sum to one. We define the
allocation, state the sense in which it conserves the measure, and list the
conditions under which `place` refuses to produce events.

## Anchors and shares

An anchor is a triple $(o, t, \pi)$ of an occurrence, a time on the target
[clock](../timecourse.qvr.md), and a share. For a list of anchors and a
[mark](../timecourse.qvr.md#clocks-marks-and-supports) $m = (o, a, v)$, let
$(t_1, \pi_1), \ldots, (t_J, \pi_J)$ be the times and shares of the anchors
whose occurrence is $o$, in list order. The allocation of $m$ is defined when

$$
J \ge 1, \qquad t_j \text{ finite}, \qquad 0 \le \pi_j \le 1, \qquad \Bigl|\sum_{j=1}^{J} \pi_j - 1\Bigr| \le 10^{-9}, \tag{1}
$$

and it is then the sequence of events

$$
\mathrm{place}(m) = \bigl\langle \mathrm{Event}\bigl(t_j,\ (o,\ a,\ (v, \pi_j))\bigr) \bigr\rangle_{j=1}^{J}. \tag{2}
$$

Each event keeps the occurrence and the availability of the mark, and its
value pairs the original value with the share. The pair is kept apart because
$v$ may have any type, whereas a product of the two is defined only for
values that can be scaled. `place` concatenates (2) over the marks in the
order given and labels the result with the caller's clock.

For real values, `amplitudes` multiplies each value by its share. In terms of
the [Dirac measures](https://en.wikipedia.org/wiki/Dirac_measure) that a
point stream denotes, the mark $m$ is thus sent to

$$
\mu_m = \sum_{j=1}^{J} \pi_j\, v\, \delta_{t_j}. \tag{3}
$$

## Conservation

The constraint on the shares in (1) makes the allocation conserve the
measure. The total mass of (3) is

$$
\mu_m(\mathbb{R}) = v \sum_{j=1}^{J} \pi_j, \qquad \text{and so} \qquad \bigl|\mu_m(\mathbb{R}) - v\bigr| \le 10^{-9}\, |v|, \tag{4}
$$

with equality to $v$ when the shares sum to one exactly. The number of
anchors thus does not affect how much of a measure enters a model: a word
with two onsets contributes the same total as a word with one. Since the
shares are nonnegative, (3) is $v$ times a
[convex combination](https://en.wikipedia.org/wiki/Convex_combination) of
unit impulses, and any linear readout inherits the weights. Against a
response kernel $h$, for instance, the mark contributes

$$
(h \ast \mu_m)(t) = v \sum_{j=1}^{J} \pi_j\, h(t - t_j) \tag{5}
$$

to the prediction at $t$, which is the form that
[`response_models.encoding`](https://github.com/aaronstevenwhite/parser-linking/blob/main/packages/response_models/response_models/encoding.qvr.md)
computes from the output of `amplitudes`.

Availability is conserved in a second sense. Every event in (2) carries the
availability $a$ of its mark, and so an
[evidence cut](../timecourse.qvr.md#evidence-cuts-and-values) keeps either
all of the events allocated from a mark or none of them, which means that a
cut cannot admit part of a measure.

## Refusals

`place` returns a problem in place of a stream when (1) fails for some mark.
It examines the marks in order and, for each mark, the anchors in order, and
it returns the first problem that it meets.

| Condition | Problem |
|---|---|
| a matching anchor has a time that is not finite | `InvalidTime` |
| a matching anchor has a share that is not finite or lies outside $[0, 1]$ | `InvalidAllocation(o)` |
| no anchor matches the occurrence | `MissingAnchor(o)` |
| the matching shares differ from one by more than $10^{-9}$ in sum | `InvalidAllocation(o)` |

The first two conditions are checked as each anchor is read, and the last
two once the anchors are exhausted. Both `MissingAnchor` and
`InvalidAllocation` name the occurrence, which tells the caller whose time
remains to be established. An anchor whose occurrence matches no mark is
ignored, and two marks with the same occurrence are each allocated to all of
that occurrence's anchors.

It might seem that requiring the shares to sum to one is stricter than
necessary, since `place` could divide each share by the sum. While
normalizing would accept more inputs, it would also conceal the error that
the constraint exists to catch: if one of two onsets for a word is lost, the
remaining anchor has share one half, and normalization would silently move
the whole measure to it. Under (1), the loss is reported at the occurrence
where it happened. The tolerance is absolute and small, and so shares
computed as $1/J$ in floating point pass, though shares that were rounded to
a few decimal places before being stored, such as three shares of $0.333$,
do not.

```qvr
import std.data as D
import timecourse as T

export record Anchor {occurrence : String, time : Real, share : Real}
export family Allocated[A : Type] : Type = {value : A, share : Real}

# Several anchors can share a mark. Their shares, rather than their number, determine its total mass.
export define place[A : Type](
    clock : T.Clock, marks : D.List[T.Mark[A]], anchors : D.List[Anchor],
) : D.Result[T.Problem, T.Stream[Allocated[A], T.Point]] !{} =
    let events <- place_all[A](marks, anchors, D.Nil)
    case events
        D.Err(problem) =>
            return D.Err(problem)
        D.Ok(entries) =>
            return D.Ok({clock = clock, entries = entries})

define place_all[A : Type](
    marks : D.List[T.Mark[A]], anchors : D.List[Anchor], reversed : D.List[T.Timed[Allocated[A]](T.Point)],
) : D.Result[T.Problem, D.List[T.Timed[Allocated[A]](T.Point)]] !{} =
    case marks
        D.Nil =>
            let entries <- D.reverse[T.Timed[Allocated[A]](T.Point)](reversed)
            return D.Ok(entries)
        D.Cons(mark, remaining) =>
            let placed <- matches[A](mark, anchors, reversed, false, 0.0)
            case placed
                D.Err(problem) =>
                    return D.Err(problem)
                D.Ok(entries) =>
                    place_all[A](remaining, anchors, entries)

define matches[A : Type](
    mark : T.Mark[A], anchors : D.List[Anchor],
    reversed : D.List[T.Timed[Allocated[A]](T.Point)], found : Bool, mass : Real,
) : D.Result[T.Problem, D.List[T.Timed[Allocated[A]](T.Point)]] !{} =
    case anchors
        D.Nil =>
            if not found then
                return D.Err(T.MissingAnchor(mark.occurrence))
            else
                if abs(mass - 1.0) > 1e-9 then
                    return D.Err(T.InvalidAllocation(mark.occurrence))
                else
                    return D.Ok(reversed)
        D.Cons(anchor, rest) =>
            if anchor.occurrence != mark.occurrence then
                matches[A](mark, rest, reversed, found, mass)
            else
                let valid_time <- T.finite(anchor.time)
                let valid_share <- T.finite(anchor.share)
                if not valid_time then
                    return D.Err(T.InvalidTime)
                else
                    if not valid_share || anchor.share < 0.0 || anchor.share > 1.0 then
                        return D.Err(T.InvalidAllocation(mark.occurrence))
                    else
                        let payload = {occurrence = mark.occurrence, available = mark.available, value = {value = mark.value, share = anchor.share}}
                        matches[A](mark, rest, D.Cons(T.Event[Allocated[A]](anchor.time, payload), reversed), true, mass + anchor.share)

export define amplitudes(source : T.Stream[Allocated[Real], T.Point]) : T.Stream[Real, T.Point] !{} =
    T.map_values[Allocated[Real], Real, T.Point](apply_share, source)
where
    define apply_share(a : Allocated[Real]) : Real !{} =
        return a.share * a.value
```

## Tests

The first test checks (2) through (4). We divide a measure with value eight
and availability three between two anchors with shares one quarter and three
quarters. The resulting impulses lie at the two anchor times with amplitudes
two and six, which sum to eight, and the second retains the availability of
the mark.

```qvr
define splits_mass() : Bool !{} =
    let clock : T.Clock = {run = "1", name = "equipment", unit = "s"}
    let marks = D.Cons({occurrence = "a", available = 3, value = 8.0}, D.Nil)
    let anchors : D.List[Anchor] = D.Cons({occurrence = "a", time = 1.0, share = 0.25}, D.Cons({occurrence = "a", time = 2.0, share = 0.75}, D.Nil))
    let aligned <- place[Real](clock, marks, anchors)
    case aligned
        D.Ok(series) =>
            let values <- amplitudes(series)
            case values.entries
                D.Cons(T.Event(first, a), D.Cons(T.Event(second, b), D.Nil)) =>
                    return first == 1.0 && second == 2.0 && a.value == 2.0 && b.value == 6.0 && b.available == 3
                _ =>
                    return false
        D.Err(_) =>
            return false

test "allocation preserves total event mass and the availability cut" [numbers=float64] =
    expect splits_mass()
```

The second test checks the refusals. A mark at the occurrence `b` has no
anchor among anchors for `a`, and the problem names `b`. Shares of one
quarter and one half sum to three quarters, and a single share of one and a
half lies outside the unit interval; in both cases the problem names `a`.

```qvr
define refused(marks : D.List[T.Mark[Real]], anchors : D.List[Anchor], expected : T.Problem) : Bool !{} =
    let clock : T.Clock = {run = "1", name = "equipment", unit = "s"}
    let aligned <- place[Real](clock, marks, anchors)
    case aligned
        D.Err(problem) =>
            T.Problem.eq(problem, expected)
        D.Ok(_) =>
            return false

define refusals() : Bool !{} =
    let at_a : D.List[T.Mark[Real]] = D.Cons({occurrence = "a", available = 1, value = 8.0}, D.Nil)
    let at_b : D.List[T.Mark[Real]] = D.Cons({occurrence = "b", available = 2, value = 8.0}, D.Nil)
    let whole : D.List[Anchor] = D.Cons({occurrence = "a", time = 1.0, share = 1.0}, D.Nil)
    let short : D.List[Anchor] = D.Cons({occurrence = "a", time = 1.0, share = 0.25}, D.Cons({occurrence = "a", time = 2.0, share = 0.5}, D.Nil))
    let excess : D.List[Anchor] = D.Cons({occurrence = "a", time = 1.0, share = 1.5}, D.Nil)
    let missing <- refused(at_b, whole, T.MissingAnchor("b"))
    let partial <- refused(at_a, short, T.InvalidAllocation("a"))
    let outside <- refused(at_a, excess, T.InvalidAllocation("a"))
    return missing && partial && outside

test "allocation names the occurrence with a missing anchor or shares that do not sum to one" [numbers=float64] =
    expect refusals()
```

[The Layers adapter](layers.qvr.md) derives anchors with equal shares from a
checked token correspondence, and the
[clock operations](../timecourse.qvr.md) convert the resulting stream to
another clock of the same run.
