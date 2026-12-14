# Aligning Layers tokens

A parser and a recording tend to tokenize the same text differently. The
parser may read *don't* as one token where a forced aligner timed *do* and
*n't* separately, and the times that we need belong to the recording's
tokens. To place a parser measure in time, we thus need two tables: one that
says which recording tokens correspond to each parser token, and one that
says when each recording token was acquired.

This module derives [anchors](alignment.qvr.md) from those two tables. The
correspondence comes from a [Layers](https://layers.pub) token alignment that
[`std.layers`](https://quivers.dev/reference/stdlib/layers.qvr/) has already
checked against the tokenizations it names, and the times come from the
caller, on the acquisition clock of the study. `equally` composes them and
gives each matched recording token an equal share of the measure. We define
the composition, show that its output satisfies the constraint that
[allocation](alignment.qvr.md#anchors-and-shares) imposes, and list the ways
in which the two tables can fail to agree.

## From matches and times to anchors

A token space is a tokenization of one text in a pinned snapshot, with
positions $0, \ldots, N - 1$. A checked alignment $\lambda$ between a source
space $X$ and a target space $Y$ determines, for each source position $i$,
the sequence of distinct target positions matched to it,

$$
R_\lambda(i) = \langle j_1, \ldots, j_n \rangle, \qquad n \ge 0, \tag{1}
$$

in the order in which they first appear in the alignment's links. This is
the result of
[`token_matches`](https://quivers.dev/reference/stdlib/layers.qvr/#token_matches-computation),
which also verifies that the space passed as the source is the alignment's
own source, with the same snapshot and tokenization, and that $i$ is a
position in it.

The acquisition-time table is a list of pairs $(j, t)$ of a target position
and a time. We say that the table is *determinate at* $j$ if exactly one
pair has first component $j$ and its time is finite, and we then write
$\tau(j)$ for that time. For a source position $i$ with occurrence
identifier $o$, `equally` returns the anchors

$$
\mathrm{equally}(\lambda, i, o, \tau) = \Bigl\langle \bigl(o,\ \tau(j_k),\ \tfrac{1}{n}\bigr) \Bigr\rangle_{k=1}^{n}, \tag{2}
$$

which are defined when the table is determinate at every position in
$R_\lambda(i)$. The anchors appear in the order of (1). Positions of the
table that $i$ does not match are not consulted, and so a table may cover a
whole recording while one call reads a few of its rows.

The shares in (2) sum to one, since

$$
\sum_{k=1}^{n} \frac{1}{n} = 1 \qquad \text{for } n \ge 1, \tag{3}
$$

and so the anchors satisfy the constraint of `place` whenever any exist. In
floating point the sum of $n$ copies of the rounded quotient differs from
one by an amount on the order of $n \cdot 2^{-53}$, which remains far inside
the tolerance of $10^{-9}$ for any number of matches that a tokenization
produces.

When $n = 0$, (2) is the empty sequence, and `equally` returns it without a
problem. Whether an unmatched token is an error depends on the analysis: a
study may drop a measure at a token that the recording does not contain, or
it may require every token to be placed. The decision is thus left to the
caller, and `place` reports a missing anchor for the occurrence if a mark is
later allocated against the empty list.

The result is a `Projection`, which pairs the anchors with the identifier of
the alignment record and the target token space. An analysis can thus state
which correspondence, in which snapshot, produced each time that it used.

## Refusals

`equally` returns a problem when the two tables cannot be composed. Each
problem other than `TokenLink` carries the target position at which the
composition failed.

| Condition | Problem |
|---|---|
| `token_matches` rejects the source space or the position | `TokenLink(p)`, with $p$ the problem from `std.layers` |
| no pair in the table has the matched position $j$ | `MissingTime(j)` |
| more than one pair in the table has the matched position $j$ | `DuplicateTime(j)` |
| the one time for the matched position $j$ is not finite | `InvalidTime(j)` |

The matched positions are examined in the order of (1), and the first
failure is returned. A duplicate is refused even when the repeated times
agree, since a table with two rows for one token tends to indicate that rows
from two runs or two tokenizations were concatenated.

A potential worry is that equal shares are a substantive assumption. When
one parser token corresponds to two recording tokens of unequal duration,
one might instead divide the measure in proportion to duration, or place all
of it at the first onset. While (2) is one choice among these, it is not
built into the allocation: `equally` only constructs anchors, and a caller
who prefers another division can construct its own from $R_\lambda(i)$ and
pass them to `place`, which enforces (3) for any shares. We have not
compared the alternatives empirically, and so the equal division should be
read as a default and not as a claim about how a measure is distributed in
time.

```qvr
import std.data as D
import std.layers as L
import timecourse as T
import timecourse.alignment as A

export family Problem : Type
    constructor TokenLink : L.AlignmentProblem -> Problem
    constructor MissingTime : Int -> Problem
    constructor DuplicateTime : Int -> Problem
    constructor InvalidTime : Int -> Problem

export record Projection {uri : String, target : L.TokenSpace, anchors : D.List[A.Anchor]}

# For each source mark, split its mass equally across the distinct checked matches.
# Target times are provided in the study's named acquisition clock.
export define equally(
    link : L.TokenAlignment, source : L.TokenSpace, index : Int, occurrence : String,
    target_times : D.List[Int * Real],
) : D.Result[Problem, Projection] !{} =
    let found <- L.token_matches(link, source, index)
    case found
        D.Err(problem) =>
            return D.Err(TokenLink(problem))
        D.Ok(matches) =>
            let uri <- L.alignment_uri(link)
            let target <- L.alignment_target(link)
            let n <- D.length[Int](matches)
            if n == 0 then
                return D.Ok({uri = uri, target = target, anchors = D.Nil})
            else
                let anchors <- stamp(matches, occurrence, 1.0 / real(n), target_times)
                case anchors
                    D.Err(problem) =>
                        return D.Err(problem)
                    D.Ok(points) =>
                        return D.Ok({uri = uri, target = target, anchors = points})

define stamp(
    indices : D.List[Int], occurrence : String, share : Real, times : D.List[Int * Real],
) : D.Result[Problem, D.List[A.Anchor]] !{} =
    case indices
        D.Nil =>
            return D.Ok(D.Nil)
        D.Cons(index, tail) =>
            let found <- matches_at(times, index, D.Nil)
            case found
                D.Nil =>
                    return D.Err(MissingTime(index))
                D.Cons(at, D.Nil) =>
                    let valid <- T.finite(at)
                    if valid then
                        let rest <- stamp(tail, occurrence, share, times)
                        case rest
                            D.Err(problem) =>
                                return D.Err(problem)
                            D.Ok(anchors) =>
                                return D.Ok(D.Cons({occurrence = occurrence, time = at, share = share}, anchors))
                    else
                        return D.Err(InvalidTime(index))
                _ =>
                    return D.Err(DuplicateTime(index))

define matches_at(times : D.List[Int * Real], index : Int, found : D.List[Real]) : D.List[Real] !{} =
    case times
        D.Nil =>
            return found
        D.Cons((token, at), rest) =>
            if token == index then
                matches_at(rest, index, D.Cons(at, found))
            else
                matches_at(rest, index, found)
```

## Tests

The fixture is an alignment in which the one source token corresponds to the
target positions 0 and 1. The first test checks (2): with times 0.1 and 0.2
for the two positions, the projection keeps the alignment's identifier and
has two anchors at those times, each with share one half. It then repeats the
call with the time for position 1 removed and expects the problem to name
that position.

```qvr
define fixture_source() : L.TokenSpace !{} =
    return {snapshot = "fixture", record_id = "text", tokenization = "source", expression = "text", size = 1}

define fixture_link(forward : L.FieldsByName) : L.TokenAlignment !{} =
    let source <- fixture_source()
    let target : L.TokenSpace = {snapshot = "fixture", record_id = "recording", tokenization = "target", expression = "audio", size = 2}
    return L.ResolvedTokenAlignment("alignment", source, target, forward, L.FieldsEmpty)

define projects_layer() : Bool !{} =
    let source : L.TokenSpace = {snapshot = "fixture", record_id = "text", tokenization = "source", expression = "text", size = 1}
    let target : L.TokenSpace = {snapshot = "fixture", record_id = "recording", tokenization = "target", expression = "audio", size = 2}
    let indices = L.ElementsSplit(1, L.ElementsOne(L.Integer(0)), L.ElementsOne(L.Integer(1)))
    let link = L.ResolvedTokenAlignment("alignment", source, target, L.FieldEntry("0", L.Array(indices), L.FieldsEmpty, L.FieldsEmpty), L.FieldsEmpty)
    let good <- equally(link, source, 0, "first", D.Cons((0, 0.1), D.Cons((1, 0.2), D.Nil)))
    let bad <- equally(link, source, 0, "first", D.Cons((0, 0.1), D.Nil))
    case (good, bad)
        (D.Ok(projection), D.Err(MissingTime(1))) =>
            case projection.anchors
                D.Cons(first, D.Cons(second, D.Nil)) =>
                    return projection.uri == "alignment" && first.time == 0.1 && second.time == 0.2 && first.share == 0.5 && second.share == 0.5
                _ =>
                    return false
        _ =>
            return false

test "Layers projection preserves one-to-many matches and reports missing acquisition times" [numbers=float64] =
    expect projects_layer()
```

The second test checks the remaining refusals on the same alignment. A table
with two times for position 0 is refused at that position, and a source
position outside the source space is refused by `std.layers`.

```qvr
define two_matches() : L.FieldsByName !{} =
    let indices = L.ElementsSplit(1, L.ElementsOne(L.Integer(0)), L.ElementsOne(L.Integer(1)))
    return L.FieldEntry("0", L.Array(indices), L.FieldsEmpty, L.FieldsEmpty)

define refuses_tables() : Bool !{} =
    let source <- fixture_source()
    let forward <- two_matches()
    let link <- fixture_link(forward)
    let repeated <- equally(link, source, 0, "first", D.Cons((0, 0.1), D.Cons((0, 0.3), D.Cons((1, 0.2), D.Nil))))
    let outside <- equally(link, source, 4, "fifth", D.Cons((0, 0.1), D.Cons((1, 0.2), D.Nil)))
    case (repeated, outside)
        (D.Err(DuplicateTime(0)), D.Err(TokenLink(_))) =>
            return true
        _ =>
            return false

test "Layers projection refuses repeated times and out-of-range positions" [numbers=float64] =
    expect refuses_tables()
```

The third test checks (3) through `place`. The two anchors derived for the
source token divide a measure of eight into impulses of four and four. For
an alignment in which the source token has no match, `equally` returns no
anchors, and `place` then names the occurrence as missing an anchor.

```qvr
define allocates() : Bool !{} =
    let source <- fixture_source()
    let forward <- two_matches()
    let matched <- fixture_link(forward)
    let unmatched <- fixture_link(L.FieldsEmpty)
    let times : D.List[Int * Real] = D.Cons((0, 0.1), D.Cons((1, 0.2), D.Nil))
    let clock : T.Clock = {run = "1", name = "acquisition", unit = "s"}
    let marks : D.List[T.Mark[Real]] = D.Cons({occurrence = "first", available = 1, value = 8.0}, D.Nil)
    let full <- equally(matched, source, 0, "first", times)
    let empty <- equally(unmatched, source, 0, "first", times)
    case (full, empty)
        (D.Ok(projection), D.Ok(nothing)) =>
            let placed <- A.place[Real](clock, marks, projection.anchors)
            let unplaced <- A.place[Real](clock, marks, nothing.anchors)
            case (placed, nothing.anchors, unplaced)
                (D.Ok(series), D.Nil, D.Err(T.MissingAnchor("first"))) =>
                    let values <- A.amplitudes(series)
                    case values.entries
                        D.Cons(T.Event(_, a), D.Cons(T.Event(_, b), D.Nil)) =>
                            return a.value == 4.0 && b.value == 4.0
                        _ =>
                            return false
                _ =>
                    return false
        _ =>
            return false

test "derived anchors conserve a measure, and an unmatched token has none" [numbers=float64] =
    expect allocates()
```

[Event allocation](alignment.qvr.md) states the constraint that these
anchors satisfy, and the [clock operations](../timecourse.qvr.md) convert the
allocated stream between clocks of one run.
