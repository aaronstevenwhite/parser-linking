# Clocks and timed observations

A parser measure becomes a predictor of a recording only once it has a time,
and a time is meaningful only relative to a clock. The onset of a word may be
known in milliseconds on the clock of the presentation software, while the
signal to be predicted is stamped in seconds by the recording equipment, and
the two clocks need not share an origin even within one trial. Moreover, two
entries with the same numerical time can make different claims: a word onset
says where an impulse occurs, whereas a sample says what a signal's value is
at that time.

This module provides the representations that keep these distinctions
explicit. We define (i) a *clock*, which names the time base of a stream;
(ii) a *mark*, which carries a value with the occurrence and the availability
it was observed at; (iii) three kinds of *support* (point, interval, and
sampled), which say what an entry asserts about the time axis; (iv) the
*evidence cut*, which restricts a stream to what was available by a given
prefix; (v) a *calibration*, an
[affine map](https://en.wikipedia.org/wiki/Affine_transformation) between two
clocks of one run that applies only to streams on its source clock; and (vi)
the *hold*, which turns samples into intervals on a declared extent.

## Clocks, marks, and supports

A clock is a triple $c = (\rho, \nu, \upsilon)$ of a run, a name, and a unit,
each a string, and two clocks are the same just in case all three components
are equal. The run is part of the clock because a time of 1.5 s in one
recording run and a time of 1.5 s in another are not comparable, even on the
same equipment.

A mark is a triple $m = (o, a, v)$ of an occurrence identifier, an
availability, and a value. The first two components are those of a
[prefix report](https://github.com/aaronstevenwhite/parser-linking/blob/main/packages/parser_observers/parser_observers/runs.qvr.md):
$o$ names the position in the stimulus that the value was computed at, and
$a$ is the number of inputs that the parser had consumed when it computed
$v$. No operation in this module changes $o$ or $a$.

A timed entry attaches a mark to part of the time axis, and its
[support index](https://quivers.dev/reference/qvr/types-and-indexed-families/)
says to which part. With $\delta_t$ the
[Dirac measure](https://en.wikipedia.org/wiki/Dirac_measure) at $t$ and
$\mathbf{1}$ the indicator function, a stream of real-valued entries on a
clock denotes one of the following:

$$
\begin{aligned}
\text{Point:} \quad & \mathrm{Event}(t_i, m_i) && x = \sum_i v_i\, \delta_{t_i} \\
\text{Interval:} \quad & \mathrm{Held}(t_i, t'_i, m_i) && x(t) = \sum_i v_i\, \mathbf{1}[t_i \le t < t'_i] \\
\text{Sampled:} \quad & \mathrm{Sample}(t_i, m_i) && x(t_i) = v_i.
\end{aligned}
\tag{1}
$$

A point stream is thus a discrete measure whose mass at $t_i$ is $v_i$, an
interval stream is a function that takes the value $v_i$ throughout an
interval, and a sampled stream constrains a signal only at the sample times.
The index is part of the type, and so a function that convolves impulses with
a response cannot be applied to samples by mistake.
[`response_models.encoding`](https://github.com/aaronstevenwhite/parser-linking/blob/main/packages/response_models/response_models/encoding.qvr.md)
realizes the first two lines of (1): against a kernel $h$, an event
contributes $v_i\, h(t - t_i)$ to the prediction at $t$, and a held value
contributes $v_i \int_{t_i}^{t'_i} h(t - s)\, ds$.

```qvr
import std.data as D
import std.math as Math

export index Support = Point | Interval | Sampled

export record Clock {run : String, name : String, unit : String}
export family Mark[A : Type] : Type = {occurrence : String, available : Int, value : A}

export family Timed[A : Type](s : Support) : Type
    constructor Event : Real * Mark[A] -> Timed[A](Point)
    constructor Held : Real * Real * Mark[A] -> Timed[A](Interval)
    constructor Sample : Real * Mark[A] -> Timed[A](Sampled)

export family Stream[A : Type, s : Support] : Type = {clock : Clock, entries : D.List[Timed[A](s)]}

export family Problem : Type deriving (Eq)
    constructor WrongClock : Problem
    constructor InvalidTime : Problem
    constructor InvalidInterval : Problem
    constructor NonIncreasingSamples : Problem
    constructor InvalidClockMap : Problem
    constructor MissingAnchor : String -> Problem
    constructor InvalidAllocation : String -> Problem

export define same_clock(a : Clock, b : Clock) : Bool !{} =
    return a.run == b.run && a.name == b.name && a.unit == b.unit
```

## Valid streams

A time is *finite* if it lies strictly between $-\infty$ and $\infty$. A
stream is *valid* if every entry satisfies the condition for its support:

$$
\begin{aligned}
\mathrm{Event}(t, m),\ \mathrm{Sample}(t, m): \quad & -\infty < t < \infty \\
\mathrm{Held}(t, t', m): \quad & -\infty < t < t' < \infty.
\end{aligned}
\tag{2}
$$

`validate` returns the stream when (2) holds of every entry and otherwise
returns the problem for the first entry that violates it, `InvalidTime` for
an event or a sample and `InvalidInterval` for a held value. Since an
interval must have positive length, a held value cannot degenerate into an
event. Validity says nothing about the order of the entries: a stream is a
list in the order that its producer chose, and events may coincide and
intervals may overlap.

```qvr
export define finite(x : Real) : Bool !{} =
    let bound <- Math.inf()
    return -bound < x && x < bound

export define validate[A : Type, s : Support](source : Stream[A, s]) : D.Result[Problem, Stream[A, s]] !{} =
    let issue <- first_issue[A, s](source.entries)
    case issue
        D.None =>
            return D.Ok(source)
        D.Some(problem) =>
            return D.Err(problem)

define first_issue[A : Type, s : Support](entries : D.List[Timed[A](s)]) : D.Option[Problem] !{} =
    case entries
        D.Nil =>
            return D.None
        D.Cons(first, rest) =>
            let issue <- entry_issue[A, s](first)
            case issue
                D.Some(_) =>
                    return issue
                D.None =>
                    first_issue[A, s](rest)

define entry_issue[A : Type, s : Support](entry : Timed[A](s)) : D.Option[Problem] !{} =
    case entry
        Event(at, _) =>
            time_issue(at)
        Sample(at, _) =>
            time_issue(at)
        Held(start, stop, _) =>
            let first <- finite(start)
            let last <- finite(stop)
            if first && last && start < stop then
                return D.None
            else
                return D.Some(InvalidInterval)

define time_issue(at : Real) : D.Option[Problem] !{} =
    let valid <- finite(at)
    if valid then
        return D.None
    else
        return D.Some(InvalidTime)
```

## Evidence cuts and values

Two operations act on the marks of a stream and leave its times alone. The
first is the evidence cut. For a stream $x$ and a prefix length $k$,
$\mathrm{through}(x, k)$ keeps, in order, the entries whose marks were
available by $k$:

$$
\mathrm{through}(x, k) = \bigl\langle e \in x : a(e) \le k \bigr\rangle, \tag{3}
$$

where $a(e)$ is the availability of the mark of $e$. A model of the response
at the $k$th word that reads its predictors through this cut is conditioned
only on reports that the parser could have produced by that word. Note that
(3) compares availabilities and not times, since an entry's time says when
its value takes effect and its availability says how much input the value
depends on. Cuts compose by taking the smaller prefix, so that
$\mathrm{through}(\mathrm{through}(x, k), k') = \mathrm{through}(x, \min(k, k'))$.

The second operation, `map_values`, applies a function to the value of every
mark and keeps each entry's time, occurrence, and availability. Since
neither operation changes the other's fields, the two commute with each other
and with the calibration defined below.

```qvr
# Restrict the reports visible at one evidence cut on the study's evidence clock.
export define through[A : Type, s : Support](source : Stream[A, s], cut : Int) : Stream[A, s] !{} =
    let entries <- D.filter[Timed[A](s)](visible, source.entries)
    return {clock = source.clock, entries = entries}
where
    define visible(entry : Timed[A](s)) : Bool !{} =
        case entry
            Event(_, mark) =>
                return mark.available <= cut
            Held(_, _, mark) =>
                return mark.available <= cut
            Sample(_, mark) =>
                return mark.available <= cut

export define map_values[A : Type, B : Type, s : Support](
    f : A -> B !{}, source : Stream[A, s],
) : Stream[B, s] !{} =
    let entries <- D.List.map[Timed[A](s), Timed[B](s)](change_mark, source.entries)
    return {clock = source.clock, entries = entries}
where
    define mark(m : Mark[A]) : Mark[B] !{} =
        let value <- f(m.value)
        return {occurrence = m.occurrence, available = m.available, value = value}
    define change_mark(entry : Timed[A](s)) : Timed[B](s) !{} =
        case entry
            Event(at, payload) =>
                let changed <- mark(payload)
                return Event(at, changed)
            Held(start, stop, payload) =>
                let changed <- mark(payload)
                return Held(start, stop, changed)
            Sample(at, payload) =>
                let changed <- mark(payload)
                return Sample(at, changed)
```

## Calibration

A calibration from a source clock $c$ to a target clock $c'$ is a pair of a
scale $\alpha$ and an offset $\beta$, which together define the affine map

$$
\varphi(t) = \alpha t + \beta. \tag{4}
$$

For instance, the calibration from a presentation clock in milliseconds to a
recording clock in seconds that started a quarter of a second earlier has
$\alpha = 0.001$ and $\beta = 0.25$, and it sends 500 ms to 0.75 s.

`convert` applies a calibration to a stream only when three conditions hold,
which it checks in the following order.

$$
\begin{aligned}
\text{(a)} \quad & \text{the source clock of } \varphi \text{ is the clock of the stream} && \text{else } \mathtt{WrongClock} \\
\text{(b)} \quad & \rho(c) = \rho(c'), \quad \alpha \text{ and } \beta \text{ finite}, \quad \alpha > 0 && \text{else } \mathtt{InvalidClockMap} \\
\text{(c)} \quad & \text{the stream is valid in the sense of (2)} && \text{else its problem}
\end{aligned}
\tag{5}
$$

Condition (a) is the check that a calibration names its source clock: a
calibration estimated for one run, or for one device within a run, is
refused for a stream from any other. Condition (b) confines a calibration to
one run and requires it to preserve the order of time. When the conditions
hold, `convert` applies (4) to every time and relabels the stream with the
target clock:

$$
\mathrm{Event}(t, m) \mapsto \mathrm{Event}(\varphi(t), m), \quad
\mathrm{Held}(t, t', m) \mapsto \mathrm{Held}(\varphi(t), \varphi(t'), m), \quad
\mathrm{Sample}(t, m) \mapsto \mathrm{Sample}(\varphi(t), m). \tag{6}
$$

The result is validated again before it is returned, since a finite time can
overflow under a large scale, and two distinct times can round to one.

Three consequences of (6) bear on how a converted stream is used. First,
marks are unchanged, and so the occurrence, the availability, and the value
of every entry survive a change of clock. In terms of (1), a point stream is
sent to its
[pushforward](https://en.wikipedia.org/wiki/Pushforward_measure)
$\sum_i v_i\, \delta_{\varphi(t_i)}$, which has the same total mass, while an
interval stream keeps its amplitudes and has each duration multiplied by
$\alpha$, since $\varphi(t') - \varphi(t) = \alpha\,(t' - t)$. Second,
because $\alpha > 0$, $\varphi$ is strictly increasing in exact arithmetic,
and so it preserves the order of entries and the orientation of intervals.
Third, calibrations compose and invert within the same family:

$$
(\alpha_2, \beta_2) \circ (\alpha_1, \beta_1) = (\alpha_2 \alpha_1,\ \alpha_2 \beta_1 + \beta_2), \qquad
(\alpha, \beta)^{-1} = (1 / \alpha,\ -\beta / \alpha). \tag{7}
$$

Converting through an intermediate clock thus agrees with converting once by
the composite, up to floating-point rounding.

A potential worry is that the check in (5a) compares names and not physical
quantities. The unit of a clock is an uninterpreted string, and nothing
relates the scale $0.001$ to the units `ms` and `s`. While (5) thus cannot
show that a calibration is correct, it does ensure that a calibration is
applied only to the stream it was stated for, which is the error that a
pipeline with several runs and several devices tends to invite. Establishing
$\alpha$ and $\beta$ themselves remains the task of whoever synchronizes the
equipment.

```qvr
export record Affine {source : Clock, target : Clock, scale : Real, offset : Real}

export define convert[A : Type, s : Support](
    mapping : Affine, source : Stream[A, s],
) : D.Result[Problem, Stream[A, s]] !{} =
    let same <- same_clock(mapping.source, source.clock)
    let valid_scale <- finite(mapping.scale)
    let valid_offset <- finite(mapping.offset)
    if not same then
        return D.Err(WrongClock)
    else
        if mapping.source.run != mapping.target.run || not valid_scale || not valid_offset || mapping.scale <= 0.0 then
            return D.Err(InvalidClockMap)
        else
            let original <- validate[A, s](source)
            case original
                D.Err(problem) =>
                    return D.Err(problem)
                D.Ok(_) =>
                    let entries <- D.List.map[Timed[A](s), Timed[A](s)](transform, source.entries)
                    validate[A, s]({clock = mapping.target, entries = entries})
where
    define transform(entry : Timed[A](s)) : Timed[A](s) !{} =
        case entry
            Event(at, mark) =>
                return Event(mapping.scale * at + mapping.offset, mark)
            Held(start, stop, mark) =>
                return Held(mapping.scale * start + mapping.offset, mapping.scale * stop + mapping.offset, mark)
            Sample(at, mark) =>
                return Sample(mapping.scale * at + mapping.offset, mark)
```

## Holding samples

A sampled stream says nothing about the time between its samples. To treat
it as a function of time, we must state a reconstruction, and the one that
this module provides is the
[zero-order hold](https://en.wikipedia.org/wiki/Zero-order_hold): each value
persists until the next sample. For samples at times $t_1, \ldots, t_n$ with
marks $m_1, \ldots, m_n$ and a declared end $T$, we set $t_{n+1} = T$ and
define

$$
\mathrm{hold}\bigl(\langle \mathrm{Sample}(t_i, m_i) \rangle_{i=1}^{n},\ T\bigr) = \bigl\langle \mathrm{Held}(t_i, t_{i+1}, m_i) \bigr\rangle_{i=1}^{n}, \tag{8}
$$

which is defined when $T$ and every $t_i$ are finite and
$t_1 < t_2 < \cdots < t_n < T$. By (1), the result denotes the step function
that equals $v_i$ on $[t_i, t_{i+1})$.

The end $T$ is an argument because the samples do not determine how long the
last value persists. `hold` reports `InvalidTime` when $T$ or a sample time
is not finite and `NonIncreasingSamples` when a sample does not precede its
successor, which includes the case in which the last sample does not precede
$T$. The samples are checked from first to last, and the first failure is
the one reported. A stream without samples yields a stream without
intervals.

```qvr
# A left-hold reconstruction on a declared support. The last sample needs an explicit end.
export define hold[A : Type](
    source : Stream[A, Sampled], end : Real,
) : D.Result[Problem, Stream[A, Interval]] !{} =
    let last_ok <- finite(end)
    if last_ok then
        intervals[A](source.entries, end, source.clock, D.Nil)
    else
        return D.Err(InvalidTime)

define intervals[A : Type](
    more : D.List[Timed[A](Sampled)], end : Real, clock : Clock,
    reverse_order : D.List[Timed[A](Interval)],
) : D.Result[Problem, Stream[A, Interval]] !{} =
    case more
        D.Nil =>
            let entries <- D.reverse[Timed[A](Interval)](reverse_order)
            return D.Ok({clock = clock, entries = entries})
        D.Cons(Sample(at, mark), rest) =>
            let stop <- next_time[A](rest, end)
            let valid <- finite(at)
            if not valid then
                return D.Err(InvalidTime)
            else
                if at >= stop then
                    return D.Err(NonIncreasingSamples)
                else
                    intervals[A](rest, end, clock, D.Cons(Held[A](at, stop, mark), reverse_order))

define next_time[A : Type](more : D.List[Timed[A](Sampled)], end : Real) : Real !{} =
    case more
        D.Nil =>
            return end
        D.Cons(Sample(at, _), _) =>
            return at
```

## Tests

The first test checks (8). Two samples at 0.25 s and 0.5 s yield the adjacent
intervals from 0.25 s to 0.5 s and from 0.5 s to 1 s once the end is set to
one second. An end of 0.5 s coincides with the last sample and would give an
interval of zero length, and so it is refused.

```qvr
define hold_checks() : Bool !{} =
    let clock : Clock = {run = "run", name = "eeg", unit = "s"}
    let mark : Mark[Real] = {occurrence = "onset", available = 1, value = 4.0}
    let samples = D.Cons(Sample[Real](0.25, mark), D.Cons(Sample[Real](0.5, mark), D.Nil))
    let good <- hold[Real]({clock = clock, entries = samples}, 1.0)
    let bad <- hold[Real]({clock = clock, entries = samples}, 0.5)
    case (good, bad)
        (D.Ok(result), D.Err(NonIncreasingSamples)) =>
            case result.entries
                D.Cons(Held(first, second, _), D.Cons(Held(third, fourth, _), D.Nil)) =>
                    return first == 0.25 && second == 0.5 && third == 0.5 && fourth == 1.0
                _ =>
                    return false
        _ =>
            return false

test "sampled amplitudes need an explicit reconstruction interval" [numbers=float64] =
    expect hold_checks()
```

The second test checks (4) and (5a) on the example above. The calibration
with scale 0.001 and offset 0.25 sends an event at 500 ms to 0.75 s and
leaves its availability and value unchanged, and it refuses a stream whose
clock has the same name and unit but belongs to another run.

```qvr
define clock_checks() : Bool !{} =
    let stimulus : Clock = {run = "trial", name = "presentation", unit = "ms"}
    let acquisition : Clock = {run = "trial", name = "recording", unit = "s"}
    let other : Clock = {run = "other", name = "presentation", unit = "ms"}
    let mark : Mark[Int] = {occurrence = "w", available = 2, value = 4}
    let entries = D.Cons(Event[Int](500.0, mark), D.Nil)
    let mapping : Affine = {source = stimulus, target = acquisition, scale = 0.001, offset = 0.25}
    let converted <- convert[Int, Point](mapping, {clock = stimulus, entries = entries})
    let mismatch <- convert[Int, Point](mapping, {clock = other, entries = entries})
    case (converted, mismatch)
        (D.Ok(output), D.Err(WrongClock)) =>
            case output.entries
                D.Cons(Event(at, payload), D.Nil) =>
                    return at == 0.75 && payload.available == 2 && payload.value == 4
                _ =>
                    return false
        _ =>
            return false

test "clock conversion preserves evidence and rejects a different run" [numbers=float64] =
    expect clock_checks()
```

The third test checks (5b). A calibration is refused when its scale is zero,
when its scale is negative, and when its target clock belongs to a run other
than that of its source.

```qvr
define refuses(mapping : Affine, source : Stream[Int, Point]) : Bool !{} =
    let result <- convert[Int, Point](mapping, source)
    case result
        D.Err(InvalidClockMap) =>
            return true
        _ =>
            return false

define map_checks() : Bool !{} =
    let stimulus : Clock = {run = "trial", name = "presentation", unit = "ms"}
    let acquisition : Clock = {run = "trial", name = "recording", unit = "s"}
    let elsewhere : Clock = {run = "other", name = "recording", unit = "s"}
    let mark : Mark[Int] = {occurrence = "w", available = 1, value = 4}
    let source : Stream[Int, Point] = {clock = stimulus, entries = D.Cons(Event[Int](500.0, mark), D.Nil)}
    let stopped <- refuses({source = stimulus, target = acquisition, scale = 0.0, offset = 0.25}, source)
    let reversed <- refuses({source = stimulus, target = acquisition, scale = -0.001, offset = 0.25}, source)
    let crossed <- refuses({source = stimulus, target = elsewhere, scale = 0.001, offset = 0.25}, source)
    return stopped && reversed && crossed

test "a calibration stays within a run and preserves the order of time" [numbers=float64] =
    expect map_checks()
```

The fourth test checks (6) and (7) on values that binary floating point
represents exactly. The calibration $(2, 1)$ sends the interval from 1 to 3
to the interval from 3 to 7, whose length is twice the original. Following
it with $(0.5, 0.25)$ gives the interval from 1.75 to 3.75, which is also the
result of the composite $(1, 0.75)$ applied to the original interval.

```qvr
define composes() : Bool !{} =
    let first : Clock = {run = "trial", name = "a", unit = "s"}
    let second : Clock = {run = "trial", name = "b", unit = "s"}
    let third : Clock = {run = "trial", name = "c", unit = "s"}
    let mark : Mark[Real] = {occurrence = "w", available = 1, value = 4.0}
    let source : Stream[Real, Interval] = {clock = first, entries = D.Cons(Held[Real](1.0, 3.0, mark), D.Nil)}
    let stretched <- convert[Real, Interval]({source = first, target = second, scale = 2.0, offset = 1.0}, source)
    let direct <- convert[Real, Interval]({source = first, target = third, scale = 1.0, offset = 0.75}, source)
    case (stretched, direct)
        (D.Ok(middle), D.Ok(once)) =>
            let finished <- convert[Real, Interval]({source = second, target = third, scale = 0.5, offset = 0.25}, middle)
            case (middle.entries, finished, once.entries)
                (D.Cons(Held(a, b, _), D.Nil), D.Ok(twice), D.Cons(Held(e, f, _), D.Nil)) =>
                    case twice.entries
                        D.Cons(Held(c, d, payload), D.Nil) =>
                            return a == 3.0 && b == 7.0 && c == 1.75 && d == 3.75 && c == e && d == f && payload.value == 4.0
                        _ =>
                            return false
                _ =>
                    return false
        _ =>
            return false

test "two calibrations compose to one affine map" [numbers=float64] =
    expect composes()
```

The last test checks (3). Of three events with availabilities 1, 2, and 3,
the cut at 2 keeps the first two in order, and a further cut at 1 keeps only
the first.

```qvr
define cut_checks() : Bool !{} =
    let clock : Clock = {run = "trial", name = "recording", unit = "s"}
    let early : Mark[Int] = {occurrence = "w1", available = 1, value = 10}
    let middle : Mark[Int] = {occurrence = "w2", available = 2, value = 20}
    let late : Mark[Int] = {occurrence = "w3", available = 3, value = 30}
    let entries = D.Cons(Event[Int](0.1, early), D.Cons(Event[Int](0.2, middle), D.Cons(Event[Int](0.3, late), D.Nil)))
    let source : Stream[Int, Point] = {clock = clock, entries = entries}
    let visible <- through[Int, Point](source, 2)
    let earlier <- through[Int, Point](visible, 1)
    case (visible.entries, earlier.entries)
        (D.Cons(Event(_, a), D.Cons(Event(_, b), D.Nil)), D.Cons(Event(_, c), D.Nil)) =>
            return a.occurrence == "w1" && b.occurrence == "w2" && c.occurrence == "w1"
        _ =>
            return false

test "an evidence cut keeps the entries available by that cut" [numbers=float64] =
    expect cut_checks()
```

[Event allocation](timecourse/alignment.qvr.md) builds point streams from
marks and the times of their occurrences, and
[the Layers adapter](timecourse/layers.qvr.md) derives those times from a
checked token correspondence.
