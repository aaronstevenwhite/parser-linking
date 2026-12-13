# Clocks and timed observations

A word onset and a sample can have the same numerical time. We give them different support indices because an onset determines where to place an impulse, whereas a sample gives the value measured at that time. A sample can also specify a held value up to the next sample. For the final sample, the caller specifies where the interval ends.

An affine calibration applies to streams from the named source clock and run. For instance, the conversion from a presentation clock in milliseconds to a recording clock in seconds may include an offset, even when both clocks refer to the same trial. The timestamp changes under this conversion, while the occurrence identifier and its position in the parser's input stay attached to the observation.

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
export record Affine {source : Clock, target : Clock, scale : Real, offset : Real}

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

export define finite(x : Real) : Bool !{} =
    let bound <- Math.inf()
    return -bound < x && x < bound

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

Two samples at 0.25 and 0.5 seconds specify adjacent intervals once we set the end time to one second. An end coinciding with the last sample would yield a zero-length interval. The second test converts 500 ms to 0.75 s using a 0.25 s offset and checks that the same conversion refuses a clock from another run.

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
