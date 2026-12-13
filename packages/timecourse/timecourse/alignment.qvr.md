# Allocating events to times

One stimulus occurrence may correspond to several acquisition times, for instance when a source token spans two target regions. An allocation gives each match a share of the event mass. The shares for a mark must sum to one. A mark without a match returns a missing-anchor diagnostic.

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
