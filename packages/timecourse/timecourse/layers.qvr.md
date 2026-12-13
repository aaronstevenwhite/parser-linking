# Aligning Layers tokens

The parser and the recording can use different tokenizations of the same text. We use a Layers correspondence to identify which recording token indices align to each parser token, and a separate table to associate those indices with acquisition times. When several distinct times match one token, each takes an equal share of its amplitude. The resulting alignment retains the reference to the correspondence used to derive it.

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

One source token corresponds to two target indices. We check the contribution at each time and repeat the projection with one target time missing. The latter case must identify the source token whose projection could not be completed.

```qvr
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
