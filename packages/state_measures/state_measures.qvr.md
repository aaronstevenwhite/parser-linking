# Measures on states and updates

A measure reads a view. Two indices specify the information used to construct the view and whether it contains one state or two adjacent states. An adapter constructs prefix views from available evidence and replay views from a selected complete analysis. An index records the adapter's claim about the evidence. A prefix-invariance test checks that claim against changes to the unseen suffix.

```qvr
export index Horizon = Prefix | Replay
export index Domain = Point | Step

export family State[S : Type](h : Horizon) : Type
    constructor AtPrefix : S -> State[S](Prefix)
    constructor AtReplay : S -> State[S](Replay)

export family View[S : Type, h : Horizon](d : Domain) : Type
    constructor At : State[S](h) -> View[S, h](Point)
    constructor Adjacent : State[S](h) * State[S](h) -> View[S, h](Step)

export family Measure[S : Type, A : Type, h : Horizon, d : Domain] : Type = View[S, h](d) -> A !{}

export define point[S : Type, A : Type, h : Horizon](read : S -> A !{}, view : View[S, h](Point)) : A !{} =
    let At(origin) = view
    case origin
        AtPrefix(state) =>
            read(state)
        AtReplay(state) =>
            read(state)

export define combine[S : Type, A : Type, B : Type, C : Type, h : Horizon, d : Domain](
    left : Measure[S, A, h, d], right : Measure[S, B, h, d], join : A * B -> C !{},
    view : View[S, h](d),
) : C !{} =
    let a <- left(view)
    let b <- right(view)
    join(a, b)

export define change[S : Type, h : Horizon](
    read : Measure[S, Real, h, Point], update : View[S, h](Step),
) : Real !{} =
    let Adjacent(previous, current) = update
    let before <- read(At(previous))
    let after <- read(At(current))
    return after - before

define project_state[S : Type, T : Type, h : Horizon](
    adapter : S -> T !{}, origin : State[S](h),
) : State[T](h) !{} =
    case origin
        AtPrefix(state) =>
            let value <- adapter(state)
            return AtPrefix(value)
        AtReplay(state) =>
            let value <- adapter(state)
            return AtReplay(value)

export define project[S : Type, T : Type, h : Horizon, d : Domain](
    adapter : S -> T !{}, view : View[S, h](d),
) : View[T, h](d) !{} =
    case view
        At(origin) =>
            let result <- project_state[S, T, h](adapter, origin)
            return At(result)
        Adjacent(previous, current) =>
            let before <- project_state[S, T, h](adapter, previous)
            let after <- project_state[S, T, h](adapter, current)
            return Adjacent(before, after)

export define pullback[S : Type, T : Type, A : Type, h : Horizon, d : Domain](
    adapter : S -> T !{}, read : Measure[T, A, h, d], view : View[S, h](d),
) : A !{} =
    let projected <- project[S, T, h, d](adapter, view)
    read(projected)
```

The example expresses occupancy in two state representations. One gives the occupied count directly. The other gives the capacity and the number of free slots. Their agreement concerns occupancy alone. For instance, the second representation lacks the identities needed to compute the age of the oldest occupant.

```qvr
record Slots {capacity : Int, free : Int}

define occupied(s : Slots) : Int !{} =
    return s.capacity - s.free

define numeric(n : Int) : Real !{} =
    return real(n)

define count[h : Horizon](v : View[Int, h](Point)) : Real !{} =
    point[Int, Real, h](numeric, v)

define delta_count(v : View[Int, Prefix](Step)) : Real !{} =
    change[Int, Prefix](prefix_count, v)

define prefix_count(v : View[Int, Prefix](Point)) : Real !{} =
    count[Prefix](v)

define replay_count(v : View[Int, Replay](Point)) : Real !{} =
    count[Replay](v)

define levels(x : Real, y : Real) : Real * Real !{} =
    return (x, y)

define through_slots(v : View[Slots, Prefix](Point)) : Real !{} =
    pullback[Slots, Int, Real, Prefix, Point](occupied, prefix_count, v)

define slots(capacity : Int, free : Int) : State[Slots](Prefix) !{} =
    return AtPrefix({capacity = capacity, free = free})

define changes(a : State[Slots](Prefix), b : State[Slots](Prefix)) : Real * Real !{} =
    let update = Adjacent(a, b)
    let first <- pullback[Slots, Int, Real, Prefix, Step](occupied, delta_count, update)
    let second <- change[Slots, Prefix](through_slots, update)
    return (first, second)

test "occupancy change agrees across views of one transition" =
    expect changes(slots(5, 3), slots(5, 1)) == (2.0, 2.0) exactly

define pair_at(v : View[Int, Replay](Point)) : Real * Real !{} =
    combine[Int, Real, Real, Real * Real, Replay, Point](replay_count, replay_count, levels, v)

test "pairing preserves both predictor values" =
    expect pair_at(At(AtReplay(4))) == (4.0, 4.0) exactly
```
