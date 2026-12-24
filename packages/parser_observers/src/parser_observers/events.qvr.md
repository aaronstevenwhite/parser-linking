---
title: "Pending events of a timed run"
description: "Inputs and timers, the commands that set and cancel timers, and the queue that orders pending events by time and then by entry."
---

A parser that runs in elapsed time must decide which pending event comes next: a word that arrives, or a timer that the parser itself has set. This module defines the events, the commands that set and cancel timers, and the queue that holds what is pending. [`parser_observers.timed`](timed.qvr.md) uses the queue to run a model, and it exports the event, command, arrival, and problem types declared here under its own name.

Times are in seconds from a common origin. Events due at the same time are processed in the order in which they entered the queue. A timer has a name, and setting a timer whose name is already in use replaces the earlier one, while cancelling a name that is not in use does nothing. Each input has the identifier of its occurrence, as in the [scan](runs.qvr.md).

A queue is a list of `Pending` entries, each a time paired with an event, and three exported functions maintain it. `valid_time(from, until)` holds just in case the second time is no earlier than the first and their difference is finite, so a time equal to the present is valid and an infinite or undefined time is not.

`offer_all(now, queue, arrivals)` adds each arrival to the queue as an input event, and `apply_commands(now, queue, commands)` applies timer commands in the order given: `Schedule` removes any timer of the same name and inserts the new one, and `Cancel` removes the timer of that name if there is one. Each function is a left fold over its list that returns `D.Err(InvalidTime)` in place of a queue once any time it is given is not valid from `now`, and the entries after the first invalid one are then not examined. All three functions have the empty effect row.

Insertion appends the entry and sorts the queue by time with `std.data.sort`. The order of entries due at the same time thus depends on that sort being stable, which the first test below checks for one queue. The following block declares the types and defines the queue functions.

```qvr
import std.data as D
import std.math as Math
import parser_observers.runs as R

export family Event[I : Type, E : Type] : Type
    constructor Input : R.Input[I] -> Event[I, E]
    constructor Timer : String * E -> Event[I, E]

export family Command[E : Type] : Type
    constructor Schedule : String * Real * E -> Command[E]
    constructor Cancel : String -> Command[E]

export family Pending[I : Type, E : Type] : Type
    constructor Queued : Real * Event[I, E] -> Pending[I, E]
export family Arrival[I : Type] : Type
    constructor Arrives : Real * R.Input[I] -> Arrival[I]

export family Problem : Type deriving (Eq)
    constructor InvalidTime : Problem
    constructor EventLimit : Problem

export define valid_time(from : Real, until : Real) : Bool !{} =
    let valid <- Math.finite(until - from)
    return valid && until >= from

define insert[I : Type, E : Type](item : Pending[I, E], queue : D.List[Pending[I, E]]) : D.List[Pending[I, E]] !{} =
    let extended <- D.append[Pending[I, E]](queue, D.Cons(item, D.Nil))
    D.sort[Pending[I, E]](by_time, extended)
where
    define by_time(a : Pending[I, E], b : Pending[I, E]) : Int !{} =
        let Queued(x, _) = a
        let Queued(y, _) = b
        D.ord_real(x, y)

define remove_timer[I : Type, E : Type](queue : D.List[Pending[I, E]], key : String) : D.List[Pending[I, E]] !{} =
    D.filter[Pending[I, E]](kept, queue)
where
    define kept(item : Pending[I, E]) : Bool !{} =
        let Queued(_, event) = item
        case event
            Timer(id, _) =>
                return not (id == key)
            Input(_) =>
                return true

export define offer_all[I : Type, E : Type](now : Real, queue : D.List[Pending[I, E]], arrivals : D.List[Arrival[I]]) : D.Result[Problem, D.List[Pending[I, E]]] !{} =
    let initial : D.Result[Problem, D.List[Pending[I, E]]] = D.Ok(queue)
    D.fold_left[Arrival[I], D.Result[Problem, D.List[Pending[I, E]]]](admit, initial, arrivals)
where
    define admit(sofar : D.Result[Problem, D.List[Pending[I, E]]], arrival : Arrival[I]) : D.Result[Problem, D.List[Pending[I, E]]] !{} =
        case sofar
            D.Err(problem) =>
                return D.Err(problem)
            D.Ok(pending) =>
                let Arrives(at, input) = arrival
                let valid <- valid_time(now, at)
                if valid then
                    let sorted <- insert[I, E](Queued(at, Input(input)), pending)
                    return D.Ok(sorted)
                else
                    return D.Err(InvalidTime)

export define apply_commands[I : Type, E : Type](now : Real, queue : D.List[Pending[I, E]], commands : D.List[Command[E]]) : D.Result[Problem, D.List[Pending[I, E]]] !{} =
    let initial : D.Result[Problem, D.List[Pending[I, E]]] = D.Ok(queue)
    D.fold_left[Command[E], D.Result[Problem, D.List[Pending[I, E]]]](execute, initial, commands)
where
    define execute(sofar : D.Result[Problem, D.List[Pending[I, E]]], command : Command[E]) : D.Result[Problem, D.List[Pending[I, E]]] !{} =
        case sofar
            D.Err(problem) =>
                return D.Err(problem)
            D.Ok(pending) =>
                case command
                    Cancel(key) =>
                        let next <- remove_timer[I, E](pending, key)
                        return D.Ok(next)
                    Schedule(key, at, value) =>
                        let valid <- valid_time(now, at)
                        if valid then
                            let remaining <- remove_timer[I, E](pending, key)
                            let next <- insert[I, E](Queued(at, Timer(key, value)), remaining)
                            return D.Ok(next)
                        else
                            return D.Err(InvalidTime)
```

## Tests

Five tests check the queue on integer inputs and real-valued timers. The first offers three events due at 1 second, two of them in both orders, and a fourth due at 0.5 seconds in a later call, and requires the queue to hold the early event first and the other three in the order in which they entered. The second sets a timer under a name already in use and requires the earlier timer to be replaced, and it cancels an unused name and requires the queue to be unchanged.

The third requires an arrival to be refused with `InvalidTime` when its time lies before the present or is infinite, and a timer to be refused when its time lies before the present. The fourth offers an arrival and sets a timer due exactly at the present and requires both to be admitted. The fifth sets two timers, cancels the first, and requires the queue to hold the earlier input and the second timer only.

Each test supports its statement for the one queue it builds. No test in this module draws queues at random. The following block states the five tests.

```qvr
define arrival(occurrence : String, at : Real) : Arrival[Int] !{} =
    return Arrives(at, {occurrence = occurrence, value = 0})

define label(item : Pending[Int, Real]) : String !{} =
    let Queued(_, event) = item
    case event
        Input(input) =>
            return input.occurrence
        Timer(key, _) =>
            return key

define due(item : Pending[Int, Real]) : Real !{} =
    let Queued(at, _) = item
    return at

define labels(result : D.Result[Problem, D.List[Pending[Int, Real]]]) : D.List[String] !{} =
    case result
        D.Ok(queue) =>
            D.List.map[Pending[Int, Real], String](label, queue)
        D.Err(_) =>
            return D.Nil

define entered(first : String, second : String) : D.List[String] !{} =
    let empty : D.List[Pending[Int, Real]] = D.Nil
    let a <- arrival(first, 1.0)
    let b <- arrival(second, 1.0)
    let c <- arrival("c", 1.0)
    let early <- arrival("early", 0.5)
    let offered <- offer_all[Int, Real](0.0, empty, D.Cons(a, D.Cons(b, D.Nil)))
    case offered
        D.Err(_) =>
            return D.Nil
        D.Ok(queue) =>
            let more <- offer_all[Int, Real](0.0, queue, D.Cons(c, D.Cons(early, D.Nil)))
            labels(more)

define entry_order() : Bool !{} =
    let forward <- entered("a", "b")
    let backward <- entered("b", "a")
    let first <- D.List.eq[String](D.eq_string, forward, D.Cons("early", D.Cons("a", D.Cons("b", D.Cons("c", D.Nil)))))
    let second <- D.List.eq[String](D.eq_string, backward, D.Cons("early", D.Cons("b", D.Cons("a", D.Cons("c", D.Nil)))))
    return first && second

test "events due at one time keep the order in which they entered the queue" =
    expect entry_order()

define replaced() : Bool !{} =
    let empty : D.List[Pending[Int, Real]] = D.Nil
    let a <- arrival("a", 1.0)
    let offered <- offer_all[Int, Real](0.0, empty, D.Cons(a, D.Nil))
    case offered
        D.Err(_) =>
            return false
        D.Ok(queue) =>
            let commands = D.Cons(Schedule("encoding", 1.0, 2.0), D.Cons(Schedule("encoding", 2.0, 5.0), D.Cons(Cancel("absent"), D.Nil)))
            let result <- apply_commands[Int, Real](0.0, queue, commands)
            case result
                D.Ok(final) =>
                    let names <- labels(result)
                    let times <- D.List.map[Pending[Int, Real], Real](due, final)
                    let same_names <- D.List.eq[String](D.eq_string, names, D.Cons("a", D.Cons("encoding", D.Nil)))
                    let same_times <- D.List.eq[Real](D.eq_real, times, D.Cons(1.0, D.Cons(2.0, D.Nil)))
                    return same_names && same_times
                D.Err(_) =>
                    return false

test "a timer set under a name in use replaces it and cancelling an unused name changes nothing" [numbers=float64] =
    expect replaced()

define refused() : Bool !{} =
    let inf <- Math.inf()
    let empty : D.List[Pending[Int, Real]] = D.Nil
    let past <- arrival("past", 0.5)
    let never <- arrival("never", inf)
    let late <- offer_all[Int, Real](1.0, empty, D.Cons(past, D.Nil))
    let unbounded <- offer_all[Int, Real](1.0, empty, D.Cons(never, D.Nil))
    let early <- apply_commands[Int, Real](1.0, empty, D.Cons(Schedule("encoding", 0.5, 2.0), D.Nil))
    case (late, unbounded, early)
        (D.Err(InvalidTime), D.Err(InvalidTime), D.Err(InvalidTime)) =>
            return true
        _ =>
            return false

test "an arrival or a timer before the present or at no finite time is refused" [numbers=float64] =
    expect refused()

define due_now() : Bool !{} =
    let empty : D.List[Pending[Int, Real]] = D.Nil
    let present <- arrival("present", 1.0)
    let offered <- offer_all[Int, Real](1.0, empty, D.Cons(present, D.Nil))
    let scheduled <- apply_commands[Int, Real](1.0, empty, D.Cons(Schedule("encoding", 1.0, 2.0), D.Nil))
    case (offered, scheduled)
        (D.Ok(D.Cons(Queued(input_at, Input(_)), D.Nil)), D.Ok(D.Cons(Queued(timer_at, Timer(key, _)), D.Nil))) =>
            return input_at == 1.0 && timer_at == 1.0 && key == "encoding"
        _ =>
            return false

test "an arrival and a timer due exactly at the present are admitted" [numbers=float64] =
    expect due_now()

define cancelled_live() : Bool !{} =
    let empty : D.List[Pending[Int, Real]] = D.Nil
    let a <- arrival("a", 1.0)
    let offered <- offer_all[Int, Real](0.0, empty, D.Cons(a, D.Nil))
    case offered
        D.Err(_) =>
            return false
        D.Ok(queue) =>
            let commands = D.Cons(Schedule("encoding", 2.0, 2.0), D.Cons(Schedule("integration", 3.0, 3.0), D.Cons(Cancel("encoding"), D.Nil)))
            let result <- apply_commands[Int, Real](0.0, queue, commands)
            let names <- labels(result)
            D.List.eq[String](D.eq_string, names, D.Cons("a", D.Cons("integration", D.Nil)))

test "cancelling a pending timer removes it and leaves the other events" [numbers=float64] =
    expect cancelled_live()
```
