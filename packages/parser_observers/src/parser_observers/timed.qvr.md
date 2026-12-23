---
title: "Parsing in continuous time"
description: "Discrete-event simulation of a parser interacting with a task, with timers, actions that elicit input, and queries at any time."
---

The [scan over an input](runs.qvr.md) advances a parser one word at a time. Some hypotheses about sentence processing need more than this: an operation may finish between two words, and an action such as a regressive eye movement may determine what the reader sees next. This module runs a parser in continuous time, in interaction with a task.

## Events, states, and actions

The method is that of [discrete-event simulation](https://en.wikipedia.org/wiki/Discrete-event_simulation). A run records the state $s$ of the parser at the most recent event, the state $w$ of the task, the time of that event, the time through which the run has been queried, and a queue of pending events. An event is either an input, such as a word, or a timer that the parser has set. A `Model` has three parts, each a pure function.

- `flow` gives the state $\phi_{\Delta}(s)$ after $\Delta$ seconds without an event.
- `step` gives the new state at an event, along with timers to set or cancel and actions to issue.
- `route` gives the task's response to an action, which is a new task state and a list of inputs with their arrival times.

If the most recent event was at time $t$ and the next event $e$ is due at $t'$, the state just after it is

$$s' = \mathrm{step}\big(\phi_{t' - t}(s),\, t',\, e\big).$$

A step applies its commands in order and then routes its actions in order. A timer may be set for the time of the current event or later, and an input that the task offers in response to an action may arrive at that time or later.

Two exported functions build a run. `start` takes an initial time, parser state, and task state, and returns `InvalidTime` if the time is not finite. `offer` adds inputs with arrival times to the queue. It returns `InvalidTime`, and adds nothing, if any arrival is earlier than the time through which the run has been queried.

The types of events, commands, and problems and the queue operations are defined in [`parser_observers.events`](events.qvr.md), and this module exports them. The code below declares the types of models, runs, and readings, and defines `start` and `offer`.

```qvr
import std.data as D
import std.math as Math
import state_measures as M
export import parser_observers.events (Event, Input, Timer, Command, Schedule, Cancel, Arrival, Arrives, Problem, InvalidTime, EventLimit)
import parser_observers.events (Pending, Queued, valid_time, offer_all, apply_commands)

export family Action[A : Type] : Type
    constructor Issued : Real * A -> Action[A]
export family Transition[S : Type, E : Type, A : Type] : Type = { state : S, commands : D.List[Command[E]], actions : D.List[A]}
export family Offer[W : Type, I : Type] : Type = {world : W, arrivals : D.List[Arrival[I]]}

export family Model[S : Type, I : Type, E : Type, A : Type, W : Type] : Type = { flow : S * Real -> S !{}, step : S * Real * Event[I, E] -> Transition[S, E, A] !{}, route : W * Real * A -> Offer[W, I] !{}}

family Cursor[S : Type, I : Type, E : Type, A : Type, W : Type] : Type = {at : Real, through : Real, state : S, world : W, available : Int, pending : D.List[Pending[I, E]], issued : D.List[Action[A]]}

export family Run[S : Type, I : Type, E : Type, A : Type, W : Type] : Type
    constructor Running : Cursor[S, I, E, A, W] -> Run[S, I, E, A, W]

export family Reading[Y : Type](h : M.Horizon) : Type
    constructor AtQuery : Real * Int * Y -> Reading[Y](M.Prefix)
    constructor AtReplay : Real * Y -> Reading[Y](M.Replay)

export define start[S : Type, I : Type, E : Type, A : Type, W : Type]( at : Real, initial : S, world : W) : D.Result[Problem, Run[S, I, E, A, W]] !{} =
    let valid <- Math.finite(at)
    if valid then
        return D.Ok(Running[S, I, E, A, W]({at = at, through = at, state = initial, world = world, available = 0, pending = D.Nil, issued = D.Nil}))
    else
        return D.Err(InvalidTime)

export define offer[S : Type, I : Type, E : Type, A : Type, W : Type]( run : Run[S, I, E, A, W], inputs : D.List[Arrival[I]]) : D.Result[Problem, Run[S, I, E, A, W]] !{} =
    let Running(cursor) = run
    let pending <- offer_all[I, E](cursor.through, cursor.pending, inputs)
    case pending
        D.Err(problem) =>
            return D.Err(problem)
        D.Ok(queue) =>
            return D.Ok(Running[S, I, E, A, W]({at = cursor.at, through = cursor.through, state = cursor.state, world = cursor.world, available = cursor.available, pending = queue, issued = cursor.issued}))
```

## Observing a run

`query` processes all events due by a time $t$, lets the state evolve until $t$, and applies a measure to it. It returns the advanced run together with a `Reading` that contains $t$, the number of inputs processed by then, and the value of the measure. Since an input is counted only when it is processed, words that the reader has not yet been shown do not count as available.

The state stored in a run remains the state at the last event, or the initial state if no event has occurred. If that state is $s_a$ at time $a$, a query at $t$ reads $\phi_{t-a}(s_a)$ after processing the pending events through $t$. Subsequent queries and events still use $s_a$ until a transition commits a new state.

The next transition thus uses the same elapsed time with or without a successful observation between events, even for a flow with $\phi_{\Delta+\Delta'}(s)\ne\phi_{\Delta'}(\phi_{\Delta}(s))$. The run accepts new input at or after the time through which it has been queried.

A parser whose state reaches a threshold between events should set a timer for the time at which this will happen and replace it if a new input changes that time. Events that cause each other without delay could continue forever, so a query takes a maximum number of events and returns `EventLimit` if more than that number are due. The run passed to the query is a value and is not changed, and so the query can be repeated on it with a larger maximum.

The unexported `drain` processes the due events by a recursion that this maximum bounds. The number of events it processes depends on the queue and on the query time, since it stops when the queue is empty or the next event is due after the query time, and each event may add further events. A fold over a list as long as the maximum would instead visit every element of that list whatever the queue held, and so we state the loop as a recursion.

`query` returns `InvalidTime` in three cases: the query time is earlier than the time through which the run has been queried or is not finite, a step sets a timer for a time before its event, or the task offers an input for a time before the action that elicited it.

`actions` lists the actions issued so far with their times, in order of issue. `replay_query` applies a measure at the replay horizon to a state reconstructed from a completed analysis. It returns a reading with a time and a value and no count of inputs, and it cannot fail. The following block defines `query`, `actions`, and `replay_query`, with the unexported functions that they use.

```qvr
define apply_actions[I : Type, E : Type, A : Type, W : Type]( now : Real, world : W, queue : D.List[Pending[I, E]], issued : D.List[Action[A]], route : W * Real * A -> Offer[W, I] !{}, actions : D.List[A]) : D.Result[Problem, W * D.List[Pending[I, E]] * D.List[Action[A]]] !{} =
    let initial : D.Result[Problem, W * D.List[Pending[I, E]] * D.List[Action[A]]] = D.Ok((world, queue, issued))
    D.fold_left[A, D.Result[Problem, W * D.List[Pending[I, E]] * D.List[Action[A]]]](respond, initial, actions)
where
    define respond(sofar : D.Result[Problem, W * D.List[Pending[I, E]] * D.List[Action[A]]], action : A) : D.Result[Problem, W * D.List[Pending[I, E]] * D.List[Action[A]]] !{} =
        case sofar
            D.Err(problem) =>
                return D.Err(problem)
            D.Ok((current, pending, journal)) =>
                let response <- route(current, now, action)
                let next <- offer_all[I, E](now, pending, response.arrivals)
                case next
                    D.Err(problem) =>
                        return D.Err(problem)
                    D.Ok(updated) =>
                        return D.Ok((response.world, updated, D.Cons(Issued(now, action), journal)))

define dispatch[S : Type, I : Type, E : Type, A : Type, W : Type]( model : Model[S, I, E, A, W], cursor : Cursor[S, I, E, A, W], item : Pending[I, E], tail : D.List[Pending[I, E]]) : D.Result[Problem, Run[S, I, E, A, W]] !{} =
    let Queued(at, event) = item
    let evolved <- model.flow(cursor.state, at - cursor.at)
    let reply <- model.step(evolved, at, event)
    let pending <- apply_commands[I, E](at, tail, reply.commands)
    case pending
        D.Err(problem) =>
            return D.Err(problem)
        D.Ok(queue) =>
            let routed <- apply_actions[I, E, A, W](at, cursor.world, queue, cursor.issued, model.route, reply.actions)
            case routed
                D.Err(problem) =>
                    return D.Err(problem)
                D.Ok((world, remaining, issued)) =>
                    let available <- count_input[I, E](cursor.available, event)
                    return D.Ok(Running[S, I, E, A, W]({at = at, through = at, state = reply.state, world = world, available = available, pending = remaining, issued = issued}))

define count_input[I : Type, E : Type](current : Int, event : Event[I, E]) : Int !{} =
    case event
        Input(_) =>
            return current + 1
        Timer(_, _) =>
            return current

define drain[S : Type, I : Type, E : Type, A : Type, W : Type]( model : Model[S, I, E, A, W], until : Real, budget : Int, cursor : Cursor[S, I, E, A, W]) : D.Result[Problem, Run[S, I, E, A, W]] !{} =
    case cursor.pending
        D.Nil =>
            return D.Ok(Running[S, I, E, A, W](cursor))
        D.Cons(head, tail) =>
            let Queued(deadline, _) = head
            if deadline > until then
                return D.Ok(Running[S, I, E, A, W](cursor))
            else
                if budget <= 0 then
                    return D.Err(EventLimit)
                else
                    let valid <- valid_time(cursor.at, deadline)
                    if not valid then
                        return D.Err(InvalidTime)
                    else
                        let next <- dispatch[S, I, E, A, W](model, cursor, head, tail)
                        case next
                            D.Err(problem) =>
                                return D.Err(problem)
                            D.Ok(Running(stepped)) =>
                                drain[S, I, E, A, W](model, until, budget - 1, stepped)

export define query[S : Type, I : Type, E : Type, A : Type, W : Type, Y : Type]( model : Model[S, I, E, A, W], run : Run[S, I, E, A, W], until : Real, budget : Int, read : M.Measure[S, Y, M.Prefix, M.Point]) : D.Result[Problem, Run[S, I, E, A, W] * Reading[Y](M.Prefix)] !{} =
    let Running(cursor) = run
    let valid <- valid_time(cursor.through, until)
    if not valid then
        return D.Err(InvalidTime)
    else
        let advanced <- drain[S, I, E, A, W](model, until, budget, cursor)
        case advanced
            D.Err(problem) =>
                return D.Err(problem)
            D.Ok(Running(next)) =>
                let elapsed <- valid_time(next.at, until)
                if not elapsed then
                    return D.Err(InvalidTime)
                else
                    let state <- model.flow(next.state, until - next.at)
                    let value <- read(M.At(M.AtPrefix(state)))
                    let saved = Running[S, I, E, A, W]({at = next.at, through = until, state = next.state, world = next.world, available = next.available, pending = next.pending, issued = next.issued})
                    return D.Ok((saved, AtQuery(until, next.available, value)))

export define actions[S : Type, I : Type, E : Type, A : Type, W : Type]( run : Run[S, I, E, A, W]) : D.List[Action[A]] !{} =
    let Running(cursor) = run
    D.reverse[Action[A]](cursor.issued)

export define replay_query[S : Type, Y : Type]( at : Real, state : S, read : M.Measure[S, Y, M.Replay, M.Point]) : Reading[Y](M.Replay) !{} =
    let value <- read(M.At(M.AtReplay(state)))
    return AtReplay(at, value)
```

## What an observation can depend on

For a given model, two runs that begin at the same time with the same parser and task states produce the same observation at $t$ when the same inputs are offered at the same points in the run through $t$. This follows by induction on the dispatched events, since `flow`, `step`, and `route` have the empty [effect row](https://quivers.dev/reference/qvr/effects-and-handlers/). The timing of an offer matters when an input and a pending timer share a deadline, because events due at one time are processed in the order in which they entered the queue.

The application of this result to a parser depends on its adapter, which must restrict both the initial state and each input to the information available at that time. The type checker does not establish this restriction.

`query` accepts only measures of states at the [prefix horizon](../../../state_measures/src/state_measures.qvr.md#horizons). `replay_query` reads a completed analysis and returns a reading indexed by the replay horizon, so the type checker rejects a program that uses one where the other is required.

## Tests

The first four tests use one step function and one task. The first input sets two timers, for 1 and 2 seconds later. When the first is due, the parser issues an action, and the task responds with a new input $0.25$ seconds later. In one run, an input at $0.5$ seconds cancels the second timer.

In the first test, the state adds the time elapsed and an amount for each event. At 1 second, the run with the cancellation has processed two inputs and reads 3.

At 2 seconds, it has processed three, it has still issued only one action, and the state is $2 + 2 + 10 = 14$. Without the cancellation, the second timer adds 3 more, for 17, and two inputs have been processed. The following block defines the model and states the first test.

```qvr
define flow_example(state : Real, elapsed : Real) : Real !{} =
    return state + elapsed

define step_example(state : Real, at : Real, event : Event[Int, Real]) : Transition[Real, Real, Int] !{} =
    case event
        Input(input) =>
            if input.value == 0 then
                return {state = state, commands = D.Cons(Schedule("encoding", at + 1.0, 2.0), D.Cons(Schedule("integration", at + 2.0, 3.0), D.Nil)), actions = D.Nil}
            else
                if input.value == 1 then
                    return {state = state, commands = D.Cons(Cancel("integration"), D.Nil), actions = D.Nil}
                else
                    return {state = state + 10.0, commands = D.Nil, actions = D.Nil}
        Timer(key, contribution) =>
            let action = select(key == "encoding", 1, 2)
            return {state = state + contribution, commands = D.Nil, actions = D.Cons(action, D.Nil)}

define route_example(world : Int, at : Real, action : Int) : Offer[Int, Int] !{} =
    if action == 1 then
        return {world = world + 1, arrivals = D.Cons(Arrives(at + 0.25, {occurrence = "offered", value = 2}), D.Nil)}
    else
        return {world = world + 1, arrivals = D.Nil}

define read_example(view : M.View[Real, M.Prefix](M.Point)) : Real !{} =
    let M.At(origin) = view
    let M.AtPrefix(state) = origin
    return state

define example_inputs(cancelled : Bool) : D.Result[Problem, Run[Real, Int, Real, Int, Int]] !{} =
    let initial <- start[Real, Int, Real, Int, Int](0.0, 0.0, 0)
    case initial
        D.Err(problem) =>
            return D.Err(problem)
        D.Ok(run) =>
            let first : Arrival[Int] = Arrives(0.0, {occurrence = "start", value = 0})
            let second : Arrival[Int] = Arrives(0.5, {occurrence = "choice", value = 1})
            if cancelled then
                offer[Real, Int, Real, Int, Int](run, D.Cons(first, D.Cons(second, D.Nil)))
            else
                offer[Real, Int, Real, Int, Int](run, D.Cons(first, D.Nil))

define checks() : Bool !{} =
    let model : Model[Real, Int, Real, Int, Int] = {flow = flow_example, step = step_example, route = route_example}
    let proposed <- example_inputs(true)
    let counterfactual <- example_inputs(false)
    case (proposed, counterfactual)
        (D.Ok(first), D.Ok(other)) =>
            let before <- query[Real, Int, Real, Int, Int, Real](model, first, 1.0, 4, read_example)
            let different <- query[Real, Int, Real, Int, Int, Real](model, other, 2.0, 4, read_example)
            case (before, different)
                (D.Ok((next, AtQuery(t, n, x))), D.Ok((_, AtQuery(_, m, old)))) =>
                    let after <- query[Real, Int, Real, Int, Int, Real](model, next, 2.0, 4, read_example)
                    case after
                        D.Ok((last, AtQuery(u, k, y))) =>
                            let journal <- actions[Real, Int, Real, Int, Int](last)
                            case journal
                                D.Cons(Issued(action_at, action), D.Nil) =>
                                    let times = t == 1.0 && u == 2.0 && action_at == 1.0
                                    let counts = n == 2 && k == 3 && m == 2
                                    let readings = x == 3.0 && y == 14.0 && old == 17.0
                                    return times && counts && readings && action == 1
                                _ =>
                                    return false
                        _ =>
                            return false
                _ =>
                    return false
        _ =>
            return false

test "a timer can offer new input independently of a cancelled timer" [numbers=float64] =
    expect checks()
```

The second test uses $\phi_\Delta(s)=s+\Delta^2$, for which the flow over two intervals differs from the flow over their sum. It compares a query at 2 seconds with the same query preceded by an observation at 0.5 seconds. Both runs include the two timers and the input elicited by the first timer, and the test requires the same reading, input count, and action sequence from both. The following block states the test.

```qvr
define flow_quadratic(state : Real, elapsed : Real) : Real !{} =
    return state + elapsed * elapsed

define expected_actions(journal : D.List[Action[Int]]) : Bool !{} =
    case journal
        D.Cons(Issued(first_at, first), D.Cons(Issued(second_at, second), D.Nil)) =>
            return first_at == 1.0 && first == 1 && second_at == 2.0 && second == 2
        _ =>
            return false

define same_run_after_read() : Bool !{} =
    let model : Model[Real, Int, Real, Int, Int] = {flow = flow_quadratic, step = step_example, route = route_example}
    let proposed <- example_inputs(false)
    case proposed
        D.Err(_) =>
            return false
        D.Ok(run) =>
            let early <- query[Real, Int, Real, Int, Int, Real](model, run, 0.5, 4, read_example)
            let direct <- query[Real, Int, Real, Int, Int, Real](model, run, 2.0, 4, read_example)
            case (early, direct)
                (D.Ok((next, AtQuery(t, n, x))), D.Ok((last, AtQuery(u, k, y)))) =>
                    let split <- query[Real, Int, Real, Int, Int, Real](model, next, 2.0, 4, read_example)
                    case split
                        D.Ok((other, AtQuery(v, m, z))) =>
                            let direct_actions <- actions[Real, Int, Real, Int, Int](last)
                            let split_actions <- actions[Real, Int, Real, Int, Int](other)
                            let direct_order <- expected_actions(direct_actions)
                            let split_order <- expected_actions(split_actions)
                            let times = t == 0.5 && u == 2.0 && u == v
                            let counts = n == 1 && k == 2 && k == m
                            let readings = x == 0.25 && y == 16.625 && y == z
                            return times && counts && readings && direct_order && split_order
                        _ =>
                            return false
                _ =>
                    return false

test "an observation preserves the later reading, input count, and action sequence" [numbers=float64] =
    expect same_run_after_read()
```

The third test queries a run with an empty queue at 1 second. An input then offered for 0.5 seconds is rejected with `InvalidTime`, and an input offered for 1 second is accepted and processed by a second query at that time. The fourth test expects `EventLimit` from a query with a maximum of zero events when events are due, and `InvalidTime` from a query at a time before the start of the run. The following block states both tests.

```qvr
define rejects_past_offer() : Bool !{} =
    let model : Model[Real, Int, Real, Int, Int] = {flow = flow_quadratic, step = step_example, route = route_example}
    let initial <- start[Real, Int, Real, Int, Int](0.0, 0.0, 0)
    case initial
        D.Err(_) =>
            return false
        D.Ok(run) =>
            let read <- query[Real, Int, Real, Int, Int, Real](model, run, 1.0, 0, read_example)
            case read
                D.Ok((next, AtQuery(_, n, _))) =>
                    let past : Arrival[Int] = Arrives(0.5, {occurrence = "past", value = 2})
                    let present : Arrival[Int] = Arrives(1.0, {occurrence = "present", value = 2})
                    let rejected <- offer[Real, Int, Real, Int, Int](next, D.Cons(past, D.Nil))
                    let accepted <- offer[Real, Int, Real, Int, Int](next, D.Cons(present, D.Nil))
                    case (rejected, accepted)
                        (D.Err(InvalidTime), D.Ok(offered)) =>
                            let later <- query[Real, Int, Real, Int, Int, Real](model, offered, 1.0, 1, read_example)
                            case later
                                D.Ok((_, AtQuery(_, m, z))) =>
                                    return n == 0 && m == 1 && z == 11.0
                                _ =>
                                    return false
                        _ =>
                            return false
                _ =>
                    return false

define limits() : Bool !{} =
    let model : Model[Real, Int, Real, Int, Int] = {flow = flow_example, step = step_example, route = route_example}
    let proposed <- example_inputs(true)
    case proposed
        D.Err(_) =>
            return false
        D.Ok(run) =>
            let exhausted <- query[Real, Int, Real, Int, Int, Real](model, run, 1.0, 0, read_example)
            let backwards <- query[Real, Int, Real, Int, Int, Real](model, run, -1.0, 4, read_example)
            case (exhausted, backwards)
                (D.Err(EventLimit), D.Err(InvalidTime)) =>
                    return true
                _ =>
                    return false

test "a query closes earlier times to new inputs and admits inputs at the query time" [numbers=float64] =
    expect rejects_past_offer()

test "queries report invalid time and budget exhaustion" [numbers=float64] =
    expect limits()
```

Each of these four tests checks the stated values exactly in 64-bit arithmetic for one run. The property at the end of this section checks the statement of [What an observation can depend on](#what-an-observation-can-depend-on) on generated inputs.

The last two tests use another model, whose flow is constant and whose state records the order of its events. In the first, two inputs offered for the same time are processed in entry order, so that exchanging the order of entry changes the reading at 1.5 seconds from 123 to 213. A timer set again under its name is replaced and cancelling an unused name has no effect, which gives the reading 128 at 2.5 seconds after five inputs. In the second, a step that sets a timer for a time before its own event makes the query return `InvalidTime`.

The property draws three lists of pairs of integers. `within` turns each pair of the first list into an input due at 0, 0.5, or 1 second, so that inputs tie with each other and with the timers that the models set, and `beyond` turns each pair of the other two lists into an input due at 1.25, 1.75, or 2.25 seconds. The property offers the first list followed by each of the other two and queries both runs at 1 second with a maximum of 100 events. It requires the two queries to return the same value and input count, or the same problem, for each of the three models used above: the model of the first test, the model with the quadratic flow, and the model that records the order of its events.

The property thus supports that statement for these three models and for inputs offered in one call before the first query. It does not vary the points in a run at which inputs are offered, and the induction given with the statement is the argument for other models. The following block defines the third model and states the last two tests and the property.

```qvr
define flow_still(state : Real, elapsed : Real) : Real !{} =
    return state

define step_ordered(state : Real, at : Real, event : Event[Int, Real]) : Transition[Real, Real, Int] !{} =
    case event
        Input(input) =>
            if input.value == 0 then
                return {state = state, commands = D.Cons(Schedule("encoding", at + 1.0, 2.0), D.Cons(Schedule("encoding", at + 2.0, 5.0), D.Nil)), actions = D.Nil}
            else
                if input.value == 7 then
                    return {state = state, commands = D.Cons(Cancel("absent"), D.Nil), actions = D.Nil}
                else
                    if input.value == 8 then
                        return {state = state, commands = D.Cons(Schedule("early", at - 0.5, 0.0), D.Nil), actions = D.Nil}
                    else
                        return {state = 10.0 * state + real(input.value), commands = D.Nil, actions = D.Nil}
        Timer(_, contribution) =>
            return {state = state + contribution, commands = D.Nil, actions = D.Nil}

define route_none(world : Int, at : Real, action : Int) : Offer[Int, Int] !{} =
    return {world = world, arrivals = D.Nil}

define arrive(value : Int, at : Real) : Arrival[Int] !{} =
    return Arrives(at, {occurrence = "word", value = value})

define ordered_reading(arrivals : D.List[Arrival[Int]], until : Real) : D.Result[Problem, Real * Int] !{} =
    let model : Model[Real, Int, Real, Int, Int] = {flow = flow_still, step = step_ordered, route = route_none}
    let initial <- start[Real, Int, Real, Int, Int](0.0, 0.0, 0)
    case initial
        D.Err(problem) =>
            return D.Err(problem)
        D.Ok(run) =>
            let offered <- offer[Real, Int, Real, Int, Int](run, arrivals)
            case offered
                D.Err(problem) =>
                    return D.Err(problem)
                D.Ok(ready) =>
                    let read <- query[Real, Int, Real, Int, Int, Real](model, ready, until, 10, read_example)
                    case read
                        D.Err(problem) =>
                            return D.Err(problem)
                        D.Ok((_, AtQuery(_, count, value))) =>
                            return D.Ok((value, count))

define ordered_run() : Bool !{} =
    let zero <- arrive(0, 0.0)
    let one <- arrive(1, 1.0)
    let cancel <- arrive(7, 1.0)
    let two <- arrive(2, 1.0)
    let three <- arrive(3, 1.0)
    let entered = D.Cons(zero, D.Cons(one, D.Cons(cancel, D.Cons(two, D.Cons(three, D.Nil)))))
    let exchanged = D.Cons(zero, D.Cons(two, D.Cons(cancel, D.Cons(one, D.Cons(three, D.Nil)))))
    let forward <- ordered_reading(entered, 1.5)
    let backward <- ordered_reading(exchanged, 1.5)
    let later <- ordered_reading(entered, 2.5)
    case (forward, backward, later)
        (D.Ok((x, n)), D.Ok((y, m)), D.Ok((z, k))) =>
            let values = x == 123.0 && y == 213.0 && z == 128.0
            let counts = n == 5 && m == 5 && k == 5
            return values && counts
        _ =>
            return false

test "simultaneous inputs follow entry order, a timer set again is replaced, and cancelling an unused name does nothing" [numbers=float64] =
    expect ordered_run()

define early_timer() : Bool !{} =
    let eight <- arrive(8, 1.0)
    let result <- ordered_reading(D.Cons(eight, D.Nil), 2.0)
    case result
        D.Err(InvalidTime) =>
            return true
        _ =>
            return false

test "a step that sets a timer before its own event gives an invalid time" [numbers=float64] =
    expect early_timer()

define reading_at(model : Model[Real, Int, Real, Int, Int], arrivals : D.List[Arrival[Int]], until : Real) : D.Result[Problem, Real * Int] !{} =
    let initial <- start[Real, Int, Real, Int, Int](0.0, 0.0, 0)
    case initial
        D.Err(problem) =>
            return D.Err(problem)
        D.Ok(run) =>
            let offered <- offer[Real, Int, Real, Int, Int](run, arrivals)
            case offered
                D.Err(problem) =>
                    return D.Err(problem)
                D.Ok(ready) =>
                    let read <- query[Real, Int, Real, Int, Int, Real](model, ready, until, 100, read_example)
                    case read
                        D.Err(problem) =>
                            return D.Err(problem)
                        D.Ok((_, AtQuery(_, count, value))) =>
                            return D.Ok((value, count))

define same_reading(left : D.Result[Problem, Real * Int], right : D.Result[Problem, Real * Int]) : Bool !{} =
    case (left, right)
        (D.Ok((x, n)), D.Ok((y, m))) =>
            return x == y && n == m
        (D.Err(a), D.Err(b)) =>
            return a == b
        (D.Ok(_), D.Err(_)) =>
            return false
        (D.Err(_), D.Ok(_)) =>
            return false

# A code (value, time) is an input of value |value| mod 10 at one of the
# times 0, 0.5 and 1 within the causal prefix, so that inputs tie with each
# other and with the timers the models set, or at one of 1.25, 1.75 and 2.25
# after it.
define within(code : Int * Int) : Arrival[Int] !{} =
    arrive(abs(code[0]) % 10, 0.5 * real(abs(code[1]) % 3))

define beyond(code : Int * Int) : Arrival[Int] !{} =
    arrive(abs(code[0]) % 10, 1.25 + 0.5 * real(abs(code[1]) % 3))

define schedule(prefix : D.List[Int * Int], suffix : D.List[Int * Int]) : D.List[Arrival[Int]] !{} =
    let early <- D.List.map[Int * Int, Arrival[Int]](within, prefix)
    let late <- D.List.map[Int * Int, Arrival[Int]](beyond, suffix)
    D.append[Arrival[Int]](early, late)

define determined(model : Model[Real, Int, Real, Int, Int], prefix : D.List[Int * Int], left : D.List[Int * Int], right : D.List[Int * Int]) : Bool !{} =
    let first <- schedule(prefix, left)
    let second <- schedule(prefix, right)
    let one <- reading_at(model, first, 1.0)
    let other <- reading_at(model, second, 1.0)
    same_reading(one, other)

define determined_for_each_model(prefix : D.List[Int * Int], left : D.List[Int * Int], right : D.List[Int * Int]) : Bool !{} =
    let linear : Model[Real, Int, Real, Int, Int] = {flow = flow_example, step = step_example, route = route_example}
    let quadratic : Model[Real, Int, Real, Int, Int] = {flow = flow_quadratic, step = step_example, route = route_example}
    let ordered : Model[Real, Int, Real, Int, Int] = {flow = flow_still, step = step_ordered, route = route_none}
    let a <- determined(linear, prefix, left, right)
    let b <- determined(quadratic, prefix, left, right)
    let c <- determined(ordered, prefix, left, right)
    return a && b && c

property "a reading depends only on the inputs offered for times up to it" [numbers=float64] forall (prefix : D.List[Int * Int], left : D.List[Int * Int], right : D.List[Int * Int]) =
    expect determined_for_each_model(prefix, left, right)
```
