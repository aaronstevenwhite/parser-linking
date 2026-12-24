---
title: "Measures on parser states and transitions"
description: "Views of parser states and transitions indexed by prefix or replay horizon, with operations that pair, difference and transport measures."
---

Accounts of
incremental comprehension tend to link the difficulty of a word to some
property of the parser's configuration at that word: the number of syntactic
dependencies that remain unresolved
([Gibson, 1998](https://doi.org/10.1016/S0010-0277%2898%2900034-1)), the number
of nodes that a parsing strategy builds
([Brennan et al., 2016](https://doi.org/10.1016/j.bandl.2016.04.008)), or the
probability mass that the word removes from the analyses under consideration
([Hale, 2001, §4](https://doi.org/10.3115/1073336.1073357);
[Levy, 2008, §2.1](https://doi.org/10.1016/j.cognition.2007.05.006)). Comparing
such proposals against the same recordings requires a statement of what each
one reads, and every proposal must settle two questions. First, it reads either one state, as a count of unresolved dependencies does, or the two states on either side of a word, as an increase in that count does. Second, the state is either computed from the words read so far or reconstructed from an analysis of the whole sentence.

This module records the answer to both questions in the type of a measure. A
state has a *horizon*, which says whether the state was obtained from a prefix
or from a completed analysis. A measure reads a *view*, which is either a
single state or a pair of adjacent states, and a *measure* is a function on
views. Four operations on measures follow: reading a state, pairing two
measures, differencing a measure across a transition, and transporting a
measure along a change in how states are represented.

## The parser as a transition system

A parser is treated here as a [transition
system](https://en.wikipedia.org/wiki/Transition_system): a set $S$ of states
with a relation ${\to} \subseteq S \times S$. A *run* on a sentence
$w_1 \cdots w_n$ is a sequence

$$
\sigma_0 \to \sigma_1 \to \cdots \to \sigma_k, \tag{1}
$$

where $\sigma_i$ is the state after the $i$-th step. The module does not fix
what a step is. An adapter for a particular parser may take one step per word
(so that $k = n$), per parser action, or per item added to a chart, and it
chooses the type $S$ accordingly.

A measure reads a run through one of two views. A *point view* is a single
state, and a *step view* is a pair of states that are adjacent in the run:

$$
\mathrm{View}_{\mathrm{Point}}(S) = S, \qquad \mathrm{View}_{\mathrm{Step}}(S) = S \times S. \tag{2}
$$

The [index](https://quivers.dev/reference/qvr/types-and-indexed-families/)
`Domain` distinguishes the two views, and the family `View` in the code below
has one constructor for each: `At` for a point view and `Adjacent` for a step
view. `Adjacent` accepts any two states of type $S$. Since $S$ is an arbitrary
type, the type checker cannot establish that the second state follows the
first under the transition relation, and so the adapter that builds a step
view is responsible for taking its two states from consecutive positions of
one run.

## Horizons

Suppose that a parser has read *the horse raced past the barn* and that the
quantity of interest is the number of unresolved dependencies at *barn*. There
are two ways to obtain it.

An incremental parser can report its state after
*barn*, having seen nothing further. Alternatively, one can parse a whole
sentence, such as the
[garden-path sentence](https://en.wikipedia.org/wiki/Garden-path_sentence) *the
horse raced past the barn fell*, and then walk through the completed analysis
to recover the state it implies at *barn*. The two states need not agree, since
only the second reflects the fact that *raced* turned out to head a reduced
relative clause.

We refer to this difference as a difference in horizon, after the index
`Horizon` that encodes it. A state has the *prefix horizon* if it is a
function of the prefix alone, and it has the *replay horizon* if it is a
function of a completed analysis $d$ of the whole sentence together with a
position. With one step per word, as in (1) with $k = n$,

$$
\sigma_i^{\mathrm{Prefix}} = \phi(w_1 \cdots w_i), \qquad \sigma_i^{\mathrm{Replay}} = \psi(d, i). \tag{3}
$$

By (3), a measure $m$ on the prefix horizon assigns the same value at position
$i$ to two sentences $w$ and $w'$ that share their first $i$ words:

$$
w_1 \cdots w_i = w'_1 \cdots w'_i \quad \Longrightarrow \quad m\bigl(\phi(w_1 \cdots w_i)\bigr) = m\bigl(\phi(w'_1 \cdots w'_i)\bigr). \tag{4}
$$

No such guarantee holds on the replay horizon, where the value at position $i$
may vary with $w_{i+1} \cdots w_n$ through $d$.

In the code, a state of type $S$ at horizon $h$ is a value of $S$ under a tag,
$\mathrm{State}_h(S) \cong S$, with the constructor `AtPrefix` for the prefix
horizon and `AtReplay` for the replay horizon.

Since the horizon is an index
of the type, the type checker establishes three properties. First, both states
of a step view share one horizon, since the two arguments of `Adjacent` are
states at the same `h`. Second, a measure declared for one horizon cannot be
applied to a view at the other. Third, a measure that is polymorphic in `h`,
such as `count` in the tests below, treats the two horizons alike.

The type checker does not establish (3). An adapter asserts (3) when it chooses
a constructor, and the types then propagate that assertion to every measure
built from the state.

The replay horizon admits measures that no incremental comprehender could
compute, which might seem to disqualify it from a model of processing
difficulty. But a number of predictors in the literature are of this kind,
including node counts taken from a tree for the whole sentence, and excluding
them would prevent the comparison that motivates the module. The index
guarantees that a replayed measure is labeled as one wherever it is used, and
it leaves the question of whether such a measure is a plausible predictor to
the study that uses it.

The following declarations define the two indices and the families of states
and views.

```qvr
import std.data as D

export index Horizon = Prefix | Replay
export index Domain = Point | Step

export family State[S : Type](h : Horizon) : Type
    constructor AtPrefix : S -> State[S](Prefix)
    constructor AtReplay : S -> State[S](Replay)

export family View[S : Type, h : Horizon](d : Domain) : Type
    constructor At : State[S](h) -> View[S, h](Point)
    constructor Adjacent : State[S](h) * State[S](h) -> View[S, h](Step)
```

## Measures

A measure with values in $A$ is a function on the views of one horizon $h$ and
one domain $d$,

$$
m : \mathrm{View}_{h,d}(S) \to A, \tag{5}
$$

and the family `Measure` abbreviates the corresponding function type, whose
[effect row](https://quivers.dev/reference/qvr/effects-and-handlers/) `!{}`
states that a measure makes no requests while it runs. The value type $A$ is
unrestricted. A measure may thus return a real number, a list of candidate
antecedents, or an attachment site, as in the
[expression](state_measures/expressions.qvr.md) and
[attachment](state_measures/attachment.qvr.md) modules.

Three operations build measures. First, `point` turns a function $r : S \to A$
on bare states into a point measure by discarding the horizon tag, so that
$\mathrm{point}(r)(\sigma) = r(\sigma)$ at either horizon. Second, `combine`
applies two measures to one view, the left before the right, and joins their
values with a function $j : A \times B \to C$:

$$
\mathrm{combine}(m_1, m_2, j)(v) = j\bigl(m_1(v), m_2(v)\bigr). \tag{6}
$$

Third, `change` takes a real-valued point measure to the step measure that
reports its [forward
difference](https://en.wikipedia.org/wiki/Finite_difference) across a
transition:

$$
\mathrm{change}(m)(\sigma, \sigma') = m(\sigma') - m(\sigma). \tag{7}
$$

Along the run in (1), the values of $\mathrm{change}(m)$ telescope, and so
the changes along a run sum to the change between its endpoints:

$$
\sum_{i=1}^{k} \mathrm{change}(m)(\sigma_{i-1}, \sigma_i) = m(\sigma_k) - m(\sigma_0). \tag{8}
$$

By (8), a step measure obtained from `change` can be read as the part of a
level that one step contributes. Since `change` requires both states at one
horizon, no term of (8) mixes a prefix state with a replayed one.

All three operations are total and have the empty effect row. The code below
defines `Measure` and the three operations.

```qvr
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
```

## Changing the representation of a state

Two parsers may differ in how they represent the same information: one may
store the number of pending dependencies, and another may store the
dependencies themselves. A measure written against the count should apply to
both, given a function $a : S \to T$ from the richer representation to the
poorer one.

`project` applies such a function to every state in a view, keeping the
horizon and the domain fixed:

$$
\mathrm{project}(a)(\sigma) = a(\sigma), \qquad \mathrm{project}(a)(\sigma, \sigma') = \bigl(a(\sigma), a(\sigma')\bigr). \tag{9}
$$

For each horizon and domain, $\mathrm{View}_{h,d}$ is thus a
[functor](https://en.wikipedia.org/wiki/Functor) on state types with
`project` as its action on functions. That is, it preserves identities and
composition:

$$
\mathrm{project}(\mathrm{id}_S) = \mathrm{id}, \qquad \mathrm{project}(b \circ a) = \mathrm{project}(b) \circ \mathrm{project}(a). \tag{10}
$$

The identities in (10) follow from (9) by cases on the view. A property in
the tests below checks them on generated integer states, at both horizons and
both domains, for the identity function and for the composite of a doubling
and a shift by three.

`pullback` then transports a measure on $T$ to a measure on $S$ by
[precomposition](https://en.wikipedia.org/wiki/Function_composition),

$$
\mathrm{pullback}(a, m) = m \circ \mathrm{project}(a), \tag{11}
$$

so that a measure written once against $T$ applies to every parser whose
adapter reaches $T$.

Differencing commutes with this transport. For a point measure $m$ on $T$,
both orders of operation yield $m(a(\sigma')) - m(a(\sigma))$, and so

$$
\mathrm{pullback}\bigl(a, \mathrm{change}(m)\bigr) = \mathrm{change}\bigl(\mathrm{pullback}(a, m)\bigr). \tag{12}
$$

That is, projecting a transition and then taking the difference gives the same
value as projecting each state inside the point measure and differencing
afterwards. The first test below checks (12) on one transition, and a
property checks it on generated pairs of states.

The adapter passed to `project` and `pullback` has the empty effect row, and
both operations preserve the horizon and the domain of the view they are
given. The code below defines them, with the unexported helper
`project_state` handling a single state.

```qvr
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

## Tests

The tests use a parser whose state is a number of occupied slots. One
representation stores that number directly. The other, `Slots`, stores a
capacity and a number of free slots, from which the adapter `occupied`
recovers the number by subtracting the second from the first.

The first test checks (12) on a transition that takes a store of capacity
five from three free slots to one, that is, from two occupied slots to four.
Both sides of (12) give $4 - 2 = 2$.

The second test checks (6) on a replayed state with four occupied slots:
pairing two reads of the count yields $(4, 4)$. Since both components read the same count, this test would not detect an implementation of `combine` that exchanged its two measures. The third test thus pairs the count with its negation and requires $(4, -4)$.

The fourth test checks the telescoping identity (8)
on the run $2 \to 4 \to 1$, whose two changes, $2$ and $-3$, sum to the change
$-1$ between its endpoints.

Each of these four tests supports its equation for the one case it evaluates.
Four properties then check the equations on generated inputs. The first
checks (8) on a run given by a generated integer and a generated list of
integers, summing the changes of its adjacent steps with `run_changes`.

The second checks (10) as described above. The third checks (6) on two generated
integer states by pairing a measure with its negation, on a point view at
both horizons and on a step view at the prefix horizon. The fourth checks (12) on two generated values of `Slots` at
both horizons.

Each property supports its equation for the states of its generator and for
the measures and adapters that the fixtures fix: `count`, its negation,
`occupied`, the doubling, and the shift. The fixtures, the four tests, and the
four properties are as follows.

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

define negated_count(v : View[Int, Replay](Point)) : Real !{} =
    let value <- replay_count(v)
    return 0.0 - value

define ordered_pair_at(v : View[Int, Replay](Point)) : Real * Real !{} =
    combine[Int, Real, Real, Real * Real, Replay, Point](replay_count, negated_count, levels, v)

test "pairing keeps the left measure in the first component" =
    expect ordered_pair_at(At(AtReplay(4))) == (4.0, -4.0) exactly

define step_change(before : Int, after : Int) : Real !{} =
    delta_count(Adjacent(AtPrefix(before), AtPrefix(after)))

define telescoped() : Real * Real !{} =
    let first <- step_change(2, 4)
    let second <- step_change(4, 1)
    let whole <- step_change(2, 1)
    return (first + second, whole)

test "changes along a run sum to the change between its endpoints" =
    expect telescoped() == (-1.0, -1.0) exactly

# The changes of the adjacent steps of the run, summed.
define run_changes(first : Int, rest : D.List[Int]) : Real !{} =
    let steps <- D.zip[Int, Int](D.Cons(first, rest), rest)
    D.fold_left[Int * Int, Real](add, 0.0, steps)
where
    define add(total : Real, step : Int * Int) : Real !{} =
        let (before, after) = step
        let here <- step_change(before, after)
        return total + here

define telescopes(first : Int, rest : D.List[Int]) : Bool !{} =
    let summed <- run_changes(first, rest)
    let last <- D.last[Int](rest)
    case last
        D.None =>
            return summed == 0.0
        D.Some(final) =>
            let whole <- step_change(first, final)
            return summed == whole

property "changes along any run sum to the change between its endpoints" forall (first : Int, rest : D.List[Int]) =
    expect telescopes(first, rest)

define point_state[S : Type, h : Horizon](view : View[S, h](Point)) : S !{} =
    let At(origin) = view
    case origin
        AtPrefix(state) =>
            return state
        AtReplay(state) =>
            return state

define step_states[S : Type, h : Horizon](view : View[S, h](Step)) : S * S !{} =
    let Adjacent(previous, current) = view
    let before <- point_state[S, h](At(previous))
    let after <- point_state[S, h](At(current))
    return (before, after)

define identity(n : Int) : Int !{} =
    return n

define double(n : Int) : Int !{} =
    return n + n

define shift(n : Int) : Int !{} =
    return n + 3

define double_then_shift(n : Int) : Int !{} =
    let doubled <- double(n)
    shift(doubled)

define point_functor[h : Horizon](view : View[Int, h](Point)) : Bool !{} =
    let original <- point_state[Int, h](view)
    let same <- project[Int, Int, h, Point](identity, view)
    let kept <- point_state[Int, h](same)
    let once <- project[Int, Int, h, Point](double_then_shift, view)
    let inner <- project[Int, Int, h, Point](double, view)
    let twice <- project[Int, Int, h, Point](shift, inner)
    let composed <- point_state[Int, h](once)
    let stepwise <- point_state[Int, h](twice)
    return kept == original && composed == stepwise

define step_functor[h : Horizon](view : View[Int, h](Step)) : Bool !{} =
    let original <- step_states[Int, h](view)
    let same <- project[Int, Int, h, Step](identity, view)
    let kept <- step_states[Int, h](same)
    let once <- project[Int, Int, h, Step](double_then_shift, view)
    let inner <- project[Int, Int, h, Step](double, view)
    let twice <- project[Int, Int, h, Step](shift, inner)
    let composed <- step_states[Int, h](once)
    let stepwise <- step_states[Int, h](twice)
    return kept[0] == original[0] && kept[1] == original[1] && composed[0] == stepwise[0] && composed[1] == stepwise[1]

define functor_laws(a : Int, b : Int) : Bool !{} =
    let prefix_point <- point_functor[Prefix](At(AtPrefix(a)))
    let replay_point <- point_functor[Replay](At(AtReplay(a)))
    let prefix_step <- step_functor[Prefix](Adjacent(AtPrefix(a), AtPrefix(b)))
    let replay_step <- step_functor[Replay](Adjacent(AtReplay(a), AtReplay(b)))
    return prefix_point && replay_point && prefix_step && replay_step

property "projection preserves identities and composition at every horizon and domain" forall (a : Int, b : Int) =
    expect functor_laws(a, b)

define prefix_negated(v : View[Int, Prefix](Point)) : Real !{} =
    let value <- prefix_count(v)
    return 0.0 - value

define negated_change(v : View[Int, Prefix](Step)) : Real !{} =
    let value <- delta_count(v)
    return 0.0 - value

define pairing(a : Int, b : Int) : Bool !{} =
    let prefix <- combine[Int, Real, Real, Real * Real, Prefix, Point](prefix_count, prefix_negated, levels, At(AtPrefix(a)))
    let replay <- combine[Int, Real, Real, Real * Real, Replay, Point](replay_count, negated_count, levels, At(AtReplay(a)))
    let step <- combine[Int, Real, Real, Real * Real, Prefix, Step](delta_count, negated_change, levels, Adjacent(AtPrefix(a), AtPrefix(b)))
    let level = real(a)
    let difference = real(b) - real(a)
    return prefix[0] == level && prefix[1] == 0.0 - level && replay[0] == level && replay[1] == 0.0 - level && step[0] == difference && step[1] == 0.0 - difference

property "pairing applies the left measure and then the right one to the same view" forall (a : Int, b : Int) =
    expect pairing(a, b)

define replay_through_slots(v : View[Slots, Replay](Point)) : Real !{} =
    pullback[Slots, Int, Real, Replay, Point](occupied, replay_count, v)

define replay_delta(v : View[Int, Replay](Step)) : Real !{} =
    change[Int, Replay](replay_count, v)

define natural(a : Slots, b : Slots) : Bool !{} =
    let prefix = Adjacent(AtPrefix(a), AtPrefix(b))
    let replay = Adjacent(AtReplay(a), AtReplay(b))
    let projected_prefix <- pullback[Slots, Int, Real, Prefix, Step](occupied, delta_count, prefix)
    let differenced_prefix <- change[Slots, Prefix](through_slots, prefix)
    let projected_replay <- pullback[Slots, Int, Real, Replay, Step](occupied, replay_delta, replay)
    let differenced_replay <- change[Slots, Replay](replay_through_slots, replay)
    return projected_prefix == differenced_prefix && projected_replay == differenced_replay

property "differencing commutes with pulling a measure back along an adapter" forall (a : Slots, b : Slots) =
    expect natural(a, b)
```

The other modules of the package use these definitions.
[Expressions](state_measures/expressions.qvr.md) give a measure a syntax that
can be inspected as well as run, and the [attachment
module](state_measures/attachment.qvr.md) uses such a syntax to state that a
measure commutes with a renaming.
[Weighted evaluation](state_measures/weighted.qvr.md) aggregates a measure
over alternative analyses in a semiring, and
[effects](state_measures/effects.qvr.md) distinguish two measures that share
one analysis from two that draw their own.
[Expectations](state_measures/expectations.qvr.md) divide the surprisal of a
word between a change in the distribution over a parser's outcomes and the
word itself, and [belief](state_measures/belief.qvr.md) divides a change in
the probabilities of analyses between exclusion and reweighting.

## References

- Brennan, J. R., Stabler, E. P., Van Wagenen, S. E., Luh, W.-M., & Hale, J. T. (2016). Abstract linguistic structure correlates with temporal activity during naturalistic comprehension. *Brain and Language*, 157–158, 81–94. [doi:10.1016/j.bandl.2016.04.008](https://doi.org/10.1016/j.bandl.2016.04.008)
- Gibson, E. (1998). Linguistic complexity: Locality of syntactic dependencies. *Cognition*, 68(1), 1–76. [doi:10.1016/S0010-0277(98)00034-1](https://doi.org/10.1016/S0010-0277%2898%2900034-1)
- Hale, J. (2001). A probabilistic Earley parser as a psycholinguistic model. *Second Meeting of the North American Chapter of the Association for Computational Linguistics*, 1–8. [doi:10.3115/1073336.1073357](https://doi.org/10.3115/1073336.1073357)
- Levy, R. (2008). Expectation-based syntactic comprehension. *Cognition*, 106(3), 1126–1177. [doi:10.1016/j.cognition.2007.05.006](https://doi.org/10.1016/j.cognition.2007.05.006)

## Package references

The following works are cited in the `state_measures` package. Each entry is
followed by the modules that cite it.

- Brennan, J. R., Stabler, E. P., Van Wagenen, S. E., Luh, W.-M., & Hale, J. T. (2016). Abstract linguistic structure correlates with temporal activity during naturalistic comprehension. *Brain and Language*, 157–158, 81–94. [doi:10.1016/j.bandl.2016.04.008](https://doi.org/10.1016/j.bandl.2016.04.008)
  Cited in [`state_measures`](state_measures.qvr.md).
- Eisner, J. (2002). Parameter estimation for probabilistic finite-state transducers. *Proceedings of the 40th Annual Meeting of the Association for Computational Linguistics*, 1–8. [doi:10.3115/1073083.1073085](https://doi.org/10.3115/1073083.1073085)
  Cited in [`state_measures.weighted`](state_measures/weighted.qvr.md).
- Frazier, L., & Fodor, J. D. (1978). The sausage machine: A new two-stage parsing model. *Cognition*, 6(4), 291–325. [doi:10.1016/0010-0277(78)90002-1](https://doi.org/10.1016/0010-0277%2878%2990002-1)
  Cited in [`state_measures.attachment`](state_measures/attachment.qvr.md).
- Gibson, E. (1998). Linguistic complexity: Locality of syntactic dependencies. *Cognition*, 68(1), 1–76. [doi:10.1016/S0010-0277(98)00034-1](https://doi.org/10.1016/S0010-0277%2898%2900034-1)
  Cited in [`state_measures`](state_measures.qvr.md).
- Goodman, J. (1999). Semiring parsing. *Computational Linguistics*, 25(4), 573–606. [aclanthology.org/J99-4004](https://aclanthology.org/J99-4004/)
  Cited in [`state_measures.weighted`](state_measures/weighted.qvr.md).
- Hale, J. (2001). A probabilistic Earley parser as a psycholinguistic model. *Second Meeting of the North American Chapter of the Association for Computational Linguistics*, 1–8. [doi:10.3115/1073336.1073357](https://doi.org/10.3115/1073336.1073357)
  Cited in [`state_measures`](state_measures.qvr.md), [`state_measures.expectations`](state_measures/expectations.qvr.md), [`state_measures.weighted`](state_measures/weighted.qvr.md).
- Levy, R. (2008). Expectation-based syntactic comprehension. *Cognition*, 106(3), 1126–1177. [doi:10.1016/j.cognition.2007.05.006](https://doi.org/10.1016/j.cognition.2007.05.006)
  Cited in [`state_measures`](state_measures.qvr.md), [`state_measures.expectations`](state_measures/expectations.qvr.md), [`state_measures.belief`](state_measures/belief.qvr.md).
- Li, Z., & Eisner, J. (2009). First- and second-order expectation semirings with applications to minimum-risk training on translation forests. *Proceedings of the 2009 Conference on Empirical Methods in Natural Language Processing*, 40–51. [doi:10.3115/1699510.1699517](https://doi.org/10.3115/1699510.1699517)
  Cited in [`state_measures.weighted`](state_measures/weighted.qvr.md).
- Plotkin, G. D., & Pretnar, M. (2013). Handling algebraic effects. *Logical Methods in Computer Science*, 9(4), Article 23. [doi:10.2168/LMCS-9(4:23)2013](https://doi.org/10.2168/LMCS-9%284:23%292013)
  Cited in [`state_measures.effects`](state_measures/effects.qvr.md).
- Roark, B., Bachrach, A., Cardenas, C., & Pallier, C. (2009). Deriving lexical and syntactic expectation-based measures for psycholinguistic modeling via incremental top-down parsing. *Proceedings of the 2009 Conference on Empirical Methods in Natural Language Processing*, 324–333. [doi:10.3115/1699510.1699553](https://doi.org/10.3115/1699510.1699553)
  Cited in [`state_measures.expectations`](state_measures/expectations.qvr.md).
- van Erven, T., & Harremoës, P. (2014). Rényi divergence and Kullback–Leibler divergence. *IEEE Transactions on Information Theory*, 60(7), 3797–3820. [doi:10.1109/TIT.2014.2320500](https://doi.org/10.1109/TIT.2014.2320500)
  Cited in [`state_measures.belief`](state_measures/belief.qvr.md).
