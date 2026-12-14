# Measures on parser states and transitions

Accounts of incremental comprehension tend to link the difficulty of a word to
some property of the parser's configuration at that word: the number of
syntactic dependencies that remain unresolved
([Gibson, 1998](https://doi.org/10.1016/S0010-0277%2898%2900034-1)), the number
of nodes that a parsing strategy builds
([Brennan et al., 2016](https://doi.org/10.1016/j.bandl.2016.04.008)), or the
probability mass that the word removes from the analyses under consideration
([Hale, 2001](https://doi.org/10.3115/1073336.1073357);
[Levy, 2008](https://doi.org/10.1016/j.cognition.2007.05.006)). To compare such
proposals against the same recordings, we need to say what each one reads from
a parser, and two questions arise for every proposal. First, does it read one
state, as a count of unresolved dependencies does, or the two states on either
side of a word, as an increase in that count does? Second, was the state
computed from the words read so far, or was it reconstructed from an analysis
of the whole sentence?

This module answers both questions in the type of a measure. We define (i) the
*horizon* of a state, which records whether the state was obtained from a
prefix or from a completed analysis; (ii) the *view* that a measure reads,
which is either a single state or a pair of adjacent states; and (iii) a
*measure*, which is a function on views. We then give four operations on
measures: reading a state, pairing two measures, differencing a measure across
a transition, and transporting a measure along a change in how states are
represented.

## The parser as a transition system

We treat a parser as a [transition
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
view. Note that `Adjacent` accepts any two states of type $S$. Since $S$ is an
arbitrary type, the module cannot check that the second state follows the first
under the transition relation, and so the adapter that builds a step view is
responsible for taking its two states from consecutive positions of one run.

## Horizons

Suppose that a parser has read *the horse raced past the barn* and that we
want the number of unresolved dependencies at *barn*. There are two ways to
obtain it. An incremental parser can report its state after *barn*, having seen
nothing further. Alternatively, we can parse a whole sentence, such as the
[garden-path sentence](https://en.wikipedia.org/wiki/Garden-path_sentence) *the
horse raced past the barn fell*, and then walk through the completed analysis
to recover the state it implies at *barn*. The two states need not agree, since
only the second reflects the fact that *raced* turned out to head a reduced
relative clause.

We refer to this difference as a difference in horizon. A state has the
*prefix horizon* if it is a function of the prefix alone, and it has the
*replay horizon* if it is a function of a completed analysis $d$ of the whole
sentence together with a position. With one step per word, as in (1) with
$k = n$,

$$
\sigma_i^{\mathrm{Prefix}} = \phi(w_1 \cdots w_i), \qquad \sigma_i^{\mathrm{Replay}} = \psi(d, i). \tag{3}
$$

The consequence of (3) for a measure $m$ is a statement about what its value
may depend on. On the prefix horizon, two sentences $w$ and $w'$ that share
their first $i$ words yield the same value at position $i$:

$$
w_1 \cdots w_i = w'_1 \cdots w'_i \quad \Longrightarrow \quad m\bigl(\phi(w_1 \cdots w_i)\bigr) = m\bigl(\phi(w'_1 \cdots w'_i)\bigr). \tag{4}
$$

No such guarantee holds on the replay horizon, where the value at position $i$
may vary with $w_{i+1} \cdots w_n$ through $d$.

In the code, a state of type $S$ at horizon $h$ is a value of $S$ under a tag,
$\mathrm{State}_h(S) \cong S$, with the constructor `AtPrefix` for the prefix
horizon and `AtReplay` for the replay horizon. The horizon is an index of the
type and not a field of the value, and so three properties hold by
construction. First, both states of a step view share one horizon, since
the two arguments of `Adjacent` are states at the same `h`. Second, a
measure declared for one horizon cannot be applied to a view at the other.
Third, a measure that is polymorphic in `h`, such as `count` in the tests
below, treats the two horizons alike. The module does not itself establish
(3): an adapter asserts it when it chooses a constructor, and the types then
carry that assertion to every measure built from the state.

A potential worry about the replay horizon is that it admits measures no
incremental comprehender could compute, and so has no place in a model of
processing difficulty. While (4) may indeed fail for such measures, a number
of predictors in the literature are of this kind, including node counts taken
from a tree for the whole sentence, and excluding them would prevent the
comparison that motivates the module. The horizon index cannot say whether a
replayed measure is a plausible predictor, though: it ensures only that a
replayed measure is labeled as one wherever it is used.

```qvr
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
unrestricted, and so a measure may return a real number, but it may equally
return a list of candidate antecedents or an attachment site, as in the
[expression](state_measures/expressions.qvr.md) and
[attachment](state_measures/attachment.qvr.md) modules.

Three operations build measures. First, `point` turns a function $r : S \to A$
on bare states into a point measure by discarding the horizon tag, so that
$\mathrm{point}(r)(\sigma) = r(\sigma)$ at either horizon. Second, `combine`
applies two measures to one view and joins their values with a function
$j : A \times B \to C$:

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

This identity is what licenses reading a step measure as the part of a level
that one step contributes. Since `change` requires both states at one horizon,
no term of (8) mixes a prefix state with a replayed one.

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

`pullback` then transports a measure on $T$ to a measure on $S$ by
[precomposition](https://en.wikipedia.org/wiki/Function_composition),

$$
\mathrm{pullback}(a, m) = m \circ \mathrm{project}(a), \tag{11}
$$

so that a measure written once against $T$ serves every parser whose adapter
reaches $T$.

Differencing commutes with this transport. For a point measure $m$ on $T$,
both orders of operation yield $m(a(\sigma')) - m(a(\sigma))$, and so

$$
\mathrm{pullback}\bigl(a, \mathrm{change}(m)\bigr) = \mathrm{change}\bigl(\mathrm{pullback}(a, m)\bigr). \tag{12}
$$

That is, we may project a transition and then take the difference, or project
each state inside the point measure and difference afterwards. The first test
below checks (12) on a small example.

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
representation stores that number directly, while the other, `Slots`, stores a
capacity and a number of free slots, from which the adapter `occupied`
recovers the number by subtracting the second from the first.

The first test checks (12) on a transition that takes a store of capacity
five from three free slots to one, that is, from two occupied slots to four.
We compute the increase in two ways: by projecting the transition to counts and then
taking the difference, and by projecting each state inside the point measure
and differencing afterwards. Both give $4 - 2 = 2$.

The second test checks (6) on a replayed state with four occupied slots:
pairing two reads of the count yields $(4, 4)$. The third checks the
telescoping identity (8) on the run $2 \to 4 \to 1$, whose two changes, $2$
and $-3$, sum to the change $-1$ between its endpoints.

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

define step_change(before : Int, after : Int) : Real !{} =
    delta_count(Adjacent(AtPrefix(before), AtPrefix(after)))

define telescoped() : Real * Real !{} =
    let first <- step_change(2, 4)
    let second <- step_change(4, 1)
    let whole <- step_change(2, 1)
    return (first + second, whole)

test "changes along a run sum to the change between its endpoints" =
    expect telescoped() == (-1.0, -1.0) exactly
```

The other modules of the package build on these definitions.
[Expressions](state_measures/expressions.qvr.md) give a measure a syntax that
can be inspected as well as run, and the [attachment
example](state_measures/attachment.qvr.md) uses such a syntax to state that a
measure commutes with a renaming.
[Weighted evaluation](state_measures/weighted.qvr.md) aggregates a measure
over alternative analyses in a semiring, [effects](state_measures/effects.qvr.md)
distinguish two measures that share one analysis from two that draw their own,
and [expectations](state_measures/expectations.qvr.md) divide the surprisal of
a word between a parser's outcomes and the word itself.

## References

- Brennan, J. R., Stabler, E. P., Van Wagenen, S. E., Luh, W.-M., & Hale, J. T. (2016). Abstract linguistic structure correlates with temporal activity during naturalistic comprehension. *Brain and Language*, 157–158, 81–94. [doi:10.1016/j.bandl.2016.04.008](https://doi.org/10.1016/j.bandl.2016.04.008)
- Gibson, E. (1998). Linguistic complexity: Locality of syntactic dependencies. *Cognition*, 68(1), 1–76. [doi:10.1016/S0010-0277(98)00034-1](https://doi.org/10.1016/S0010-0277%2898%2900034-1)
- Hale, J. (2001). A probabilistic Earley parser as a psycholinguistic model. *Second Meeting of the North American Chapter of the Association for Computational Linguistics*, 1–8. [doi:10.3115/1073336.1073357](https://doi.org/10.3115/1073336.1073357)
- Levy, R. (2008). Expectation-based syntactic comprehension. *Cognition*, 106(3), 1126–1177. [doi:10.1016/j.cognition.2007.05.006](https://doi.org/10.1016/j.cognition.2007.05.006)
