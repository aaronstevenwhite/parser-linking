# Memory along a completed MG derivation

Given a completed MG proof, we can ask how long a parser following that proof
would hold each prediction before expanding or scanning it. A node’s *tenure* is
the number of steps from its introduction until the parser expands or scans
it. `mg.memory` also measures the intervals between the introduction of a landing site and the introduction of the
subtree that moves to it. We read these quantities from one proof under the
replay horizon. [Graf, Monette, and Zhang (2017)](https://doi.org/10.15398/jlm.v5i1.157)

The atom receives the grammar and a point view of the proof. If the memory
annotation is undefined, it returns `D.None`. A converging proof with no
movers has a movement count of zero. Thus the option distinguishes a missing
annotation from a measured zero.

```qvr
import grammar.address as A
import grammar.derivation as V
import mg.chains as G
import mg.derivations as T
import mg.memory as K
import proof_ports.mg as P
import state_measures as M
import state_measures.expressions as E
import state_measures.weighted as W
import std.data as D

export family ReplayView : Type = M.View[T.Tree, M.Replay](M.Point)

define observe(grammar : P.Grammar, view : ReplayView) : D.Option[K.Memory] !{} =
    M.point[T.Tree, D.Option[K.Memory], M.Replay](read, view)
where
    define read(proof : T.Tree) : D.Option[K.Memory] !{} =
        K.memory(grammar.rules, grammar.lexicon, grammar.start, proof)

export define memory() : W.Parameterized[P.Grammar, ReplayView, D.Option[K.Memory]] !{} =
    return E.Atom("proof_ports.mg_memory.memory", observe)
```

## Selecting a number

Each field gives a real-valued point measure on a replay view of an available
memory record. The records can thus enter `M.combine` or `M.change` through the
same field selector. `value` selects a field from a proof evaluation and
`change` takes the difference between two proof evaluations. `value` returns
`D.None` when the annotation is missing. `change` returns `D.None` when either
endpoint lacks an annotation.

```qvr
export family Field : Type
    constructor MaxTenure : Field
    constructor SumTenure : Field
    constructor Payload : Field
    constructor Movers : Field
    constructor MaxSize : Field
    constructor SumSize : Field

export define field(which : Field, view : M.View[K.Memory, M.Replay](M.Point)) : Real !{} =
    M.point[K.Memory, Real, M.Replay](pick, view)
where
    define pick(summary : K.Memory) : Real !{} =
        case which
            MaxTenure =>
                return real(summary.max_tenure)
            SumTenure =>
                return real(summary.sum_tenure)
            Payload =>
                return real(summary.payload)
            Movers =>
                return real(summary.movers)
            MaxSize =>
                return real(summary.max_size)
            SumSize =>
                return real(summary.sum_size)

export define value(grammar : P.Grammar, which : Field, view : ReplayView) : D.Option[Real] !{} =
    let summary <- observe(grammar, view)
    case summary
        D.Some(found) =>
            let selected <- field(which, M.At(M.AtReplay(found)))
            return D.Some(selected)
        D.None =>
            return D.None

export define change(grammar : P.Grammar, which : Field, update : M.View[T.Tree, M.Replay](M.Step)) : D.Option[Real] !{} =
    let M.Adjacent(previous, current) = update
    let before <- observe(grammar, M.At(previous))
    let after <- observe(grammar, M.At(current))
    case (before, after)
        (D.Some(a), D.Some(b)) =>
            let difference <- M.change[K.Memory, M.Replay](selected, M.Adjacent(M.AtReplay(a), M.AtReplay(b)))
            return D.Some(difference)
        _ =>
            return D.None
where
    define selected(view : M.View[K.Memory, M.Replay](M.Point)) : Real !{} =
        field(which, view)
```

## Agreement on one proof

Under head-initial Merge, the overt head in *sees Jo* can select *Jo*
directly. The same lexicon also
permits a derivation in which a silent head first selects the overt verb
and then selects *Jo*. In the direct proof, the predictions
for *sees* and *Jo* wait one and two steps, respectively. In the proof with
the silent selector, they wait two and four steps.

The native FeatureMG replay computes overt leaf tenures on the completed
proof. We compare those tenures by address after checking that the addresses
name the right surface tokens. Native prefix persistence answers a different
question. Its prediction can inherit an earlier birth step across a head
continuation, and each prefix can have a distribution of retained analyses.

```qvr
define fixture(nested : Bool) : P.Grammar * T.Tree !{} =
    let rules <- G.head_initial()
    let selects_object = G.Sel(G.ByStatus, G.Separate, "d", G.Cat("s", G.End))
    let direct = T.Item("sees", selects_object)
    let object = T.Item("Jo", G.Cat("d", G.End))
    let silent = T.Item("", G.Sel(G.ByStatus, G.Separate, "v", selects_object))
    let verb = T.Item("sees", G.Cat("v", G.End))
    let lexicon = D.Cons(direct, D.Cons(object, D.Cons(silent, D.Cons(verb, D.Nil))))
    let grammar : P.Grammar = {rules = rules, lexicon = lexicon, start = "s"}
    if nested then
        return (grammar, T.Join(G.Pending, T.Join(G.Pending, T.Leaf(2), T.Leaf(3)), T.Leaf(1)))
    else
        return (grammar, T.Join(G.Pending, T.Leaf(0), T.Leaf(1)))

define tenure_at(address : D.List[Int], visits : D.List[K.Visit]) : D.Option[Int] !{} =
    case visits
        D.Nil =>
            return D.None
        D.Cons(visit, rest) =>
            let here <- D.List.eq[Int](D.eq_int, address, visit.address)
            if here then
                let duration <- K.tenure(visit)
                return D.Some(duration)
            else
                tenure_at(address, rest)

define token_at(tree : V.Tree[T.ProofStep], address : D.List[Int], index : Int) : Bool !{} =
    let selected <- A.subtree[T.ProofStep](tree, address)
    case selected
        D.Some(V.Tip(_, V.AtToken(position))) =>
            return position == index
        _ =>
            return false

define head_address(nested : Bool) : D.List[Int] !{} =
    if nested then
        return D.Cons(0, D.Cons(1, D.Nil))
    else
        return D.Cons(0, D.Nil)

define replay_agrees(nested : Bool, first : Int, second : Int) : Bool !{} =
    let (grammar, proof) <- fixture(nested)
    let located <- K.locate(grammar.rules, grammar.lexicon, grammar.start, proof)
    let visits <- K.annotate(grammar.rules, grammar.lexicon, grammar.start, proof)
    case (located, visits)
        (D.Some(tree), D.Some(rows)) =>
            let head <- head_address(nested)
            let argument = D.Cons(1, D.Nil)
            let first_token <- token_at(tree, head, 0)
            let second_token <- token_at(tree, argument, 1)
            let a <- tenure_at(head, rows)
            let b <- tenure_at(argument, rows)
            case (a, b)
                (D.Some(x), D.Some(y)) =>
                    return first_token && second_token && x == first && y == second
                _ =>
                    return false
        _ =>
            return false
```

## Tests

The direct proof and the proof with the silent selector differ in maximum
tenure. A proof that tries to use *Jo* as the selector fails to converge.
We test both the available difference and the propagation of absence.

```qvr
define combined(summary : K.Memory) : Real * Real !{} =
    let view : M.View[K.Memory, M.Replay](M.Point) = M.At(M.AtReplay(summary))
    M.combine[K.Memory, Real, Real, Real * Real, M.Replay, M.Point](maximum, movers, pair, view)
where
    define maximum(view : M.View[K.Memory, M.Replay](M.Point)) : Real !{} =
        field(MaxTenure, view)
    define movers(view : M.View[K.Memory, M.Replay](M.Point)) : Real !{} =
        field(Movers, view)
    define pair(tenure : Real, count : Real) : Real * Real !{} =
        return (tenure, count)

define checks_memory() : Bool !{} =
    let (grammar, direct) <- fixture(false)
    let (_, nested) <- fixture(true)
    let observer <- memory()
    let summary <- W.evaluate[P.Grammar, ReplayView, D.Option[K.Memory]](observer, grammar, M.At(M.AtReplay(direct)))
    let level <- value(grammar, MaxTenure, M.At(M.AtReplay(direct)))
    let delta <- change(grammar, MaxTenure, M.Adjacent(M.AtReplay(direct), M.AtReplay(nested)))
    case (summary, level, delta)
        (D.Some(observed), D.Some(before), D.Some(difference)) =>
            let pair <- combined(observed)
            return pair[0] == 2.0 && pair[1] == 0.0 && before == 2.0 && difference == 2.0
        _ =>
            return false

define checks_absence() : Bool !{} =
    let (grammar, direct) <- fixture(false)
    let invalid = T.Join(G.Pending, T.Leaf(1), T.Leaf(0))
    let missing <- value(grammar, MaxTenure, M.At(M.AtReplay(invalid)))
    let incomplete <- change(grammar, MaxTenure, M.Adjacent(M.AtReplay(direct), M.AtReplay(invalid)))
    case (missing, incomplete)
        (D.None, D.None) =>
            return true
        _ =>
            return false

test "replay reads a numeric field and compares two completed proofs" =
    expect checks_memory()

test "a proof that fails to converge has no memory value or change" =
    expect checks_absence()

test "the two licensed proofs have different overt leaf tenures" =
    expect replay_agrees(false, 1, 2)
    expect replay_agrees(true, 2, 4)
```
