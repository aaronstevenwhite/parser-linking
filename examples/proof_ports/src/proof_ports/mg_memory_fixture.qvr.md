---
title: "Memory measures on four small MG proofs"
description: "Work through the tenure and movement-size measures on two proofs of one string and on two proofs with movers, and test the observation on each."
---

The measures of [`proof_ports.mg_memory`](mg_memory.qvr.md) are defined by equations (1) to (7) of that module, which the text below cites by number. This module applies them by hand to four small proofs and tests `memory`, `value` and `change` against the results.

## Two proofs of *sees Jo*

The fixture lexicon licenses two proofs of *sees Jo* under head-initial Merge. In the *direct proof* $d_1$, an entry *sees* that selects a `d` and has category `s` merges with *Jo*. In the *nested proof* $d_2$, a silent head first selects an entry *sees* of category `v` and then selects *Jo*. Applying (2) and (3) to $d_1$, with each node identified by its address, gives the annotation in (8).

$$
\begin{array}{lllll}
\text{address} & \text{node} & \iota & o & \mathrm{ten} \\
\hline
\varepsilon & \text{Merge} & 1 & 2 & 1 \\
0 & \textit{sees} & 2 & 3 & 1 \\
1 & \textit{Jo} & 2 & 4 & 2
\end{array} \tag{8}
$$

In $d_2$ the silent head precedes *sees* in the derived string, so the parser scans it before either word, and the annotation is the one in (9).

$$
\begin{array}{lllll}
\text{address} & \text{node} & \iota & o & \mathrm{ten} \\
\hline
\varepsilon & \text{Merge} & 1 & 2 & 1 \\
0 & \text{Merge} & 2 & 3 & 1 \\
00 & \text{silent head} & 3 & 4 & 1 \\
01 & \textit{sees} & 3 & 5 & 2 \\
1 & \textit{Jo} & 2 & 6 & 4
\end{array} \tag{9}
$$

The two proofs derive the same string, but the prediction for *Jo* waits two steps in $d_1$ and four in $d_2$, while the parser works through the nested head. Thus $\mathrm{MaxT}(d_1) = 2$ and $\mathrm{MaxT}(d_2) = 4$, and $\mathrm{change}_{\mathrm{MaxT}}(G, d_1, d_2) = 2$. Only *Jo* in $d_2$ has a nontrivial tenure, so $\mathrm{SumT}(d_2) = 4$ and $\mathrm{Box}(d_2) = 1$, against zero for both in $d_1$. Neither proof has a mover.

`replay_agrees` checks the leaf rows of (8) and (9) against expected tenures passed as arguments. It first confirms through [`grammar.address`](https://github.com/quivers-dev/grammars/blob/v0.1.0/packages/grammar/src/grammar/address.qvr.md) that the addresses compared are the leaves located at tokens 0 and 1, and then compares the tenure of each. The check [`test_mg_replay_memory.py`](../../checks/test_mg_replay_memory.py), in the `checks/` directory of this client, calls it with leaf tenures recorded from the FeatureMG parser described in the [parser guide](../../../recordings/src/recordings/parsers.qvr.md), which builds the same two proofs. That check requires agreement on each proof and disagreement when the nested proof is paired with the tenures of the direct one.

A potential worry is that this agreement might be taken to validate the measures used in the recording examples. While it shows that the two implementations assign the same tenures to the overt leaves of these two completed proofs, it cannot bear on the prefix measures of that parser, which answer a different question. A prediction held at a prefix can inherit an earlier starting step from the head it continues, and each prefix has a distribution over retained analyses in place of one proof.

```qvr
import grammar.address as A
import grammar.derivation as V
import mg.chains as G
import mg.derivations as T
import mg.memory as K
import mg.memory.leaves as Leaves
import proof_ports.mg as P
import proof_ports.mg_memory as Memory
import state_measures as M
import state_measures.weighted as W
import std.data as D
open Memory

define fixture(nested : Bool) : P.Grammar * T.Tree !{} =
    let rules : G.Rules = {order = G.HeadInitial, locality = G.Capacity(1), specifiers = G.Transparent, heads = false, covert = false, rightward = false}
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
    let found <- D.find[K.Visit](here, visits)
    D.Option.map[K.Visit, Int](K.tenure, found)
where
    define here(visit : K.Visit) : Bool !{} =
        D.List.eq[Int](D.eq_int, address, visit.address)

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
    let located <- Leaves.locate(grammar.rules, grammar.lexicon, grammar.start, proof)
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
                (D.None, _) =>
                    return false
                (D.Some(_), D.None) =>
                    return false
        (D.None, _) =>
            return false
        (D.Some(_), D.None) =>
            return false

# The verdicts that this client's check reads with the tenures that the
# FeatureMG parser records: each proof agrees with its own tenures, and the
# nested proof disagrees with the tenures of the direct one.
define replay_verdicts(direct_first : Int, direct_second : Int, nested_first : Int, nested_second : Int) : Bool !{} =
    let direct <- replay_agrees(false, direct_first, direct_second)
    let crossed <- replay_agrees(true, direct_first, direct_second)
    let nested <- replay_agrees(true, nested_first, nested_second)
    return direct && not crossed && nested
```

## Tests

The first test evaluates `memory` on $d_1$ and reads $\mathrm{MaxT} = 2$ and $\mathrm{Movers} = 0$ through `combine`, then checks $\mathrm{value}_{\mathrm{MaxT}}(G, d_1) = 2$ and $\mathrm{change}_{\mathrm{MaxT}}(G, d_1, d_2) = 2$. The second exchanges the two leaves of $d_1$, which asks *Jo* to select *sees*. That proof fails to converge, and by (7) neither its value nor a change that ends at it is defined. The third checks the leaf tenures of (8) and (9). The fourth checks the summed tenure and the payload of both proofs and that the nested proof has no mover. The fifth checks all six fields on two proofs with movers. In the first, *sees* attracts *Jo* after merging with it, which gives the string *Jo sees* and the values $\mathrm{MaxT} = 2$, $\mathrm{SumT} = 0$, $\mathrm{Box} = 0$, $\mathrm{Movers} = 1$, $\mathrm{MaxS} = 2$ and $\mathrm{SumS} = 2$. In the second, a verb merges with two arguments and attracts both under a capacity of two, which gives the string *O S v*, movement sizes 2 and 4, and the values $\mathrm{MaxT} = 3$, $\mathrm{SumT} = 6$, $\mathrm{Box} = 2$, $\mathrm{Movers} = 2$, $\mathrm{MaxS} = 4$ and $\mathrm{SumS} = 6$.

The tests thus cover the tenure-based fields on two proofs without movement and the size-based fields of (5) on proofs with one and with two movers.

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
    expect not replay_agrees(true, 1, 2)
    expect replay_verdicts(1, 2, 2, 4)
    expect not replay_verdicts(1, 2, 1, 2)

define checks_sums() : Bool !{} =
    let (grammar, direct) <- fixture(false)
    let (_, nested) <- fixture(true)
    let direct_sum <- value(grammar, SumTenure, M.At(M.AtReplay(direct)))
    let direct_payload <- value(grammar, Payload, M.At(M.AtReplay(direct)))
    let nested_sum <- value(grammar, SumTenure, M.At(M.AtReplay(nested)))
    let nested_payload <- value(grammar, Payload, M.At(M.AtReplay(nested)))
    let nested_movers <- value(grammar, Movers, M.At(M.AtReplay(nested)))
    case (direct_sum, direct_payload, nested_sum, nested_payload, nested_movers)
        (D.Some(a), D.Some(b), D.Some(c), D.Some(e), D.Some(f)) =>
            return a == 0.0 && b == 0.0 && c == 4.0 && e == 1.0 && f == 0.0
        _ =>
            return false

test "only the nested proof has a nontrivial tenure" =
    expect checks_sums()

define one_mover() : P.Grammar * T.Tree !{} =
    let rules : G.Rules = {order = G.Structural, locality = G.UniqueAtMove, specifiers = G.Transparent, heads = false, covert = false, rightward = false}
    let verb = T.Item("sees", G.Sel(G.ByStatus, G.Separate, "d", G.Lic(G.Overt, "k", G.Cat("s", G.End))))
    let object = T.Item("Jo", G.Cat("d", G.Lce("k", G.End)))
    let grammar : P.Grammar = {rules = rules, lexicon = D.Cons(verb, D.Cons(object, D.Nil)), start = "s"}
    return (grammar, T.Attract(0, G.Pending, T.Join(G.Pending, T.Leaf(0), T.Leaf(1))))

define two_movers() : P.Grammar * T.Tree !{} =
    let rules : G.Rules = {order = G.Structural, locality = G.Capacity(2), specifiers = G.Transparent, heads = false, covert = false, rightward = false}
    let verb = T.Item("v", G.Sel(G.ByStatus, G.Separate, "d", G.Sel(G.ByStatus, G.Separate, "d", G.Lic(G.Overt, "k", G.Lic(G.Overt, "k", G.Cat("s", G.End))))))
    let object = T.Item("O", G.Cat("d", G.Lce("k", G.End)))
    let subject = T.Item("S", G.Cat("d", G.Lce("k", G.End)))
    let grammar : P.Grammar = {rules = rules, lexicon = D.Cons(verb, D.Cons(object, D.Cons(subject, D.Nil))), start = "s"}
    let phrase = T.Join(G.Pending, T.Join(G.Pending, T.Leaf(0), T.Leaf(1)), T.Leaf(2))
    return (grammar, T.Attract(0, G.Pending, T.Attract(0, G.Pending, phrase)))

define all_fields() : D.List[Field] !{} =
    return D.Cons(MaxTenure, D.Cons(SumTenure, D.Cons(Payload, D.Cons(Movers, D.Cons(MaxSize, D.Cons(SumSize, D.Nil))))))

define measured_fields(grammar : P.Grammar, proof : T.Tree) : D.List[D.Option[Real]] !{} =
    let fields <- all_fields()
    D.List.map[Field, D.Option[Real]](read, fields)
where
    define read(which : Field) : D.Option[Real] !{} =
        value(grammar, which, M.At(M.AtReplay(proof)))

define measured(pair : Bool) : D.List[D.Option[Real]] !{} =
    if pair then
        let (grammar, proof) <- two_movers()
        measured_fields(grammar, proof)
    else
        let (grammar, proof) <- one_mover()
        measured_fields(grammar, proof)

define measures_equal(pair : Bool, expected : D.List[Real]) : Bool !{} =
    let observed <- measured(pair)
    let wanted <- D.List.map[Real, D.Option[Real]](wrap, expected)
    D.List.eq[D.Option[Real]](same, observed, wanted)
where
    define wrap(x : Real) : D.Option[Real] !{} =
        return D.Some(x)
    define same(x : D.Option[Real], y : D.Option[Real]) : Bool !{} =
        D.Option.eq[Real](D.eq_real, x, y)

test "a proof with movers sets the size-based fields" =
    expect measures_equal(false, D.Cons(2.0, D.Cons(0.0, D.Cons(0.0, D.Cons(1.0, D.Cons(2.0, D.Cons(2.0, D.Nil)))))))
    expect measures_equal(true, D.Cons(3.0, D.Cons(6.0, D.Cons(2.0, D.Cons(2.0, D.Cons(4.0, D.Cons(6.0, D.Nil)))))))
```

These measures idealize the parser as one that never pursues a wrong analysis, and they are relative to an analysis, which is what allows them to compare structural proposals. For the annotation itself, including repeated and silent leaves and the identification of movement dependencies, see [`mg.memory`](https://github.com/quivers-dev/grammars/blob/v0.1.0/packages/mg/src/mg/memory.qvr.md) and its [worked example](https://github.com/quivers-dev/grammars/blob/v0.1.0/packages/mg/src/mg/examples/memory.qvr.md). For a verdict that is available at a prefix, see [`proof_ports.mg`](mg.qvr.md).
