# Memory along a completed MG derivation

A derivation tree says which lexical items a proof combines, but not how long a parser working through the string would have to hold each of them. Work on minimalist parsing answers that question by annotating the derivation with the steps at which a top-down parser predicts and discharges each node, and by reading measures of memory usage from the annotation ([Kobele, Gerth, & Hale, 2013](https://doi.org/10.1007/978-3-642-39998-5_3); [Graf & Marcinek, 2014](https://doi.org/10.3115/v1/W14-2004); [Graf, Monette, & Zhang, 2017](https://doi.org/10.15398/jlm.v5i1.157)). The [`mg.memory`](https://github.com/quivers-dev/mg/blob/main/mg/memory.qvr.md) module of the official [`mg`](https://github.com/quivers-dev/mg) package computes that annotation and six measures over it.

This module makes those measures available as a [state measure](../../../packages/state_measures/state_measures.qvr.md). It provides (i) `memory`, an observation of a completed proof that returns the six measures or reports that they are undefined; (ii) `value` and `change`, which select one measure as a real number on one proof or as a difference between two; and (iii) a worked comparison of two proofs of *sees Jo* that differ in tenure, with a check that the leaf tenures agree with those of an independent parser.

The measures are defined on a completed proof, and so every view in this module carries the replay horizon. The step at which a parser discharges a node is fixed only once the entire derivation is, and thus the quantities below describe what a parser following the given derivation would have held, not what an incremental parser holds at a prefix, where several derivations remain open.

## Tenure and movement dependencies

We state the definitions that `mg.memory` implements, following [Graf, Monette, & Zhang (2017)](https://doi.org/10.15398/jlm.v5i1.157). Let $d$ be a proof that converges at the start category of a grammar $G$, let $N(d)$ be its nodes, and let $\rho(l)$ be the *rank* of a leaf $l$, its position in the string that $d$ derives, counting silent leaves. The *key* of a node is the least rank among the leaves it dominates,

$$
\kappa(n) = \min \lbrace \rho(l) : l \text{ is a leaf and } n \text{ reflexively dominates } l \rbrace. \tag{1}
$$

The top-down parser of [Stabler (2013)](https://doi.org/10.1111/tops.12031) is simulated with a queue of predicted nodes that initially holds the root. At step $c = 1, 2, \ldots$ the node $n_c$ with the least key leaves the queue and its daughters enter it. The *index* $\iota(n)$ is the step at which $n$ is predicted and the *outdex* $o(n)$ is the step at which the parser has finished with it:

$$
\iota(\mathrm{root}) = 1, \qquad o(n_c) = c + 1, \qquad \iota(n) = o(\mathrm{mother}(n)) \text{ for } n \neq \mathrm{root}. \tag{2}
$$

A leaf is finished by scanning it, which also takes one step. The *tenure* of a node is the number of steps for which the parser holds it,

$$
\mathrm{ten}(n) = o(n) - \iota(n), \tag{3}
$$

and a tenure of at most 2 is called *trivial*, since the second of two sisters to be expanded waits two steps in any derivation. The three tenure-based measures are the maximum tenure, the summed nontrivial tenure, and the number of nodes with nontrivial tenure, which Graf and Marcinek term the *payload*:

$$
\mathrm{MaxT}(d) = \max_{n \in N(d)} \mathrm{ten}(n), \qquad
\mathrm{SumT}(d) = \sum_{n : \mathrm{ten}(n) > 2} \mathrm{ten}(n), \qquad
\mathrm{Box}(d) = \bigl| \lbrace n \in N(d) : \mathrm{ten}(n) > 2 \rbrace \bigr|. \tag{4}
$$

For movement, let $M(d)$ be the set of nodes that root a subtree undergoing movement, and for $m \in M(d)$ let $f(m)$ be the highest Move node that checks a feature of $m$. The *size* of the dependency is the number of steps between the prediction of the landing site and the prediction of the phrase that lands there, $\iota(m) - \iota(f(m))$, which is positive because $f(m)$ dominates $m$. The three size-based measures are

$$
\mathrm{Movers}(d) = |M(d)|, \qquad
\mathrm{MaxS}(d) = \max_{m \in M(d)} \bigl(\iota(m) - \iota(f(m))\bigr), \qquad
\mathrm{SumS}(d) = \sum_{m \in M(d)} \bigl(\iota(m) - \iota(f(m))\bigr), \tag{5}
$$

with $\mathrm{MaxS}(d) = 0$ when $M(d)$ is empty. $\mathrm{SumS}$ is the measure that [Graf et al. (2015)](https://doi.org/10.3115/v1/W15-2301) introduce. The record `Memory` holds the six quantities of (4) and (5) in the fields `max_tenure`, `sum_tenure`, `payload`, `movers`, `max_size`, and `sum_size`.

## The observation

The observation is a partial function of a grammar and a proof,

$$
\mu(G, d) =
\begin{cases}
\mathrm{Some}\bigl(\mathrm{MaxT}(d), \mathrm{SumT}(d), \mathrm{Box}(d), \mathrm{Movers}(d), \mathrm{MaxS}(d), \mathrm{SumS}(d)\bigr) & \text{if } d \text{ converges at the start category of } G \text{ and every leaf has a rank,} \\
\mathrm{None} & \text{otherwise.}
\end{cases} \tag{6}
$$

The second condition excludes a proof in which a chain is discarded without being pronounced, for which (1) is undefined. A converging proof with no movers has $\mathrm{Movers}(d) = 0$, a measured zero. The option thus distinguishes a missing annotation from a zero, and a model that reads $\mu$ cannot mistake a proof the grammar does not license for one that places no demand on memory.

`memory` packages (6) as a named atom of [`state_measures.expressions`](../../../packages/state_measures/state_measures/expressions.qvr.md), parameterized by the grammar in the sense of [`state_measures.weighted`](../../../packages/state_measures/state_measures/weighted.qvr.md), over a point view of the proof under the replay horizon.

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

A response model needs a real-valued predictor, and (6) returns a record inside an option. Write $\phi_k$ for the projection of a `Memory` record onto its field $k$, one of the six constructors of `Field`. `field` is $\phi_k$ as a point measure on a replay view of a record, so it composes with [`combine`](../../../packages/state_measures/state_measures.qvr.md) and [`change`](../../../packages/state_measures/state_measures.qvr.md) like any other measure. The two exported selectors lift it through the option:

$$
\mathrm{value}_k(G, d) = \phi_k(\mu(G, d)), \qquad
\mathrm{change}_k(G, d, d') = \phi_k(\mu(G, d')) - \phi_k(\mu(G, d)), \tag{7}
$$

where $\mathrm{value}_k$ is defined just in case $\mu(G, d)$ is, and $\mathrm{change}_k$ just in case both $\mu(G, d)$ and $\mu(G, d')$ are. The step view that `change` takes pairs two completed proofs. It does not pair two parser states at successive words, and (7) is thus a contrast between analyses, such as two structural proposals for one sentence.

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

## Two proofs of *sees Jo*

The fixture lexicon licenses two proofs of *sees Jo* under head-initial Merge. In the *direct proof* $d_1$, an entry *sees* that selects a `d` and has category `s` merges with *Jo*. In the *nested proof* $d_2$, a silent head first selects an entry *sees* of category `v` and then selects *Jo*. Applying (2) and (3) to $d_1$, whose nodes we name by address, gives the annotation in (8).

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

`replay_agrees` checks the leaf rows of (8) and (9) against expected tenures passed as arguments. It first confirms through [`grammar.address`](https://github.com/quivers-dev/grammar/blob/main/grammar/address.qvr.md) that the addresses compared are the leaves located at tokens 0 and 1, and then compares the tenure of each. The workspace check [`test_mg_replay_memory.py`](../../../checks/test_mg_replay_memory.py) calls it with leaf tenures recorded from the FeatureMG parser described in the [parser guide](../../recordings/PARSERS.md), which builds the same two proofs, and requires agreement on each proof and disagreement when the tenures of one proof are paired with the other.

A potential worry is that this agreement might be taken to validate the measures used in the recording examples. While it shows that the two implementations assign the same tenures to the overt leaves of a completed proof, it cannot bear on the prefix measures of that parser, which answer a different question: a prediction held at a prefix can inherit an earlier starting step from the head it continues, and each prefix has a distribution over retained analyses in place of one proof.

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

The first test evaluates `memory` on $d_1$ and reads $\mathrm{MaxT} = 2$ and $\mathrm{Movers} = 0$ through `combine`, then checks $\mathrm{value}_{\mathrm{MaxT}}(G, d_1) = 2$ and $\mathrm{change}_{\mathrm{MaxT}}(G, d_1, d_2) = 2$. The second exchanges the two leaves of $d_1$, which asks *Jo* to select *sees*. That proof fails to converge, and by (7) neither its value nor a change that ends at it is defined. The third checks the leaf tenures of (8) and (9), and the fourth checks the summed tenure and payload of both proofs.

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
```

These measures idealize the parser as one that never pursues a wrong analysis, and they are relative to an analysis, which is what lets them compare structural proposals. For the annotation itself, including repeated and silent leaves and the identification of movement dependencies, see [`mg.memory`](https://github.com/quivers-dev/mg/blob/main/mg/memory.qvr.md) and its [worked example](https://github.com/quivers-dev/mg/blob/main/mg/examples/memory.qvr.md). For a verdict that is available at a prefix, see [`proof_ports.mg`](mg.qvr.md).

## References

- Graf, T., Fodor, B., Monette, J., Rachiele, G., Warren, A., & Zhang, C. (2015). A refined notion of memory usage for minimalist parsing. *Proceedings of the 14th Meeting on the Mathematics of Language (MoL 2015)*, 1–14. [doi:10.3115/v1/W15-2301](https://doi.org/10.3115/v1/W15-2301)
- Graf, T., & Marcinek, B. (2014). Evaluating evaluation metrics for minimalist parsing. *Proceedings of the Fifth Workshop on Cognitive Modeling and Computational Linguistics*, 28–36. [doi:10.3115/v1/W14-2004](https://doi.org/10.3115/v1/W14-2004)
- Graf, T., Monette, J., & Zhang, C. (2017). Relative clauses as a benchmark for Minimalist parsing. *Journal of Language Modelling*, 5(1), 57–106. [doi:10.15398/jlm.v5i1.157](https://doi.org/10.15398/jlm.v5i1.157)
- Kobele, G. M., Gerth, S., & Hale, J. (2013). Memory resource allocation in top-down minimalist parsing. *Formal Grammar*, 32–51. [doi:10.1007/978-3-642-39998-5_3](https://doi.org/10.1007/978-3-642-39998-5_3)
- Stabler, E. P. (2013). Two models of minimalist, incremental syntactic analysis. *Topics in Cognitive Science*, 5(3), 611–633. [doi:10.1111/tops.12031](https://doi.org/10.1111/tops.12031)
