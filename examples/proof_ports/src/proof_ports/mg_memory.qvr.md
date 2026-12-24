---
title: "Memory along a completed MG derivation"
description: "Read tenure and movement-size memory measures from a completed minimalist derivation, and contrast two proofs of the same string."
---

A derivation tree says which lexical items a proof combines, but it does not say how long a parser that follows the derivation would have to hold each node of it. Work on minimalist parsing supplies this by annotating the derivation with the steps at which a top-down parser predicts and discharges each node, and by reading measures of memory usage from the annotation ([Kobele, Gerth, & Hale, 2013](https://doi.org/10.1007/978-3-642-39998-5_3); [Graf & Marcinek, 2014](https://doi.org/10.3115/v1/W14-2004); [Graf, Monette, & Zhang, 2017](https://doi.org/10.15398/jlm.v5i1.157)). The [`mg.memory`](https://github.com/quivers-dev/grammars/blob/v0.1.0/packages/mg/src/mg/memory.qvr.md) module of the [`mg`](https://github.com/quivers-dev/grammars/tree/v0.1.0/packages/mg) package computes that annotation and six measures over it.

This module makes those measures available as a [state measure](../../../../packages/state_measures/src/state_measures.qvr.md). It provides (i) `memory`, an observation of a completed proof that returns the six measures or reports that they are undefined; (ii) `value` and `change`, which select one measure as a real number on one proof or as a difference between two; and (iii) the definitions (1) to (7) of the measures on which they rest. The [fixture module](mg_memory_fixture.qvr.md) works through two proofs of *sees Jo* that differ in tenure and two proofs with movers, and it tests these operations on them.

The measures are defined on a completed proof, and so every view in this module has the replay horizon. The step at which a parser discharges a node is fixed only once the entire derivation is. The quantities below thus describe what a parser following the given derivation would have held. They do not describe what an incremental parser holds at a prefix, where several derivations remain open.

## Tenure and movement dependencies

The definitions that `mg.memory` implements are stated here following [Graf, Monette, & Zhang (2017)](https://doi.org/10.15398/jlm.v5i1.157). Let $d$ be a proof that converges at the start category of a grammar $G$, let $N(d)$ be its nodes, and let $\rho(l)$ be the *rank* of a leaf $l$, which is its position in the string that $d$ derives, counting silent leaves. The *key* of a node is the least rank among the leaves it dominates,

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

The second condition excludes a proof in which a chain is discarded without being pronounced, for which (1) is undefined. A converging proof with no movers has $\mathrm{Movers}(d) = 0$, which is a measured zero. The option thus distinguishes a missing annotation from a zero, so that a model reading $\mu$ receives no number for a proof that the grammar does not license.

`memory` exports (6) as a named atom of [`state_measures.expressions`](../../../../packages/state_measures/src/state_measures/expressions.qvr.md), parameterized by the grammar in the sense of [`state_measures.weighted`](../../../../packages/state_measures/src/state_measures/weighted.qvr.md), over a point view of the proof under the replay horizon. The exported type `ReplayView` is that view, and the observation has no effects.

```qvr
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

A response model needs a real-valued predictor, and (6) returns a record inside an option. Let $\phi_k$ be the projection of a `Memory` record onto its field $k$, where $k$ is one of the six constructors of `Field`. `field` is $\phi_k$ as a point measure on a replay view of a record, and so it composes with [`combine`](../../../../packages/state_measures/src/state_measures.qvr.md) and [`change`](../../../../packages/state_measures/src/state_measures.qvr.md) like any other measure. The two exported selectors lift it through the option:

$$
\mathrm{value}_k(G, d) = \phi_k(\mu(G, d)), \qquad
\mathrm{change}_k(G, d, d') = \phi_k(\mu(G, d')) - \phi_k(\mu(G, d)), \tag{7}
$$

where $\mathrm{value}_k$ is defined just in case $\mu(G, d)$ is, and $\mathrm{change}_k$ just in case both $\mu(G, d)$ and $\mu(G, d')$ are. The step view that `change` takes pairs two completed proofs, with $d$ in the first position and $d'$ in the second. It does not pair two parser states at successive words, and (7) is thus a contrast between analyses, such as two structural proposals for one sentence.

The following definitions give `Field`, `field`, `value` and `change`. Both selectors return `D.None` exactly where (7) is undefined.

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
        (D.None, _) =>
            return D.None
        (D.Some(_), D.None) =>
            return D.None
where
    define selected(view : M.View[K.Memory, M.Replay](M.Point)) : Real !{} =
        field(which, view)
```

## References

- Graf, T., Fodor, B., Monette, J., Rachiele, G., Warren, A., & Zhang, C. (2015). A refined notion of memory usage for minimalist parsing. *Proceedings of the 14th Meeting on the Mathematics of Language (MoL 2015)*, 1–14. [doi:10.3115/v1/W15-2301](https://doi.org/10.3115/v1/W15-2301)
- Graf, T., & Marcinek, B. (2014). Evaluating evaluation metrics for minimalist parsing. *Proceedings of the Fifth Workshop on Cognitive Modeling and Computational Linguistics*, 28–36. [doi:10.3115/v1/W14-2004](https://doi.org/10.3115/v1/W14-2004)
- Graf, T., Monette, J., & Zhang, C. (2017). Relative clauses as a benchmark for Minimalist parsing. *Journal of Language Modelling*, 5(1), 57–106. [doi:10.15398/jlm.v5i1.157](https://doi.org/10.15398/jlm.v5i1.157)
- Kobele, G. M., Gerth, S., & Hale, J. (2013). Memory resource allocation in top-down minimalist parsing. *Formal Grammar*, 32–51. [doi:10.1007/978-3-642-39998-5_3](https://doi.org/10.1007/978-3-642-39998-5_3)
- Stabler, E. P. (2013). Two models of minimalist, incremental syntactic analysis. *Topics in Cognitive Science*, 5(3), 611–633. [doi:10.1111/tops.12031](https://doi.org/10.1111/tops.12031)
