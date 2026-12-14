# Observing checked proofs from three grammars

A measure defined on derivations, such as how many premises an inference has or how deeply a constituent is embedded, should be comparable across the formalisms that supply the derivations. But a derivation in a [Minimalist Grammar](https://en.wikipedia.org/wiki/Minimalist_grammar) (MG; [Stabler, 1997](https://doi.org/10.1007/BFb0052152)), a derivation in Combinatory Categorial Grammar (CCG; [Steedman, 2000](https://doi.org/10.7551/mitpress/6591.001.0001)), and a proof in a type-logical grammar (TLG; [Moortgat, 1997](https://doi.org/10.1016/B978-044481714-3/50005-9)) are values of three different types, and each is well formed by a different criterion. An MG derivation must converge at the start category under the feature calculus, a CCG derivation must use licensed combinators on its lexical signs, and a TLG proof must instantiate the rules of its sequent calculus. A measure written against one of these types says nothing about the other two.

This module provides one *adapter* for each formalism. An adapter passes a proof to the checker of the official package for that formalism ([`mg`](https://github.com/quivers-dev/mg), [`ccg`](https://github.com/quivers-dev/ccg), or [`tlg`](https://github.com/quivers-dev/tlg)) and, when the checker accepts, returns the proof as an ordered tree under the replay horizon of [`state_measures`](../../packages/state_measures/state_measures.qvr.md). The tree type is the one all three packages share, [`grammar.derivation`](https://github.com/quivers-dev/grammar/blob/main/grammar/derivation.qvr.md), with labels of the originating formalism. We refer to a measure that reads only this tree as a *shared readout*, and the module tests one, [`parser_observers.shape`](../../packages/parser_observers/parser_observers.qvr.md), on a binary step of each grammar.

## The shared readout

Let $\mathsf{T}(L)$ be the set of finite ordered trees whose leaves and internal nodes carry labels in $L$, the type `Tree[L]` of `grammar.derivation`. Each formalism $F \in \lbrace \mathrm{MG}, \mathrm{CCG}, \mathrm{TLG} \rbrace$ has a type of proofs $P_F$, a label type $L_F$, and a checker, which we write as a partial function

$$
\mathrm{check}_F : \Theta_F \times P_F \rightharpoonup \mathsf{T}(L_F), \tag{1}
$$

where $\Theta_F$ collects what the checker needs besides the proof and $\mathrm{check}_F(\theta, p)$ is defined just in case $p$ is well formed under $\theta$. The three checkers are as follows.

| Formalism | Checker | $\Theta_F$ | Labels $L_F$ | Failure |
|---|---|---|---|---|
| MG | [`realize`](https://github.com/quivers-dev/mg/blob/main/mg/derivations.qvr.md), then `project` | rules, lexicon, start category | `ProofStep`: a lexical entry, a Merge step, or a Move step | `D.None` |
| CCG | [`inspect`](https://github.com/quivers-dev/ccg/blob/main/ccg/proof.qvr.md) | spine, normal-form policy, crossing permissions, lexical signs | `Judgment`: a derivation history and the sign derived | `D.Err` with a `Problem` |
| TLG | [`inspect`](https://github.com/quivers-dev/tlg/blob/main/tlg/proof.qvr.md) | calculus, root sequent | `ProofNode`: a sequent and the inference that justifies it | `D.Err` with an `Issue` |

An adapter composes the checker with the embedding of a tree as a point view under the replay horizon,

$$
\mathrm{view}_F(\theta, p) = \mathrm{At}\bigl(\mathrm{AtReplay}(\mathrm{check}_F(\theta, p))\bigr), \tag{2}
$$

and is undefined wherever the checker is. The replay horizon records that the tree is a completed analysis of the entire input, as opposed to the state of a parser at a prefix. Since no constructor converts a replay view to a prefix view, a measure applied to (2) cannot be reported as though it had been available word by word.

A shared readout is then any function on $\mathsf{T}(L)$ that is defined for every $L$. The readout `shape` erases the labels and the input locations of a tree and keeps its branching:

$$
\varepsilon(\mathrm{Tip}(l, x)) = \mathrm{Leaf}, \qquad \varepsilon(\mathrm{Branch}(l, t_1, \ldots, t_n)) = \mathrm{Inference}(\varepsilon(t_1), \ldots, \varepsilon(t_n)). \tag{3}
$$

It is a fold of the tree (a [catamorphism](https://ncatlab.org/nlab/show/catamorphism)), and it does not inspect a label. Thus for any relabeling $f : L \to L'$ applied at every node, $\varepsilon(\mathsf{T}(f)(t)) = \varepsilon(t)$, and two proofs from different formalisms have the same shape just in case their trees agree up to labels and locations. Any numerical measure $m$ on shapes yields the measure $m \circ \varepsilon \circ \mathrm{check}_F$ on the proofs of each formalism, and the three measures are comparable by construction.

```qvr
import std.data as D
import std.syntax.lambda as L
import grammar.sign as G
import mg.chains as M
import mg.derivations as MG
import categorial as C
import ccg.normal_form as N
import ccg.proof as CC
import ccg.rules as CR
import tlg.structure as T
import tlg.rules as TR
import tlg.proof as TL
import parser_observers as P
import state_measures.expressions as E

export define minimalist_view(rules : M.Rules, lexicon : D.List[MG.Entry], start : String, proof : MG.Tree) : D.Option[P.ReplayView[MG.ProofStep]] !{} =
    let checked <- MG.realize(rules, lexicon, start, proof)
    case checked
        D.Some(_) =>
            let tree <- MG.project(proof)
            let view <- P.replay[MG.ProofStep](tree)
            return D.Some(view)
        D.None =>
            return D.None

export define combinatory_view(
    spine : CR.Spine, policy : N.Policy, permit : N.History * C.Category * C.Category -> D.Option[CR.Crossing] !{},
    proof : CC.Proof, lexicon : D.List[G.Sign[C.Category]],
) : D.Result[CC.Problem, P.ReplayView[CC.Judgment]] !{} =
    let checked <- CC.inspect(spine, policy, permit, proof, lexicon)
    case checked
        CC.Accepted(_, tree) =>
            let view <- P.replay[CC.Judgment](tree)
            return D.Ok(view)
        CC.Rejected(problem) =>
            return D.Err(problem)

export define type_logical_view(
    calculus : T.Calculus, judgment : T.Sequent, proof : TL.Proof,
) : D.Result[TL.Issue, P.ReplayView[TL.ProofNode]] !{} =
    let checked <- TL.inspect(calculus, judgment, proof)
    case checked
        D.Ok(tree) =>
            let view <- P.replay[TL.ProofNode](tree)
            return D.Ok(view)
        D.Err(issue) =>
            return D.Err(issue)
```

The adapters differ in their result types because the checkers do. The MG interpreter reports only whether a derivation converges, and so `minimalist_view` returns an option. The CCG and TLG checkers report why a proof fails, and `combinatory_view` and `type_logical_view` pass that reason on.

## Tests

The fixtures are one binary step in each grammar. In the MG, the verb *sees* selects a `d` and has category `v`, *Jo* has category `d`, and Merge combines them. In CCG, forward application combines an expression of category $A/B$ with one of category $B$. In the nonassociative Lambek calculus `NL`, the left rule for division takes two identity premises:

$$
\frac{B \vdash B \qquad A \vdash A}{A/B \circ B \vdash A}. \tag{4}
$$

By (3), each accepted proof should have the shape $\mathrm{Inference}(\mathrm{Leaf}, \mathrm{Leaf})$. Each of the first three tests requires the formalism's checker to accept the proof before it compares the shape, so a test fails if the adapter returns a view for a proof that the checker rejects or no view for one that it accepts. The last test exchanges the two leaves of the MG proof, which asks *Jo* to select *sees*. That proof does not converge, and the adapter returns no view.

```qvr
define binary_proof[A : Type](proof : P.ReplayView[A]) : Bool !{} =
    let measure <- P.shape[A]()
    let observed <- E.run[P.ReplayView[A], P.Shape](measure, proof)
    let expected = P.Inference(D.Cons(P.Leaf, D.Cons(P.Leaf, D.Nil)))
    P.Shape.eq(observed, expected)

define minimalist() : Bool !{} =
    let rules <- M.standard()
    let verb = MG.Item("sees", M.Sel(M.ByStatus, M.Separate, "d", M.Cat("v", M.End)))
    let noun = MG.Item("Jo", M.Cat("d", M.End))
    let lexicon = D.Cons(verb, D.Cons(noun, D.Nil))
    let proof = MG.Join(M.Pending, MG.Leaf(0), MG.Leaf(1))
    let checked <- minimalist_view(rules, lexicon, "v", proof)
    case checked
        D.Some(view) =>
            binary_proof[MG.ProofStep](view)
        D.None =>
            return false

define permit(step : N.History, head : C.Category, arg : C.Category) : D.Option[CR.Crossing] !{} =
    return D.Some(CR.Both)

define combinatory() : Bool !{} =
    let a = C.Atom("A")
    let b = C.Atom("B")
    let head = G.Paired(C.Over(a, b), L.Const("f", L.Unknown("p")))
    let arg = G.Paired(b, L.Const("x", L.Base("e")))
    let proof = CC.Join(N.B(C.Right, 0), CC.Word, CC.Word)
    let checked <- combinatory_view(CR.Innermost, N.All, permit, proof, D.Cons(head, D.Cons(arg, D.Nil)))
    case checked
        D.Ok(view) =>
            binary_proof[CC.Judgment](view)
        D.Err(_) =>
            return false

define type_logical() : Bool !{} =
    let a = C.Atom("A")
    let b = C.Atom("B")
    let root = T.Entails(T.Combine(C.Plain, T.Hyp(C.Over(a, b)), T.Hyp(b)), a)
    let arg = T.Entails(T.Hyp(b), b)
    let body = T.Entails(T.Hyp(a), a)
    let rule = TR.Premises(TR.DivisionL(C.Right, T.Here), arg, body)
    let checked <- type_logical_view(T.NL, root, TL.Split(rule, TL.Close, TL.Close))
    case checked
        D.Ok(view) =>
            binary_proof[TL.ProofNode](view)
        D.Err(_) =>
            return false

test "MG selection has two premises" =
    expect minimalist()

test "CCG application has two premises" =
    expect combinatory()

test "TLG division left has two premises" =
    expect type_logical()

define rejected() : Bool !{} =
    let rules <- M.standard()
    let verb = MG.Item("sees", M.Sel(M.ByStatus, M.Separate, "d", M.Cat("v", M.End)))
    let noun = MG.Item("Jo", M.Cat("d", M.End))
    let lexicon = D.Cons(verb, D.Cons(noun, D.Nil))
    let proof = MG.Join(M.Pending, MG.Leaf(1), MG.Leaf(0))
    let checked <- minimalist_view(rules, lexicon, "v", proof)
    case checked
        D.Some(_) =>
            return false
        D.None =>
            return true

test "an MG proof that fails to converge has no view" =
    expect rejected()
```

The other modules of this example apply the same pattern to prefixes and to richer readouts. [`proof_ports.mg`](proof_ports/mg.qvr.md) runs the MG recognizer at each cut of an input, [`proof_ports.mg_memory`](proof_ports/mg_memory.qvr.md) reads tenure and movement dependencies from a completed MG proof, and [`proof_ports.study`](proof_ports/study.qvr.md) carries one recognizer report through to likelihoods for four kinds of recording.

## References

- Moortgat, M. (1997). Categorial type logics. In *Handbook of logic and language* (pp. 93–177). Elsevier. [doi:10.1016/B978-044481714-3/50005-9](https://doi.org/10.1016/B978-044481714-3/50005-9)
- Stabler, E. (1997). Derivational minimalism. In C. Retoré (Ed.), *Logical aspects of computational linguistics* (Lecture Notes in Computer Science, Vol. 1328, pp. 68–95). Springer. [doi:10.1007/BFb0052152](https://doi.org/10.1007/BFb0052152)
- Steedman, M. (2000). *The syntactic process*. MIT Press. [doi:10.7551/mitpress/6591.001.0001](https://doi.org/10.7551/mitpress/6591.001.0001)
