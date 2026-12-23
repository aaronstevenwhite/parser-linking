---
title: "Observing checked proofs from three grammars"
description: "Check MG, CCG and TLG proofs with each formalism's own checker and read one label-free shape from the resulting replay trees."
---

A measure defined on derivations, such as the number of premises of an inference or the depth at which a constituent is embedded, is comparable across formalisms only under conditions on the derivations. A derivation in a [Minimalist Grammar](https://en.wikipedia.org/wiki/Minimalist_grammar) (MG; [Stabler, 1997](https://doi.org/10.1007/BFb0052152)), a derivation in Combinatory Categorial Grammar (CCG; [Steedman, 2000](https://doi.org/10.7551/mitpress/6591.001.0001)), and a proof in a type-logical grammar (TLG; [Moortgat, 1997](https://doi.org/10.1016/B978-044481714-3/50005-9)) are values of three different types, and each is well formed by a different criterion. An MG derivation must converge at the start category under the feature calculus, a CCG derivation must use licensed combinators on its lexical signs, and a TLG proof must instantiate the rules of its sequent calculus. A measure written against one of these types is thus undefined on the other two.

This module provides one *adapter* for each formalism. An adapter passes a proof to the checker of the package for that formalism in the Grammars workspace ([`mg`](https://github.com/quivers-dev/grammars/tree/v0.1.0/packages/mg), [`ccg`](https://github.com/quivers-dev/grammars/tree/v0.1.0/packages/ccg), or [`tlg`](https://github.com/quivers-dev/grammars/tree/v0.1.0/packages/tlg)) and, when the checker accepts, returns the proof as an ordered tree under the replay horizon of [`state_measures`](../../../packages/state_measures/src/state_measures.qvr.md). The tree type is the one that all three packages share, [`grammar.derivation`](https://github.com/quivers-dev/grammars/blob/v0.1.0/packages/grammar/src/grammar/derivation.qvr.md), with the labels of the originating formalism. A measure that reads only this tree, and that is defined for every label type, is called a *shared readout* below, as shorthand. The module tests one such measure, [`parser_observers.shape`](../../../packages/parser_observers/src/parser_observers.qvr.md), on a binary step of each grammar.

## The shared readout

Let $\mathsf{T}(L)$ be the set of finite ordered trees whose leaves and internal nodes have labels in $L$, which is the type `Tree[L]` of `grammar.derivation`. Each formalism $F \in \lbrace \mathrm{MG}, \mathrm{CCG}, \mathrm{TLG} \rbrace$ has a type of proofs $P_F$, a label type $L_F$, and a checker, written here as a partial function

$$
\mathrm{check}_F : \Theta_F \times P_F \rightharpoonup \mathsf{T}(L_F), \tag{1}
$$

where $\Theta_F$ collects what the checker needs besides the proof and $\mathrm{check}_F(\theta, p)$ is defined just in case $p$ is well formed under $\theta$. The following table gives, for each formalism, the checker, the contents of $\Theta_F$, the label type, and the value that the adapter returns when the checker rejects.

| Formalism | Checker | $\Theta_F$ | Labels $L_F$ | Failure |
|---|---|---|---|---|
| MG | [`realize`](https://github.com/quivers-dev/grammars/blob/v0.1.0/packages/mg/src/mg/derivations.qvr.md), then `project` | rules, lexicon, start category | `ProofStep`: a lexical entry, a Merge step, or a Move step | `D.None` |
| CCG | [`inspect`](https://github.com/quivers-dev/grammars/blob/v0.1.0/packages/ccg/src/ccg/proof.qvr.md) | spine, normal-form policy, crossing permissions, lexical signs | `Judgment`: a derivation history and the sign derived | `D.Err` with a `Problem` |
| TLG | [`inspect`](https://github.com/quivers-dev/grammars/blob/v0.1.0/packages/tlg/src/tlg/proof.qvr.md) | calculus, root sequent | `ProofNode`: a sequent and the inference that justifies it | `D.Err` with an `Issue` |

An adapter composes the checker with the embedding of a tree as a point view under the replay horizon,

$$
\mathrm{view}_F(\theta, p) = \mathrm{At}\bigl(\mathrm{AtReplay}(\mathrm{check}_F(\theta, p))\bigr), \tag{2}
$$

and it is undefined wherever the checker is. The replay horizon records that the tree is a completed analysis of the entire input, as opposed to the state of a parser at a prefix. Since `state_measures` has no constructor that converts a replay view to a prefix view, a well-typed program cannot report a measure applied to (2) as though it had been available word by word.

A shared readout is then any function on $\mathsf{T}(L)$ that is defined for every $L$. The readout `shape` erases the labels and the input locations of a tree and keeps its branching:

$$
\varepsilon(\mathrm{Tip}(l, x)) = \mathrm{Leaf}, \qquad \varepsilon(\mathrm{Branch}(l, t_1, \ldots, t_n)) = \mathrm{Inference}(\varepsilon(t_1), \ldots, \varepsilon(t_n)). \tag{3}
$$

It is a fold of the tree (a [catamorphism](https://ncatlab.org/nlab/show/catamorphism)), and it does not inspect a label. It follows from (3) that $\varepsilon(\mathsf{T}(f)(t)) = \varepsilon(t)$ for any relabeling $f : L \to L'$ applied at every node, and so two proofs from different formalisms have the same shape just in case their trees agree up to labels and locations. Any numerical measure $m$ on shapes thus yields the measure $m \circ \varepsilon \circ \mathrm{check}_F$ on the proofs of each formalism, and the three measures are comparable because they share $m \circ \varepsilon$.

The three exported adapters implement (2). Each takes the components of $\Theta_F$ and a proof, has no effects, and returns a replay view exactly when the checker accepts.

```qvr
import std.data as D
import std.syntax.lambda as L
import grammar.sign as G
import mg.chains as M
import mg.derivations as MG
import categorial as C
import ccg.normal_form as N
import ccg.proof as CC
import ccg.inspection as CI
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
) : D.Result[CC.Problem, P.ReplayView[CI.Judgment]] !{} =
    let checked <- CI.inspect(spine, policy, permit, proof, lexicon)
    case checked
        CI.Accepted(_, tree) =>
            let view <- P.replay[CI.Judgment](tree)
            return D.Ok(view)
        CI.Rejected(problem) =>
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

The adapters differ in their result types because the checkers do. The MG interpreter reports only whether a derivation converges, and so `minimalist_view` returns an option. The CCG and TLG checkers report why a proof fails, and `combinatory_view` and `type_logical_view` return that reason unchanged in `D.Err`.

## Tests

The fixtures are one binary step in each grammar. In the MG, the verb *sees* selects a `d` and has category `v`, *Jo* has category `d`, and Merge combines them. In CCG, forward application combines an expression of category $A/B$ with one of category $B$. In the nonassociative Lambek calculus `NL`, the left rule for division takes two identity premises:

$$
\frac{B \vdash B \qquad A \vdash A}{A/B \circ B \vdash A}. \tag{4}
$$

By (3), each accepted proof should have the shape $\mathrm{Inference}(\mathrm{Leaf}, \mathrm{Leaf})$. Each of the first three tests passes only if the adapter returns a view for its proof and the shape of that view is the expected one, so a test fails if the checker rejects the fixture or if the tree has any other branching. The fourth test exchanges the two leaves of the MG proof, which asks *Jo* to select *sees*. That proof does not converge, and the test requires `minimalist_view` to return no view for it. The last two tests give the other two adapters a proof that their checkers reject: a forward application over the signs in the order $B$, $A/B$, and the proof (4) checked against the root sequent $A/B \circ B \vdash B$. Each adapter must return an error.

These six tests cover one accepted and one rejected proof per formalism. The invariance of $\varepsilon$ under relabeling is a consequence of (3) that the tests illustrate on three label types without checking it in general.

```qvr
define binary_proof[A : Type](proof : P.ReplayView[A]) : Bool !{} =
    let measure <- P.shape[A]()
    let observed <- E.run[P.ReplayView[A], P.Shape](measure, proof)
    let expected = P.Inference(D.Cons(P.Leaf, D.Cons(P.Leaf, D.Nil)))
    P.Shape.eq(observed, expected)

define minimalist() : Bool !{} =
    let rules : M.Rules = {order = M.Structural, locality = M.UniqueAtMove, specifiers = M.Transparent, heads = false, covert = false, rightward = false}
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
    let head = G.Paired(C.Forward(C.Plain, a, b), L.Const("f", L.Unknown("p")))
    let arg = G.Paired(b, L.Const("x", L.Base("e")))
    let proof = CC.Join(N.B(C.Right, 0), CC.Word, CC.Word)
    let checked <- combinatory_view(CR.Innermost, N.All, permit, proof, D.Cons(head, D.Cons(arg, D.Nil)))
    case checked
        D.Ok(view) =>
            binary_proof[CI.Judgment](view)
        D.Err(_) =>
            return false

define type_logical() : Bool !{} =
    let a = C.Atom("A")
    let b = C.Atom("B")
    let root = T.Entails(T.Combine(C.Plain, T.Hyp(C.Forward(C.Plain, a, b)), T.Hyp(b)), a)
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
    let rules : M.Rules = {order = M.Structural, locality = M.UniqueAtMove, specifiers = M.Transparent, heads = false, covert = false, rightward = false}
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

define combinatory_rejected() : Bool !{} =
    let a = C.Atom("A")
    let b = C.Atom("B")
    let head = G.Paired(C.Forward(C.Plain, a, b), L.Const("f", L.Unknown("p")))
    let arg = G.Paired(b, L.Const("x", L.Base("e")))
    let proof = CC.Join(N.B(C.Right, 0), CC.Word, CC.Word)
    let checked <- combinatory_view(CR.Innermost, N.All, permit, proof, D.Cons(arg, D.Cons(head, D.Nil)))
    case checked
        D.Ok(_) =>
            return false
        D.Err(_) =>
            return true

define type_logical_rejected() : Bool !{} =
    let a = C.Atom("A")
    let b = C.Atom("B")
    let root = T.Entails(T.Combine(C.Plain, T.Hyp(C.Forward(C.Plain, a, b)), T.Hyp(b)), b)
    let arg = T.Entails(T.Hyp(b), b)
    let body = T.Entails(T.Hyp(a), a)
    let rule = TR.Premises(TR.DivisionL(C.Right, T.Here), arg, body)
    let checked <- type_logical_view(T.NL, root, TL.Split(rule, TL.Close, TL.Close))
    case checked
        D.Ok(_) =>
            return false
        D.Err(_) =>
            return true

test "a CCG application over exchanged signs has no view" =
    expect combinatory_rejected()

test "a TLG proof of the wrong succedent has no view" =
    expect type_logical_rejected()
```

The other modules of this example apply the same pattern to prefixes and to measures that read more of a proof. [`proof_ports.mg`](proof_ports/mg.qvr.md) runs the MG recognizer at each cut of an input, and [`proof_ports.mg_memory`](proof_ports/mg_memory.qvr.md) reads tenure and movement dependencies from a completed MG proof. [`proof_ports.study`](proof_ports/study.qvr.md) takes one recognizer report through to likelihoods for four kinds of recording, and [`proof_ports.timed`](proof_ports/timed.qvr.md) runs an MG recognizer and a TLG prover in a task that responds to the parser.

## References

- Moortgat, M. (1997). Categorial type logics. In J. van Benthem & A. ter Meulen (Eds.), *Handbook of logic and language* (pp. 93–177). Elsevier. [doi:10.1016/B978-044481714-3/50005-9](https://doi.org/10.1016/B978-044481714-3/50005-9)
- Stabler, E. (1997). Derivational minimalism. In C. Retoré (Ed.), *Logical aspects of computational linguistics* (Lecture Notes in Computer Science, Vol. 1328, pp. 68–95). Springer. [doi:10.1007/BFb0052152](https://doi.org/10.1007/BFb0052152)
- Steedman, M. (2000). *The syntactic process*. MIT Press. [doi:10.7551/mitpress/6591.001.0001](https://doi.org/10.7551/mitpress/6591.001.0001)
