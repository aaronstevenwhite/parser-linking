# Observing checked proofs from three grammars

A Minimalist Grammar (MG) derivation, a Combinatory Categorial Grammar (CCG)
derivation, and a type-logical grammar (TLG) proof have different criteria for
well-formedness. Each adapter uses the originating formalism's checker and
returns a replay view of the ordered tree on success. This gives
`parser_observers.shape` a uniform input while retaining the formalism's type
for the labels.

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

## Tests

The fixtures use MG selection in *sees Jo*, CCG application of an expression
of category `A/B` to one of category `B`, and TLG division left with two
identity premises. For each accepted proof, we expect the shape to have one
inference node with two leaf children. The three assertions require the
formalism's checker to accept each proof before comparing its shape.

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
```
