---
title: "Branching structure of a proof"
description: "Replay views of completed derivations and a label-erasing shape observation for comparing branching structure across MG, CCG and TLG proofs."
---

Some measures of processing difficulty are defined on a completed
analysis and not on the state of a parser at a prefix: the depth at which a
word is embedded, for instance, or the number of inference steps that dominate
it. Comparing such measures across formalisms requires a description of a
proof that does not mention the formalism's own labels. A Minimalist Grammar
(MG) derivation ([Stabler, 1997](https://doi.org/10.1007/BFb0052152)) labels its
steps with merge and move, a Combinatory Categorial Grammar (CCG) derivation
([Steedman, 2000](https://doi.org/10.7551/mitpress/6591.001.0001)) labels them
with judgments about categories, and a type-logical grammar (TLG) proof
([Lambek, 1958](https://doi.org/10.1080/00029890.1958.11989160)) labels them
with sequents.

This module provides `replay` and `shape`. `replay` marks a
[derivation tree](https://github.com/quivers-dev/grammars/blob/v0.1.0/packages/grammar/src/grammar/derivation.qvr.md)
as evidence obtained from a completed analysis, so that the type of a measure
of it differs from the type of a measure available at a prefix. `shape` is an
observation that erases every label from such a tree and keeps the ordered
tree of inference steps. The sections below define the erasure, show
that it is a [homomorphism](https://en.wikipedia.org/wiki/F-algebra) of trees
that preserves the order of daughters, and then say which proofs it identifies
within and across the three formalisms.

## Replaying a completed proof

A measure in
[`state_measures`](../../state_measures/src/state_measures.qvr.md)
reads a *view*, which is indexed by a *horizon*: `Prefix` for a state computed
from the input available so far and `Replay` for a state reconstructed after
the analysis is complete. The two horizons are distinct
[type indices](https://quivers.dev/reference/qvr/types-and-indexed-families/),
and so a measure written for one does not accept a view at the other.

Let $\mathcal{T}_L$ be the derivation trees of
[`grammar.derivation`](https://github.com/quivers-dev/grammars/blob/v0.1.0/packages/grammar/src/grammar/derivation.qvr.md)
whose labels have type $L$. A tree is either a tip, which has a label and the
location of an occurrence in the input, or a branch, which has a label and a
finite sequence of daughters:

$$
t ::= \mathrm{Tip}(\ell, p) \mid \mathrm{Branch}(\ell, t_1 \cdots t_k), \qquad \ell \in L,\ k \ge 0. \tag{1}
$$

`replay` wraps a tree $t \in \mathcal{T}_L$ as a view of a single state at the
replay horizon, $\mathrm{replay}(t) = \mathrm{At}(\mathrm{AtReplay}(t))$. This
wrapping records, in the type of every measure computed from the tree, that
the measure had access to the full input, and it adds no information to the
tree. `replay` is total and pure, and it does not check that the tree
came from a checked proof. The following block declares `ReplayView` and
defines `replay`.

```qvr
import grammar.address as A
import grammar.derivation as V
import std.data as D
import state_measures as M
import state_measures.expressions as E

export family ReplayView[L : Type] : Type = M.View[V.Tree[L], M.Replay](M.Point)

export define replay[L : Type](tree : V.Tree[L]) : ReplayView[L] !{} =
    return M.At(M.AtReplay(tree))
```

## Erasing labels

A *shape* is an ordered tree with two kinds of node and no labels:

$$
\sigma ::= \mathrm{Leaf} \mid \mathrm{Inference}(\sigma_1 \cdots \sigma_k), \qquad k \ge 0. \tag{2}
$$

The erasure $\mathrm{erase} : \mathcal{T}_L \to \mathrm{Shape}$ sends each tip
to a leaf and each branch to an inference node over the erasures of its
daughters, in the same order:

$$
\begin{aligned}
\mathrm{erase}(\mathrm{Tip}(\ell, p)) &= \mathrm{Leaf} \\
\mathrm{erase}(\mathrm{Branch}(\ell, t_1 \cdots t_k)) &= \mathrm{Inference}(\mathrm{erase}(t_1) \cdots \mathrm{erase}(t_k)).
\end{aligned}
\tag{3}
$$

The code implements (3) with the
[fold](https://github.com/quivers-dev/grammars/blob/v0.1.0/packages/grammar/src/grammar/derivation.qvr.md#computing-over-a-derivation)
of `grammar.derivation`, which is the
[catamorphism](https://en.wikipedia.org/wiki/Catamorphism) for (1). The leaf
function discards the occurrence, and the branch function discards the label
and the address and keeps the list of results.

`shape` packages the erasure
as a named
[expression](../../state_measures/src/state_measures/expressions.qvr.md)
on replay views, so that it can be composed with other observations and listed
among the operations that a measure uses. Its name in a record of operations
is `"parser_observers.shape"`.

The code below declares `Shape`, with a derived equality, and defines `shape`
through the unexported `erase` and `from_replay`.

```qvr
export family Shape : Type deriving (Eq)
    constructor Leaf : Shape
    constructor Inference : D.List[Shape] -> Shape

define erase[L : Type](tree : V.Tree[L]) : Shape !{} =
    V.fold[L, Shape](tree, leaf, branch)
where
    define leaf(occurrence : V.Occurrence[L]) : Shape !{} =
        return Leaf
    define branch(label : L, address : D.List[Int], children : D.List[Shape]) : Shape !{} =
        return Inference(children)

define from_replay[L : Type](view : ReplayView[L]) : Shape !{} =
    M.point[V.Tree[L], Shape, M.Replay](erase, view)

export define shape[L : Type]() : E.Expr[ReplayView[L], Shape] !{} =
    return E.Atom("parser_observers.shape", from_replay)
```

## What erasure preserves

The grammar in (1) says that $\mathcal{T}_L$ is the
[initial algebra](https://ncatlab.org/nlab/show/initial+algebra+of+an+endofunctor)
of the functor $F_L(X) = (L \times \mathrm{Loc}) + (L \times X^{\ast})$, where
$\mathrm{Loc}$ is the type of locations and $X^{\ast}$ is the type of finite
sequences over $X$. Likewise, (2) says that $\mathrm{Shape}$ is the initial
algebra of $G(X) = 1 + X^{\ast}$.

Forgetting labels and locations gives a map
$\pi_X : F_L(X) \to G(X)$ for every $X$, and (3) states that $\mathrm{erase}$
is the unique function that commutes with the two constructors along $\pi$.
That is, $\mathrm{erase}$ is the homomorphism of $F_L$-algebras from
$\mathcal{T}_L$ to $\mathrm{Shape}$.

Three properties follow from (3) by induction on the tree. The
[tests](#tests) check each on small fixed trees and on trees read from
generated lists of integers.

First, erasure commutes with taking subtrees. Let $t|_u$ be the subtree of $t$ at the
[address](https://github.com/quivers-dev/grammars/blob/v0.1.0/packages/grammar/src/grammar/address.qvr.md)
$u$ ([Gorn, 1967](https://doi.org/10.3138/9781487592769-008)), which is a
sequence of zero-based daughter indices, and let $\mathrm{dom}(t)$ be the set
of addresses of the nodes of $t$. Then

$$
\mathrm{erase}(t)|_u = \mathrm{erase}(t|_u) \qquad \text{for every } u \in \mathrm{dom}(t). \tag{4}
$$

The $i$th daughter of the shape is thus the shape of the $i$th daughter, and
so a left-branching proof and its right-branching mirror image have different
shapes.

Second, erasure is invariant under relabeling. For any function
$g : L \to L'$, with $\mathcal{T}_g$ the function that applies $g$ to every
label of a tree,

$$
\mathrm{erase}(\mathcal{T}_g(t)) = \mathrm{erase}(t). \tag{5}
$$

Replacing one lexical item with another of the same category, or one rule
name with another, leaves the shape unchanged, and the labels of the two
trees need not have the same type.

Third, two trees have the same shape just in case they have the same nodes
and the same tips:

$$
\mathrm{erase}(t) = \mathrm{erase}(t') \iff \mathrm{dom}(t) = \mathrm{dom}(t') \text{ and } \mathrm{tips}(t) = \mathrm{tips}(t'), \tag{6}
$$

where $\mathrm{tips}(t) \subseteq \mathrm{dom}(t)$ is the set of addresses at
which $t$ has a tip. The second conjunct matters only for nodes without
daughters, since (2) distinguishes $\mathrm{Leaf}$ from
$\mathrm{Inference}()$, an inference with no premises. Any quantity that is a
function of the shape (the number of inference steps, the depth of each leaf,
the number of daughters at each node) is thus the same for every pair of
proofs that (6) relates.

## What erasure identifies across grammars

A checked proof of each formalism is read as a tree in
$\mathcal{T}_L$ with its own label type $L$, and (5) allows the resulting
shapes to be compared directly. The following table gives, for each
formalism, the conversion and the kind of step that becomes a tip, a unary
inference, and a binary inference. For MG and TLG the conversion is a
function of the formalism's package. A CCG derivation is a certificate of a
chart, and the client reads it as a tree with an
[interpretation](https://quivers.dev/guides/deduction/#interpreting-a-proof)
of that chart. The conversions agree on the arity of the steps that the
three formalisms share.

| Formalism | Conversion | Tip | Unary inference | Binary inference |
|---|---|---|---|---|
| MG | [`mg.derivations`](https://github.com/quivers-dev/grammars/blob/v0.1.0/packages/mg/src/mg/derivations.qvr.md#inspecting-a-proof) | a lexical entry | move | merge |
| CCG | an `interpret` declaration of the chart, applied to a certificate whose check [`ccg.proof`](https://github.com/quivers-dev/grammars/blob/v0.1.0/packages/ccg/src/ccg/proof.qvr.md) reads as valid | a word of the input | type raising | a combinatory rule |
| TLG | [`tlg.proof`](https://github.com/quivers-dev/grammars/blob/v0.1.0/packages/tlg/src/tlg/proof.qvr.md#inspecting-a-proof) | a rule instance without premises | a rule instance with one premise | a rule instance with two premises |

The table omits steps of other arities. A CCG coordination, for instance, has
three daughters, one of them a lexical leaf for the coordinator.

The simplest proofs in the three formalisms thus receive one shape. An MG
merge of *sees* with *Jo*, a CCG application of an expression of category
$A/B$ to one of category $B$, and a TLG proof that ends in the left rule for
a slash with two identity axioms as its premises all erase to

$$
\mathrm{Inference}(\mathrm{Leaf}\ \mathrm{Leaf}). \tag{7}
$$

The [proof examples](https://github.com/aaronstevenwhite/parser-linking/blob/v0.2.0/examples/proof_ports/src/proof_ports.qvr.md)
check (7) against each formalism's own proof checker.

Agreement in shape might be read as agreement in analysis. While (7) shows
that the three formalisms can assign one branching structure to a head and its
argument, erasure cannot establish more than this, for two reasons. First, the
unary steps are specific to each formalism: a CCG derivation that raises the
type of a subject before combining it with a verb phrase has one more unary
node than a derivation that applies the verb phrase to the subject, and an MG
derivation has one unary node for every movement step, which a CCG derivation
of the same string need not match. Second, the tips do not denote the same
kind of object: the tips of an MG or CCG tree correspond to lexical items, but
the tips of a TLG sequent proof are rule instances without premises, such as
identity axioms, of which a single word may contribute several.
Equality of shapes is thus a statement about the ordered trees of inference
steps, and it should be interpreted through the conversion that produced each
tree.

## Tests

Three tests check one instance each of (4) through (6) on small trees. The
first compares a tree whose labels are strings with a tree whose labels are
integers and expects one shape, as (5) requires. The second expects a
left-branching tree and its mirror image to differ, as (4) requires. The third
expects a unary inference over a tip to differ from the tip alone, and an
inference without premises to differ from a tip, as (6) requires.

Three properties then check (4) through (6) on generated trees. `grow` reads a
tree with integer labels off a list of integers, in which a code whose
magnitude has remainder 0 or 1 modulo 5 is a tip, any other code is an
inference with as many daughters as the remainder of its magnitude modulo 4,
and an exhausted list reads as a tip, so that every generated list gives a
tree. `grow` is a recursive function because each daughter is read from the
codes that the daughter before it left unread.

The first property
compares, at every address in the `domain` that `grammar.address` computes for
the tree, the subshape of the erasure (`shape_at`, a fold over the address)
with the erasure of the subtree. The second relabels every node with a string
and expects the shape to be unchanged.

The third property reads two trees and requires their shapes to be equal just
in case their address lists and their lists of tip addresses are equal, and it
requires the same of the first tree paired with the tree read from the negated
list. The three properties thus support (4) through (6) for the trees that
`grow` produces, and the induction is the argument for trees in general. The
following block states the three tests and the three properties.

```qvr
define observed[L : Type](tree : V.Tree[L]) : Shape !{} =
    let measure <- shape[L]()
    let view <- replay[L](tree)
    E.run[ReplayView[L], Shape](measure, view)

define binary() : Shape !{} =
    return Inference(D.Cons(Leaf, D.Cons(Leaf, D.Nil)))

define relabeling_is_invisible() : Bool !{} =
    let words : V.Tree[String] = V.DerivationBranch("merge", D.Cons(V.Tip("sees", V.AtToken(0)), D.Cons(V.Tip("Jo", V.AtToken(1)), D.Nil)))
    let numbers : V.Tree[Int] = V.DerivationBranch(7, D.Cons(V.Tip(1, V.Unlocated), D.Cons(V.Tip(2, V.Unlocated), D.Nil)))
    let first <- observed[String](words)
    let second <- observed[Int](numbers)
    let pair <- binary()
    let same <- Shape.eq(first, second)
    let expected <- Shape.eq(first, pair)
    return same && expected

test "relabeling a proof preserves its shape" =
    expect relabeling_is_invisible()

define order_is_visible() : Bool !{} =
    let pair : V.Tree[String] = V.DerivationBranch("r", D.Cons(V.Tip("a", V.Unlocated), D.Cons(V.Tip("b", V.Unlocated), D.Nil)))
    let tip : V.Tree[String] = V.Tip("c", V.Unlocated)
    let left : V.Tree[String] = V.DerivationBranch("r", D.Cons(pair, D.Cons(tip, D.Nil)))
    let right : V.Tree[String] = V.DerivationBranch("r", D.Cons(tip, D.Cons(pair, D.Nil)))
    let first <- observed[String](left)
    let second <- observed[String](right)
    let inner <- binary()
    let same <- Shape.eq(first, second)
    let expected <- Shape.eq(first, Inference(D.Cons(inner, D.Cons(Leaf, D.Nil))))
    return expected && not same

test "erasure preserves the order of daughters" =
    expect order_is_visible()

define arity_is_visible() : Bool !{} =
    let tip : V.Tree[String] = V.Tip("a", V.Unlocated)
    let raised : V.Tree[String] = V.DerivationBranch("raise", D.Cons(tip, D.Nil))
    let axiom : V.Tree[String] = V.DerivationBranch("axiom", D.Nil)
    let bare <- observed[String](tip)
    let unary <- observed[String](raised)
    let empty <- observed[String](axiom)
    let leaf <- Shape.eq(bare, Leaf)
    let one <- Shape.eq(unary, Inference(D.Cons(Leaf, D.Nil)))
    let raised_is_leaf <- Shape.eq(unary, bare)
    let empty_is_leaf <- Shape.eq(empty, bare)
    return leaf && one && not raised_is_leaf && not empty_is_leaf

test "a unary inference and an inference without premises are not leaves" =
    expect arity_is_visible()

# Reads a tree off a list of codes: a code whose remainder modulo 5 is 0 or 1
# is a tip labeled by the code, and any other code is an inference labeled by
# the code with (code mod 4) daughters, read from the codes that follow. An
# exhausted list reads as a tip, so every list reads as a tree.
define grow(codes : D.List[Int]) : V.Tree[Int] * D.List[Int] !{} =
    case codes
        D.Nil =>
            let none : D.List[Int] = D.Nil
            return (V.Tip(0, V.Unlocated), none)
        D.Cons(code, rest) =>
            if abs(code) % 5 < 2 then
                return (V.Tip(code, V.AtToken(abs(code))), rest)
            else
                let built <- daughters(abs(code) % 4, rest)
                return (V.DerivationBranch(code, built[0]), built[1])
where
    define daughters(count : Int, remaining : D.List[Int]) : D.List[V.Tree[Int]] * D.List[Int] !{} =
        if count <= 0 then
            let none : D.List[V.Tree[Int]] = D.Nil
            return (none, remaining)
        else
            let first <- grow(remaining)
            let others <- daughters(count - 1, first[1])
            return (D.Cons(first[0], others[0]), others[1])

define tree_of(codes : D.List[Int]) : V.Tree[Int] !{} =
    let built <- grow(codes)
    return built[0]

# The subshape at an address: each index of the address selects a daughter.
define shape_at(s : Shape, address : D.List[Int]) : D.Option[Shape] !{} =
    D.fold_left[Int, D.Option[Shape]](descend, D.Some(s), address)
where
    define descend(found : D.Option[Shape], i : Int) : D.Option[Shape] !{} =
        case found
            D.None =>
                return D.None
            D.Some(Leaf) =>
                return D.None
            D.Some(Inference(children)) =>
                D.nth[Shape](children, i)

define commutes_at(tree : V.Tree[Int], whole : Shape, address : D.List[Int]) : Bool !{} =
    let below <- A.subtree[Int](tree, address)
    let selected <- shape_at(whole, address)
    case (below, selected)
        (D.Some(sub), D.Some(part)) =>
            let erased <- erase[Int](sub)
            Shape.eq(erased, part)
        (D.None, _) =>
            return false
        (D.Some(_), D.None) =>
            return false

define subtrees_commute(codes : D.List[Int]) : Bool !{} =
    let tree <- tree_of(codes)
    let whole <- erase[Int](tree)
    let addresses <- A.domain[Int](tree)
    D.all[D.List[Int]](at, addresses)
where
    define at(address : D.List[Int]) : Bool !{} =
        let tree <- tree_of(codes)
        let whole <- erase[Int](tree)
        commutes_at(tree, whole, address)

define spelled(n : Int) : String !{} =
    let digits <- D.show_int(n)
    D.append_string("w", digits)

define relabel(tree : V.Tree[Int]) : V.Tree[String] !{} =
    V.fold[Int, V.Tree[String]](tree, tip, branch)
where
    define tip(occurrence : V.Occurrence[Int]) : V.Tree[String] !{} =
        let V.Occurs(label, location, _) = occurrence
        let word <- spelled(label)
        return V.Tip(word, location)
    define branch(label : Int, address : D.List[Int], children : D.List[V.Tree[String]]) : V.Tree[String] !{} =
        let word <- spelled(label)
        return V.DerivationBranch(word, children)

define relabeling_invariant(codes : D.List[Int]) : Bool !{} =
    let tree <- tree_of(codes)
    let renamed <- relabel(tree)
    let before <- erase[Int](tree)
    let after <- erase[String](renamed)
    Shape.eq(before, after)

define is_tip(tree : V.Tree[Int], address : D.List[Int]) : Bool !{} =
    let found <- A.subtree[Int](tree, address)
    case found
        D.Some(V.Tip(_, _)) =>
            return true
        D.Some(V.DerivationBranch(_, _)) =>
            return false
        D.None =>
            return false

define tips(tree : V.Tree[Int]) : D.List[D.List[Int]] !{} =
    let addresses <- A.domain[Int](tree)
    D.filter[D.List[Int]](tip, addresses)
where
    define tip(address : D.List[Int]) : Bool !{} =
        is_tip(tree, address)

define same_addresses(left : D.List[D.List[Int]], right : D.List[D.List[Int]]) : Bool !{} =
    D.List.eq[D.List[Int]](same_address, left, right)
where
    define same_address(a : D.List[Int], b : D.List[Int]) : Bool !{} =
        D.List.eq[Int](D.eq_int, a, b)

define characterized(first : V.Tree[Int], second : V.Tree[Int]) : Bool !{} =
    let one <- erase[Int](first)
    let other <- erase[Int](second)
    let equal_shapes <- Shape.eq(one, other)
    let first_domain <- A.domain[Int](first)
    let second_domain <- A.domain[Int](second)
    let first_tips <- tips(first)
    let second_tips <- tips(second)
    let equal_domains <- same_addresses(first_domain, second_domain)
    let equal_tips <- same_addresses(first_tips, second_tips)
    return equal_shapes == (equal_domains && equal_tips)

define negated(code : Int) : Int !{} =
    return 0 - code

define shapes_and_addresses(left : D.List[Int], right : D.List[Int]) : Bool !{} =
    let first <- tree_of(left)
    let second <- tree_of(right)
    let mirrored <- D.List.map[Int, Int](negated, left)
    let image <- tree_of(mirrored)
    let different <- characterized(first, second)
    let same <- characterized(first, image)
    return different && same

property "erasure commutes with taking the subtree at every address" forall (codes : D.List[Int]) =
    expect subtrees_commute(codes)

property "relabeling a tree leaves its shape unchanged" forall (codes : D.List[Int]) =
    expect relabeling_invariant(codes)

property "two trees have one shape just in case they have the same addresses and the same tips" forall (left : D.List[Int], right : D.List[Int]) =
    expect shapes_and_addresses(left, right)
```

Shapes describe a proof once it is complete. For observations indexed by the
amount of input that a parser has consumed, see
[prefix runs](parser_observers/runs.qvr.md).

## References

- Gorn, S. (1967). Explicit definitions and linguistic dominoes. In J. F. Hart & S. Takasu (Eds.), *Systems and computer science* (pp. 77–115). University of Toronto Press. [doi:10.3138/9781487592769-008](https://doi.org/10.3138/9781487592769-008)
- Lambek, J. (1958). The mathematics of sentence structure. *The American Mathematical Monthly*, 65(3), 154–170. [doi:10.1080/00029890.1958.11989160](https://doi.org/10.1080/00029890.1958.11989160)
- Stabler, E. (1997). Derivational minimalism. In C. Retoré (Ed.), *Logical aspects of computational linguistics* (Lecture Notes in Computer Science, Vol. 1328, pp. 68–95). Springer. [doi:10.1007/BFb0052152](https://doi.org/10.1007/BFb0052152)
- Steedman, M. (2000). *The syntactic process*. MIT Press. [doi:10.7551/mitpress/6591.001.0001](https://doi.org/10.7551/mitpress/6591.001.0001)

## Package references

The following works are cited in the `parser_observers` package. Each entry
is followed by the modules that cite it.

- Gorn, S. (1967). Explicit definitions and linguistic dominoes. In J. F. Hart & S. Takasu (Eds.), *Systems and computer science* (pp. 77–115). University of Toronto Press. [doi:10.3138/9781487592769-008](https://doi.org/10.3138/9781487592769-008)
  Cited in [`parser_observers`](parser_observers.qvr.md).
- Hale, J. (2001). A probabilistic Earley parser as a psycholinguistic model. *Second Meeting of the North American Chapter of the Association for Computational Linguistics*, 1–8. [doi:10.3115/1073336.1073357](https://doi.org/10.3115/1073336.1073357)
  Cited in [`parser_observers.runs`](parser_observers/runs.qvr.md).
- Lambek, J. (1958). The mathematics of sentence structure. *The American Mathematical Monthly*, 65(3), 154–170. [doi:10.1080/00029890.1958.11989160](https://doi.org/10.1080/00029890.1958.11989160)
  Cited in [`parser_observers`](parser_observers.qvr.md).
- Nivre, J. (2008). Algorithms for deterministic incremental dependency parsing. *Computational Linguistics*, 34(4), 513–553. [doi:10.1162/coli.07-056-R1-07-027](https://doi.org/10.1162/coli.07-056-R1-07-027)
  Cited in [`parser_observers.runs`](parser_observers/runs.qvr.md).
- Stabler, E. (1997). Derivational minimalism. In C. Retoré (Ed.), *Logical aspects of computational linguistics* (Lecture Notes in Computer Science, Vol. 1328, pp. 68–95). Springer. [doi:10.1007/BFb0052152](https://doi.org/10.1007/BFb0052152)
  Cited in [`parser_observers`](parser_observers.qvr.md).
- Steedman, M. (2000). *The syntactic process*. MIT Press. [doi:10.7551/mitpress/6591.001.0001](https://doi.org/10.7551/mitpress/6591.001.0001)
  Cited in [`parser_observers`](parser_observers.qvr.md).
