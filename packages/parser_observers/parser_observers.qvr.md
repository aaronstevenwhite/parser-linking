# Observing the branching structure of a proof

Erasing node labels and input locations from a projected proof leaves an ordered tree of its inferences, preserving leaf formation, branch formation, and child order. Relabeling lexical items preserves the result, while contracting a unary inference generally changes it. Thus the same observation applies to proofs with and without surface positions on their leaves.

```qvr
import grammar.derivation as V
import std.data as D
import state_measures as M
import state_measures.expressions as E

export family ReplayView[L : Type] : Type = M.View[V.Tree[L], M.Replay](M.Point)

export define replay[L : Type](tree : V.Tree[L]) : ReplayView[L] !{} =
    return M.At(M.AtReplay(tree))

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
