---
title: Observing the shape of a lexical derivation
description: The shape measurement reports a leaf for a lexical tip, independent of its label and token location.
---

This example computes the shape of a derivation with no inference steps. The example builds a tree that consists of one lexical tip, labeled `"word"` and located at token 0, wraps it as a replay view, and runs the `shape` expression on it. By the definition of the [erasure](../../parser_observers.qvr.md#erasing-labels), a tip erases to a leaf whatever its label and location.

The test checks that the observed shape equals `Leaf` for this one tree.

```qvr
import grammar.derivation as G
import state_measures.expressions as E
import parser_observers as P

define tip_shape() : Bool !{} =
    let tree : G.Tree[String] = G.Tip("word", G.AtToken(0))
    let replay <- P.replay[String](tree)
    let measure <- P.shape[String]()
    let observed <- E.run[P.ReplayView[String], P.Shape](measure, replay)
    P.Shape.eq(observed, P.Leaf)

test "a lexical tip contributes one leaf" =
    expect tip_shape()
```
