---
title: Composing two measurements
description: An expression names each operation. The denotation passes the result of the first operation to the second.
---

This example shows what an expression records when one operation is applied twice. The example builds an atom named `increment` from a function that adds one, and composes the atom with itself. By the definition of the [denotation](../expressions.qvr.md#denotation), the composite passes the result of the first operation to the second, and so its value on 2 should be 4.

The test checks that value. It supports the claim for this one input.

```qvr
import state_measures.expressions as E

define increment(x : Int) : Int !{} =
    return x + 1

define twice() : Int !{} =
    let step : E.Expr[Int, Int] = E.Atom("increment", increment)
    let term : E.Expr[Int, Int] = E.Compose(step, step)
    E.run[Int, Int](term, 2)

test "two increments take two steps" =
    expect twice() == 4
```
