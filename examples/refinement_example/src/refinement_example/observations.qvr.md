---
title: "Three comparisons of models"
description: "Hand-checkable instances of averaging, lost information under acquisition, and joint observation, each showing when an experiment separates two parser hypotheses."
---

An experiment can separate two hypotheses about a parser only if its recordings have different distributions under the two. The [page on observational equivalence](equivalence.qvr.md) states conditions for five kinds of comparison, and this module gives a numerical instance of three of them, each small enough to check by hand. Each instance has one test, which checks the stated numbers and no more general claim.

## Averaging

Suppose that the next word has probability $1/4$ in one history and $3/4$ in another, and that the two histories are equally frequent. The average probability is $1/2$, and expected surprisal exceeds the surprisal of the average probability by

$$\tfrac12 \big({-\log \tfrac14} - \log \tfrac34\big) + \log \tfrac12 = \tfrac12 \log \tfrac43.$$

`before_averaging` computes this difference with the natural logarithm and checks that it is positive and within $10^{-12}$ of $\tfrac12 \log \tfrac43$.

## Loss of information

Unit activity at the first or the second of two times, convolved with the kernel $(1, 1)$, gives the signals $(1, 1, 0)$ and $(0, 1, 1)$. A scanner that samples only the second point cannot distinguish them, while one that samples the first can. `acquired` checks that the two signals are equal at the second point and unequal at the first.

## Joint observation

Let both reading and comprehension have two outcomes. If the two always agree, the joint probabilities are $1/2$ on the diagonal and zero elsewhere, and if they are independent, every combination has probability $1/4$. In both cases, each outcome of reading and each outcome of comprehension has probability $1/2$.

`paired_responses` writes each joint distribution as a matrix with one axis for each response. It checks that the sums over the last axis agree between the two matrices, that the sums over the first axis agree, and that the probability of the second outcome of both responses differs. A sum that names no axis reduces the last one ([Quivers, *Axes, order statistics, and compaction*, "Axis arguments"](https://github.com/quivers-dev/quivers/blob/5779580e843978c196310c2edd26d91f0152b86e/docs/reference/qvr/axes-and-order-statistics.md#axis-arguments)). The following block states the three tests.

```qvr
define surprisal(probability : Real) : Real !{} =
    return -log(probability)

define before_averaging() : Bool !{} =
    let p = 0.25
    let q = 0.75
    let coarse <- surprisal((p + q) / 2.0)
    let first <- surprisal(p)
    let second <- surprisal(q)
    let difference = (first + second) / 2.0 - coarse
    return difference > 0.0 && abs(difference - 0.5 * log(4.0 / 3.0)) < 1e-12

test "equal mean prediction can give different expected surprisal" [numbers=float64] =
    expect before_averaging()

define acquired() : Bool !{} =
    let kernel = [1.0, 1.0]
    let early = convolve([1.0, 0.0], kernel, mode="full")
    let late = convolve([0.0, 1.0], kernel, mode="full")
    return early[1] == late[1] && early[0] != late[0]

test "acquisition can erase a drive difference that another sample retains" [numbers=float64] =
    expect acquired()

define paired_responses() : Bool !{} =
    let shared_reanalysis = [[0.5, 0.0], [0.0, 0.5]]
    let independent = [[0.25, 0.25], [0.25, 0.25]]
    let reading_matches = sum(abs(sum(shared_reanalysis) - sum(independent))) == 0.0
    let answers_match = sum(abs(sum(shared_reanalysis, axis=0) - sum(independent, axis=0))) == 0.0
    return reading_matches && answers_match && shared_reanalysis[1, 1] != independent[1, 1]

test "paired responses distinguish models with the same timing and accuracy marginals" [numbers=float64] =
    expect paired_responses()
```
