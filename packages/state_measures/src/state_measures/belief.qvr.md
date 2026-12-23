---
title: "How a word changes a parser's beliefs"
description: "Divergence between a parser's beliefs before and after a word, split into excluded analyses and reweighting, with Rényi generalizations."
---

A parser that maintains several analyses of a sentence can change its beliefs at a word in two ways: the word may rule some analyses out, and it may make the remaining ones more or less likely relative to each other. This module measures the two separately.

## The size of a change

Let $p$ and $q$ be the probabilities of the same analyses before and after a word. The size of the change can be measured by the [Kullback–Leibler divergence](https://en.wikipedia.org/wiki/Kullback%E2%80%93Leibler_divergence)

$$D(q \,\|\, p) = \sum_{i:\, q_i > 0} q_i \log \frac{q_i}{p_i}.$$

[Levy (2008, §2.1, eq. 4)](https://doi.org/10.1016/j.cognition.2007.05.006) shows that if the word does nothing but rule out the analyses that are incompatible with it, then this divergence is the word's surprisal.

## Two parts of the change

Let $A$ be the analyses compatible with the word, so that $q_i = 0$ outside $A$, and let $p(A) = \sum_{i \in A} p_i$. Since $p(i \mid A) = p_i / p(A)$ for $i \in A$,

$$D(q \,\|\, p) = \underbrace{-\log p(A)}_{\text{exclusion}} + \underbrace{D\big(q \,\|\, p(\cdot \mid A)\big)}_{\text{reweighting}}.$$

The first part depends only on the probability of the analyses that the word rules out. The second is zero if and only if the probabilities of the others are unchanged relative to each other, which is the case that Levy considers. A parser that also uses the word's plausibility, or that keeps only some of its analyses, can have a positive second part.

`shift` returns both parts and their sum in a `Shift` record, and `exclusion` returns the first part alone. All are in nats, since the inputs are natural logarithms.

## What must be supplied

The weights before and after the word are given as natural logarithms and need not be normalized, with $-\infty$ for an analysis of probability zero. The set $A$ is a separate Boolean argument, since an analysis can be compatible with the word and nonetheless lose all of its probability.

Position $i$ must refer to the same analysis before and after the word. The functions cannot check this, and so an adapter has to ensure it if the parser renumbers its analyses.

Both functions return a `Result`, and four conditions produce a `Problem`. A weight that is $+\infty$ or not a number gives `InvalidWeights`. Weights that are all $-\infty$, before or after the word, give `EmptyBelief`.

An analysis with positive probability after the word must have had positive probability before it and must be in $A$. Otherwise, the divergence is infinite or the decomposition does not apply, and `shift` returns `UnsupportedPosterior`. `InvalidOrder` is returned only by `renyi`, below.

`exclusion` does not fail when $A$ contains no analysis with positive prior probability. In that case $p(A) = 0$ and it returns $+\infty$, the surprisal of an event of prior probability zero. `shift` rejects the same input, since any posterior with positive mass is then unsupported.

The code below declares the problems and the `Shift` record and defines the two functions.

```qvr
import std.data as D
import std.math as Math

export family Problem : Type deriving (Eq)
    constructor InvalidWeights : Problem
    constructor EmptyBelief : Problem
    constructor UnsupportedPosterior : Problem
    constructor InvalidOrder : Problem

export record Shift {exclusion : Real, reweighting : Real, total : Real}

define valid_weights[n : Nat](weights : Real[Fin n]) : Bool !{} =
    let inf <- Math.inf()
    return sum(select(weights < inf, 0.0, 1.0)) == 0.0

export define exclusion[n : Nat](before_weights : Real[Fin n], admits : Bool[Fin n]) : D.Result[Problem, Real] !{} =
    let valid <- valid_weights[n](before_weights)
    let inf <- Math.inf()
    let prior_mass = logsumexp(before_weights)
    let admitted_mass = logsumexp(select(admits, before_weights, -inf))
    if not valid then
        return D.Err(InvalidWeights)
    else
        if prior_mass == -inf then
            return D.Err(EmptyBelief)
        else
            return D.Ok(prior_mass - admitted_mass)

export define shift[n : Nat]( before_weights : Real[Fin n], posterior : Real[Fin n], admits : Bool[Fin n]) : D.Result[Problem, Shift] !{} =
    let before <- exclusion[n](before_weights, admits)
    let valid <- valid_weights[n](posterior)
    let inf <- Math.inf()
    let posterior_mass = logsumexp(posterior)
    let positive = posterior > -inf
    let admitted_prior = select(admits, before_weights, -inf)
    let missing = sum(select(positive, select(admitted_prior > -inf, 0.0, 1.0), 0.0))
    case before
        D.Err(problem) =>
            return D.Err(problem)
        D.Ok(lost) =>
            if not valid then
                return D.Err(InvalidWeights)
            else
                if posterior_mass == -inf then
                    return D.Err(EmptyBelief)
                else
                    if missing > 0.0 then
                        return D.Err(UnsupportedPosterior)
                    else
                        let q = posterior - posterior_mass
                        let p = admitted_prior - logsumexp(admitted_prior)
                        let relative = select(positive, q, 0.0) - select(positive, p, 0.0)
                        let change = sum(exp(q) * relative)
                        return D.Ok({exclusion = lost, reweighting = change, total = lost + change})
```

## Rényi divergence

The [Rényi divergence](https://en.wikipedia.org/wiki/R%C3%A9nyi_entropy#R%C3%A9nyi_divergence) of order $\alpha > 0$, $\alpha \neq 1$, generalizes the measure above ([van Erven & Harremoës, 2014, Definition 2](https://doi.org/10.1109/TIT.2014.2320500)),

$$D_\alpha(q \,\|\, p) = \frac{1}{\alpha - 1} \log \sum_{i:\, q_i > 0} q_i^{\alpha}\, p_i^{1 - \alpha},$$

with $D_1 = D$ as the limit ([van Erven & Harremoës, 2014, Theorem 5](https://doi.org/10.1109/TIT.2014.2320500)). It does not decrease as $\alpha$ increases ([Theorem 3](https://doi.org/10.1109/TIT.2014.2320500)), and larger orders give more weight to analyses whose probability has risen by a larger factor.

`renyi` computes $D_\alpha$ in nats from unnormalized log weights. It returns `InvalidOrder` unless the order is finite and positive, and at order 1 it returns the total of `shift`.

At the other orders it checks the weights as `shift` does and returns `UnsupportedPosterior` exactly when $D_\alpha$ is infinite by Definition 2. For $\alpha > 1$ this is the case whenever an analysis with positive posterior probability has prior probability zero. For $\alpha < 1$ it is the case only when no analysis has positive probability both before and after, and the sum otherwise runs over the analyses that are positive under both.

## Tests

Let three analyses have probabilities $0.5$, $0.3$, and $0.2$, and let a word rule out the third. If the other two keep their relative probabilities, the change is $-\log 0.8$, all of it exclusion. If the first analysis receives all of the probability, reweighting adds $\log(0.8/0.5) = \log 1.6$, for a total of $\log 2$.

The divergence of order 2 of $(1/2, 1/2)$ from $(1/4, 3/4)$ is $\log(1 + 1/3) = \log(4/3)$.

The first two tests check these values to within $10^{-12}$ in 64-bit arithmetic. The third checks two of the failures: a posterior with mass on an analysis of prior probability zero gives `UnsupportedPosterior`, and a posterior with no mass gives `EmptyBelief`.

The remaining seven tests check the failures and the other orders. The fourth requires `exclusion` to return $+\infty$ for an admitted set without prior mass and `shift` to refuse the same input. The fifth requires `InvalidWeights` for a weight of $+\infty$ or NaN before or after, and the sixth requires `InvalidOrder` for the orders $0$, $-1$, $+\infty$ and NaN.

The seventh checks orders below one: $\log 2$ at order $1/2$ on partially overlapping supports, $-\tfrac{4}{3} \log(2^{-1.25} + 2^{-1.75})$ at order $1/4$, and `UnsupportedPosterior` for disjoint supports at order $1/2$ and for an unsupported posterior at order 2. The eighth checks $\tfrac{1}{2} \log(44/9)$ at order 3 and the Kullback–Leibler divergence at order 1 on unnormalized weights. The ninth checks a large finite order: at order $200$ the divergence of $(1/2, 1/2)$ from $(1/4, 3/4)$ is $\tfrac{198}{199} \log 2$ to within the tolerance of the test. The tenth checks that the weights are validated below order one as they are in `shift`.

The expected values of the second, seventh, and eighth tests are closed forms. The host check `checks/test_renyi_reference.py` compares each with a direct computation of Definition 2 to within $10^{-15}$, and it requires the same computation to be infinite in the two cases for which `renyi` returns `UnsupportedPosterior`.

Two properties then check Theorem 3 and nonnegativity in 64-bit arithmetic on generated inputs. Each draws three prior log weights, three posterior log weights, and a Boolean mask that sets the second and third posterior weights to $-\infty$ where it is false, so that the first analysis always keeps its mass. An order is $10^{-6} + |r|$ for a generated rational $r$, and so the orders are drawn from the positive line and fall below, at, and above one.

The first property draws a second order as the first plus $|s|$ for a further generated rational $s$ and requires that the divergence at the lower order not exceed the divergence at the higher one. The second requires the divergence at one drawn order to be nonnegative.

Both properties allow a tolerance, `rounding`, that bounds the rounding error of one divergence. The bound is a multiple of the unit roundoff that grows with the magnitude of the log weights and with the larger of the order and one, and that is divided by $|\alpha - 1|$ away from order 1. The properties thus support the two claims, up to that bound, for the weights and orders that the generator draws.

The code below defines `renyi`, the tests, and the properties.

```qvr
export define renyi[n : Nat](order : Real, before_weights : Real[Fin n], posterior : Real[Fin n]) : D.Result[Problem, Real] !{} =
    let finite <- Math.finite(order)
    if not finite || order <= 0.0 then
        return D.Err(InvalidOrder)
    else
        let inf <- Math.inf()
        if order == 1.0 then
            let comparison <- shift[n](before_weights, posterior, before_weights > -inf)
            case comparison
                D.Err(problem) =>
                    return D.Err(problem)
                D.Ok(value) =>
                    return D.Ok(value.total)
        else
            let before_valid <- valid_weights[n](before_weights)
            let after_valid <- valid_weights[n](posterior)
            let prior_mass = logsumexp(before_weights)
            let posterior_mass = logsumexp(posterior)
            let positive = posterior > -inf
            let supported = before_weights > -inf
            let unsupported = sum(select(positive, select(supported, 0.0, 1.0), 0.0))
            let shared = sum(select(positive, select(supported, 1.0, 0.0), 0.0))
            if not before_valid then
                return D.Err(InvalidWeights)
            else
                if prior_mass == -inf then
                    return D.Err(EmptyBelief)
                else
                    if not after_valid then
                        return D.Err(InvalidWeights)
                    else
                        if posterior_mass == -inf then
                            return D.Err(EmptyBelief)
                        else
                            if shared == 0.0 || (order > 1.0 && unsupported > 0.0) then
                                return D.Err(UnsupportedPosterior)
                            else
                                let q = select(positive, posterior - posterior_mass, 0.0)
                                let p = select(supported, before_weights - prior_mass, 0.0)
                                let terms = select(positive, select(supported, order * q + (1.0 - order) * p, -inf), -inf)
                                return D.Ok(logsumexp(terms) / (order - 1.0))

define near(x : Real, y : Real) : Bool !{} =
    return abs(x - y) < 1e-12

define conditional() : Bool !{} =
    let inf <- Math.inf()
    let comparison <- shift[3](log([0.5, 0.3, 0.2]), [log(0.5), log(0.3), -inf], [true, true, false])
    case comparison
        D.Ok(value) =>
            let a <- near(value.exclusion, -log(0.8))
            let b <- near(value.reweighting, 0.0)
            let c <- near(value.total, -log(0.8))
            return a && b && c
        D.Err(_) =>
            return false

define redistribution() : Bool !{} =
    let inf <- Math.inf()
    let result <- shift[3](log([0.5, 0.3, 0.2]), [0.0, -inf, -inf], [true, true, false])
    let order_two <- renyi[2](2.0, log([0.25, 0.75]), log([0.5, 0.5]))
    case (result, order_two)
        (D.Ok(change), D.Ok(divergence)) =>
            let a <- near(change.reweighting, log(1.6))
            let b <- near(change.total, log(2.0))
            let c <- near(divergence, log(4.0 / 3.0))
            return a && b && c
        _ =>
            return false

define bad_support() : Bool !{} =
    let inf <- Math.inf()
    let bad <- shift[2]([0.0, -inf], [-inf, 0.0], [true, true])
    let empty <- shift[2]([0.0, -inf], [-inf, -inf], [true, true])
    case (bad, empty)
        (D.Err(UnsupportedPosterior), D.Err(EmptyBelief)) =>
            return true
        _ =>
            return false

test "conditioning reduces the belief shift to exclusion" [numbers=float64] =
    expect conditional()

test "redistribution contributes KL and order two gives Renyi divergence" [numbers=float64] =
    expect redistribution()

test "a comparison checks both support and nonempty mass" [numbers=float64] =
    expect bad_support()

define excluded_event() : Bool !{} =
    let inf <- Math.inf()
    let unreachable <- exclusion[2]([0.0, -inf], [false, true])
    let refused <- shift[2]([0.0, -inf], [-inf, 0.0], [false, true])
    case (unreachable, refused)
        (D.Ok(value), D.Err(UnsupportedPosterior)) =>
            return value == inf
        _ =>
            return false

test "an admitted set without prior mass has infinite surprisal" [numbers=float64] =
    expect excluded_event()

define invalid_weights() : Bool !{} =
    let inf <- Math.inf()
    let nan <- Math.nan()
    let infinite_before <- shift[1]([inf], [0.0], [true])
    let undefined_before <- exclusion[1]([nan], [true])
    let infinite_after <- shift[1]([0.0], [inf], [true])
    let undefined_after <- shift[1]([0.0], [nan], [true])
    case (infinite_before, undefined_before, infinite_after, undefined_after)
        (D.Err(InvalidWeights), D.Err(InvalidWeights), D.Err(InvalidWeights), D.Err(InvalidWeights)) =>
            return true
        _ =>
            return false

test "a weight of plus infinity or not a number is invalid before and after" [numbers=float64] =
    expect invalid_weights()

define invalid_orders() : Bool !{} =
    let inf <- Math.inf()
    let nan <- Math.nan()
    let zero <- renyi[1](0.0, [0.0], [0.0])
    let negative <- renyi[1](-1.0, [0.0], [0.0])
    let infinite <- renyi[1](inf, [0.0], [0.0])
    let undefined <- renyi[1](nan, [0.0], [0.0])
    case (zero, negative, infinite, undefined)
        (D.Err(InvalidOrder), D.Err(InvalidOrder), D.Err(InvalidOrder), D.Err(InvalidOrder)) =>
            return true
        _ =>
            return false

test "an order that is not finite and positive is invalid" [numbers=float64] =
    expect invalid_orders()

define orders_below_one() : Bool !{} =
    let inf <- Math.inf()
    let overlap <- renyi[2](0.5, [0.0, -inf], log([0.5, 0.5]))
    let partial <- renyi[4](0.25, [log(2.0), 0.0, -inf, 0.0], [0.0, -inf, 0.0, log(2.0)])
    let disjoint <- renyi[2](0.5, [0.0, -inf], [-inf, 0.0])
    let unsupported <- renyi[2](2.0, [0.0, -inf], log([0.5, 0.5]))
    let a = exp(-1.25 * log(2.0))
    let b = exp(-1.75 * log(2.0))
    case (overlap, partial, disjoint, unsupported)
        (D.Ok(half), D.Ok(quarter), D.Err(UnsupportedPosterior), D.Err(UnsupportedPosterior)) =>
            let x <- near(half, log(2.0))
            let y <- near(quarter, log(a + b) / (0.25 - 1.0))
            return x && y
        _ =>
            return false

test "below order one only disjoint supports make the divergence infinite" [numbers=float64] =
    expect orders_below_one()

define orders_above_one() : Bool !{} =
    let inf <- Math.inf()
    let three <- renyi[3](3.0, [log(2.0), 0.0, 0.0], [0.0, log(2.0), -inf])
    let one <- renyi[3](1.0, [log(2.0), 0.0, 0.0], [0.0, log(2.0), -inf])
    let kl = (1.0 / 3.0) * log((1.0 / 3.0) / 0.5) + (2.0 / 3.0) * log((2.0 / 3.0) / 0.25)
    case (three, one)
        (D.Ok(cubic), D.Ok(limit)) =>
            let x <- near(cubic, 0.5 * log(44.0 / 9.0))
            let y <- near(limit, kl)
            return x && y
        _ =>
            return false

test "order three and order one agree with their definitions on unnormalized weights" [numbers=float64] =
    expect orders_above_one()

# At order 200 the divergence of (1/2, 1/2) from (1/4, 3/4) is
# (198/199) log 2 + log(1 + 3^-199) / 199, and the second term is below the
# rounding of the first.
define large_order() : Bool !{} =
    let divergence <- renyi[2](200.0, log([0.25, 0.75]), log([0.5, 0.5]))
    case divergence
        D.Ok(value) =>
            near(value, (198.0 / 199.0) * log(2.0))
        D.Err(_) =>
            return false

test "a large finite order is defined and agrees with its closed form" [numbers=float64] =
    expect large_order()

define renyi_problems() : Bool !{} =
    let inf <- Math.inf()
    let nan <- Math.nan()
    let invalid_before <- renyi[2](0.5, [nan, 0.0], [0.0, 0.0])
    let empty_before <- renyi[2](0.5, [-inf, -inf], [0.0, 0.0])
    let invalid_after <- renyi[2](0.5, [0.0, 0.0], [inf, 0.0])
    let empty_after <- renyi[2](0.5, [0.0, 0.0], [-inf, -inf])
    case (invalid_before, empty_before, invalid_after, empty_after)
        (D.Err(InvalidWeights), D.Err(EmptyBelief), D.Err(InvalidWeights), D.Err(EmptyBelief)) =>
            return true
        _ =>
            return false

test "below order one the weights are checked as in a shift" [numbers=float64] =
    expect renyi_problems()

# The rounding bound of one divergence: each log weight is shifted by its
# log-sum-exp and multiplied by at most max(order, 1), the log-sum-exp of n
# such terms rounds each by a few units in the last place, and the division by
# |order - 1| (or the KL sum at order one) scales that error by 1 / |order - 1|.
define rounding(order : Real, before_weights : Real[Fin 3], posterior : Real[Fin 3]) : Real !{} =
    let epsilon = 2.220446049250313e-16
    let magnitude = 2.0 * (1.0 + max(abs(before_weights)) + max(abs(select(posterior > -1.0e308, posterior, 0.0))))
    let gap = select(order == 1.0, 1.0, abs(order - 1.0))
    return 16.0 * 3.0 * epsilon * max([order, 1.0]) * magnitude / gap

define kept(admitted : Bool[Fin 3], posterior : Real[Fin 3]) : Real[Fin 3] !{} =
    let inf <- Math.inf()
    let mask = [true, admitted[1], admitted[2]]
    return select(mask, posterior, -inf)

define monotone(low : Real, high : Real, before_weights : Real[Fin 3], admitted : Bool[Fin 3], weights : Real[Fin 3]) : Bool !{} =
    let posterior <- kept(admitted, weights)
    let first <- renyi[3](low, before_weights, posterior)
    let second <- renyi[3](high, before_weights, posterior)
    let slack_low <- rounding(low, before_weights, posterior)
    let slack_high <- rounding(high, before_weights, posterior)
    case (first, second)
        (D.Ok(smaller), D.Ok(larger)) =>
            return low >= high || smaller <= larger + slack_low + slack_high
        (D.Err(_), _) =>
            return false
        (_, D.Err(_)) =>
            return false

define nonnegative(order : Real, before_weights : Real[Fin 3], admitted : Bool[Fin 3], weights : Real[Fin 3]) : Bool !{} =
    let posterior <- kept(admitted, weights)
    let divergence <- renyi[3](order, before_weights, posterior)
    let slack <- rounding(order, before_weights, posterior)
    case divergence
        D.Ok(value) =>
            return value >= 0.0 - slack
        D.Err(_) =>
            return false

# A positive order from a generated rational: its magnitude, moved off zero.
# Generated rationals have every denominator up to the size, so the orders
# fall below, at and above one and grow with the size.
define positive_order(r : Real) : Real !{} =
    return 0.000001 + abs(r)

define monotone_orders(a : Real, b : Real, before_weights : Real[Fin 3], admitted : Bool[Fin 3], weights : Real[Fin 3]) : Bool !{} =
    let low <- positive_order(a)
    monotone(low, low + abs(b), before_weights, admitted, weights)

define nonnegative_order(r : Real, before_weights : Real[Fin 3], admitted : Bool[Fin 3], weights : Real[Fin 3]) : Bool !{} =
    let order <- positive_order(r)
    nonnegative(order, before_weights, admitted, weights)

property "the divergence does not decrease as the order increases" [numbers=float64] forall (a : Real, b : Real, before_weights : Real[Fin 3], admitted : Bool[Fin 3], weights : Real[Fin 3]) =
    expect monotone_orders(a, b, before_weights, admitted, weights)

property "the divergence is nonnegative at every order" [numbers=float64] forall (r : Real, before_weights : Real[Fin 3], admitted : Bool[Fin 3], weights : Real[Fin 3]) =
    expect nonnegative_order(r, before_weights, admitted, weights)
```

## References

- Levy, R. (2008). Expectation-based syntactic comprehension. *Cognition*, 106(3), 1126–1177. [doi:10.1016/j.cognition.2007.05.006](https://doi.org/10.1016/j.cognition.2007.05.006)
- van Erven, T., & Harremoës, P. (2014). Rényi divergence and Kullback–Leibler divergence. *IEEE Transactions on Information Theory*, 60(7), 3797–3820. [doi:10.1109/TIT.2014.2320500](https://doi.org/10.1109/TIT.2014.2320500)
