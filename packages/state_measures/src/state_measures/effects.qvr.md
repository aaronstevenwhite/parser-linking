---
title: "Observations that share or draw an analysis"
description: "Combinators over open effect rows that let two observations share one requested analysis or each request their own."
---

Two measures read at the same word need not read the same analysis. Suppose that the two are the number of unresolved dependencies and the depth of the parser's
stack, and that a predictor is their product. Each measure is a function of
the analysis the parser holds, and when that analysis is uncertain, the
predictor's value depends on a matter that neither measure settles alone:
whether the two read one analysis or each draws its own. In the first case the
two values covary, since both reflect one underlying choice, while in the
second they are independent.

This module makes the distinction a property of how observations are
composed. An observation may *request* an analysis while it runs, as an
[algebraic effect](https://ncatlab.org/nlab/show/algebraic+effect) in the
sense of [Plotkin and Pretnar
(2013)](https://doi.org/10.2168/LMCS-9%284:23%292013), and a
[handler](https://quivers.dev/reference/qvr/effects-and-handlers/) decides how
each request is answered. The module exports two combinators, one that reuses
the result of a request and one that allows a further request. Its tests
define two handlers, one that averages over the answers and one that replays a
recorded sequence of answers, under each of which the two combinators yield
different values.

## Shared and separate analyses

Let $Z$ be an analysis drawn from a distribution $\mu$ on a finite set, and
let $f$ and $g$ be two real-valued measures on analyses. We describe the pair
$(f(Z), g(Z))$ as reading a *shared* analysis and the pair $(f(Z), g(Z'))$,
where $Z'$ is a second draw from $\mu$ independent of $Z$, as reading
*separate* analyses. The two pairs have the same
[marginal distributions](https://en.wikipedia.org/wiki/Marginal_distribution)
and different joint distributions:

$$
P_{\mathrm{shared}}(a, b) = \mu\lbrace z : f(z) = a,\ g(z) = b \rbrace, \qquad P_{\mathrm{separate}}(a, b) = \mu\lbrace z : f(z) = a \rbrace \cdot \mu\lbrace z : g(z) = b \rbrace. \tag{1}
$$

That is, the shared law is the image of $\mu$ under $z \mapsto (f(z), g(z))$,
and the separate law is the
[product](https://en.wikipedia.org/wiki/Product_measure) of the two marginals.
The expected value of the product of the two measures differs accordingly,
and the difference is their
[covariance](https://en.wikipedia.org/wiki/Covariance) under $\mu$:

$$
\mathbb{E}[f(Z) g(Z)] - \mathbb{E}[f(Z)] \mathbb{E}[g(Z')] = \mathrm{Cov}\bigl(f(Z), g(Z)\bigr). \tag{2}
$$

When $f = g$, the left side compares a second moment with a squared mean, and
the difference is the variance of $f(Z)$. An interaction between two measures
thus has a different expectation under the two readings whenever the measures
are correlated across analyses, and a model that states the interaction must
say which reading it intends.

## Requests and their composition

In the code, an observation from $A$ to $B$ is a computation of type
`A -> B !{| rho}`. The
[effect row](https://quivers.dev/reference/qvr/effects-and-handlers/) after
the `!` lists the requests the computation may make, and the row variable
`rho` leaves that list open, so that the same combinator applies whichever
effects are in play. Whether two observations share an analysis is then a
matter of how many requests the composite makes.

`sequence` passes the result of a first observation to a second, and both may
make requests in the row `rho`:

$$
\mathrm{sequence}(f, g)(x) = \bigl(y \leftarrow f(x);\ g(y)\bigr). \tag{3}
$$

This is composition in the [Kleisli
category](https://ncatlab.org/nlab/show/Kleisli+category) of the computations
with effects `rho`. If $f$ and $g$ each request an analysis, the composite
makes two requests, and the two observations read separate analyses.

`map_result` applies a pure function $p$ to the result of an
observation:

$$
\mathrm{map\text{-}result}(f, p)(x) = \bigl(y \leftarrow f(x);\ \mathrm{return}\ p(y)\bigr). \tag{4}
$$

The type of $p$ has the empty row `!{}`, and so the type checker establishes
that $p$ makes no request. Whatever $p$ computes, it computes from the one
analysis that $f$ obtained, however many times it uses that analysis.

`map_result` is the special case of `sequence` in which the second computation
makes no request, and its type records that restriction where the type of
`sequence` does not. The following block defines the two combinators.

```qvr
export define sequence[A : Type, M : Type, B : Type](
    first : A -> M !{| rho}, second : M -> B !{| rho}, input : A,
) : B !{| rho} =
    let result <- first(input)
    second(result)

export define map_result[A : Type, M : Type, B : Type](
    observe : A -> M !{| rho}, project : M -> B !{}, input : A,
) : B !{| rho} =
    let result <- observe(input)
    project(result)
```

## Tests

The tests declare an effect `Branch` with one operation, `select`, which
returns a real number standing for the analysis. The observation `selected`
makes one request. Two functions consume its result: `square`, which is
pure and multiplies the result by itself, and `product_with_fresh`, which
makes a second request and multiplies the two results. In the notation of the
first section, both compute a product of two reads with $f$ and $g$ the
identity, the first reading a shared analysis and the second separate ones.

Two handlers interpret the request. In (5) and (6), $k$ is the
[continuation](https://en.wikipedia.org/wiki/Continuation) of a request, that
is, the rest of the computation as a function of the answer, and
$\mathcal{H}$ is the handler applied to a computation.

The handler `marginal` treats `select` as a fair draw from $\lbrace 0, 1 \rbrace$.
It resumes the continuation once with each answer and averages the two
results:

$$
\mathcal{H}_{\mathrm{marginal}}(\mathrm{return}\ v) = v, \qquad \mathcal{H}_{\mathrm{marginal}}(\mathrm{select};\ k) = \tfrac{1}{2} \mathcal{H}_{\mathrm{marginal}}(k(0)) + \tfrac{1}{2} \mathcal{H}_{\mathrm{marginal}}(k(1)). \tag{5}
$$

Since the handler is reinstalled around each resumption, a second request
inside $k$ is averaged in the same way, independently of the first. The
handled value of a computation is thus its expected value when every request
is an independent draw of $Z$ from the
[Bernoulli distribution](https://en.wikipedia.org/wiki/Bernoulli_distribution)
with parameter $\tfrac{1}{2}$.

The handler `replay` is deterministic and has two parameters, an answer for
the next request and an answer for every request after it:

$$
\mathcal{H}_{\mathrm{replay}(a, b)}(\mathrm{return}\ v) = v, \qquad \mathcal{H}_{\mathrm{replay}(a, b)}(\mathrm{select};\ k) = \mathcal{H}_{\mathrm{replay}(b, b)}(k(a)). \tag{6}
$$

Successive requests under $\mathrm{replay}(a, b)$ are thus answered
$a, b, b, \ldots$, as they would be if the answers were read back from a
record.

### Replay

Under $\mathrm{replay}(1, 0)$, the first request is answered $1$ and the
second $0$. The composite built with `map_result` makes one request and
squares its answer, giving $1 \cdot 1 = 1$. The composite built with
`sequence` makes two requests and multiplies their answers, giving
$1 \cdot 0 = 0$.

The test thus detects whether a combinator repeats the
request: a `map_result` that requested again would return $0$, and a
`sequence` that reused the first answer would return $1$. The following block
declares the effect and the two handlers, defines the fixtures, and states
the test.

```qvr
effect Branch
    select : Unit -> Real

instance analysis : Branch

handler marginal for Branch : Real -> Real [coverage=total, forwards=none, implementation=authored]
    return result =>
        return result
    select resumes omega =>
        let zero <- resume(0.0)
        let one <- resume(1.0)
        return 0.5 * zero + 0.5 * one

handler replay for Branch : Real -> Real with (first : Real, next : Real) [coverage=total, forwards=none, implementation=authored]
    return result =>
        return result
    select resumes 1 =>
        resume(first) with (next, next)

define selected(input : Unit) : Real !{analysis} =
    perform analysis.select()

define square(x : Real) : Real !{} =
    return x * x

define product_with_fresh(x : Real) : Real !{analysis} =
    let y <- perform analysis.select()
    return x * y

define replay_shared() : Real !{} =
    handle analysis with replay(1.0, 0.0) in
        map_result[Unit, Real, Real](selected, square, unit)

define replay_fresh() : Real !{} =
    handle analysis with replay(1.0, 0.0) in
        sequence[Unit, Real, Real](selected, product_with_fresh, unit)

test "open-row composition preserves one or two requests in replay" =
    expect replay_shared() == 1.0 exactly
    expect replay_fresh() == 0.0 exactly
```

### Marginalization

Under `marginal`, the two composites compute the two sides of (2) with
$f = g$ the identity. Reading a shared analysis gives the second moment,

$$
\mathbb{E}[Z \cdot Z] = \tfrac{1}{2} \cdot 0^2 + \tfrac{1}{2} \cdot 1^2 = \tfrac{1}{2}, \tag{7}
$$

and reading separate analyses gives the product of the means,

$$
\mathbb{E}[Z \cdot Z'] = \mathbb{E}[Z] \cdot \mathbb{E}[Z'] = \tfrac{1}{2} \cdot \tfrac{1}{2} = \tfrac{1}{4}. \tag{8}
$$

The difference, $\tfrac{1}{4}$, is the variance of $Z$, as (2) requires.

The marginalization tests bind the requests directly and do not call
`sequence` or `map_result`. The clause for `select` in `marginal` has
[grade](https://quivers.dev/reference/qvr/effects-and-handlers/) `omega`,
since it resumes its continuation twice, and QVR resumes a continuation more
than once only if every value pending in it can be duplicated. The
continuations inside the two combinators hold a function argument, which
cannot be duplicated, while the continuations in these tests hold only real
numbers.

The combinators are thus tested under `replay`, whose clause has
grade `1`, and the arithmetic of (7) and (8) is tested here on computations
with the same sequence of requests that the combinators would produce. The
following block states the two marginalization tests.

```qvr
define marginal_shared() : Real !{} =
    handle analysis with marginal in
        let x <- selected(unit)
        square(x)

define marginal_fresh() : Real !{} =
    handle analysis with marginal in
        let x <- selected(unit)
        product_with_fresh(x)

test "one shared analysis gives a second moment" =
    expect marginal_shared() == 0.5 exactly

test "two fresh analyses give the product of the means" =
    expect marginal_fresh() == 0.25 exactly
```

The `marginal` handler averages over two equally likely answers. For a finite
collection of weighted analyses listed in advance, the [expectation
semiring](weighted.qvr.md#the-expectation-semiring) computes the corresponding
average of a single measure, and the [expectations
module](expectations.qvr.md) compares the distribution over a parser's
outcomes before a word with the distribution after it.

## References

- Plotkin, G. D., & Pretnar, M. (2013). Handling algebraic effects. *Logical Methods in Computer Science*, 9(4), Article 23. [doi:10.2168/LMCS-9(4:23)2013](https://doi.org/10.2168/LMCS-9%284:23%292013)
