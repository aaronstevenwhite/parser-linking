---
title: "Formal belief update and lexical surprisal"
description: "Decomposes a word's surprisal into a formal divergence over parser outcomes and a lexical expected surprisal given the outcome."
---

The [surprisal](https://en.wikipedia.org/wiki/Information_content) of a word is
among the most widely used predictors of processing difficulty
([Hale, 2001, §4](https://doi.org/10.3115/1073336.1073357);
[Levy, 2008, §2](https://doi.org/10.1016/j.cognition.2007.05.006)), but a
single number does not say why a word is improbable. A word may be improbable because
it forces an improbable analysis, as *fell* does in *the horse raced past the
barn fell*, or because it is a rare word in an expected position, as
*aardvark* is after *the*.

The two can be separated with a parser, which
licenses a set of outcomes at each word, such as the word's syntactic category
or the parser action it triggers, and the observed word changes the
distribution over those outcomes.

This module divides the surprisal of a word into two scores, which we label
*formal* and *lexical* after the fields of the record that `decompose`
returns. The formal score measures how far the word moves the distribution
over outcomes, and the lexical score measures how unexpected the word remains
once the outcome is known. For inputs derived from one joint distribution, the
two scores are nonnegative and sum to the surprisal.

[Roark et al. (2009, §3.2, eqs. 8 and 9)](https://doi.org/10.3115/1699510.1699553)
pursue a similar aim by dividing the steps of a top-down derivation into
syntactic and lexical ones, which yields a syntactic and a lexical surprisal
that also sum to the total. The division here is stated for any
outcome variable that has a joint distribution with the word, and so it does
not depend on the parsing strategy.

## The decomposition

Let $W$ be the next word and $Z$ the outcome, with a joint distribution $P$
given the preceding context. For the observed word $w$, write

$$
s(w) = -\log P(w), \qquad p(z) = P(z), \qquad q(z) = P(z \mid w), \qquad s(w \mid z) = -\log P(w \mid z) \tag{1}
$$

for the surprisal of the word, the prior and posterior distributions over
outcomes, and the surprisal of the word given an outcome. By [Bayes'
theorem](https://en.wikipedia.org/wiki/Bayes%27_theorem),
$q(z) = P(w \mid z) p(z) / P(w)$, and taking logarithms gives, for every $z$
with $q(z) > 0$,

$$
\log q(z) - \log p(z) = s(w) - s(w \mid z). \tag{2}
$$

The left side of (2) is the contribution of the outcome $z$ to the update:
it is positive when the word makes $z$ more probable. Averaging both sides
under the posterior and rearranging yields the decomposition:

$$
s(w) = \underbrace{\sum_{z : q(z) > 0} q(z) \bigl(\log q(z) - \log p(z)\bigr)}_{\text{formal}} \ + \ \underbrace{\sum_{z : q(z) > 0} q(z)\ s(w \mid z)}_{\text{lexical}}. \tag{3}
$$

The formal score is the [Kullback–Leibler
divergence](https://en.wikipedia.org/wiki/Kullback%E2%80%93Leibler_divergence)
$D(q \Vert p)$ of the posterior from the prior, and the lexical score is the
posterior expectation of the word's conditional surprisal. Both are
nonnegative, the first by [Gibbs'
inequality](https://en.wikipedia.org/wiki/Gibbs%27_inequality) and the second because
$P(w \mid z) \le 1$, and so each lies between zero and $s(w)$.

Three limiting cases indicate what the two scores track. First, if the word
determines the outcome, so that $q$ puts all its mass on one outcome $z^\ast$,
then (3) reduces to the chain rule $s(w) = s(z^\ast) + s(w \mid z^\ast)$: the
formal score is the surprisal of the outcome and the lexical score is the
surprisal of the word within it.

Second, if the outcome determines the word,
as it does when outcomes are complete analyses of the prefix, then
$s(w \mid z) = 0$ wherever $q(z) > 0$, the lexical score vanishes, and (3)
is the identity between surprisal and the divergence over analyses shown by
[Levy (2008, §2.1, eq. 4)](https://doi.org/10.1016/j.cognition.2007.05.006).
Third, if the word carries no information about the outcome, then $q = p$,
the formal score vanishes, and all of the surprisal is lexical.

The coarser the outcomes, the more of the surprisal is assigned to the word,
and so the two scores are always relative to a choice of outcome variable.

## What the code computes

`decompose` takes the surprisal $s(w)$ and three arrays indexed by a finite
set of $n$ outcomes: the posterior probabilities $q_i$, the prior log
probabilities $\log p_i$, and the posterior log probabilities $\log q_i$. It
returns

$$
\mathrm{formal} = \sum_{i=1}^{n} q_i \bigl(\log q_i - \log p_i\bigr), \qquad \mathrm{lexical} = \sum_{i=1}^{n} q_i \bigl(s(w) - (\log q_i - \log p_i)\bigr). \tag{4}
$$

The lexical score in (4) is computed from the left side of (2), without the
conditional probabilities $P(w \mid z)$, and it equals the lexical term of (3)
whenever the inputs satisfy (2). Whatever the inputs,

$$
\mathrm{formal} + \mathrm{lexical} = s(w) \sum_{i=1}^{n} q_i, \tag{5}
$$

and so the two scores sum to the surprisal exactly when the posterior sums to
one. Two properties in the tests below check (5) on generated inputs, with
three outcomes and with one.

The function checks neither (2) nor the normalization of the posterior, and
it reports no failure. The caller
is thus responsible for passing a normalized posterior and for computing the
prior and the posterior from one joint distribution, with the same projection
from analyses to outcomes in both.

Three conventions make (4) agree with (3).

1. The index covers the support of the posterior, since the sums in (3) range
   over the outcomes with $q(z) > 0$. An outcome that the word excludes
   contributes nothing to either sum and has no finite posterior log
   probability, and so it is left out of the arrays.
2. The prior is not renormalized. The prior log probabilities are those of
   the original distribution over all outcomes, including the ones the word
   excludes, and so the $p_i$ may sum to less than one. Renormalizing the
   prior over the $n$ indexed outcomes would subtract $-\log \sum_i p_i$ from
   the formal score. That quantity is the part of the update that consists in
   excluding outcomes, and in the first limiting case above it is all of the
   update.
3. Nothing in (4) fixes the base of the logarithm, and so the caller chooses
   the unit. The scores are in nats if the three logarithmic inputs are, and in bits if
   they are.

The code below declares the record of scores and defines `decompose`, which is
total and pure.

```qvr
export record ExpectationScores {formal : Real, lexical : Real}

export define decompose[n : Nat](
    word : Real,
    posterior : Real[Fin n],
    log_prior : Real[Fin n],
    log_posterior : Real[Fin n],
) : ExpectationScores !{} =
    let ratio = log_posterior - log_prior
    let formal = sum(posterior * ratio)
    let lexical = sum(posterior * (word - ratio))
    return {formal = formal, lexical = lexical}
```

## Tests

The three tests take outcomes to be syntactic categories, and each checks (4)
on one set of inputs. The two properties that follow them draw the surprisal
and the three arrays without constraint, for three outcomes and for one, and
require the sum of the two scores to equal $s(w) \sum_i q_i$ exactly, which
is (5). They do not constrain the inputs to satisfy (2), and so they support
(5) and say nothing about the agreement of (4) with (3).

The first is the first limiting case. The observed word has one possible
category, whose prior log probability is $-1$, and the word's surprisal is
$3$. The formal score is the category's surprisal, $1$, and the lexical score
is the remainder, $2$, the surprisal of the word within its category. The
prior mass on the other categories does not appear in the arrays, in keeping
with the second convention.

The second is the third limiting case. Two categories each have probability
$\tfrac{1}{2}$ before and after the word, with logarithms in nats, and so the
formal score is zero and the whole surprisal, $4$, is lexical.

The third is a case in which the update both excludes categories and reweights
the ones that remain. Working in bits, two categories have prior probabilities
$\tfrac{1}{4}$ and $\tfrac{1}{16}$, with the remaining $\tfrac{11}{16}$ on
categories the word excludes, and the word has probability $\tfrac{1}{16}$, a
surprisal of $4$ bits. If the word has probability $\tfrac{1}{8}$ in the first
category and $\tfrac{1}{2}$ in the second, the posterior is
$(\tfrac{1}{2}, \tfrac{1}{2})$.

By (4), the formal score is
$\tfrac{1}{2}(-1 + 2) + \tfrac{1}{2}(-1 + 4) = 2$ bits. The lexical score is
$4 - 2 = 2$ bits, which agrees with the lexical term of (3),
$\tfrac{1}{2} \cdot 3 + \tfrac{1}{2} \cdot 1 = 2$. The following block states
the three tests and the two properties.

```qvr
define deterministic() : Real * Real !{} =
    let result <- decompose(3.0, [1.0], [-1.0], [0.0])
    return (result.formal, result.lexical)

define unchanged() : Real * Real !{} =
    let result <- decompose(4.0, [0.5, 0.5], [-0.6931471805599453, -0.6931471805599453], [-0.6931471805599453, -0.6931471805599453])
    return (result.formal, result.lexical)

define reweighted() : Real * Real !{} =
    let result <- decompose(4.0, [0.5, 0.5], [-2.0, -4.0], [-1.0, -1.0])
    return (result.formal, result.lexical)

test "the category and lexical scores add to word surprisal" =
    expect deterministic() == (1.0, 2.0) exactly

test "an unchanged formal distribution assigns all surprisal to the word" =
    expect unchanged() == (0.0, 4.0) exactly

test "excluded prior mass and reweighting both count toward the formal score" =
    expect reweighted() == (2.0, 2.0) exactly

define residual[n : Nat](word : Real, posterior : Real[Fin n], log_prior : Real[Fin n], log_posterior : Real[Fin n]) : Real !{} =
    let result <- decompose[n](word, posterior, log_prior, log_posterior)
    return result.formal + result.lexical - word * sum(posterior)

property "the two scores sum to the surprisal times the posterior mass over three outcomes" forall (word : Real, posterior : Real[Fin 3], log_prior : Real[Fin 3], log_posterior : Real[Fin 3]) =
    expect residual[3](word, posterior, log_prior, log_posterior) == 0.0 exactly

property "the two scores sum to the surprisal times the posterior mass over one outcome" forall (word : Real, posterior : Real[Fin 1], log_prior : Real[Fin 1], log_posterior : Real[Fin 1]) =
    expect residual[1](word, posterior, log_prior, log_posterior) == 0.0 exactly
```

The posterior in (1) is a distribution over the alternatives that a
[sum-product expression](weighted.qvr.md#sum-product-expressions) lists, once
they are projected to outcomes, and the formal score is one instance of an
expectation under that distribution. The module makes no use of where the two
distributions come from, and so the
[horizon](../state_measures.qvr.md#horizons) of the parser states behind them
is for the caller to record.

## References

- Hale, J. (2001). A probabilistic Earley parser as a psycholinguistic model. *Second Meeting of the North American Chapter of the Association for Computational Linguistics*, 1–8. [doi:10.3115/1073336.1073357](https://doi.org/10.3115/1073336.1073357)
- Levy, R. (2008). Expectation-based syntactic comprehension. *Cognition*, 106(3), 1126–1177. [doi:10.1016/j.cognition.2007.05.006](https://doi.org/10.1016/j.cognition.2007.05.006)
- Roark, B., Bachrach, A., Cardenas, C., & Pallier, C. (2009). Deriving lexical and syntactic expectation-based measures for psycholinguistic modeling via incremental top-down parsing. *Proceedings of the 2009 Conference on Empirical Methods in Natural Language Processing*, 324–333. [doi:10.3115/1699510.1699553](https://doi.org/10.3115/1699510.1699553)
