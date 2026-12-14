# Changelog

## 0.1.0

- [`state_measures`](state_measures.qvr.md) defines measures on single parser
  states and on pairs of adjacent states, typed by a prefix or replay horizon,
  with operations that pair measures, difference a measure across a
  transition, and transport a measure along a change in the representation of
  states.
- [`state_measures.expressions`](state_measures/expressions.qvr.md) defines
  typed expressions that can be evaluated and whose named operations can be
  listed in evaluation order.
- [`state_measures.attachment`](state_measures/attachment.qvr.md) states that
  an attachment preference commutes with a renaming of the candidate sites,
  and checks the equation on a finite agenda.
- [`state_measures.weighted`](state_measures/weighted.qvr.md) defines
  parameterized observations, evaluates sum-product expressions over
  alternative analyses in a semiring, and constructs the expectation semiring
  from a weight algebra and a semimodule of features.
- [`state_measures.effects`](state_measures/effects.qvr.md) composes
  observations that request an analysis, distinguishing two observations that
  share one analysis from two that draw separate analyses.
- [`state_measures.expectations`](state_measures/expectations.qvr.md) divides
  the surprisal of a word into a formal score, the divergence of the posterior
  over a parser's outcomes from the prior, and a lexical score.
