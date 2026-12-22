# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.0] - Unreleased

### Added

- [`state_measures.belief`](src/state_measures/belief.qvr.md) decomposes a belief update into exclusion and reweighting on a shared set of labeled alternatives. It also computes the Rényi divergence of a finite positive order and reports an unsupported posterior exactly when that divergence is infinite.

## [0.1.0] - 2026-12-14

- [`state_measures`](src/state_measures.qvr.md) defines measures on single parser states and on pairs of adjacent states, typed by a prefix or replay horizon, with operations that pair measures, difference a measure across a transition, and transport a measure along a change in the representation of states.
- [`state_measures.expressions`](src/state_measures/expressions.qvr.md) defines typed expressions that can be evaluated and whose named operations can be listed in evaluation order.
- [`state_measures.attachment`](src/state_measures/attachment.qvr.md) states that an attachment preference commutes with a renaming of the candidate sites, and checks the equation on a finite agenda.
- [`state_measures.weighted`](src/state_measures/weighted.qvr.md) defines parameterized observations, evaluates sum-product expressions over alternative analyses in a semiring, and constructs the expectation semiring from a weight algebra and a semimodule of features.
- [`state_measures.effects`](src/state_measures/effects.qvr.md) composes observations that request an analysis, distinguishing two observations that share one analysis from two that draw separate analyses.
- [`state_measures.expectations`](src/state_measures/expectations.qvr.md) divides the surprisal of a word into a formal score, the divergence of the posterior over a parser's outcomes from the prior, and a lexical score.
