# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.0] - 2027-01-01

### Added

- [`state_measures.belief`](src/state_measures/belief.qvr.md) decomposes a belief update into exclusion and reweighting on a shared set of labeled alternatives. It also computes the Rényi divergence of a finite positive order and reports an unsupported posterior exactly when that divergence is infinite.
- [`state_measures.weighted`](src/state_measures/weighted.qvr.md) exports `Inside` and `Moments`, which evaluate a sum-product expression in the inside semiring and in the expectation semiring over the reals.
- [`state_measures.weighted`](src/state_measures/weighted.qvr.md) derives the fold of `SumProduct`, so that a client can interpret a sum-product term with `SumProduct.fold` by giving one function for each constructor. `specialize` is this fold at a weight algebra.
- [`state_measures.expressions`](src/state_measures/expressions.qvr.md) derives the fold of `Expr`, and `operations` is that fold at the type of lists of names.
- [`state_measures.weighted_checks`](src/state_measures/weighted_checks.qvr.md) tests `state_measures.weighted` on three fixed terms and by a property that compares `specialize` with a sum over the enumerated analyses of generated terms. It has no exports.

### Changed

- **Breaking.** In [`state_measures.weighted`](src/state_measures/weighted.qvr.md), a weight algebra was a value of the record type `Algebra[K]` whose laws the caller had to ensure. It is a module ascribed to the signature `WeightAlgebra`, whose eight equations for a commutative semiring Quivers tests at every such module. `specialize` took the algebra as its first argument, as in `specialize(real_weights(), image, term)`. It is a member of the functor `Evaluation(A : WeightAlgebra)` and takes the image and the term, as in `Inside.specialize(image, term)`. A client with its own algebra ascribes a module to `WeightAlgebra` and applies `Evaluation` to it.
- **Breaking.** In the same module, `Semimodule[K, V]` was a record type and `expectation(weights, features)` a function that returned an `Algebra[K * V]`. `Semimodule` is a signature that holds its weights as a nested module `Scalars : WeightAlgebra` and states the semimodule laws as equations, and `Expectation(F : Semimodule)` is a functor whose result is ascribed to `WeightAlgebra`. The functions `real_weights` and `scalar_features` are replaced by the modules `RealWeights` and `ScalarFeatures`, and `RealExpectation` is `Expectation(ScalarFeatures)`. A client that built `expectation(real_weights(), scalar_features())` uses `RealExpectation`, or `Moments.specialize` to evaluate a term in it.

## [0.1.0] - 2026-12-14

### Added

- [`state_measures`](src/state_measures.qvr.md) defines measures on single parser states and on pairs of adjacent states, typed by a prefix or replay horizon, with operations that pair measures, difference a measure across a transition, and transport a measure along a change in the representation of states.
- [`state_measures.expressions`](src/state_measures/expressions.qvr.md) defines typed expressions that can be evaluated and whose named operations can be listed in evaluation order.
- [`state_measures.attachment`](src/state_measures/attachment.qvr.md) states that an attachment preference commutes with a renaming of the candidate sites, and checks the equation on a finite agenda.
- [`state_measures.weighted`](src/state_measures/weighted.qvr.md) defines parameterized observations, evaluates sum-product expressions over alternative analyses in a semiring, and constructs the expectation semiring from a weight algebra and a semimodule of features.
- [`state_measures.effects`](src/state_measures/effects.qvr.md) composes observations that request an analysis, distinguishing two observations that share one analysis from two that draw separate analyses.
- [`state_measures.expectations`](src/state_measures/expectations.qvr.md) divides the surprisal of a word into a formal score, the divergence of the posterior over a parser's outcomes from the prior, and a lexical score.
