# Measures of parser states

Theories of sentence processing relate how hard a word is to understand to
something that a parser does at that word: how many dependencies it leaves
incomplete, how many nodes it builds, where it attaches a phrase, or how much
the word changes the probabilities of the possible analyses. Such a quantity is
usually computed by code written for one parser, which makes it hard to compute
the same quantity from another parser, or to tell whether two studies measured
the same thing.

`state_measures` provides a common way to define these quantities in
[QVR](https://quivers.dev/reference/qvr/). A *measure* is a function of a
parser's state at a word, or of its states before and after the word. Its type
records whether those states were computed from the words read so far or
reconstructed from an analysis of the whole sentence, so that a measure of the
second kind cannot be applied where one of the first kind is required. Measures
can be combined, applied to a different parser through a map between the states
of the two, and averaged over the analyses of an ambiguous sentence.

## Getting started

Use Quivers 0.100 or later with its `layers` extra. From a checkout, set the `state_measures` dependency of a local project to the path of this package and run `qvr lock`. The registry name of the package is `@aaronstevenwhite.io/parser_linking/state_measures`. Then import `state_measures` in a QVR module.

The [first worked example](src/state_measures/examples/composed_measure.qvr.md) is a runnable QVR test that composes one named operation with itself.

For a registry installation, install Quivers with the `layers` extra using Python 3.14 or later and run
`qvr add` from the directory containing the project's `qvr.toml`, as in the
following commands.

```sh
python -m pip install 'quivers[layers]>=0.100'
qvr add @aaronstevenwhite.io/parser_linking/state_measures@0.2.0
```

See the [package guide](https://quivers.dev/reference/qvr/packages/) for
version constraints and lockfiles.

## Interface

The principal abstractions are the view, which holds one parser state or two adjacent ones at a prefix or replay horizon, and the measure, which is a pure function on views. A client chooses the state type, the horizon of each state, the semiring in which alternatives are aggregated, and the outcome variable for a decomposition of surprisal.

The type checker enforces agreement of horizons and the absence of effects in a measure. Quivers tests the laws of a commutative semiring at every module ascribed to the signature `WeightAlgebra` and refuses a module at which one fails. The correspondence between an adapter's states and a parser's run is the client's responsibility.

The following table lists the public modules, what each provides, and the mathematics it states.

| Module | Provides | Mathematical content |
|---|---|---|
| [`state_measures`](src/state_measures.qvr.md) | horizons, point and step views, measures; `point`, `combine`, `change`, `project`, `pullback` | a parser as a transition system; prefix and replay horizons as a constraint on what a measure may depend on; the forward difference $m(\sigma') - m(\sigma)$ and its telescoping sum; functoriality of views |
| [`state_measures.expressions`](src/state_measures/expressions.qvr.md) | typed expressions with `run` and `operations`; `identity`, `pair` | typing rules; a denotation $⟦t⟧ : A \to B$ and a record of operations defined by recursion on one term |
| [`state_measures.attachment`](src/state_measures/attachment.qvr.md) | a theory of site preferences, a view into a theory of ranked agendas, a finite model, a two-sorted syntax of terms with its folds | equivariance $\pi \circ \rho = \varepsilon \circ \pi$ as a commuting square; involutions; the reduct of a model along a view |
| [`state_measures.weighted`](src/state_measures/weighted.qvr.md), tested in [`state_measures.weighted_checks`](src/state_measures/weighted_checks.qvr.md) | parameterized observations; sum-product expressions; signatures `WeightAlgebra` and `Semimodule`; functors `Evaluation` (with `specialize`) and `Expectation`; instances `Inside` and `Moments` | semiring axioms; evaluation as a sum over analyses of products of weights; sum-product, max-product, and expectation semirings; $\mathbb{E}[x] = \bar{r} / Z$ |
| [`state_measures.effects`](src/state_measures/effects.qvr.md) | `sequence` and `map_result` for observations that request an analysis | shared and separate analyses as two joint distributions; $\mathbb{E}[f(Z) g(Z)] - \mathbb{E}[f(Z)] \mathbb{E}[g(Z')] = \mathrm{Cov}(f(Z), g(Z))$ |
| [`state_measures.expectations`](src/state_measures/expectations.qvr.md) | `decompose`, which divides a word's surprisal into formal and lexical scores | $s(w) = D(q \Vert p) + \mathbb{E}_q[s(w \mid Z)]$ for prior $p$ and posterior $q$ over a parser's outcomes |
| [`state_measures.belief`](src/state_measures/belief.qvr.md) | `shift`, `exclusion`, `renyi`, which measure how a word changes the probabilities of analyses | $D(q \Vert p) = -\log p(A) + D(q \Vert p(\cdot \mid A))$ for the analyses $A$ compatible with the word |

Most operations are total. The functions of `state_measures.belief` return a `Result` whose failures are invalid weights, an empty belief, a posterior outside the support of the prior, and an invalid order.

To define a measure, start from the [root module](src/state_measures.qvr.md), and decide first what
the measure reads. A level, such as the number of unresolved dependencies at a
word, reads a point view, which holds one state. An increment, such as the
change in that number across a word, reads a step view, which holds the states
on either side. `change` turns a real-valued level into the corresponding
increment.

Then record the horizon of the states. Wrap a state in `AtPrefix` if the
adapter computed it from the words read so far, and in `AtReplay` if it was
reconstructed from an analysis of the whole sentence. The horizon is part of a
measure's type, so a measure declared for one horizon cannot be applied to
states at the other, and the two states of a step view always share one.

Write the measure against the simplest state type that contains the
information it needs. If one parser stores a count of pending dependencies and
another stores the dependencies themselves, write the measure on the count and
use `pullback` with a function from the second parser's states to counts. The
root module shows that taking a difference commutes with this transport.

To keep a record of what a measure is built from, write it as an
[expression](src/state_measures/expressions.qvr.md). An `Atom` pairs a name with
a function, `Compose` chains two expressions, and `Combine` applies two
expressions to one input. `run` evaluates an expression and `operations` lists
the names it evaluates, in order. An expression may return any QVR value, such
as a list of candidate antecedents.

The [attachment module](src/state_measures/attachment.qvr.md) works through a
measure whose value is an attachment site. It states, as an equation in a
[theory](https://quivers.dev/reference/qvr/theories/), that choosing a site
commutes with renaming the candidate sites, and checks the equation
exhaustively on a finite model and on generated terms of a two-sorted syntax.

When a measure has parameters that an inference program should vary, such as
a cost per dependency, write it as a
[parameterized observation](src/state_measures/weighted.qvr.md), which takes the
parameters as part of its input.

When a prefix has several weighted analyses, represent them as a
[sum-product expression](src/state_measures/weighted.qvr.md#sum-product-expressions)
and evaluate it with `specialize` in a semiring. `specialize` is a member of
the functor `Evaluation`, which takes the semiring as a module ascribed to
`WeightAlgebra`.

`Inside`, the instance
at `RealWeights`, gives the total weight of the analyses. `Moments`, the
instance at `RealExpectation`, gives that total together with the weighted
total of a feature, whose ratio is the feature's expected value. The functor
`Expectation` builds such a semiring from a `Semimodule`.

When two measures are multiplied or otherwise combined under uncertainty about
the analysis, decide whether they read one analysis or two. The [effects
module](src/state_measures/effects.qvr.md) provides `map_result` for the first
case and `sequence` for the second, and shows that the two differ by a
covariance.

To separate the part of a word's surprisal that reflects a change in the
parser's expectations from the part that reflects the word itself, pass the
prior and posterior distributions over the parser's outcomes to
[`decompose`](src/state_measures/expectations.qvr.md). To separate the
analyses that a word excludes from the reweighting of those that remain, pass
the weights before and after the word to
[`shift`](src/state_measures/belief.qvr.md).

Each module lists the works it cites, and the root module collects them under
[Package references](src/state_measures.qvr.md#package-references), each with
the modules that cite it.

## Examples

- [Composing two measurements](src/state_measures/examples/composed_measure.qvr.md) asks what an expression computes when one named operation is applied twice. The composite of two increments should take 2 to 4.

## Checks

Run `qvr ci source` at the workspace root to stage the pinned dependencies and run the workspace source checks, which include every `test` in this package and the Python check in its `checks/` directory. With a lockfile in this package directory, `qvr test --no-cache src` runs the package's literate tests alone, and `python -m pytest -q checks` runs the Python check alone. That check compares the closed forms used by the Rényi tests with a direct computation of Definition 2 of [van Erven and Harremoës (2014)](https://doi.org/10.1109/TIT.2014.2320500) to within $10^{-15}$.

`qvr test` does not check a declared `model`. From this package directory, `qvr check --no-cache --root src src/state_measures/attachment.qvr.md` checks the equations of the finite model in `state_measures.attachment` exhaustively, and the workspace's source job runs the same check.

The *Tests* section of each literate module defines its fixtures and states which equation each test or property checks. A test establishes its equation for the fixture it evaluates, and a property supports its equation for the inputs that its generator draws. The tests of `state_measures.belief` compare real values to within $10^{-12}$ in 64-bit arithmetic, and all other numerical tests compare exactly on values that floating-point arithmetic represents without error.

## Versions

The manifest identifies version 0.2.0, which requires Quivers 0.100 or later. Workspace release 0.2.0 publishes `state_measures` at 0.2.0 under `aaronstevenwhite.io`, and `qvr add @aaronstevenwhite.io/parser_linking/state_measures` adds it to a project. See the [changelog](CHANGELOG.md) for changes and migration notes.

## License

The package is released under the MIT License, copyright Aaron Steven White. See [LICENSE](LICENSE). It contains no separately licensed material.
