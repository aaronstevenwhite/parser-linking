# Measures of parser states

A linking hypothesis in sentence processing relates a property of an
incremental parser to a behavioral or neural response at each word: the number
of dependencies left unresolved, the number of nodes built, the site at which
a phrase is attached, or the probability mass a word removes. Such hypotheses
are hard to compare when each is written against the internals of one parser.
`state_measures` gives [QVR](https://quivers.dev/reference/qvr/) a
parser-independent vocabulary for them. A *measure* is a function of one
parser state or of two adjacent states, typed by whether those states were
available at the prefix or were replayed from a completed analysis, and the
package provides the operations that the mathematics of measures supports:
composition, transport along a change of representation, aggregation over
alternative analyses, and expectation.

Each module is a [literate
program](https://quivers.dev/reference/qvr/literate-modules/) that states a
problem, defines the objects that address it, gives the code that realizes the
definitions, and tests the equations it states.

## Add to a QVR project

Install Quivers with the `layers` extra using Python 3.14 or later. Run
`qvr add` from the directory containing your project's `qvr.toml`.

```sh
python -m pip install 'quivers[layers]>=0.89'
qvr add @aaronstevenwhite.io/state_measures@0.1.0
```

See the [package guide](https://quivers.dev/reference/qvr/packages/) for
version constraints and lockfiles.

## What the package provides

| Module | Provides | Mathematical content |
|---|---|---|
| [`state_measures`](state_measures.qvr.md) | horizons, point and step views, measures; `point`, `combine`, `change`, `project`, `pullback` | a parser as a transition system; prefix and replay horizons as a constraint on what a measure may depend on; the forward difference $m(\sigma') - m(\sigma)$ and its telescoping sum; functoriality of views |
| [`state_measures.expressions`](state_measures/expressions.qvr.md) | typed expressions with `run` and `operations`; `identity`, `pair` | typing rules; a denotation $⟦t⟧ : A \to B$ and a record of operations defined by recursion on one term |
| [`state_measures.attachment`](state_measures/attachment.qvr.md) | a theory of site preferences, a view into a theory of ranked agendas, a finite model, sort-indexed expressions | equivariance $\pi \circ \rho = \varepsilon \circ \pi$ as a commuting square; involutions; the reduct of a model along a view |
| [`state_measures.weighted`](state_measures/weighted.qvr.md) | parameterized observations; sum-product expressions; `specialize`; the `expectation` algebra | semiring axioms; evaluation as a sum over analyses of products of weights; sum-product, max-product, and expectation semirings; $\mathbb{E}[x] = \bar{r} / Z$ |
| [`state_measures.effects`](state_measures/effects.qvr.md) | `sequence` and `map_result` for observations that request an analysis | shared and separate analyses as two joint distributions; $\mathbb{E}[f(Z) g(Z)] - \mathbb{E}[f(Z)] \mathbb{E}[g(Z')] = \mathrm{Cov}(f(Z), g(Z))$ |
| [`state_measures.expectations`](state_measures/expectations.qvr.md) | `decompose`, which divides a word's surprisal into formal and lexical scores | $s(w) = D(q \Vert p) + \mathbb{E}_q[s(w \mid Z)]$ for prior $p$ and posterior $q$ over a parser's outcomes |

## Defining a measure

Start from the [root module](state_measures.qvr.md), and decide first what
your measure reads. A level, such as the number of unresolved dependencies at a
word, reads a point view, which holds one state. An increment, such as the
change in that number across a word, reads a step view, which holds the states
on either side. `change` turns a real-valued level into the corresponding
increment.

Then record the horizon of the states. Wrap a state in `AtPrefix` if your
adapter computed it from the words read so far, and in `AtReplay` if it was
reconstructed from an analysis of the whole sentence. The horizon is part of a
measure's type, so a measure declared for one horizon cannot be applied to
states at the other, and the two states of a step view always share one.

Write the measure against the simplest state type that carries the
information it needs. If one parser stores a count of pending dependencies and
another stores the dependencies themselves, write the measure on the count and
use `pullback` with a function from the second parser's states to counts. The
root module shows that taking a difference commutes with this transport.

## Naming and inspecting a measure

To keep a record of what a measure is built from, write it as an
[expression](state_measures/expressions.qvr.md). An `Atom` pairs a name with
a function, `Compose` chains two expressions, and `Combine` applies two
expressions to one input. `run` evaluates an expression and `operations` lists
the names it evaluates, in order. An expression may return any QVR value, such
as a list of candidate antecedents, and is not limited to numbers.

The [attachment example](state_measures/attachment.qvr.md) works through a
measure whose value is an attachment site. It states, as an equation in a
[theory](https://quivers.dev/reference/qvr/theories/), that choosing a site
commutes with renaming the candidate sites, and checks the equation on a
finite model and on a pair of typed expressions.

## Aggregating over analyses

When a measure has parameters that an inference program should vary, such as
a cost per dependency, write it as a
[parameterized observation](state_measures/weighted.qvr.md), which takes the
parameters as part of its input.

When a prefix has several weighted analyses, represent them as a
[sum-product expression](state_measures/weighted.qvr.md#sum-product-expressions)
and evaluate it with `specialize` in a semiring of your choice. `real_weights`
gives the total weight of the analyses. The algebra built by `expectation`
gives that total together with the weighted total of a feature, whose ratio is
the feature's expected value.

When two measures are multiplied or otherwise combined under uncertainty about
the analysis, decide whether they read one analysis or two. The [effects
module](state_measures/effects.qvr.md) provides `map_result` for the first
case and `sequence` for the second, and shows that the two differ by a
covariance.

To separate the part of a word's surprisal that reflects a change in the
parser's expectations from the part that reflects the word itself, pass the
prior and posterior distributions over the parser's outcomes to
[`decompose`](state_measures/expectations.qvr.md).

## Run the tests

Each literate module explains its fixtures in a *Tests* section and states
which equation each test checks. The package is a member of a
[workspace](https://github.com/aaronstevenwhite/parser-linking/blob/main/README.md).
From the workspace root, the following command builds every member against
the workspace's pinned dependencies and runs their tests.

```sh
python .github/qvr-ci.py source
```

## References

The works cited across the modules are collected in
[REFERENCES.md](REFERENCES.md), each with the modules that cite it.

## License

[MIT](https://github.com/aaronstevenwhite/parser-linking/blob/main/LICENSE)
