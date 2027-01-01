# Parser observations

An incremental parser builds the structure of a sentence one word at a time,
and its operations can be used to predict how long people take to read each word
or how their brains respond to it. A prediction of this kind is sound only if
it uses what the parser had computed when the response occurred: a quantity
that depends on later words cannot explain the response to an earlier one.

`parser_observers` runs a parser in
[QVR](https://quivers.dev/reference/qvr/) and records each observation together
with the amount of input consumed at the time. A parser
can be observed after each word, or in continuous time, with operations that
take time and a task that reacts to them. A completed derivation can also be
observed, in which case the type of the result records that the whole input
was used. The quantities themselves are defined with
[`state_measures`](../state_measures/README.md), and any parser that can be
written as a state and a transition function can be used.

Each module is a [literate
program](https://quivers.dev/reference/qvr/literate-modules/), with tests
that check both accepted and rejected cases.

## Getting started

Use Quivers 0.100 or later with its `layers` extra. From a checkout, set the `parser_observers` dependency of a local project to the path of this package, with `grammars/grammar` and `state_measures` resolvable, and run `qvr lock`. The registry name of the package is `@aaronstevenwhite.io/parser_linking/parser_observers`. Then import `parser_observers` in a QVR module.

The [first worked example](src/parser_observers/examples/lexical_shape.qvr.md) is a runnable QVR test that observes the shape of a one-node derivation.

For a registry installation, install Quivers with the `layers` extra using Python 3.14 or later and run
`qvr add` from the directory containing the project's `qvr.toml`, as in the
following commands.

```sh
python -m pip install 'quivers[layers]>=0.100'
qvr add @aaronstevenwhite.io/parser_linking/parser_observers@0.2.0
```

Quivers resolves the package from the records of its publisher. See the
[package guide](https://quivers.dev/reference/qvr/packages/) for version
constraints and lockfiles. The package depends on
[`grammars/grammar`](https://github.com/quivers-dev/grammars/blob/v0.1.0/packages/grammar/README.md) for
derivation trees and on
[`state_measures`](../state_measures/README.md)
for views, horizons, and expressions.

## Interface

The principal abstractions are the report, which pairs an observed value with its occurrence and the number of inputs consumed, the timed run, which holds a parser state, a task state, and a queue of events, and the shape of a completed proof. A client supplies the initial state and transition function of a parser, the observation, and, for a timed run, the flow between events and the task's response to actions.

All exported functions are pure. `start`, `offer`, and `query` in `parser_observers.timed` return a `Result` whose failures are an invalid time and, for `query`, an exhausted event limit. `offer_all` and `apply_commands` in `parser_observers.events` return a `Result` that fails on an invalid time, and the other functions are total.

The type checker establishes that a prefix report or a timed reading is not used where a replayed one is required, and that the client's functions have no effects. It does not establish that an adapter's initial state and inputs are free of later input, which remains the client's responsibility.

The following table lists the public modules, what each provides, and the mathematics it states.

| Module | Provides | Mathematical content |
|---|---|---|
| [`parser_observers`](src/parser_observers.qvr.md) | replay views of derivation trees; the shape of a proof | erasure of labels as a homomorphism $\mathrm{erase} : \mathcal{T}_L \to \mathrm{Shape}$ that preserves daughter order; invariance under relabeling; the proofs that erasure identifies |
| [`parser_observers.runs`](src/parser_observers/runs.qvr.md) | inputs, reports indexed by horizon, and a scan over an input | parsing as a fold $s_t = \delta(s_{t-1}, w_t)$; the report $r_t = (o_t, t, f(\theta, (s_{t-1}, s_t)))$; causality of prefix reports |
| [`parser_observers.events`](src/parser_observers/events.qvr.md) | events, timer commands, arrivals, and the queue of pending events of a timed run | a queue ordered by time and then by entry, in which a timer set again under its name replaces the earlier one |
| [`parser_observers.timed`](src/parser_observers/timed.qvr.md) | runs in continuous time, with timers, actions, and a task that responds to them | discrete events between which the readout uses the flow $\phi_{t-a}(s_a)$ from the most recent event at $a$ |

Use [`parser_observers.runs`](src/parser_observers/runs.qvr.md) when the measure
is defined on the parser's state as the input arrives. An adapter for a
parser defines an initial state, a step that consumes one input, and an
observation of the states on either side of that step. Each input is paired
with an occurrence identifier that gives its position in the stimulus.

`scan` folds the step over the input and returns one `PrefixReport` for each
input, which contains the occurrence, the number of inputs consumed, and the
observed value. A report depends only on the prefix that its availability
index gives. The module states this property and what it leaves for the
adapter to guarantee. The
[prefix recognition example](https://github.com/aaronstevenwhite/parser-linking/blob/v0.2.0/examples/proof_ports/src/proof_ports/mg.qvr.md)
writes such an adapter for the Minimalist Grammar recognizer in
[`mg.recognizer`](https://github.com/quivers-dev/grammars/blob/v0.1.0/packages/mg/src/mg/recognizer.qvr.md).

Use [`parser_observers.timed`](src/parser_observers/timed.qvr.md) when operations
take time or when the reader's actions determine what is shown next. The parser
can set timers and issue actions, the task can respond with new input, and a
query reads the parser's state at a given time. Each reading uses the state at
the latest event and the time elapsed since it. The
[comparison of two grammars](https://github.com/aaronstevenwhite/parser-linking/blob/v0.2.0/examples/proof_ports/src/proof_ports/timed.qvr.md)
runs a Minimalist and a type-logical parser in the same task.

Use the root module, [`parser_observers`](src/parser_observers.qvr.md), when the
measure is defined on an analysis of the full input. `replay` wraps a
derivation tree as a view at the replay horizon, and so the type of every
measure computed from it records that the measure was not available at a
prefix.

`shape` erases the lexical occurrences and inference labels of such a tree
and keeps the ordered tree of inference steps. Since the result does not
mention the labels of any formalism, the shapes of proofs from different
grammars can be compared. The
[proof examples](https://github.com/aaronstevenwhite/parser-linking/blob/v0.2.0/examples/proof_ports/src/proof_ports.qvr.md)
obtain replay views from checked proofs in
[`grammars/mg`](https://github.com/quivers-dev/grammars/blob/v0.1.0/packages/mg/src/mg/derivations.qvr.md),
[`grammars/ccg`](https://github.com/quivers-dev/grammars/blob/v0.1.0/packages/ccg/src/ccg/proof.qvr.md), and
[`grammars/tlg`](https://github.com/quivers-dev/grammars/blob/v0.1.0/packages/tlg/src/tlg/proof.qvr.md), and
the root module says which differences between those proofs the shape
retains.

A report's occurrence and availability are the two fields that
[`timeseries/timecourse`](https://github.com/quivers-dev/timeseries/blob/v0.1.0/packages/timecourse/README.md)
needs to place its value on a recording clock: the occurrence selects the
time at which the word was presented, and the availability determines whether
the value may be used at a given evidence cut.

Each module lists the works it cites, and the root module collects them under
[Package references](src/parser_observers.qvr.md#package-references), each
with the modules that cite it.

## Examples

- [Observing the shape of a lexical derivation](src/parser_observers/examples/lexical_shape.qvr.md) asks what shape a derivation with no inference steps has. The shape of a single lexical tip should be a leaf, whatever its label and token location.

## Checks

Run `qvr ci source` at the workspace root to stage the pinned dependencies and run the workspace source checks, which include every `test` in this package. With a lockfile in this package directory, `qvr test --no-cache src` runs the package's literate tests alone.

The *Tests* section of each module says which statement each test checks. A `test` establishes its statement for the fixture it evaluates, and a `property` checks its statement on generated inputs: reports of generated prefixes and continuations in `parser_observers.runs`, shapes of trees read from generated lists in the root module, and readings of three models on generated arrivals in `parser_observers.timed`. The tests of `parser_observers.timed` compare times and states exactly in 64-bit arithmetic, on values that are sums of dyadic fractions.

## Versions

The manifest identifies version 0.2.0, which requires Quivers 0.100 or later, `grammars/grammar` 0.4.0, and `state_measures` 0.2.0. Workspace release 0.2.0 publishes `parser_observers` at 0.2.0 under `aaronstevenwhite.io`, and `qvr add @aaronstevenwhite.io/parser_linking/parser_observers` adds it to a project. See the [changelog](CHANGELOG.md) for changes and migration notes.

## License

The package is released under the MIT License, copyright Aaron Steven White. See [LICENSE](LICENSE). It contains no separately licensed material.
