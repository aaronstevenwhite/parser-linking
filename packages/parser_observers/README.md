# Parser observations

To relate a parser to a reading time or a sampled signal, we need more than
the value of a measure at each word. We also need to know which occurrence in
the input triggered the computation and how much of the input the parser had
consumed when the value became available, since a predictor that depends on
later words cannot be attributed to an earlier one. `parser_observers`
provides the two kinds of observation that keep this information for
[QVR](https://quivers.dev/reference/qvr/): reports of parser transitions
indexed by the length of the prefix consumed, and observations of completed
proofs that are marked as having used the full input.

Each module is a [literate
program](https://quivers.dev/reference/qvr/literate-modules/): it states a
problem, defines the objects that address it, and gives the code that
realizes the definitions, with tests that check both what the code accepts
and what it rejects.

## Add to a QVR project

Install Quivers with the `layers` extra using Python 3.14 or later. Run
`qvr add` from the directory containing your project's `qvr.toml`.

```sh
python -m pip install 'quivers[layers]>=0.89'
qvr add @aaronstevenwhite.io/parser_observers@0.1.0
```

Quivers resolves the package through its default atproto index. See the
[package guide](https://quivers.dev/reference/qvr/packages/) for version
constraints and lockfiles. The package depends on
[`grammar`](https://github.com/quivers-dev/grammar/blob/main/README.md) for
derivation trees and on
[`state_measures`](https://github.com/aaronstevenwhite/parser-linking/blob/main/packages/state_measures/README.md)
for views, horizons, and expressions.

## What the package provides

| Module | Provides | Mathematical content |
|---|---|---|
| [`parser_observers`](parser_observers.qvr.md) | replay views of derivation trees; the shape of a proof | erasure of labels as a homomorphism $\mathrm{erase} : \mathcal{T}_L \to \mathrm{Shape}$ that preserves daughter order; invariance under relabeling; the proofs that erasure identifies |
| [`parser_observers.runs`](parser_observers/runs.qvr.md) | inputs, reports indexed by horizon, and a scan over an input | parsing as a fold $s_t = \delta(s_{t-1}, w_t)$; the report $r_t = (o_t, t, f(\theta, (s_{t-1}, s_t)))$; causality of prefix reports |

## Observing a parser at each prefix

Use [`parser_observers.runs`](parser_observers/runs.qvr.md) when the measure
is defined on the parser's state as the input arrives. An adapter for a
parser supplies three things: the initial state, a step that consumes one
input, and an observation of the states on either side of that step. Each
input is paired with an occurrence identifier that names its position in the
stimulus.

`scan` folds the step over the input and returns one `PrefixReport` for each
input, which carries the occurrence, the number of inputs consumed, and the
observed value. The module shows that a report depends only on the prefix
that its availability index names, and it says what this property leaves for
the adapter to guarantee. The
[prefix recognition example](https://github.com/aaronstevenwhite/parser-linking/blob/main/examples/proof_ports/proof_ports/mg.qvr.md)
writes such an adapter for the Minimalist Grammar recognizer in
[`mg.recognizer`](https://github.com/quivers-dev/mg/blob/main/mg/recognizer.qvr.md).

## Observing a completed proof

Use the root module, [`parser_observers`](parser_observers.qvr.md), when the
measure is defined on an analysis of the full input. `replay` wraps a
derivation tree as a view at the replay horizon, and so the type of every
measure computed from it records that the measure was not available at a
prefix.

`shape` erases the lexical occurrences and inference labels of such a tree
and keeps the ordered tree of inference steps. Since the result does not
mention the labels of any formalism, the shapes of proofs from different
grammars can be compared. The
[proof examples](https://github.com/aaronstevenwhite/parser-linking/blob/main/examples/proof_ports/proof_ports.qvr.md)
obtain replay views from checked proofs in
[`mg`](https://github.com/quivers-dev/mg/blob/main/mg/derivations.qvr.md),
[`ccg`](https://github.com/quivers-dev/ccg/blob/main/ccg/proof.qvr.md), and
[`tlg`](https://github.com/quivers-dev/tlg/blob/main/tlg/proof.qvr.md), and
the root module says which differences between those proofs the shape
retains.

## Passing reports to a response model

A report's occurrence and availability are the two fields that
[`timecourse`](https://github.com/aaronstevenwhite/parser-linking/blob/main/packages/timecourse/README.md)
needs to place its value on a recording clock: the occurrence selects the
time at which the word was presented, and the availability determines whether
the value may be used at a given evidence cut.

## Run the tests

The members of the workspace depend on one another, and so the tests run from
the workspace root, where
[`.github/qvr-ci.py`](https://github.com/aaronstevenwhite/parser-linking/blob/main/.github/qvr-ci.py)
resolves each member against the workspace's pinned dependencies.

```sh
python .github/qvr-ci.py source
```

The *Tests* section of each module says which property each test checks.

## References

The works cited across the modules are collected in
[REFERENCES.md](REFERENCES.md), each with the modules that cite it.
