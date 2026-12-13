# Measures of parser states

Two parsers may differ in how they represent pending dependencies. One may
store their count, and another may store the dependencies themselves. A measure
that reads the count can use either representation once the second parser's
adapter projects the dependencies to their count.

## Add to a QVR project

Install Quivers with the `layers` extra using Python 3.14 or later. Run
`qvr add` from the directory containing your project's `qvr.toml`.

```sh
python -m pip install 'quivers[layers]>=0.88'
qvr add @aaronstevenwhite.io/state_measures@0.1.0
```

## Defining a measure

A measure can read one state or compare successive states. Both inputs
carry a horizon that distinguishes evidence available at a prefix from evidence
obtained by replaying a completed analysis. [State and transition views](state_measures.qvr.md)

An expression can return a number or another QVR value, such as a list of
candidate referents. The attachment example asks whether choosing a site commutes
with renaming the candidates, so its output type is an attachment site.
[Expressions](state_measures/expressions.qvr.md) · [Attachment preference](state_measures/attachment.qvr.md)

An inference program can vary an observation's coefficients, and it can use a
semiring to aggregate over alternative analyses. Effect handlers distinguish
two observations sharing an analysis from observations drawing separate
analyses. [Weights and semirings](state_measures/weighted.qvr.md) · [Effects](state_measures/effects.qvr.md)

## Run the examples and tests

Each literate module with tests explains its fixtures in a Tests section.
Run `python .github/qvr-ci.py source` from the workspace root to run the tests
with the workspace's pinned dependencies.
