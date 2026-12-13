# Measures of parser states

`state_measures` defines typed observations of states and transitions. We can use the same expression with different parser representations when their adapters expose the operations the expression uses.

## Add to a QVR project

Install Quivers with the `layers` extra using Python 3.14 or later. Run
`qvr add` from the directory containing your project's `qvr.toml`.

```sh
python -m pip install 'quivers[layers]>=0.88'
qvr add @aaronstevenwhite.io/state_measures@0.1.0
```

## Defining a measure

Use [the indexed views](state_measures.qvr.md) to distinguish one state from a transition and prefix evidence from replay. [Expressions](state_measures/expressions.qvr.md) compose observations with arbitrary QVR input and result types. [Weighting](state_measures/weighted.qvr.md) gives the coefficients and aggregation algebra separately. The [attachment example](state_measures/attachment.qvr.md) checks that renaming sites commutes with asking which site an analysis prefers.

## Run the examples and tests

The package's examples and tests are part of its literate modules. Run
`python .github/qvr-ci.py source` from the workspace root to check them
against the reviewed dependency commits.
