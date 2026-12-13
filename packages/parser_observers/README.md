# Parser observations

To relate a parser transition to a reading time, we need to know which input
occurrence triggered the transition and how much input the parser had consumed
when it reported the result. `parser_observers` records both for prefix
observations. It also provides observations of completed proofs for analyses
that use the full input.

## Add to a QVR project

Install Quivers with the `layers` extra using Python 3.14 or later. Run
`qvr add` from the directory containing your project's `qvr.toml`.

```sh
python -m pip install 'quivers[layers]>=0.88'
qvr add @aaronstevenwhite.io/parser_observers@0.1.0
```

## Observing a parse

For a prefix run, provide the parser's initial state, the transition for one
input occurrence, and an observation of the states on either side of that
transition. `scan` wraps each result in a `PrefixReport`.
[Prefix runs](parser_observers/runs.qvr.md)

For a completed proof, we can compare the branching structure of trees from
different grammars by erasing lexical occurrences and inference labels
while preserving the order of the children. [Proof replay](parser_observers.qvr.md)

## Run the examples and tests

The Tests section of the prefix-run module describes a check for dependence on
the unobserved suffix. Run `python .github/qvr-ci.py source` from the workspace
root to run the tests with the workspace's pinned dependencies.
