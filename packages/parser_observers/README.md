# Parser observations

`parser_observers` interprets completed proof trees and runs observations over successive states of an incremental parser. The latter observations retain the cut at which each report becomes available.

## Add to a QVR project

Install Quivers with the `layers` extra using Python 3.14 or later. Run
`qvr add` from the directory containing your project's `qvr.toml`.

```sh
python -m pip install 'quivers[layers]>=0.88'
qvr add @aaronstevenwhite.io/parser_observers@0.1.0
```

## Observing a parse

Use [proof replay](parser_observers.qvr.md) to apply a common observation to trees produced by different grammars. Use [prefix runs](parser_observers/runs.qvr.md) when the measure depends on changes to a parser state as new evidence arrives. Each parser defines its transition and the operations its observations can read.

## Run the examples and tests

The package's examples and tests are part of its literate modules. Run
`python .github/qvr-ci.py source` from the workspace root to check them
against the reviewed dependency commits.
