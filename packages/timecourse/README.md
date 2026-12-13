# Time courses

`timecourse` represents point events, maintained values, and sampled signals on named clocks. The same event can be aligned to word presentation, fixation, or acquisition times by changing the alignment used in a study.

## Add to a QVR project

Install Quivers with the `layers` extra using Python 3.14 or later. Run
`qvr add` from the directory containing your project's `qvr.toml`.

```sh
python -m pip install 'quivers[layers]>=0.88'
qvr add @aaronstevenwhite.io/timecourse@0.1.0
```

## Aligning predictors

Use [clocks and streams](timecourse.qvr.md) to convert times and specify how samples give rise to intervals. [Event allocation](timecourse/alignment.qvr.md) defines how a mark is divided across targets. [Layers alignment](timecourse/layers.qvr.md) obtains the targets from a checked token link and retains its URI.

## Run the examples and tests

The package's examples and tests are part of its literate modules. Run
`python .github/qvr-ci.py source` from the workspace root to check them
against the reviewed dependency commits.
