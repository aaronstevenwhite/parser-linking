# Time courses

A noun's onset may be known on the stimulus clock, while the signal we want to predict is timed by the recording equipment. To use an onset as a predictor, we identify the recording run, convert the time to its clock, and retain the occurrence identifier for the noun. The same clock is used for point events, intervals, and samples, with a support index that specifies which of these each stream contains.

## Add to a QVR project

Install Quivers with its `layers` extra using Python 3.14 or later. Run
`qvr add` from the directory containing your project's `qvr.toml`.

```sh
python -m pip install 'quivers[layers]>=0.88'
qvr add @aaronstevenwhite.io/timecourse@0.1.0
```

## Align parser observations

The [clock operations](timecourse.qvr.md) check that a calibration names the clock used by the source stream. When a single measure has multiple anchors, [event allocation](timecourse/alignment.qvr.md) divides the measure according to the shares assigned to those anchors. [The Layers adapter](timecourse/layers.qvr.md) derives the anchors from a checked token correspondence and a table of acquisition times.

## Run the examples and tests

Run `python .github/qvr-ci.py source` from the workspace root. The *Tests* sections of the literate modules describe the clock mismatches, missing anchors, and timing cases checked by this command.
