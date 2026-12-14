# Time courses

A parser reports a measure at a word, and a recording reports a signal at a
time. To use the first as a predictor of the second, we must say when the
word occurred on the clock that stamps the signal, and three things can go
wrong on the way: the onset may be known only on another clock, the parser
and the recording may tokenize the text differently, and a measure may be
used at a point in the analysis before the parser could have produced it.
`timecourse` provides representations for
[QVR](https://quivers.dev/reference/qvr/) that make each of these explicit,
so that a stream of predictors carries its clock, its kind of support, and
the occurrence and availability of every value.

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
qvr add @aaronstevenwhite.io/timecourse@0.1.0
```

Quivers resolves the package through its default atproto index. See the
[package guide](https://quivers.dev/reference/qvr/packages/) for version
constraints and lockfiles. The package depends only on the standard library.

## What the package provides

| Module | Provides | Mathematical content |
|---|---|---|
| [`timecourse`](timecourse.qvr.md) | clocks, marks, and streams of events, intervals, and samples; validation; evidence cuts; calibration; the hold | the support index; the calibration $\varphi(t) = \alpha t + \beta$ with $\alpha > 0$, its composition and inverse; the pushforward of an impulse train; the zero-order hold on a declared extent |
| [`timecourse.alignment`](timecourse/alignment.qvr.md) | anchors with shares; allocation of marks to events; amplitudes | the allocation $\mu_m = \sum_j \pi_j\, v\, \delta_{t_j}$ with $\sum_j \pi_j = 1$; conservation of total mass and of availability |
| [`timecourse.layers`](timecourse/layers.qvr.md) | anchors derived from a checked Layers token alignment and a table of acquisition times | composition of a match relation with a time table; equal shares $1/n$ over $n$ matches |

## From a report to a timed predictor

The modules are used in the order that the following diagram shows. A
report from
[`parser_observers`](https://github.com/aaronstevenwhite/parser-linking/blob/main/packages/parser_observers/README.md)
supplies the occurrence, the availability, and the value of a mark, and the
resulting stream is the input to a kernel in
[`response_models`](https://github.com/aaronstevenwhite/parser-linking/blob/main/packages/response_models/README.md).

```mermaid
flowchart TD
    report["Prefix report: occurrence, availability, value"] --> mark["Mark"]
    link["Checked Layers token alignment"] --> equally["equally"]
    times["Acquisition-time table"] --> equally
    equally --> anchors["Anchors: occurrence, time, share"]
    mark --> place["place"]
    anchors --> place
    place --> allocated["Point stream of allocated values"]
    allocated --> amplitudes["amplitudes"]
    amplitudes --> through["through: evidence cut"]
    through --> convert["convert: calibration to another clock"]
    convert --> kernel["Response kernel"]
```

### Find the times of an occurrence

When the parser and the recording share a tokenization and every word has
one onset, write one anchor with share one for each occurrence. When they
differ, use [`timecourse.layers`](timecourse/layers.qvr.md): `equally` looks
up the recording tokens that a checked
[Layers](https://layers.pub) alignment matches to a parser token, finds the
acquisition time of each in a table, and returns one anchor for each match
with equal shares. It refuses a table that lacks a time for a matched token
or that lists two.

### Place marks at their anchors

Use [`timecourse.alignment`](timecourse/alignment.qvr.md) to turn marks and
anchors into a stream of point events on a named clock. `place` requires
every mark to have at least one anchor and the shares at each occurrence to
sum to one, and it names the occurrence when either condition fails.
`amplitudes` multiplies each real value by its share, so that the impulses
allocated from one mark sum to its value.

### Restrict to the evidence available

Use `through` in [`timecourse`](timecourse.qvr.md) to keep the entries whose
marks were available by a given prefix length. Since allocation and
calibration preserve availability, the cut can be applied at any stage.

### Move between clocks

Use `convert` in [`timecourse`](timecourse.qvr.md) to carry a stream from the
clock on which its times were recorded to the clock of the signal. A
calibration names its source and target clocks, and `convert` refuses a
stream on any clock other than the source, a target in another run, and a
scale that is not positive. For a signal that is given as samples, `hold`
states the interval over which each sample's value persists.

## Run the tests

The members of the workspace are tested together from the workspace root,
where
[`.github/qvr-ci.py`](https://github.com/aaronstevenwhite/parser-linking/blob/main/.github/qvr-ci.py)
resolves each member against the workspace's pinned dependencies.

```sh
python .github/qvr-ci.py source
```

The *Tests* section of each module says which definition each test checks:
the clock and run mismatches and the composition of calibrations in
[`timecourse`](timecourse.qvr.md), the missing anchors and incomplete shares
in [`timecourse.alignment`](timecourse/alignment.qvr.md), and the missing and
repeated acquisition times in [`timecourse.layers`](timecourse/layers.qvr.md).
