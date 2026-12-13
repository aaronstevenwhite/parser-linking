# Parser linking

Suppose a parser combines two expressions at *saw* and holds a dependency open until *them*. A duration model can use the count available at the word being read. A model of sampled neural activity can ask whether the same count predicts activity during the interval that follows the word's onset. In both cases, we need to specify the state that the count is read from, when that state was available, and how its value enters the likelihood.

The four QVR packages follow those steps. The table lists the input to each package and the result that it passes to the next part of the analysis.

| Package | Input and result |
| --- | --- |
| [`state_measures`](packages/state_measures/README.md) | A parser view and a parameterized expression yield a measure or a semiring aggregate. |
| [`parser_observers`](packages/parser_observers/README.md) | A parser run yields reports indexed by the input available at each step. |
| [`timecourse`](packages/timecourse/README.md) | A report and its alignment yield events and intervals on the recording clock. |
| [`response_models`](packages/response_models/README.md) | Timed predictors yield observation means and likelihoods for behavior and sampled signals. |

## Fit a recording

The [worked recordings](examples/recordings/README.md) begin with public self-paced reading, eye-tracking, EEG, MEG, and fMRI data. Each example imports the relevant words and observations into a local Layers repository, obtains predictors from a trained parser, and fits a likelihood to the observations in the first part of a recording. The fit reports predictions and log densities for the remainder.

Two shorter examples isolate operations that are hard to inspect in a full recording. [The native QVR program](examples/parse_timecourse.qvr.md) estimates a distribution over parses and two reading weights jointly from simulated observations. [The proof examples](examples/proof_ports/proof_ports.qvr.md) apply the same readout to derivations in Minimalist Grammar (MG), Type-Logical Grammar (TLG), and Combinatory Categorial Grammar (CCG).

## Install and test

Each member has its own version. After publication, install a member from the directory containing your project's `qvr.toml`, for instance with `qvr add @aaronstevenwhite.io/timecourse@0.1.0`. To test the source before publication, install Quivers with its `layers` extra in a Python 3.14 environment and run the workspace check.

```sh
python .github/qvr-ci.py source
```

The check builds a temporary copy against the grammar source revisions in `.github/qvr-ci.toml`. [The release instructions](RELEASING.md) describe how the publisher records the member versions and verifies them from a fresh consumer project.
