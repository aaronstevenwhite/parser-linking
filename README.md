# Parser linking

Suppose a parser combines two expressions at *saw* and holds a dependency open until *them*. A duration model can use the count available at the word being read. For a sampled signal, we also need the time at which the parser could first have produced that count. In both cases, we need to specify the state that the count is read from, when that state was available, and how its value enters the likelihood.

The four QVR packages follow those steps. The table lists the input to each package and the result that it passes to the next part of the analysis.

| Package | Input and result |
| --- | --- |
| [`state_measures`](packages/state_measures/README.md) | A parser view and a parameterized expression yield a measure or a semiring aggregate. |
| [`parser_observers`](packages/parser_observers/README.md) | A parser run yields reports indexed by the input available at each step. |
| [`timecourse`](packages/timecourse/README.md) | A report and its alignment yield events and intervals on the recording clock. |
| [`response_models`](packages/response_models/README.md) | Timed predictors yield observation means and likelihoods for behavior and sampled signals. |

## Fit and evaluate recording models

The worked analyses import public recordings through Lairs and align them to measures from a trained parser. The [behavioral benchmark](examples/recordings/behavioral/README.md) pools self-paced reading and eye-tracking data across readers and texts. The [neural benchmark](examples/recordings/neural/README.md) fits EEG and MEG through a source model and fMRI through a vascular model. Each analysis evaluates prediction on readers, listeners, or stories reserved from fitting. The [single-run pilots](examples/recordings/README.md#single-recording-pilots) use smaller selections to check the import and fit. To rebuild the recording pools and rerun the reported fits with the original predictors, see the [replication guide](examples/recordings/REPRODUCE.md). The guide lists which predictor inputs are available with the source.

Two shorter examples isolate operations that are hard to inspect in a full recording. [The native QVR program](examples/parse_timecourse.qvr.md) estimates a distribution over parses and attachment and completion coefficients jointly from simulated recordings. [The proof examples](examples/proof_ports/proof_ports.qvr.md) apply the same readout to derivations in Minimalist Grammar (MG), Type-Logical Grammar (TLG), and Combinatory Categorial Grammar (CCG). [The MG replay example](examples/proof_ports/proof_ports/mg_memory.qvr.md) measures tenure and movement dependencies on one completed proof.

## Install and test

Each member has its own version. After publication, install a member from the directory containing your project's `qvr.toml`, for instance with `qvr add @aaronstevenwhite.io/timecourse@0.1.0`. To test the source before publication, install Quivers with its `layers` extra and SciPy in a Python 3.14 environment and run the workspace check.

```sh
python .github/qvr-ci.py source
```

The check builds a temporary copy against the grammar source revisions in `.github/qvr-ci.toml`. [The release instructions](RELEASING.md) describe how the publisher records the member versions and verifies them from a fresh consumer project.
