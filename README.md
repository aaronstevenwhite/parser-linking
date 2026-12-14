# Parser linking

Suppose a parser combines two expressions at *saw* and holds a dependency open until *them*. To test whether either operation predicts a reading time or a neural signal, we need a *linking hypothesis*: a statement of which quantity is read from the parser, when that quantity was available, and how it enters the distribution of the response. Each part can fail independently of the other two. A count read from a completed analysis was not available at the word it is assigned to; a count assigned to a word's onset on the stimulus clock may be misplaced on the recording clock; and a count that enters a reading time and a hemodynamic signal in the same way ignores how the two responses are generated.

This workspace provides four [QVR](https://quivers.dev/reference/qvr/) packages that state a linking hypothesis in these three parts, together with worked analyses of public behavioral and neural recordings. Let $w_1, \ldots, w_n$ be the words of a stimulus, let $s_t$ be the state of a parser that has received the prefix $w_{1..t}$, and let $y$ be a recording. The linking problem is to specify

$$
\begin{aligned}
x_t &= m(s_t), \qquad s_t = \sigma(w_{1..t}) && \text{a measure of the parser state at a prefix,} \\
\tau_t &= a \tilde{\tau}_t + b && \text{the time of word } t \text{ on the recording clock, and} \\
y &\sim p\bigl(\cdot \mid \mu\bigr), \qquad \mu(u) = \sum_{t} x_t k(u - \tau_t) && \text{a likelihood for the response.}
\end{aligned} \tag{1}
$$

In the first line, $\sigma$ is the parser and $m$ a measure of its state, which may also compare $s_{t-1}$ with $s_t$. The requirement that $x_t$ depend on the prefix alone is what makes it a candidate cause of a response to word $t$. In the second line, $\tilde{\tau}_t$ is the onset of word $t$ on the stimulus clock and the affine map with $a > 0$ calibrates that clock to the recording's. In the third line, $k$ is a lag kernel and $\mu$ the predicted response at time $u$. For a response that refers to one word, such as a reading time, $\mu$ reduces to a function of $x_t$ and no clock is needed.

Each module of the workspace is a [literate program](https://quivers.dev/reference/qvr/literate-modules/): it states a problem, defines the objects that address it, and gives the code that realizes the definitions, with tests that check the formulas it states.

## The packages

The four packages follow the lines of (1) from top to bottom. The table lists what each provides and the mathematics it implements.

| Package | Provides | Mathematical content |
|---|---|---|
| [`state_measures`](packages/state_measures/README.md) | views of a parser state at a prefix or on a completed analysis; measures of one state or of a transition; typed expressions that record the observations a predictor was built from; aggregation over alternative analyses | measures as functions on views, with pullback along an adapter; sum-product expressions evaluated in a commutative [semiring](https://ncatlab.org/nlab/show/rig); the expectation semiring; the decomposition of a word's surprisal into a formal update and a lexical term |
| [`parser_observers`](packages/parser_observers/README.md) | a scan that runs a measure over an input and stamps each result with the amount of input consumed; observations of completed derivations | the report $(o_t, t, m(s_{t-1}, s_t))$ as a function of $w_{1..t}$ alone; ordered derivation trees and their shape as a fold |
| [`timecourse`](packages/timecourse/README.md) | clocks; streams of point events, intervals, and samples; conversion between clocks; allocation of one measure to several anchors | affine calibration $\tau = a \tilde{\tau} + b$ with $a > 0$; shares over anchors that sum to one, which conserves the measure's total |
| [`response_models`](packages/response_models/README.md) | lag kernels and their evaluation at acquisition times; likelihoods for durations, fixations, and sampled series; observation models for EEG, MEG, and fMRI | convolution of an event train with a kernel; log-normal and censored durations, softmax fixation choice, Gaussian series with independent or first-order autoregressive noise, mixtures over parses; the lead-field projection; the balloon model and its BOLD readout |

`parser_observers` builds on `state_measures`, and `response_models` builds on `timecourse`. The two pairs are otherwise independent, so a study can adopt the measures without the response models or place events from another source on a recording clock.

## Install a member

Install Quivers with the `layers` extra using Python 3.14 or later. Then run `qvr add` from the directory containing your project's `qvr.toml`, naming the member by its publisher-qualified name.

```sh
python -m pip install 'quivers[layers]>=0.89'
qvr add @aaronstevenwhite.io/timecourse@0.1.0
```

Each member has its own version, and `qvr add` resolves the other members it depends on. See the [package guide](https://quivers.dev/reference/qvr/packages/) for version constraints and lockfiles.

## Worked analyses

The [recording examples](examples/recordings/README.md) apply (1) to public recordings. They import each recording from its original repository, align it to the measures of a trained parser, and compare a baseline model with a model that adds parser measures by the log density each assigns to held-out observations.

- The [behavioral benchmark](examples/recordings/behavioral/README.md) pools self-paced reading times and eye movements across readers and texts and assesses the selected parser model on readers and texts reserved from fitting.
- The [neural benchmark](examples/recordings/neural/README.md) fits EEG and MEG through a source model and fMRI through a vascular model, and assesses each on recordings reserved from fitting and validation. The [factorial design](examples/recordings/neural/FACTORIAL.md) crosses the parser measures with the expectations of two language models.
- The [single-recording pilots](examples/recordings/README.md#single-recording-pilots) run the same import and fit on one recording of each kind, as a check on the tools before a pooled fit.
- The [replication guide](examples/recordings/REPRODUCE.md) rebuilds the recording pools and reruns the reported fits from the original predictors.

The guides on [recording data](examples/recordings/MAPPING.md) and [parser readouts](examples/recordings/PARSERS.md) describe how the recordings are stored and where the parser measures come from.

## Shorter examples

Three smaller examples isolate operations that are hard to inspect inside a full recording analysis.

- [Estimating attachment and completion weights](examples/parse_timecourse.qvr.md) is a QVR program that estimates a distribution over the parses of a sentence jointly with the response coefficients of two parser operations. A [Python driver](examples/fit_parse_timecourse.py) checks the program's log density against a direct calculation and recovers planted parameters.
- [The semiring example](examples/semiring_example.py) computes expected rule counts over a chart in the expectation semiring, fits a linear readout to them, and then reweights the analyses without rebuilding the chart.
- [The proof examples](examples/proof_ports/proof_ports.qvr.md) apply one readout to derivations checked by the official Minimalist Grammar, Combinatory Categorial Grammar, and type-logical grammar packages ([`mg`](https://github.com/quivers-dev/mg), [`ccg`](https://github.com/quivers-dev/ccg), [`tlg`](https://github.com/quivers-dev/tlg)). They also [run a recognizer at each cut of an input](examples/proof_ports/proof_ports/mg.qvr.md), [measure tenure and movement dependencies on a completed proof](examples/proof_ports/proof_ports/mg_memory.qvr.md), and [carry one report through to four likelihoods](examples/proof_ports/proof_ports/study.qvr.md).

## Check the source

To test the workspace from a checkout, create a Python 3.14 environment with `quivers[layers]==0.89.0` and SciPy, and run the source check from the repository root.

```sh
python -m pip install 'quivers[layers]==0.89.0' scipy
python .github/qvr-ci.py source
```

The check copies the workspace to a temporary directory and links the packages against the grammar source revisions recorded in [`.github/qvr-ci.toml`](.github/qvr-ci.toml), which it fetches from GitHub. It then builds the workspace, runs the tests of every literate module in the four packages, of the proof examples, and of the [neural observation models](examples/recordings/neural/neural_models.qvr.md), and runs the two Python examples above. The unit checks under [`checks/`](checks) run first. The recording fits are not part of this check, since they need the recordings.

## Reproduce the reported fits

The [replication guide](examples/recordings/REPRODUCE.md) gives the commands for every reported fit and names the reference environment. The fits read parser and language-model predictors from two derived archives, which are published as assets of the workspace's GitHub release. To download both into their data directories and check each against its SHA-256 digest, run

```sh
python -m examples.recordings.reproduce fetch
```

from the repository root. The raw recordings are not redistributed. The import commands in the guide fetch them from their original repositories.

## Release a version

[RELEASING.md](RELEASING.md) describes how the member versions are recorded, what the release workflow checks before it publishes, and how a published workspace is verified from a fresh consumer project.

## References

The works cited across the packages and examples are collected in [REFERENCES.md](REFERENCES.md), each with the pages that cite it.

## License

[MIT](LICENSE)
