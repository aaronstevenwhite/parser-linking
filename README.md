# Parser Linking

[![Check](https://github.com/aaronstevenwhite/parser-linking/actions/workflows/check.yml/badge.svg?branch=main)](https://github.com/aaronstevenwhite/parser-linking/actions/workflows/check.yml)

Some words in a sentence take longer to read than others, and the brain's response also changes from word to word. Theories of sentence processing explain such differences by what a comprehender has to do at each word, for instance retrieve an earlier phrase or abandon an analysis that the word rules out. An incremental parser, which builds the structure of a sentence one word at a time, makes a theory of this kind explicit, and its predictions can then be tested against reading times, eye movements, and recordings of brain activity.

A parser does not predict a reading time or a voltage by itself, though. The two are related by a *linking hypothesis*, which states (i) what quantity is computed from the parser at each word, such as the number of dependencies that are still incomplete; (ii) when that quantity was available, on the clock of the recording; and (iii) how it affects the distribution of the response. This workspace provides [QVR](https://quivers.dev/reference/qvr/) packages for stating linking hypotheses and for comparing them across parsers, together with worked examples that use public behavioral and neural recordings.

The two member packages define measures of parser states and the observations of a parser from which those measures are read. The example clients pass those observations to the timecourse and recording models of the Time Series and Process Models workspaces for behavioral and neural recordings.

## Getting started

Use Python 3.14 and Quivers 0.100.0 with its `layers` extra. From a checkout, run `qvr ci source` at the workspace root. The source check stages the pinned Logics, Grammars, Time Series, and Process Models workspaces, builds the members and the example clients, and runs their tests.

It should finish without a failed test. The [first client](examples/proof_ports/src/proof_ports.qvr.md) states the expected result of its calculation, which is that checked proofs of a head and its argument in three grammar formalisms have one shape.

### Use a package

Install Quivers with the `layers` extra using Python 3.14 or later, and run `qvr add` from the directory that contains the project's `qvr.toml`, with the name of one package, as `@aaronstevenwhite.io/parser_linking/parser_observers` below.

```sh
python -m pip install 'quivers[layers]>=0.100'
qvr add @aaronstevenwhite.io/parser_linking/parser_observers@0.2.0
```

Each member has its own version, and `qvr add` resolves the other members it depends on. See the [package guide](https://quivers.dev/reference/qvr/packages/) for version constraints and lockfiles.

## Packages

The following table lists the members in dependency order, with the purpose of each and the sibling it depends on directly. Neither member has an optional integration.

| Member | Purpose | Direct siblings |
| --- | --- | --- |
| [`state_measures`](packages/state_measures/README.md) | Views of parser states and transitions indexed by prefix or replay horizon, with operations that pair, difference and transport measures, aggregate them over alternative analyses, and decompose a word's surprisal. | None |
| [`parser_observers`](packages/parser_observers/README.md) | Reports of a parser's transitions at each prefix, runs of a parser in continuous time with a task, and replay views of completed derivations with a label-erasing shape observation for comparing branching structure across MG, CCG and TLG proofs. | `state_measures` |

## Examples

Each of the following clients is registered in `.github/qvr-ci.toml`, and so `qvr ci source` at the workspace root runs it.

- [Observing checked proofs from three grammars](examples/proof_ports/src/proof_ports.qvr.md) asks when a measure defined on derivations is comparable across formalisms. The client is `examples/proof_ports`, and it uses both members with the grammar packages of the Grammars workspace.
- [Two histories with the same number of dependencies](examples/refinement_example/src/refinement_example.qvr.md) asks when a model that distinguishes more parser histories makes a different prediction for an experiment than one that distinguishes fewer. The client is `examples/refinement_example`, and it uses `state_measures`.
- [Parser measures and time-aligned observations](examples/examples/src/examples.qvr.md) asks how a quantity computed from a parser becomes a prediction for a recording. The client is `examples/examples`, and it depends on the Time Series and Process Models workspaces for the timecourse and recording models.
- [Fitting parser predictors to public recordings](examples/recordings/src/recordings.qvr.md) asks how the measures that a parser assigns to words can be compared with public behavioral and neural recordings. The client is `examples/recordings`, and it depends on the Time Series and Process Models workspaces. Its data come from the two clients [`recording_benchmark_data`](examples/recording_benchmark_data/src/recording_benchmark_data.qvr.md) and [`neural_anchor_data`](examples/neural_anchor_data/src/neural_anchor_data.qvr.md), which declare the predictor archives and define nothing else.

## Development

The members are under `packages/`, the example clients under `examples/`, and the host-side Python checks in the `checks/` directory of the package they load. Run `qvr ci source` at the workspace root to check the members and the registered clients, or add `--member state_measures` to check one. The source check stages sibling dependencies by path and runs the literate examples, while a reusable library that depends on a member resolves its dependencies afresh.

The recording benchmarks are the client `examples/recordings`, with their Python drivers under its `benchmarks/` directory. The two predictor archives that the benchmarks read are declared by the clients `examples/recording_benchmark_data` and `examples/neural_anchor_data`, each with a tracked lock that pins the bytes of its archive, so that the recorded analyses can be replayed.

### The parts of a linking hypothesis

Each of the three parts can be wrong while the other two are right. A quantity computed from the analysis of the whole sentence was not available in the middle of it. A quantity assigned to the onset of a word may be misplaced if the stimulus and the recording were timed by different clocks. And a quantity that affects a reading time at one word affects a hemodynamic signal over many seconds.

Let $w_1, \ldots, w_n$ be the words of a stimulus, let $s_t$ be the state of a parser that has received the prefix $w_{1..t}$, and let $y$ be a recording. A linking hypothesis specifies

$$
\begin{aligned}
x_t &= m(s_t), \qquad s_t = \sigma(w_{1..t}) && \text{a measure of the parser state at a prefix,} \\
\tau_t &= a \tilde{\tau}_t + b && \text{the time of word } t \text{ on the recording clock, and} \\
y &\sim p\bigl(\cdot \mid \mu\bigr), \qquad \mu(u) = \sum_{t} x_t k(u - \tau_t) && \text{a likelihood for the response.}
\end{aligned} \tag{1}
$$

In the first line, $\sigma$ is the parser and $m$ a measure of its state, which may also compare $s_{t-1}$ with $s_t$. Because $x_t$ depends on the prefix alone, it can be a cause of a response to word $t$. In the second line, $\tilde{\tau}_t$ is the onset of word $t$ on the stimulus clock and the affine map with $a > 0$ calibrates that clock to the recording's.

In the third line, $k$ is a lag kernel and $\mu$ the predicted response at time $u$. For a response that refers to one word, such as a reading time, $\mu$ reduces to a function of $x_t$ and no clock is needed.

Each module of the workspace is a [literate program](https://quivers.dev/reference/qvr/literate-modules/), with tests that check instances of the formulas it states.

### The packages

The two packages concern the first line of (1): the states of a parser, the quantities computed from them, and how those quantities become available as an experiment unfolds. The [Packages](#packages) table gives the purpose of each package.

`parser_observers` depends on `state_measures`. For the second and third lines of (1), the examples use packages from the [Time Series](https://github.com/quivers-dev/timeseries) workspace. Those packages align clocks, evaluate lag kernels at acquisition times, and score behavioral and neural recordings.

The packages do not include adapters for external parsers. An adapter supplies the states, and the packages cannot check that those states were computed from the prefix alone.

### Examples with public recordings

The [recording examples](examples/recordings/src/recordings.qvr.md) show how to apply (1) to public recordings. They import each recording from its original repository, align it to the measures of a trained parser, and compare a baseline model with a model that adds parser measures by the log density each assigns to held-out observations. The scores in these guides illustrate the procedure. They come from a parser with [known limitations](examples/recordings/src/recordings/parsers.qvr.md#accuracy-of-the-parser) and are not findings about sentence processing.

- The [behavioral guide](examples/recordings/src/recordings/behavioral.qvr.md) pools self-paced reading times and eye movements across readers and texts and scores the selected parser model on readers and texts reserved from fitting.
- The [neural guide](examples/recordings/src/recordings/neural.qvr.md) fits EEG and MEG through a source model and fMRI through a vascular model, and scores each on recordings reserved from fitting and validation. The [factorial design](examples/recordings/src/recordings/neural/factorial.qvr.md) crosses the parser measures with the expectations of two language models.
- The [single-recording pilots](examples/recordings/src/recordings.qvr.md#single-recording-pilots) run the same import and fit on one recording of each kind, as a check on the tools before a pooled fit.
- The [replication guide](examples/recordings/src/recordings/reproduce.qvr.md) rebuilds the recording pools and reruns the reported fits from the archived predictors.

The guides on [recording data](examples/recordings/src/recordings/mapping.qvr.md) and [parser readouts](examples/recordings/src/recordings/parsers.qvr.md) describe how the recordings are stored and where the parser measures come from.

### Shorter examples

Four smaller examples isolate operations that are hard to inspect inside a full recording analysis.

- [Estimating attachment and completion weights](examples/examples/src/examples/parse_timecourse.qvr.md) is a QVR program that estimates a distribution over the parses of a sentence jointly with the response coefficients of two parser operations. A [Python driver](examples/examples/benchmarks/fit_parse_timecourse.py) checks the program's log density against a direct calculation and recovers planted parameters.
- [The semiring example](examples/examples/benchmarks/semiring_example.py) computes expected rule counts over a chart in the expectation semiring, fits a linear readout to them, and then reweights the analyses without rebuilding the chart.
- [The proof examples](examples/proof_ports/src/proof_ports.qvr.md) apply one readout to derivations checked by the Minimalist Grammar, Combinatory Categorial Grammar, and type-logical grammar packages of the [Grammars](https://github.com/quivers-dev/grammars) workspace ([`grammars/mg`](https://github.com/quivers-dev/grammars/tree/v0.1.0/packages/mg), [`grammars/ccg`](https://github.com/quivers-dev/grammars/tree/v0.1.0/packages/ccg), [`grammars/tlg`](https://github.com/quivers-dev/grammars/tree/v0.1.0/packages/tlg)). They also [run a recognizer at each cut of an input](examples/proof_ports/src/proof_ports/mg.qvr.md), [measure tenure and movement dependencies on a completed proof](examples/proof_ports/src/proof_ports/mg_memory.qvr.md), [pass one report through to four likelihoods](examples/proof_ports/src/proof_ports/study.qvr.md), and [run two grammars in a task that responds to the parser](examples/proof_ports/src/proof_ports/timed.qvr.md).
- [Refinement and observation](examples/refinement_example/src/refinement_example/equivalence.qvr.md) asks when an experiment can distinguish two hypotheses about a parser.

### Check the source

To test the workspace from a checkout, create a Python 3.14 environment with the Quivers release that `.github/actions/setup-qvr/action.yml` pins, with pytest and SciPy, and run the checks from the repository root, as in the following commands.

```sh
python -m pip install 'quivers[layers]>=0.100' pytest scipy
qvr ci layout
qvr ci source
```

`qvr ci layout` checks the member manifests, module lists, and links, and prints the name of each source check. `qvr ci source` copies the workspace to a temporary directory, along with the Logics, Grammars, Time Series, and Process Models workspaces at the revisions pinned in [`.github/qvr-ci.toml`](.github/qvr-ci.toml). It builds the members and the example clients, tests every literate module along with the laws of each `model` that it declares, and runs the Python checks in each package's `checks/` directory, which include the two simulation drivers.

The source check does not run the recording fits. Those require the public datasets and have a separate replication workflow.

### Reproduce the reported fits

The [replication guide](examples/recordings/src/recordings/reproduce.qvr.md) gives the commands for every fit in the examples and specifies the reference environment. The fits read parser and language-model predictors from two derived archives, which are published as assets of the pre-release `predictors-2026-12-16` of this repository. To download both into their data directories and check each against its SHA-256 digest, run the following command from the repository root.

```sh
python -m examples.recordings.benchmarks.reproduce fetch
```

The raw recordings are not redistributed. The import commands in the guide fetch them from their original repositories.

### References

The member modules and the recording examples contain the references for their definitions and analyses.

## Releases

A workspace release associates the member packages with one Git commit and
one workspace record. Each member keeps its own version in its `qvr.toml`, and
the workspace version is set in `.github/qvr-ci.toml`. The most recent release
tag is `v0.2.0`.

Lockfiles are not tracked for the members or the example
clients, which resolve their dependencies at each check. The two data
clients, `examples/recording_benchmark_data` and `examples/neural_anchor_data`,
track their `qvr.lock`, since the recorded analyses depend on exact replay.

### Checks before a release

On a pull request and on each push to `main`, a source job for each member
and client runs on Linux with the released Quivers named in
`.github/actions/setup-qvr/action.yml`. Each job runs `qvr ci source`, as in
[Check the source](#check-the-source), on its package. The layout job runs
`qvr ci layout`, which checks that each member's module list agrees with its
literate files and that each relative link on a member's pages resolves to a
file of that member or to a page that the workspace publishes.

The [replication guide](examples/recordings/src/recordings/reproduce.qvr.md)
gives the commands for the recording benchmarks, which need the public
datasets.

### Publishing a release

1. Set each changed member's version and changelog, and set the workspace
   `version` in `.github/qvr-ci.toml`. Each member version must satisfy the
   requirements of the members that depend on it. While `exact_members = true`,
   every member record must pin the release commit. Remove that setting to let
   a later release reuse a member version whose directory has the same Git
   tree.
2. Merge the change to `main` as one squashed commit and wait for the layout
   job and every source job to pass on it. Publication refuses a commit on
   which any of them did not pass, and it refuses a private repository, since readers fetch each member
   from the recorded commit.
3. Tag that commit `vMAJOR.MINOR.PATCH` with the annotation
   `Parser Linking MAJOR.MINOR.PATCH`, and publish a stable GitHub release of
   the tag with the same title. The two derived predictor archives stay at
   the pre-release `predictors-2026-12-16`, which the fetch command and the
   source job read, though the following command also attaches a copy.
   Changed archives go to a new `predictors-*` pre-release, with
   `reproduce.py`, `.github/workflows/check.yml`, and the data locks updated
   to match.

   ```sh
   version=$(python -c 'import tomllib; print(tomllib.load(open(".github/qvr-ci.toml", "rb"))["release"]["version"])')
   gh release create "v$version" --verify-tag --title "Parser Linking $version" \
     --notes-file NOTES.md
   ```

   Attach the archives whose digests `examples/recordings/benchmarks/reproduce.py` and the
   two data locks record, and check them first with `shasum -a 256`.
4. The planning job runs `qvr ci plan`. It checks the tag, the event commit,
   the source jobs, and the dependency versions in the public registry, and
   saves a publication plan.
   Publication starts without an approval step, so publish the GitHub release
   only when the members are ready.
5. The publishing job runs `qvr ci publish`. It checks the plan's digest and
   publishes the members in dependency order, checking each version against the live registry before
   writing it. When both member records are readable, it installs them by
   publisher DID in a fresh project and builds against the pinned records
   offline. It then writes the workspace record. The verification job runs
   `qvr ci verify`, which checks the public workspace and its members from a
   fresh project.

If a run stops after a member has been published, rerun the failed jobs. A
record at the expected version is reused when its source tree, public modules,
and dependencies agree with the plan, and an identical workspace release is
reused in the same way. A conflict at a published version requires a new
version.

### Publishing credential

Create `QVR_ATPROTO_APP_PASSWORD` as a secret in the `package-index`
environment, holding a dedicated app password for the publishing account named
by `QVR_ATPROTO_IDENTIFIER` in the workflow. Configure the environment to
permit only version tags.

The publishing step
is the only step that receives the password, and the default workflow token
stays read-only. The QVR documentation describes
[how publication and grants work](https://quivers.dev/reference/qvr/packages/#publish-and-grant-a-name).

See the [workspace changelog](CHANGELOG.md) for changes shared by its members.

## License

The workspace is released under the MIT License, copyright Aaron Steven White. See [LICENSE](LICENSE). Each member README identifies the license of that member.
