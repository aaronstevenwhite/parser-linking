# Reproduce the recording benchmarks

A reported fit depends on three inputs: the public recordings, the parser and language-model predictors computed for their words, and the software that fits the models. A replay holds all three fixed: the recordings come from their original repositories at pinned versions, the predictors come from two archives whose bytes are checked against recorded digests, and the [reference environment](#reference-environment) names the software. The [replay driver](reproduce.py) has four subcommands: `fetch` downloads the predictor archives, `prepare` imports the public recordings, `fit` reruns the benchmark fits from the archived predictors, and `compare` checks replayed EEG and MEG reports against the reports of the original fits.

This guide covers the behavioral, EEG, MEG, and fMRI benchmarks and the pilots. The [factorial run guide](neural/FACTORIAL-RUNS.md) gives the corresponding commands for the GPT-2 and OLMo 2 EEG and MEG comparisons. Run every command from the repository root in the [recording environment](README.md#set-up-the-tools).

## Fetch the predictor archives

The predictors are published as two archives, both assets of the `v0.1.0` release of this repository on GitHub.

| Archive | Destination | SHA-256 |
| --- | --- | --- |
| `parser-linking-predictors.zip` | `examples/recordings/benchmark_data/data/` | `4e4fc3b2b766e21eea5659c3ab3efb136ef7cc40def549cd07be67ed386d70d2` |
| `parser-linking-anchor-predictors.zip` | `examples/recordings/neural/anchor_data/data/` | `70f03c8d68ec35caff39d730390224083f641a97801865157e134cfd7ed87ca5` |

```sh
python -m examples.recordings.reproduce fetch
```

The command downloads both archives into the directories above and checks each against its SHA-256 digest. Add `--only benchmark` or `--only anchor` to fetch one. The benchmarks in this guide read the first archive, and the factorial comparisons read the second.

Each destination belongs to a Quivers data package: the [benchmark data package](benchmark_data/qvr.toml) and the [anchor data package](neural/anchor_data/qvr.toml) declare the archives, and their locks ([benchmark](benchmark_data/qvr.lock), [anchor](neural/anchor_data/qvr.lock)) record a BLAKE3 digest for each. When a fit reads an archive, Quivers checks the bytes against that pin, and a fit thus cannot proceed from an archive other than the published one.

The benchmark archive holds the FeatureMG readouts and GPT-2 predictors keyed by run and word, in two profiles (`ordinary/` and `native/`), and the reports of the original EEG and MEG fits under `reference/`. Word strings, recording arrays, source corpora, and model weights are excluded. The raw recordings are not redistributed in any form, and the next step imports them from their original repositories.

## Prepare the public recordings

```sh
python -m examples.recordings.reproduce prepare \
  --prepared work/recordings/prepared --cache work/recordings/cache
```

The importers download each source into `--cache` and check the files against the release manifests and digests in [Recording data in Layers](MAPPING.md). Under `--prepared`, they write Lairs repositories, ordered word tables and, where used, packed response arrays. The full EEG and MEG response sources require about 110 GB of downloads, plus space for audio and the local Layers datasets.

The `--only` option restricts preparation to some of the six suites: `spr`, `eye`, `eeg`, `meg`, `fmri`, and `pilots`. For instance, `--only spr eye fmri` prepares the smaller pooled datasets. Rerunning preparation at the same path reuses completed imports.

## Replay the benchmark fits

```sh
python -m examples.recordings.reproduce fit \
  --prepared work/recordings/prepared --cache work/recordings/cache \
  --reports work/recordings/replay
```

The driver reads the benchmark archive through Quivers and checks each predictor table against its recorded digest and against the digest of the imported word table, so that predictors computed for one tokenization cannot be joined to another. It then runs the fits for each suite and writes one JSON report per fit to `--reports`.

Three details of the command matter in practice.

1. The `--reports` directory must not exist: the driver creates it, and each replay thus needs a path of its own.
2. For EEG and MEG, keep `--reports` on the same filesystem as the imports, so that the temporary analysis directories can share the committed response files.
3. The `--only` option selects suites as it does for preparation.

The driver recomputes the acoustic controls for the local acquisition clocks. For each EEG and MEG follow-up model, it saves a development report before it fits the model to the assessment data. The behavioral fits download the SUBTLEX-US frequency table separately and verify the digest recorded by the original runs. The [behavioral](behavioral/README.md) and [neural](neural/README.md) guides describe the comparisons and their scoring units.

The reports have the following names.

| Suite | Reports |
| --- | --- |
| `spr`, `eye` | `behavior-<suite>-assessment.json` and `behavior-<suite>-lexical-assessment.json` |
| `eeg`, `meg` | `<suite>-assessment.json`, then `<suite>-<label>-development.json` and `<suite>-<label>-assessment.json` for each follow-up label |
| `fmri` | `fmri-10mm-assessment.json` and `fmri-6mm-assessment.json` |
| `pilots` | one directory per pilot with `fit.json` and `predictions.tsv` |

The EEG follow-up labels are `history`, `history-ar2`, `history-spatial`, `combined`, `combined-alternative`, and `combined-scale`. The MEG labels are the same without `history-spatial`, which gives 13 EEG reports and 11 MEG reports.

## Compare a replay with the original reports

```sh
python -m examples.recordings.reproduce compare --reports work/recordings/replay
```

The benchmark archive holds the original report of each of the 24 EEG and MEG fits under `reference/`. The `compare` command pairs every replayed EEG and MEG report in the directory with the original of the same name and walks the two in parallel. Two numeric values $a$ and $b$ match when

$$
|a-b|\le 10^{-10}\,\max\big\{1,\ |a|,\ |b|\big\}, \tag{1}
$$

that is, within a relative and an absolute tolerance of $10^{-10}$. The scored fields are the densities, differences, listener intervals, per-run scores, coefficient norms, and fitted autoregressive coefficients of every model in a report, and the fitted settings (the selected penalties and gain) must be equal. The command writes `comparison.json` to the report directory, lists the original reports that were not replayed, and exits with status 1 when a score or a fitted setting differs or a model is missing from the replay. It reports differences in input digests and design fields without treating them as failures, because the digest of a locally recomputed input can change with its metadata while the arrays it holds stay equal.

## What the replay has shown

For a fresh import of the EEG and MEG pools, the event tables, packed responses, and sensor geometry matched the original data. On a replay of those two suites, `compare` reports that all 3,653 numeric values in the 13 EEG reports and all 108,719 numeric values in the 11 MEG reports match the original reports. Six EEG reports differed only in the digests of the acoustic sidecar, whose alignment metadata differs between the two runs while its arrays are equal.

These checks cover the EEG and MEG benchmark fits. The archive holds no original reports for the behavioral, fMRI, and pilot fits, so `compare` does not cover them. The driver reruns those fits from the same locked predictors, and their results can be read against the tables in the [behavioral](behavioral/README.md) and [neural](neural/README.md) guides. We did so for the behavioral benchmark: from a fresh checkout, `prepare --only spr eye` followed by `fit --only spr eye` reproduced every split count and every mean log density in the behavioral guide's Natural Stories and Provo tables to the six decimals it reports. The fMRI and pilot replays, `fit --only fmri` and `fit --only pilots` after the matching preparation, also reproduced the neural guide's regional table at both radii and every pilot row's training count, held-out count, and difference to the precision reported.

## Reference environment

We ran the recording fits with Python 3.14.2, Lairs 0.10.5, MNE 1.13.2, NumPy 2.5.5, and SciPy 1.18.1, and with Quivers at commit `18b57d0518ad59746c239be1eec0f6f68f2ef9a9`. That commit is a development commit included in Quivers release 0.89.0; it is not release 0.88.0. The workspace runs on the released package, which the [set-up instructions](README.md#set-up-the-tools) install with `python -m pip install 'quivers[layers]==0.89.0' numpy scipy mne`.

The predictor environment used PyTorch 2.11.0, Transformers 5.27.0, tokenizers 0.23.3, safetensors 0.8.0, and huggingface-hub 2.6.0. The GPU runs used the CUDA 12.8 PyTorch build. A replay uses the archived predictor tables and can thus run in a separate CPU environment.

When comparing numerical results across machines, keep the dataset and predictor digests fixed and record the dependency versions and the arithmetic backend. The tolerance in (1) was met on the replay described above, though other linear algebra backends might differ by more.

## Regenerate the parser predictors

A replay starts from the archived predictors, and regenerating them requires the checkpoint and lexicon listed in the [parser guide](PARSERS.md#causal-feature-based-parser), plus the matching FeatureMG runtime. The original and rich predictors use two FeatureMG source exports, which the parser guide describes. The parser source, fitted checkpoint, and fitted lexicon have no public download in this workspace. The public ParsePort [pilot](README.md#obtain-parser-measures-for-the-pilots) provides a worked analysis of prefix derivations from a separately trained parser.
