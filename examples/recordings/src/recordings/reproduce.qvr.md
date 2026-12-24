---
title: "Reproduce the recording benchmarks"
description: "How to replay a reported fit with its three inputs held fixed: the public recordings, the archived predictors and the fitting software."
---

Obtaining a reported fit again requires holding its inputs fixed. A replay fixes the three inputs on which a fit depends: the public recordings, the parser and language-model predictors computed for their words, and the software that fits the models. The recordings come from their original repositories at pinned versions, the predictors come from two archives whose bytes are checked against recorded digests, and the [reference environment](#reference-environment) lists the software.

The [replay driver](../../benchmarks/reproduce.py) has four subcommands: `fetch` downloads the predictor archives, `prepare` imports the public recordings, `fit` reruns the benchmark fits from the archived predictors, and `compare` checks replayed EEG and MEG reports against the reference reports. This guide covers the behavioral, EEG, MEG, and fMRI benchmarks and the pilots. The [factorial run guide](neural/factorial_runs.qvr.md) gives the corresponding commands for the GPT-2 and OLMo 2 EEG and MEG comparisons. Run every command from the repository root in the [recording environment](../recordings.qvr.md#set-up-the-tools).

## Fetch the predictor archives

The predictors are published as two archives, both assets of the pre-release `predictors-2026-12-16` of this repository on GitHub. The following table gives the directory into which each archive is downloaded and its SHA-256 digest, and the command after it fetches both.

| Archive | Destination | SHA-256 |
| --- | --- | --- |
| `parser-linking-predictors.zip` | `examples/recording_benchmark_data/data/` | `f0af3db380c332db40c36a2ad8f5dd7adfedf80724e8a9c387490295a65fcfd9` |
| `parser-linking-anchor-predictors.zip` | `examples/neural_anchor_data/data/` | `0a3309cfb7c245475089186f2f0be31d58560cc8f0e7f13c84c2760f3053200b` |

```sh
python -m examples.recordings.benchmarks.reproduce fetch
```

The command checks each downloaded archive against its digest. Add `--only benchmark` or `--only anchor` to fetch one. The benchmarks in this guide read the first archive, and the factorial comparisons read the second.

Each destination belongs to a Quivers data package: the [benchmark data package](../../../recording_benchmark_data/qvr.toml) and the [anchor data package](../../../neural_anchor_data/qvr.toml) declare the archives, and their locks ([benchmark](../../../recording_benchmark_data/qvr.lock), [anchor](../../../neural_anchor_data/qvr.lock)) record a BLAKE3 digest for each. When a fit reads an archive, Quivers checks the bytes against that pin, so a fit cannot proceed from an archive whose bytes differ from the published ones.

The benchmark archive holds the FeatureMG readouts and GPT-2 predictors keyed by run and word, in two profiles (`ordinary/` for the tables that the adapter writes by default and `native/` for the rich tables that it writes with `--rich`), and the reference reports for the EEG and MEG fits under `reference/`. It excludes word strings, recording arrays, source corpora, and model weights. The raw recordings are not redistributed, and the next step imports them from their original repositories.

## Prepare the public recordings

The `prepare` subcommand takes a root for the imports and a cache for the source downloads.

```sh
python -m examples.recordings.benchmarks.reproduce prepare \
  --prepared work/recordings/prepared --cache work/recordings/cache
```

The importers download each source into `--cache` and check the files against the release manifests and digests in [Recording data in Layers](mapping.qvr.md). Under `--prepared`, they write Lairs repositories, ordered word tables and, where used, packed response arrays. The full EEG and MEG response sources require about 110 GB of downloads, plus space for audio and the local Layers datasets.

The `--only` option restricts preparation to some of the six suites: `spr`, `eye`, `eeg`, `meg`, `fmri`, and `pilots`. For instance, `--only spr eye fmri` prepares the smaller pooled datasets. Rerunning preparation at the same path skips every import whose output directory exists.

## Replay the benchmark fits

The `fit` subcommand takes the same two paths and a directory for its reports.

```sh
python -m examples.recordings.benchmarks.reproduce fit \
  --prepared work/recordings/prepared --cache work/recordings/cache \
  --reports work/recordings/replay
```

The driver reads the benchmark archive through Quivers and checks each predictor table against its recorded digest and against the digest of the imported word table, so that predictors computed for one tokenization cannot be joined to another. It then runs the fits for each suite and writes one JSON report per fit to `--reports`.

Three constraints apply to the command.

1. The `--reports` directory must not exist. The driver creates it, and each replay thus needs a path of its own.
2. For EEG and MEG, keep `--reports` on the same filesystem as the imports, so that the temporary analysis directories can share the committed response files.
3. The `--only` option selects suites as it does for preparation.

The driver recomputes the acoustic controls for the local acquisition clocks. For each EEG and MEG follow-up model, it saves a development report before it fits the model to the assessment data. The behavioral fits download the SUBTLEX-US frequency table separately and verify the digest recorded by the reported fits. The [behavioral](behavioral.qvr.md) and [neural](neural.qvr.md) guides describe the comparisons and their scoring units.

The following table gives the names of the reports that each suite writes.

| Suite | Reports |
| --- | --- |
| `spr`, `eye` | `behavior-<suite>-assessment.json` and `behavior-<suite>-lexical-assessment.json` |
| `eeg`, `meg` | `<suite>-assessment.json`, then `<suite>-<label>-development.json` and `<suite>-<label>-assessment.json` for each follow-up label |
| `fmri` | `fmri-10mm-assessment.json` and `fmri-6mm-assessment.json` |
| `pilots` | one directory per pilot outcome, named `pilot-<source>-<channel>`, with `fit.json` and `predictions.tsv` |

The EEG follow-up labels are `history`, `history-ar2`, `history-spatial`, `combined`, `combined-alternative`, and `combined-scale`. The MEG labels are the same without `history-spatial`, which gives 13 EEG reports and 11 MEG reports.

## Compare a replay with the reference reports

The `compare` subcommand takes the report directory of a replay.

```sh
python -m examples.recordings.benchmarks.reproduce compare --reports work/recordings/replay
```

The benchmark archive holds the reference report for each of the 24 EEG and MEG fits under `reference/`. The command pairs every replayed EEG and MEG report in the directory with the reference of the same name and compares the two field by field. Two numeric values $a$ and $b$ match when

$$
|a-b|\le 10^{-10}\,\max\big\{1,\ |a|,\ |b|\big\}, \tag{1}
$$

that is, within a relative and an absolute tolerance of $10^{-10}$. The scored fields are the densities, differences, listener intervals, per-run scores, coefficient norms, and fitted autoregressive coefficients of every model in a report, and the fitted settings (the selected penalties and gain) must be equal.

The command writes `comparison.json` to the report directory and lists there the reference reports that were not replayed. It exits with status 1 when a score or a fitted setting differs or a model is missing from the replay. It reports differences in input digests and design fields without treating them as failures, because the digest of a locally recomputed input can change with its metadata while the arrays it holds stay equal.

## Replays of the reported fits

We replayed the reported results from the archived predictors, suite by suite, with the following outcomes.

- For MEG, a fresh import of the pool reproduced the event tables, packed responses, and sensor geometry of the reported fits, and `compare` matched all 108,719 numeric values in the 11 MEG reference reports.
- For EEG, the 13 reference reports score the 59 orthonormal coordinates of the average-reference range of the 60-channel montage. They reproduce all 3,653 numeric values and every fitted setting of the fits behind the EEG tables.
- For the behavioral suites, a replay reproduced every split count and every mean log density in the Natural Stories and Provo tables to six decimal places.
- For the pilots, a replay reproduced the training count, held-out count, and difference in each pilot row to the reported precision.
- For fMRI, a replay through the Time Series fMRI operators reproduced all 30 held-out means at each of the 10 mm and 6 mm radii exactly, with the listener sets and selected penalties of the reported fits.

The archive holds no reference reports for the behavioral, fMRI, and pilot fits, so `compare` does not cover them. Read their replays against the tables in the [behavioral](behavioral.qvr.md) and [neural](neural.qvr.md) guides. The archives of the [v0.1.0 release](https://github.com/aaronstevenwhite/parser-linking/releases/tag/v0.1.0) belong to a different analysis, whose EEG reports score the 60 average-referenced channels as separate coordinates.

## Reference environment

The behavioral, MEG, and pilot results come from fits with Python 3.14.2, Lairs 0.10.5, MNE 1.13.2, NumPy 2.5.5, and SciPy 1.18.1, with Quivers at commit `18b57d0518ad59746c239be1eec0f6f68f2ef9a9`, which the 0.89.0 release contains. The fitters in this repository run under Quivers 0.97.0 and load the Time Series packages pinned by the examples lock, as described in the [set-up instructions](../recordings.qvr.md#set-up-the-tools).

The predictor environment used PyTorch 2.11.0, Transformers 5.27.0, tokenizers 0.23.3, safetensors 0.8.0, and huggingface-hub 2.6.0. The GPU runs used the CUDA 12.8 PyTorch build. A replay reads the archived predictor tables and can thus run in a separate CPU environment.

When comparing numerical results across machines, keep the dataset and predictor digests fixed and record the dependency versions and the arithmetic backend. The EEG and MEG replays above met the tolerance in (1), though other linear algebra backends might differ by more.

## Regenerate the parser predictors

A replay starts from the archived predictors, whereas the steps in this section recompute them. Recomputation requires the FeatureMG source archive, the checkpoint, and the lexicon, none of which is public, so the commands record how the archived tables were computed. The parser guide states [what can be replicated without them](parsers.qvr.md#reference-inputs). The GPT-2 tables need only public inputs, so step 4 can be run on its own.

1. Import the recordings with the [`prepare` command](#prepare-the-public-recordings). It writes an `events.tsv` for each recording, which is the only recording file that the parser and the language model read.

2. Create an environment for the parser, apart from the one that fits the responses. Unpack the source archive and set `FEATUREMG` to the directory that contains `trf_tenure/`.

   ```sh
   python3.14 -m venv .venv-parser
   . .venv-parser/bin/activate
   python -m pip install \
     'quivers @ git+https://github.com/quivers-dev/quivers@27bf1ac14e896c21da752dcfaa2baa315ce3b401' \
     numpy scipy torch==2.11.0 transformers==5.27.0 tokenizers==0.23.3 \
     safetensors==0.8.0 huggingface-hub==2.6.0
   export PYTHONPATH="$FEATUREMG"
   shasum -a 256 "$CHECKPOINT" "$LEXICON"
   ```

   Compare the two digests, and that of the source archive, with the ones in the [parser guide](parsers.qvr.md#reference-inputs). The archived rich tables came from this Quivers commit and source archive. The archived ordinary tables came from Quivers at `e0b843452c27386a799ac138d04be50c918d931a` and a separate export of the parser source, for which no digest is recorded. The comparison in step 5 thus tests whether the source archive gives the same ordinary readouts.

3. Compute the ordinary readouts for all 244 recordings and save them outside the recording directories, because the rich run writes to the same file names. Then compute the rich readouts for the EEG and MEG recordings.

   ```sh
   prepared=work/recordings/prepared
   tables=work/recordings/predictors
   save () {
     profile=$1; shift
     for recording in "$@"; do
       target="$tables/$profile/$(basename "$recording")"
       mkdir -p "$target"
       cp "$recording/parser_features.tsv" "$recording/parser_provenance.json" "$target/" || return
     done
   }

   python -m examples.recordings.benchmarks.shared.trf_features \
     "$prepared"/decoded/eeg-* "$prepared"/decoded/meg-* \
     "$prepared"/behavior-* "$prepared"/fmri-* "$prepared"/pilot-* \
     --checkpoint "$CHECKPOINT" --lexicon "$LEXICON"
   save ordinary "$prepared"/decoded/eeg-* "$prepared"/decoded/meg-* \
     "$prepared"/behavior-* "$prepared"/fmri-* "$prepared"/pilot-*

   python -m examples.recordings.benchmarks.shared.trf_features \
     "$prepared"/decoded/eeg-* "$prepared"/decoded/meg-* \
     --rich --checkpoint "$CHECKPOINT" --lexicon "$LEXICON"
   save native "$prepared"/decoded/eeg-* "$prepared"/decoded/meg-*
   ```

   The adapter sets the beam and the other search limits, so they need no options. Pass `--device cuda` or `--device mps` to run the lexical model on a GPU.

4. Score the words under GPT-2 for every recording except the pilots, whose models do not use surprisal.

   ```sh
   python -m examples.recordings.benchmarks.shared.word_surprisal \
     "$prepared"/decoded/eeg-* "$prepared"/decoded/meg-* \
     "$prepared"/behavior-* "$prepared"/fmri-* --model gpt2
   ```

5. Compare the parser tables with the archived ones.

   ```sh
   archive=examples/recording_benchmark_data/data/parser-linking-predictors.zip
   for table in "$tables"/*/*/parser_features.tsv; do
     name=${table#"$tables"/}
     unzip -p "$archive" "$name" | cmp -s - "$table" || echo "differs: $name"
   done
   ```

   The five pilot tables are always listed, because the archived ones hold only the Merge and Move counts and the two indicators, whereas the adapter writes five further readouts. Compare their first six columns.

   The other tables may be listed as well, since the lexical model's arithmetic depends on the device and the PyTorch version, and a small change in a score can change which analyses the beam retains. Compare their values in that case. Each `parser_provenance.json` records the digests of the event table, checkpoint, and lexicon, which locates a difference in the inputs.

   As a guide to the size of such differences, we regenerated the ordinary table for the fMRI chapter on an Apple GPU with PyTorch 2.15.0. The failure and truncation indicators were equal to the archived ones at every word, and 11 of the 2,102 words had a readout that differed by more than 0.001. The largest difference was 0.16, in parse depth, and the largest difference in an expected Merge count was 0.01.

6. Fit the responses from the new tables in the [recording environment](../recordings.qvr.md#set-up-the-tools). The `fit` subcommand reads only the published archive, so a fit from new tables calls the fitters directly, with the commands in the [behavioral guide](behavioral.qvr.md#fit-and-assess) and the [neural guide](neural.qvr.md#eeg-and-meg-pools). These read the predictor files in each recording directory.

   Copy the files from `$tables/ordinary` back into the recording directories for the first assessments and the history comparisons, and from `$tables/native` for the combined ones. The [replay driver](../../benchmarks/reproduce.py) lists the options of every reported fit.

The predictors of the factorial comparisons have their own steps in the [factorial run guide](neural/factorial_runs.qvr.md#regenerate-the-predictor-tables).
