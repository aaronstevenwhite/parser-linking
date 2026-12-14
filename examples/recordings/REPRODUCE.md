# Reproduce the recording benchmarks

Run from the checkout root in the [recording environment](README.md#set-up-the-tools). The benchmark driver rebuilds the public recording pools and reruns the historical fits from locked predictor tables. The [factorial replay guide](neural/FACTORIAL-RUNS.md) gives the corresponding commands for the GPT-2 and OLMo 2 EEG and MEG comparisons.

## Prepare the public recordings

```sh
python -m examples.recordings.reproduce prepare \
  --prepared work/recordings/prepared --cache work/recordings/cache
```

The downloaders check the source files against the release manifests and digests in [Recording data in Layers](MAPPING.md). The imports write Lairs repositories, ordered word tables and, where used, packed response arrays. The full EEG and MEG response sources require about 110 GB of downloads, plus space for audio and the local Layers datasets. Add `--only spr eye fmri` to prepare the smaller pooled datasets. Use `--only eeg`, `--only meg` or `--only pilots` to prepare just one other suite. Rerunning preparation at the same path reuses completed imports.

## Replay the historical fits

Place the original `parser-linking-predictors.zip` artifact in `examples/recordings/benchmark_data/data/`. The workspace provides the lock for this archive. Request the archive from the authors. It currently has no public download. Its SHA-256 is `13f40474eb3eaa9f654ecd3301d7d483c570a49d7d0e08c003c599b6e7461e11`. The [benchmark data package](benchmark_data/qvr.toml) declares the archive and its [lock](benchmark_data/qvr.lock) records its BLAKE3 digest. The fitter reads the pinned bytes through Quivers and checks each feature table against its digest and the digest of the imported word table.

```sh
PREDICTOR_ARCHIVE=/path/to/parser-linking-predictors.zip
mkdir -p examples/recordings/benchmark_data/data
cp "$PREDICTOR_ARCHIVE" examples/recordings/benchmark_data/data/parser-linking-predictors.zip
python -m examples.recordings.reproduce fit \
  --prepared work/recordings/prepared --cache work/recordings/cache \
  --reports work/recordings/replay
```

The `--only` options also apply to fitting. Choose a new path for `--reports` on each run. For EEG and MEG, keep that path on the same filesystem as the imports so the temporary analysis directories can share the committed response files. The driver recomputes the acoustic controls for the local acquisition clocks. It saves a development report before fitting each follow-up model to the assessment data. The individual [behavioral](behavioral/README.md) and [neural](neural/README.md) guides describe the comparisons and their scoring units.

The archive holds the original FeatureMG readouts and GPT-2 predictors keyed by run and word. Word strings, recording arrays, source corpora, and model weights are excluded. The behavior fits download the SUBTLEX-US frequency table separately and verify the digest recorded by the original runs.

In a fresh import, the EEG and MEG event tables, packed responses, and sensor geometry matched the original data. We compared 3,653 common EEG metrics and 108,719 common MEG metrics with the archived reports and obtained the same values. Six EEG reports differed in their acoustic-sidecar digests despite matching scores. These checks covered the EEG and MEG historical fits. The driver also has commands for the behavioral and fMRI benchmarks and the pilots.

## Reference environment

We used Python 3.14.2, Lairs 0.10.5, MNE 1.13.2, NumPy 2.5.5, and SciPy 1.18.1 with the workspace Quivers pin (`18b57d0518ad59746c239be1eec0f6f68f2ef9a9`, version 0.88.0) for the recording fits. The predictor environment used PyTorch 2.11.0, Transformers 5.27.0, tokenizers 0.23.3, safetensors 0.8.0, and huggingface-hub 2.6.0. The GPU runs used the CUDA 12.8 PyTorch build. The fit replay uses the archived predictor tables and can run in a separate CPU environment. When comparing numerical results across machines, keep the dataset and predictor digests fixed and record the dependency versions and arithmetic backend.

## Regenerate the parser predictors

The fits use the measured features from the locked archive. Regenerating those features requires the original checkpoint and lexicon listed in the [parser guide](PARSERS.md), plus the matching FeatureMG runtime. The original and rich predictors use two FeatureMG source exports, described in the [parser guide](PARSERS.md). The parser source, fitted checkpoint, and fitted lexicon have no public download in this workspace. The public ParsePort pilot provides a worked analysis of prefix derivations from a separately trained parser.
