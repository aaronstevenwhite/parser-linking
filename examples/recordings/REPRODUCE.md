# Reproduce the recording benchmarks

Run from the checkout root in the [recording environment](README.md#set-up-the-tools). The benchmark driver builds the same analysis inputs used by the individual examples and runs the development and assessment comparisons with their original flags.

## Prepare the public recordings

```sh
python -m examples.recordings.reproduce prepare \
  --prepared work/recordings/prepared --cache work/recordings/cache
```

The downloaders check the source files against the release manifests and digests in [Recording data in Layers](MAPPING.md). The imports write Lairs repositories, ordered word tables and, where used, packed response arrays. The full EEG and MEG response sources require about 110 GB of downloads, plus space for audio and the local Layers datasets. Add `--only spr eye fmri` to prepare the smaller pooled datasets. Use `--only eeg`, `--only meg` or `--only pilots` to prepare just one other suite. Rerunning preparation at the same path reuses completed imports.

## Replay the fits

Place the original `parser-linking-predictors.zip` artifact in `examples/recordings/benchmark_data/data/`. The exact archive is currently available to the project locally. Its SHA-256 is `13f40474eb3eaa9f654ecd3301d7d483c570a49d7d0e08c003c599b6e7461e11`. The [benchmark data package](benchmark_data/qvr.toml) declares the archive and its [lock](benchmark_data/qvr.lock) records its BLAKE3 digest. The fitter reads the pinned bytes through Quivers and checks each feature table against its digest and the digest of the imported word table.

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

## Regenerate the parser predictors

The fits use the measured features from the locked archive. Regenerating those features requires the original checkpoint and lexicon listed in the [parser guide](PARSERS.md), plus the matching FeatureMG runtime. The original measures use the FeatureMG source from the ordinary TRF export with Quivers 0.79.2. The native EEG and MEG measures use the TRF source export with SHA-256 `6f738fd8fcf262b39db09c97633580904e1725d2942c85e39922d2588a3d3f32` and Quivers 0.79.4. That export supports both `state_summaries=True` and `dependency_readouts=True`. The two engine revisions share the same checkpoint and lexicon. The native extraction uses `parser_features --backend trf --rich`. Model fitting uses the workspace's Quivers 0.88.0 pin. Keep the parser and fitting environments separate.

The parser runtimes and learned model inputs have no public download in this workspace. The public ParsePort pilot provides a separate worked analysis of prefix derivations.
