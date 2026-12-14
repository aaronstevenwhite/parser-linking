# Fitting parser predictors to public recordings

A self-paced reading duration refers to a word. A sampled signal can reflect activity following several words. We link the behavioral data by word identifier and evaluate the neural predictors on the acquisition clock. The [behavioral benchmark](behavioral/README.md) pools responses across readers and texts. The [neural benchmark](neural/README.md) explains the source models, the recording pools, and the held-out comparisons. The [replication guide](REPRODUCE.md) gives the commands for preparing the full pools and replaying the historical benchmarks and the GPT-2 and OLMo 2 factorial fits.

The table lists the collections available to those analyses. The neural guide reports which recordings enter each actual fit.

| Recording | Available pool |
| --- | --- |
| Self-paced reading | All 10 Natural Stories and the eligible reading durations |
| Eye tracking | All 55 Provo passages and the eligible first-pass fixation and gaze-duration observations |
| EEG | All 39 eligible Alice listening recordings with the 60 common EEG electrodes |
| MEG | A 196-acquisition MEG-MASC inventory with 208 common axial gradiometers. The imports retain the annotated story stretches. |
| fMRI | All 28 listeners and all six regional series at both published sphere radii (6 mm and 10 mm) from the public Alice ROI release. Each series has 362 retained frames. |

## Set up the tools

Use Python 3.14 or later in an environment with the Quivers runtime used by the workspace. The runtime is recorded in [the runtime pin](../../.github/quivers-runtime). To create an environment for the worked examples, run these commands from the repository root.

```sh
python -m venv .venv
. .venv/bin/activate
QVR_REV=$(cat .github/quivers-runtime)
python -m pip install "quivers[layers] @ git+https://github.com/quivers-dev/quivers.git@$QVR_REV" numpy scipy mne
python -m pip install torch 'transformers>=4.57,<6'
```

The importer caches each archive under `work/recordings/cache` in the commands below. It writes the local repository under `lairs/` in each prepared directory. The accompanying TSV files mirror the event and observation rows. [Recording data in Layers](MAPPING.md) gives the data revisions, clocks, and record structure.

Follow the [parser setup](PARSERS.md) to obtain the inputs for the pooled benchmarks. The commands below run the smaller pilots and can be used to check alignment before preparing a pool.

### Obtain parser measures for the pilots

The public ParsePort release provides a model trained to emit Minimalist Grammar (MG) derivations. Download the [ParsePort model archive](https://dhstatic.hum.uu.nl/mg-parser/model.tar.gz) and install its inference dependencies. The adapter checks the archive against the release it supports.

```sh
mkdir -p work/recordings/models
curl -fL https://dhstatic.hum.uu.nl/mg-parser/model.tar.gz -o work/recordings/models/model.tar.gz
```

Define this shell function for the five pilots in the behavioral and neural guides. It accepts a data directory and writes `parser_features.tsv` and `parser_provenance.json` there. Use `--device cuda` or `--device mps` if that device is available for the inference backend.

```sh
parse_words () {
  python -m examples.recordings.shared.parser_features \
    --backend parseport --checkpoint work/recordings/models/model.tar.gz "$@"
}
```

ParsePort parses each successive prefix as an input in its own right. Its merge and move counts summarize the returned prefix derivation. Where a prefix does not yield a valid derivation, the adapter records a failure indicator. If a causal feature-based MG model and its lexicon are already available, use the `trf` backend to obtain expected merge and move counts at individual parser steps. The two backends differ in which structures their counts describe. The model and backend in `parser_provenance.json` identify the quantities estimated in a specific run. The pilot tables use the causal model. To reproduce their parser predictors, follow the [causal parser setup](PARSERS.md), then use this definition of `parse_words`.

```sh
parse_words () {
  python -m examples.recordings.shared.parser_features \
    --backend trf --lexicon "$LEXICON" --checkpoint "$CHECKPOINT" "$@"
}
```

## Single-recording pilots

Use a pilot to check reading or listening data before preparing a pool. The behavioral and neural guides give the commands for the respective recordings.

- [Self-paced reading and eye tracking](behavioral/README.md#single-recording-pilots)
- [EEG, MEG, and fMRI](neural/README.md#single-recording-pilots)

## Inspect a pilot fit

The [pilot importer](shared/import_recordings.py) retains source versions, word identifiers, observation units, and clocks in a local Lairs repository. A behavioral preparation can include several readers. The [pilot fitter](shared/fit_recording.py) selects one run and verifies the match between its committed word sequence and the parser tables.

For each pilot, we fit a baseline and a model with merge and move counts. Both include word length and indicators for parser failure and search truncation. In the sampled models, an impulse is anchored at each word onset. The length, duration, and parser measures are anchored at the word offset, after the parser has received the current word. We apply the same lag basis at each of those anchors. Behavioral fits read the features for the current word. The observed reading duration, gaze duration, or first-pass fixation enters the likelihood. We hold out the last fifth of observations by default and estimate standardization and residual scale on the training portion. The coefficient penalty is fixed.

`fit.json` gives the coefficient estimates and the mean held-out log density under each model. A positive difference favors the model with parser measures for the held-out portion of this run. `predictions.tsv` gives the observations and predictions in source units, with the held-out rows flagged. A duration prediction is the conditional median. A fixation prediction is a probability. A sampled prediction is a conditional mean. The [QVR programs](shared/recording_models.qvr.md) evaluate the held-out log densities after fitting.

The pilots use one reader or listener and one held-out interval or sequence per fit. The resulting differences describe prediction within those recordings. An analysis of generalization to new readers or stories would require holding out those readers or stories.
