# Fitting parser predictors to public recordings

We use five recordings to show how to align parser measures to observations. In self-paced reading and eye tracking, an observation refers to a particular word. In EEG, MEG, and fMRI, a sample can reflect activity following several word onsets. We link behavioral data by word identifier and construct the sampled predictors on the acquisition clock recorded for each run.

Each fit selects one run from a public dataset. The behavioral importers can prepare more than one reader. The [importer](import_recordings.py) retains the source version, word identifiers, observation units, and clock in a local Lairs repository. The [parser adapter](parser_features.py) reads the words in stimulus order and writes a row of features per word. The [fitter](fit_recording.py) reads the recording from Lairs and checks that the parser features join by run and word identifier.

The [full behavioral benchmark](BEHAVIOR.md) fits across readers and texts, while the [pooled neural analyses](NEURAL.md) use the source and observation models in [the literate QVR program](neural_models.qvr.md). The smaller runs on this page allow a local check of the same data sources before fitting the pools.

## Set up the tools

Use Python 3.14 or later in an environment with the Quivers runtime used by the workspace. The runtime is recorded in [the runtime pin](../../.github/quivers-runtime). To create an environment for the worked examples, run these commands from the repository root.

```sh
python -m venv .venv
. .venv/bin/activate
QVR_REV=$(cat .github/quivers-runtime)
python -m pip install "quivers[layers] @ git+https://github.com/quivers-dev/quivers.git@$QVR_REV" numpy scipy mne
```

The importer caches each archive under `work/recordings/cache` in the commands below. It writes the local repository under `lairs/` in each prepared directory. The accompanying TSV files mirror the event and observation rows. [Recording data in Layers](MAPPING.md) gives the data revisions, clocks, and record structure.

### Obtain parser measures

The public ParsePort release provides a model trained to emit Minimalist Grammar (MG) derivations. Download the [ParsePort model archive](https://dhstatic.hum.uu.nl/mg-parser/model.tar.gz) and install its inference dependencies. The adapter checks the archive against the release it supports.

```sh
python -m pip install torch 'transformers>=4.57,<6'
mkdir -p work/recordings/models
curl -fL https://dhstatic.hum.uu.nl/mg-parser/model.tar.gz -o work/recordings/models/model.tar.gz
```

Define this shell function for the five commands below. It accepts a data directory and writes `parser_features.tsv` and `parser_provenance.json` there. Use `--device cuda` or `--device mps` if that device is available for the inference backend.

```sh
parse_words () {
  python examples/recordings/parser_features.py \
    --backend parseport --checkpoint work/recordings/models/model.tar.gz "$@"
}
```

ParsePort parses each successive prefix as an input in its own right. Its merge and move counts summarize the returned prefix derivation. Where a prefix does not yield a valid derivation, the adapter records a failure indicator. If a causal feature-based MG model and its lexicon are already available, use the `trf` backend to obtain expected merge and move counts at individual parser steps. The two backends differ in which structures their counts describe. The model and backend in `parser_provenance.json` identify the quantities estimated in a specific run. See [the parser setup](PARSERS.md) for the optional causal backend and its dependencies.

```sh
python examples/recordings/parser_features.py work/recordings/spr \
  --backend trf --lexicon /path/to/lexicon.json --checkpoint /path/to/checkpoint
```

## Self-paced reading

The Natural Stories dataset provides a presentation order and the time between successive word reveals. We use item 1 and select a reader from the prepared runs. The fitter uses the first run by default or the run named by `--run`. Adding the measured intervals yields elapsed presentation times. The duration likelihood uses the positive interval in seconds as the response and links each interval to the word that was visible during it.

```sh
python examples/recordings/import_recordings.py spr work/recordings/spr --cache work/recordings/cache
parse_words work/recordings/spr
python examples/recordings/fit_recording.py work/recordings/spr \
  --outcome duration --channel reading_time --output work/recordings/spr/fit
```

[Source data and license](https://github.com/languageMIT/naturalstories)

## Eye tracking

The Provo Corpus provides the word regions and first-pass behavior for a paragraph displayed as a whole. For a selected reader of item 1, we ask whether each region received a first-pass fixation. The same preparation also yields positive gaze durations for regions that were fixated, so we can fit a duration model conditional on fixation. We use text order to split these observations between fitting and evaluation. Fixation timestamps, when present, remain on the observation rows.

```sh
python examples/recordings/import_recordings.py eye work/recordings/eye --cache work/recordings/cache
parse_words work/recordings/eye
python examples/recordings/fit_recording.py work/recordings/eye \
  --outcome fixation --channel fixated --output work/recordings/eye/fixation
python examples/recordings/fit_recording.py work/recordings/eye \
  --outcome duration --channel gaze_duration --output work/recordings/eye/duration
```

[Source data and license](https://osf.io/sjefs/)

## EEG

The Alice in Wonderland EEG recording contains word annotations on the acquisition clock. We use a 90-second window of subject 001 and resample channel `27` to 20 Hz. The temporal response function (TRF) uses triangular basis functions whose peaks range from 0.1 to 0.7 seconds after the predictor's anchor. The response is expressed in microvolts.

```sh
python examples/recordings/import_recordings.py eeg work/recordings/eeg --cache work/recordings/cache
parse_words work/recordings/eeg
python examples/recordings/fit_recording.py work/recordings/eeg \
  --outcome amplitude --channel 27 --output work/recordings/eeg/fit
```

[Source data and BIDS metadata](https://github.com/nemarDatasets/nm000180)

## MEG

MEG-MASC provides word onsets aligned to the listening recording. We use subject 01, session 0, and task 0, and fit the TRF to one axial gradiometer (`MEG 001`). We retain up to 90 seconds from the first continuous story stretch, resample it to 20 Hz, and express it in femtotesla. When a gap in the word annotations interrupts the parser input, parsing resumes from the first word with evidence after that gap.

```sh
python examples/recordings/import_recordings.py meg work/recordings/meg --cache work/recordings/cache
parse_words work/recordings/meg
python examples/recordings/fit_recording.py work/recordings/meg \
  --outcome amplitude --channel 'MEG 001' --output work/recordings/meg/fit
```

[Source data and license](https://osf.io/ag3kj/) · [BIDS metadata](https://github.com/nemarDatasets/nm000229)

## fMRI

The Alice in Wonderland fMRI example uses subject 18 and the 10-mm left anterior temporal lobe region of interest (`LATL`). The published region series contains one observation per 2-second repetition interval. Its first ten volumes were discarded, which places the first retained value 20 seconds after the start of acquisition. We use word times from the accompanying stimulus annotations and convolve each word predictor with the double-gamma hemodynamic response function. An untimed transcript word remains in the parser input. Its measures do not become time-locked predictors. A valid onset with a missing offset enters the onset baseline.

```sh
python examples/recordings/import_recordings.py fmri work/recordings/fmri --cache work/recordings/cache
parse_words work/recordings/fmri
python examples/recordings/fit_recording.py work/recordings/fmri \
  --outcome amplitude --channel LATL --output work/recordings/fmri/fit
```

[Regional time courses and license](https://sites.lsa.umich.edu/cnllab/2016/06/11/data-sharing-fmri-timecourses-story-listening/) · [Stimulus annotations and BIDS metadata](https://openneuro.org/datasets/ds002322/versions/1.0.4)

## Inspect the fits

For each example, we fit a baseline and a model with merge and move counts. Both include word length and indicators for parser failure and search truncation. In the sampled models, an impulse is anchored at each word onset. The length, duration, and parser measures are anchored at the word offset, after the parser has received the current word. We apply the same lag basis at each of those anchors. Behavioral fits read the features for the current word. The observed reading duration, gaze duration, or first-pass fixation enters the likelihood. We hold out the last fifth of observations by default and estimate standardization and residual scale on the training portion. The coefficient penalty is fixed.

`fit.json` gives the coefficient estimates and the mean held-out log density under each model. A positive difference favors the model with parser measures for the held-out portion of this run. `predictions.tsv` gives the observations and predictions in source units, with the held-out rows flagged. A duration prediction is the conditional median. A fixation prediction is a probability. A sampled prediction is a conditional mean. The [QVR programs](recording_models.qvr.md) evaluate the held-out log densities after fitting.

These examples use one reader or listener and one held-out interval or sequence per fit. The resulting differences describe prediction within those recordings. An analysis of generalization to new readers or stories would require holding out those readers or stories.

## Pilot results

The table reports fits from the causal feature-based parser, using the default split, channels, and penalty. The last column subtracts the baseline's mean held-out log density from that of the model with Merge and Move counts, in nats per observation. We obtain a lower held-out score with the count predictors in each run.

| Outcome | Training observations | Held-out observations | Difference |
| --- | ---: | ---: | ---: |
| Natural Stories reading time | 858 | 215 | −0.00440 |
| Provo first-pass fixation | 45 | 11 | −0.01925 |
| Provo gaze duration | 30 | 7 | −0.04324 |
| Alice EEG amplitude | 1,440 | 360 | −0.00075 |
| MEG-MASC amplitude | 643 | 161 | −0.00024 |
| Alice fMRI left anterior temporal lobe amplitude | 290 | 72 | −0.00747 |

The estimates compare two predictor sets on a selected portion of each recording. Further analyses could test whether another parser measure, a different observation model, or additional training recordings changes the held-out comparison.
