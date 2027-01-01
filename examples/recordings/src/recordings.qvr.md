---
title: "Fitting parser predictors to public recordings"
description: "A guide to fitting the measures that an incremental parser assigns to words to public recordings of reading and listening, from setting up the tools to replaying the reported fits."
---

The measures that an incremental parser assigns to words cannot be compared directly with a recording of reading or listening. The parser's measures are indexed by word: the number of operations a word triggered, the uncertainty of the parser before the word, the change in the set of analyses after it. A recording is indexed differently, since a self-paced reading time or a first-pass fixation refers to one word, whereas a sample of an EEG, MEG, or fMRI signal refers to a time on an acquisition clock and can reflect activity that follows several words.

Relating the two thus requires two choices beyond the parser itself: (i) a link between word-level measures and the coordinates of the response; and (ii) a score that compares a model with the measures to a model without them. These examples make both choices with the packages of this workspace, using five public recordings. Behavioral responses are linked to parser measures by word identifier, and predictors of sampled signals are placed on the acquisition clock at the time the parser could have computed them. A baseline model is then compared with a model that adds parser measures, and both are scored by the log density they assign to observations held out from fitting.

Let $H$ be the held-out observations and $\hat\theta_m$ the parameters of model $m$ estimated on the remaining data. Every table in these guides reports the *mean held-out log density*

$$
\bar\ell_m=\frac{1}{|H|}\sum_{i\in H}\log p_m\big(y_i\mid\hat\theta_m\big) \tag{1}
$$

in nats per observation, or the difference $\Delta=\bar\ell_{\mathrm{parser}}-\bar\ell_{\mathrm{base}}$. A positive $\Delta$ favors the parser model on those observations. The held-out unit differs by analysis (the end of one run, readers and texts, listeners, or stories), and each guide states its unit.

The numbers in the tables are illustrative output: they show what the commands produce and allow a replay to be checked, and they support no claim about how people process sentences. The parser behind them completes fewer than half of the [treebank sentences on which we tested it](recordings/parsers.qvr.md#accuracy-of-the-parser). A test of a theory of processing would need a more accurate parser, several training runs of it, and recordings that played no part in developing the models.

The other guides divide the material as follows.

- The [behavioral guide](recordings/behavioral.qvr.md) pools reading times and eye movements across readers and texts and scores the models on readers and texts reserved from fitting.
- The [neural guide](recordings/neural.qvr.md) fits source models to the EEG and MEG pools and a vascular model to the fMRI pool, and scores them on reserved listeners or stories.
- The [factorial design](recordings/neural/factorial.qvr.md) crosses 44 parser measures with language-model expectations on the EEG and MEG pools, and the [factorial run guide](recordings/neural/factorial_runs.qvr.md) gives its commands.
- [Recording data in Layers](recordings/mapping.qvr.md) describes the source releases, clocks, and stored records, and [Parser readouts](recordings/parsers.qvr.md) describes the parsers and their measures.
- The [replication guide](recordings/reproduce.qvr.md) fetches the derived predictor archives, prepares the public recordings, and replays the fits of this example.
- The [reference list](recordings/references.qvr.md) collects the works cited across these guides.

The following table lists, for each kind of recording, the collection available to the analyses. The behavioral and neural guides state which recordings enter each fit.

| Recording | Available pool |
| --- | --- |
| Self-paced reading | All 10 Natural Stories ([Futrell et al., 2021](https://doi.org/10.1007/s10579-020-09503-7)) and the eligible reading durations |
| Eye tracking | All 55 Provo passages ([Luke & Christianson, 2018](https://doi.org/10.3758/s13428-017-0908-4)) and the eligible first-pass fixation and gaze-duration observations |
| EEG | All 39 eligible Alice listening recordings ([Bhattasali et al., 2020](https://aclanthology.org/2020.lrec-1.15/)) with the 60 common EEG electrodes |
| MEG | A 196-acquisition MEG-MASC inventory ([Gwilliams et al., 2023](https://doi.org/10.1038/s41597-023-02752-5)) with 208 common axial gradiometers. The imports retain the annotated story stretches. |
| fMRI | All 28 listeners and all six regional series at both published sphere radii (6 mm and 10 mm) from the public [Alice region-of-interest archive](https://sites.lsa.umich.edu/cnllab/2016/06/11/data-sharing-fmri-timecourses-story-listening/), with the word intervals of the Alice datasets ([Bhattasali et al., 2020](https://aclanthology.org/2020.lrec-1.15/)). Each series has 362 retained frames. |

## Set up the tools

Use Python 3.14 or later. To create an environment for the worked examples, run these commands from the repository root.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install 'quivers[layers]>=0.100' numpy scipy mne
qvr lock --package examples/examples
python -m pip install torch 'transformers>=4.57,<6'
```

The first install line provides the Quivers runtime, the Layers store, and the numerical libraries that the importers and fitters use. The lock command records the release of the [Time Series](https://github.com/quivers-dev/timeseries) workspace and of its members, and the fitters read the QVR modules from those pins.

The second install line provides the inference dependencies for the public parser and the language-model scorers. A replay from the predictor archives can omit it. The [reference environment](recordings/reproduce.qvr.md#reference-environment) lists the versions behind the fits of this example.

Run every command in these guides from the repository root. The importer caches each source archive under `work/recordings/cache`. In each prepared directory, it writes a local [Layers](https://quivers.dev/api/layers/) repository under `lairs/` with [Lairs](https://github.com/layers-pub/lairs), the Layers client that the `layers` extra installs, and it writes TSV files that mirror the event and observation rows. [Recording data in Layers](recordings/mapping.qvr.md) gives the data revisions, clocks, and record structure.

### Obtain parser measures for the pilots

A pilot needs a table of parser measures for its words. The public ParsePort release provides a model trained to emit Minimalist Grammar (MG) derivations. The following commands download the [ParsePort model archive](https://dhstatic.hum.uu.nl/mg-parser/model.tar.gz), which the adapter checks against the digest of the release it supports.

```sh
mkdir -p work/recordings/models
curl -fL https://dhstatic.hum.uu.nl/mg-parser/model.tar.gz -o work/recordings/models/model.tar.gz
```

The five pilots in the behavioral and neural guides call the shell function `parse_words`, which the next block defines. The function accepts one or more data directories and writes `parser_features.tsv` and `parser_provenance.json` in each. Add `--device cuda` or `--device mps` if that device is available.

```sh
parse_words () {
  python -m examples.recordings.benchmarks.shared.parseport_features \
    --checkpoint work/recordings/models/model.tar.gz "$@"
}
```

ParsePort parses each successive prefix as an input in its own right, and its Merge and Move counts summarize the derivation returned for that prefix. Where a prefix does not yield a valid derivation, the adapter records a failure indicator. A backend may declare measures beyond the two counts, and the table then has a column for each. The adapter stops with an error if the readout of a word lacks a declared measure, and a word that gave the parser no input receives zeros in every count and measure with `parser_failed` set to 1.

If [FeatureMG](recordings/parsers.qvr.md#causal-feature-based-parser), a causal feature-based MG parser, is available with its checkpoint and lexicon, the `trf` backend gives expected Merge and Move counts at individual parser steps. The two backends thus count operations in different structures, and the model and backend recorded in `parser_provenance.json` identify the quantities estimated in a specific run.

The pilot tables in these guides use the causal model. To reproduce their parser predictors, follow the [causal parser setup](recordings/parsers.qvr.md#causal-feature-based-parser) and then use the following definition of `parse_words`.

```sh
parse_words () {
  python -m examples.recordings.benchmarks.shared.trf_features \
    --lexicon "$LEXICON" --checkpoint "$CHECKPOINT" "$@"
}
```

The pooled benchmarks read their measures from the published predictor archives, with the commands in the [replication guide](recordings/reproduce.qvr.md).

## Single-recording pilots

A pilot fits one run of one recording. Use it to check that reading or listening data align with the parser tables before preparing a pool. The behavioral and neural guides give the commands for their respective recordings.

- [Self-paced reading and eye tracking](recordings/behavioral/pilots.qvr.md#single-recording-pilots)
- [EEG, MEG, and fMRI](recordings/neural/pilots.qvr.md#single-recording-pilots)

## Inspect a pilot fit

The [pilot importer](../benchmarks/shared/import_recordings.py) retains source versions, word identifiers, observation units, and clocks in a local Lairs repository. A behavioral preparation can include several readers. The [pilot fitter](../benchmarks/shared/fit_recording.py) selects one run, the first by default or the one named by `--run`, and verifies that its committed word sequence matches the parser tables.

Each pilot fits a baseline and a model that adds the Merge and Move counts. Both models include the word-length predictor $\log(1+\text{length in characters})$ and indicators for parser failure and search truncation. Behavioral fits read the features of the current word, and the observed reading duration, gaze duration, or first-pass fixation enters the likelihood.

In the sampled models, a unit impulse is anchored at each word onset, whereas word length, word duration, the two indicators, and the two counts are anchored at the word offset, since the parser has received the current word only then. The same lag basis applies at each anchor. The [pilot likelihoods](recordings/shared/recording_models.qvr.md) define the linear predictor, the lag basis, and the three observation models.

The fitter holds out the last fifth of the observations by default (`--holdout 0.2`) and estimates the standardization, coefficients, and residual scale on the training portion, with the coefficient penalty fixed (`--penalty 10`). The two models thus share the split, the standardization rule, and the penalty, and they differ in the two count predictors. The fitter rejects a holdout fraction outside the open interval from 0 to 0.5, a penalty that is not positive and finite, and a channel with fewer than 30 observations.

`fit.json` gives the coefficient estimates and the mean held-out log density in (1) under each model, with their difference in `heldout_log_density_difference`. `predictions.tsv` gives the observations and predictions in source units, with the held-out rows flagged. A duration prediction is the conditional median, a fixation prediction is a probability, and a sampled prediction is a conditional mean.

A pilot uses one reader or listener and one held-out stretch of one run. Its difference thus describes prediction later in the same recording. The pooled fits reserve readers, listeners, texts, and stories because a pilot cannot show whether a difference extends to new readers or new stories.

## References

- Bhattasali, S., Brennan, J., Luh, W.-M., Franzluebbers, B., & Hale, J. (2020). The Alice datasets: fMRI & EEG observations of natural language comprehension. *Proceedings of the Twelfth Language Resources and Evaluation Conference*, 120–125. [aclanthology.org/2020.lrec-1.15](https://aclanthology.org/2020.lrec-1.15/)
- Futrell, R., Gibson, E., Tily, H. J., Blank, I., Vishnevetsky, A., Piantadosi, S. T., & Fedorenko, E. (2021). The Natural Stories corpus: A reading-time corpus of English texts containing rare syntactic constructions. *Language Resources and Evaluation*, 55(1), 63–77. [doi:10.1007/s10579-020-09503-7](https://doi.org/10.1007/s10579-020-09503-7)
- Gwilliams, L., Flick, G., Marantz, A., Pylkkänen, L., Poeppel, D., & King, J.-R. (2023). Introducing MEG-MASC a high-quality magneto-encephalography dataset for evaluating natural speech processing. *Scientific Data*, 10, 862. [doi:10.1038/s41597-023-02752-5](https://doi.org/10.1038/s41597-023-02752-5)
- Luke, S. G., & Christianson, K. (2018). The Provo Corpus: A large eye-tracking corpus with predictability norms. *Behavior Research Methods*, 50(2), 826–833. [doi:10.3758/s13428-017-0908-4](https://doi.org/10.3758/s13428-017-0908-4)
