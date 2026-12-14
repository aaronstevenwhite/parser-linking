# Fitting parser predictors to public recordings

An incremental parser assigns measures to words: how many operations a word triggered, how uncertain the parser was before it, how much the set of analyses changed after it. A recording assigns values to something else. A self-paced reading time or a first-pass fixation refers to one word, whereas a sample of an EEG, MEG, or fMRI signal refers to a time on an acquisition clock and can reflect activity that follows several words. Testing whether parser measures predict a response thus requires two commitments beyond the parser itself: (i) a link between word-level measures and the coordinates of the response; and (ii) a comparison that could come out against the measures.

These examples make both commitments on five public recordings. We link behavioral responses by word identifier and place predictors of sampled signals on the acquisition clock at the time the parser could have computed them. We then compare a baseline model with a model that adds parser measures, scoring both by the log density they assign to observations held out from fitting. Let $H$ be the held-out observations and $\hat\theta_m$ the parameters of model $m$ estimated on the remaining data. Every table in these guides reports the *mean held-out log density*

$$
\bar\ell_m=\frac{1}{|H|}\sum_{i\in H}\log p_m\big(y_i\mid\hat\theta_m\big) \tag{1}
$$

in nats per observation, or the difference $\Delta=\bar\ell_{\mathrm{parser}}-\bar\ell_{\mathrm{base}}$. A positive $\Delta$ favors the parser model on those observations. What counts as held out differs by analysis (the end of one run, readers and texts, listeners, or stories), and each guide states its unit.

The guides are organized as follows.

- The [behavioral benchmark](behavioral/README.md) pools reading times and eye movements across readers and texts and assesses on readers and texts reserved from fitting.
- The [neural benchmark](neural/README.md) fits source models to the EEG and MEG pools and a vascular model to the fMRI pool, and assesses on reserved listeners or stories.
- The [factorial design](neural/FACTORIAL.md) crosses 44 parser measures with language-model expectations on the EEG and MEG pools, and the [factorial run guide](neural/FACTORIAL-RUNS.md) gives its commands.
- [Recording data in Layers](MAPPING.md) describes the source releases, clocks, and stored records, and [Parser readouts](PARSERS.md) describes the parsers and their measures.
- The [replication guide](REPRODUCE.md) fetches the derived predictor archives, prepares the public recordings, and replays the reported fits.
- The [reference list](REFERENCES.md) collects the works cited across these guides.

The table lists the collections available to the analyses. The benchmark guides report which recordings enter each fit.

| Recording | Available pool |
| --- | --- |
| Self-paced reading | All 10 Natural Stories ([Futrell et al., 2021](https://doi.org/10.1007/s10579-020-09503-7)) and the eligible reading durations |
| Eye tracking | All 55 Provo passages ([Luke & Christianson, 2018](https://doi.org/10.3758/s13428-017-0908-4)) and the eligible first-pass fixation and gaze-duration observations |
| EEG | All 39 eligible Alice listening recordings ([Bhattasali et al., 2020](https://aclanthology.org/2020.lrec-1.15/)) with the 60 common EEG electrodes |
| MEG | A 196-acquisition MEG-MASC inventory ([Gwilliams et al., 2023](https://doi.org/10.1038/s41597-023-02752-5)) with 208 common axial gradiometers. The imports retain the annotated story stretches. |
| fMRI | All 28 listeners and all six regional series at both published sphere radii (6 mm and 10 mm) from the public Alice region-of-interest release ([Brennan et al., 2016](https://doi.org/10.1016/j.bandl.2016.04.008)). Each series has 362 retained frames. |

## Set up the tools

Use Python 3.14 or later. To create an environment for the worked examples, run these commands from the repository root.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install 'quivers[layers]==0.89.0' numpy scipy mne
python -m pip install torch 'transformers>=4.57,<6'
```

The first install line provides the Quivers runtime, the Layers store, and the numerical libraries that the importers and fitters use. The second provides the inference dependencies for the public parser and the language-model scorers, and a replay from the predictor archives does not need it. The [reference environment](REPRODUCE.md#reference-environment) lists the versions behind the reported fits.

All commands in these guides run from the repository root. The importer caches each source archive under `work/recordings/cache` and writes a local repository under `lairs/` in each prepared directory, with TSV files that mirror the event and observation rows. [Recording data in Layers](MAPPING.md) gives the data revisions, clocks, and record structure.

### Obtain parser measures for the pilots

A pilot needs a table of parser measures for its words. The public ParsePort release provides a model trained to emit Minimalist Grammar (MG) derivations. Download the [ParsePort model archive](https://dhstatic.hum.uu.nl/mg-parser/model.tar.gz). The adapter checks the archive against the release it supports.

```sh
mkdir -p work/recordings/models
curl -fL https://dhstatic.hum.uu.nl/mg-parser/model.tar.gz -o work/recordings/models/model.tar.gz
```

Define this shell function for the five pilots in the behavioral and neural guides. It accepts one or more data directories and writes `parser_features.tsv` and `parser_provenance.json` in each. Add `--device cuda` or `--device mps` if that device is available.

```sh
parse_words () {
  python -m examples.recordings.shared.parser_features \
    --backend parseport --checkpoint work/recordings/models/model.tar.gz "$@"
}
```

ParsePort parses each successive prefix as an input in its own right, and its Merge and Move counts summarize the derivation returned for that prefix. Where a prefix does not yield a valid derivation, the adapter records a failure indicator. If a causal feature-based MG model and its lexicon are available, the `trf` backend instead gives expected Merge and Move counts at individual parser steps. The two backends thus count operations in different structures, and the model and backend recorded in `parser_provenance.json` identify the quantities estimated in a specific run. The pilot tables in these guides use the causal model. To reproduce their parser predictors, follow the [causal parser setup](PARSERS.md#causal-feature-based-parser), then use this definition of `parse_words`.

```sh
parse_words () {
  python -m examples.recordings.shared.parser_features \
    --backend trf --lexicon "$LEXICON" --checkpoint "$CHECKPOINT" "$@"
}
```

The pooled benchmarks read their measures from the published predictor archives. The [replication guide](REPRODUCE.md) gives that route.

## Single-recording pilots

A pilot fits one run of one recording. Use it to check that reading or listening data align with the parser tables before preparing a pool. The behavioral and neural guides give the commands for the respective recordings.

- [Self-paced reading and eye tracking](behavioral/README.md#single-recording-pilots)
- [EEG, MEG, and fMRI](neural/README.md#single-recording-pilots)

## Inspect a pilot fit

The [pilot importer](shared/import_recordings.py) retains source versions, word identifiers, observation units, and clocks in a local Lairs repository. A behavioral preparation can include several readers. The [pilot fitter](shared/fit_recording.py) selects one run, the first by default or the one named by `--run`, and verifies that its committed word sequence matches the parser tables.

For each pilot, we fit a baseline and a model that adds the Merge and Move counts. Both include log word length and indicators for parser failure and search truncation. Behavioral fits read the features of the current word, and the observed reading duration, gaze duration, or first-pass fixation enters the likelihood. In the sampled models, a unit impulse is anchored at each word onset, and word length, word duration, the two indicators, and the two counts are anchored at the word offset, after the parser has received the current word. The same lag basis applies at each anchor. The [pilot likelihoods](shared/recording_models.qvr.md) define the linear predictor, the lag basis, and the three observation models.

We hold out the last fifth of the observations by default (`--holdout 0.2`) and estimate the standardization, coefficients, and residual scale on the training portion. The coefficient penalty is fixed (`--penalty 10`). Both models thus share everything except the two count predictors.

`fit.json` gives the coefficient estimates and the mean held-out log density in (1) under each model, with their difference in `heldout_log_density_difference`. `predictions.tsv` gives the observations and predictions in source units, with the held-out rows flagged. A duration prediction is the conditional median, a fixation prediction is a probability, and a sampled prediction is a conditional mean.

A pilot uses one reader or listener and one held-out stretch of one run. Its difference thus describes prediction later in the same recording. It cannot speak to new readers or new stories, and the pooled benchmarks reserve those units for that reason.

## References

- Bhattasali, S., Brennan, J., Luh, W.-M., Franzluebbers, B., & Hale, J. (2020). The Alice datasets: fMRI & EEG observations of natural language comprehension. *Proceedings of the Twelfth Language Resources and Evaluation Conference*, 120-125. [aclanthology.org/2020.lrec-1.15](https://aclanthology.org/2020.lrec-1.15/)
- Brennan, J. R., Stabler, E. P., Van Wagenen, S. E., Luh, W.-M., & Hale, J. T. (2016). Abstract linguistic structure correlates with temporal activity during naturalistic comprehension. *Brain and Language*, 157-158, 81-94. [doi:10.1016/j.bandl.2016.04.008](https://doi.org/10.1016/j.bandl.2016.04.008)
- Futrell, R., Gibson, E., Tily, H. J., Blank, I., Vishnevetsky, A., Piantadosi, S. T., & Fedorenko, E. (2021). The Natural Stories corpus: A reading-time corpus of English texts containing rare syntactic constructions. *Language Resources and Evaluation*, 55(1), 63-77. [doi:10.1007/s10579-020-09503-7](https://doi.org/10.1007/s10579-020-09503-7)
- Gwilliams, L., Flick, G., Marantz, A., Pylkkänen, L., Poeppel, D., & King, J.-R. (2023). Introducing MEG-MASC a high-quality magneto-encephalography dataset for evaluating natural speech processing. *Scientific Data*, 10, 862. [doi:10.1038/s41597-023-02752-5](https://doi.org/10.1038/s41597-023-02752-5)
- Luke, S. G., & Christianson, K. (2018). The Provo Corpus: A large eye-tracking corpus with predictability norms. *Behavior Research Methods*, 50(2), 826-833. [doi:10.3758/s13428-017-0908-4](https://doi.org/10.3758/s13428-017-0908-4)
