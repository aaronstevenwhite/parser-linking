---
title: "Recording data in Layers"
description: "How recordings are represented in Layers so that a response model knows, for every observation, which stimulus words could have affected it and when."
---

A response model needs to know, for every observation, which stimulus words could have affected it and when. The five public recordings give this information in different coordinates. A self-paced reading duration is tied to a word and has no time of its own, and an eye-tracking report is tied to an interest area within a passage that is visible all at once. An EEG or MEG sample and an fMRI volume are tied to a time on an acquisition clock, on which the words also have onsets and offsets.

Each recording is stored in [Layers](https://quivers.dev/api/layers/) with both coordinates (word identity and acquisition time), so that the parser reads the stimulus as it was presented and the response model reads each observation where the source recorded it.

The [recording importer](../../benchmarks/shared/import_recordings.py) builds these stores. Its first argument selects one of five sources (`spr`, `eye`, `eeg`, `meg`, `fmri`), and its second gives an output directory, which must not exist. The following command imports the self-paced reading source.

```sh
python -m examples.recordings.benchmarks.shared.import_recordings spr work/recordings/spr --cache work/recordings/cache
```

The importer downloads each source file from its original repository into `--cache` and verifies it against the digest of the pinned release. It reads BrainVision EEG and KIT MEG files with MNE and resamples the selected channels with SciPy. The readers that need no MNE and the NEMAR fetchers are in its [library module](../../benchmarks/shared/public_recordings.py).

The sections below give the coordinates of each source, then the stored records, and then the preparation of recording pools with their signal arrays and geometry.

## Coordinates and responses

The following table lists the default selections for the single-recording pilots and the coordinates retained for each acquisition. Each row keeps the coordinates of its source. For instance, the MEG export retains time in the original recording even though the example starts within it.

| Example | Stimulus coordinate | Response coordinate |
| --- | --- | --- |
| Self-paced reading | Natural Stories item 1, identified by its published word zones | Two complete reading records. Duration is the observed keypress interval in seconds. Each reveal time is the sum of the preceding intervals. |
| Eye tracking | Provo text 1 in the full published passage. All words become visible at trial onset. | The interest-area report identifies first-pass skips and observed first fixations. Gaze duration is the first-run dwell time in seconds, conditional on first-pass fixation. |
| EEG | Alice in Wonderland, participant `sub-001`, first 90 s of NEMAR `nm000180` v1.1.2 | Sensor 27 in microvolts, converted from 500 to 20 Hz. The word onsets and the sensor measurements use the same recording clock. |
| MEG | MEG-MASC `sub-01`, `ses-0`, `task-0` of NEMAR `nm000229` v1.0.2 | Axial gradiometer `MEG 001` in femtotesla, converted from 1000 to 20 Hz. The window starts 1 s before the first story word and ends at the earliest word-list annotation. |
| fMRI | Alice in Wonderland, scanner-relative word intervals in OpenNeuro `ds002322` 1.0.4 | The 10 mm left anterior temporal lobe ROI from participant 18. The source provides 362 successive volumes at 2 s intervals, starting 20 s into the scanner clock because the first ten volumes were omitted from this release. |

### Reading

Natural Stories ([Futrell et al., 2021](https://doi.org/10.1007/s10579-020-09503-7)) reports a reading time for each word a reader revealed, and those times are the observed responses. The corpus reports no presentation clock, so the importer derives one. If a reader spent $d_1,\dots,d_K$ seconds on the $K$ words of a story, word $k$ was revealed at

$$
\tau_k=\sum_{j<k}d_j, \tag{1}
$$

and it stayed on screen for $d_k$ seconds. The clock in (1) is thus a function of the responses. The behavioral models link durations by word identifier and make no use of it.

In Provo ([Luke & Christianson, 2018](https://doi.org/10.3758/s13428-017-0908-4)), the complete passage includes words that lack eligible interest-area rows. These words remain in the stimulus, so the parser reads the passage that the reader saw. An observed first-pass skip has a binary response and a word anchor, and first fixation time is recorded for fixated words when the source provides it. The [Natural Stories source](https://github.com/languageMIT/naturalstories) is licensed under CC BY-NC-SA 4.0 and the [Provo source](https://osf.io/sjefs/) under CC BY 4.0.

### EEG and MEG

The Alice EEG recordings ([Bhattasali et al., 2020](https://aclanthology.org/2020.lrec-1.15/); [EEG release](https://nemar.org/dataset/nm000180?v=v1.1.2)) and the MEG-MASC recordings ([Gwilliams et al., 2023](https://doi.org/10.1038/s41597-023-02752-5); [MEG release](https://nemar.org/dataset/nm000229?v=v1.0.2)) publish word onsets and durations on the clock of each recording. The importer converts a channel sampled at $f$ Hz to 20 Hz by polyphase [resampling](https://en.wikipedia.org/wiki/Sample-rate_conversion) with the rational factor $20/f$ in lowest terms (1/25 for EEG and 1/50 for MEG). It rejects a source rate for which no such rational factor reproduces 20 Hz to within $10^{-10}$. Sample $n$ of the result has time

$$
t_n=n/20 \tag{2}
$$

seconds from the start of the recording. A word with onset $\tau^{\mathrm{on}}$ and duration $d$ has offset $\tau^{\mathrm{off}}=\tau^{\mathrm{on}}+d$ on the same clock, and the response models compare $t_n$ with these two anchors. EEG values are stored in microvolts and MEG values in femtotesla.

In the MEG recordings, some story sequences have gaps in their published timed word indices. The parser starts a new fragment at the first documented word after each gap. The original positions, sequence IDs, and acquisition times remain in the records.

### fMRI

The fMRI word intervals and the regional series come from two releases of the same experiment: the [word annotations](https://github.com/OpenNeuroDatasets/ds002322/blob/1.0.4/code/annotations.tsv) of the Alice datasets ([Bhattasali et al., 2020](https://aclanthology.org/2020.lrec-1.15/)), and the [region-of-interest archive](https://sites.lsa.umich.edu/cnllab/2016/06/11/data-sharing-fmri-timecourses-story-listening/) published by Jonathan Brennan's laboratory. The word table is CC0 and the archive is CC BY 4.0. Volume $i$ of the 362 in a series, counting from zero, has time

$$
t_i=20+2i \tag{3}
$$

seconds on the scanner clock, on which the word intervals are also expressed.

The word table leaves contraction fragments untimed, and the importer joins these fragments to their timed host for parsing. It retains one untimed full word at the preceding offset and one word with a reversed interval at its recorded onset, and the word metadata record those two timing decisions. The sentence boundaries come from the Alice EEG sentence annotations by lexical alignment. The EEG times in those annotations stay on the EEG recording clock and do not enter the fMRI word intervals.

## Local repository

The importer writes one acquisition session per run. The session records its clock, links the stimulus and response streams, and identifies readers by local pseudonyms. The source recording is an external media reference. Scalar exports store response values in local annotation layers, and the pooled analyses use the packed arrays described [below](#signal-arrays-and-geometry).

The expression holds the displayed or spoken words, and its segmentation records hold UTF-8 byte spans and acquisition-clock time spans. Word-identity annotations give the source word ID and sentence position, whereas response annotations use a time anchor when the acquisition reports one and a token anchor when an observation is tied only to a word. Each time anchor identifies the session and the media stream, and nanosecond fields retain the source timing precision alongside the millisecond fields.

Three files outside the store index it.

1. `recording.json` indexes the records and pins the local commit under `lairs/`. The response model and the TSV export both read that commit.
2. `events.tsv` has one row per stimulus word per run.
3. `observations.tsv` has, for scalar imports, one row per measured response and channel.

A behavioral row joins to an event by run and word ID, whereas a sample joins to the run by time. Every analysis in the [recording guide](../recordings.qvr.md) links parser measures to responses through one of these two joins.

## Preparing recording pools

A pooled analysis needs the same channels in the same order for every recording. To set that order, the [pool planner](../../benchmarks/neural/prepare_neural_pool.py) reads the released inventories and channel tables before any response values. It writes the runs, source releases, participant splits, and the ordered intersection of the usable primary channels to an output directory, which must not exist. Add `--stimuli`, as in the following command, to export the lexical inputs without downloading the raw recordings.

```sh
python -m examples.recordings.benchmarks.neural.prepare_neural_pool work/recordings/pool \
  --cache work/recordings/cache --stimuli
```

The pinned releases contain 39 EEG recordings with published word annotations and the required BrainVision files, and 196 MEG runs with word annotations, KIT data, and channel tables. The common channel lists contain 60 EEG electrodes and 208 MEG axial gradiometers.

The inventory assigns subject 1 to development and marks every fifth eligible subject, counting from the second eligible ID, for evaluation. The EEG fit uses its participant labels and assigns additional development listeners by subject ID, whereas the MEG fit uses the task split and holds out task 3. The [neural guide](neural.qvr.md#held-out-units) states the resulting partitions.

Use the listed subject, session, and task numbers to prepare an individual run. The data cache and output paths can be anywhere writable. The three commands below prepare one EEG recording, one MEG run, and the fMRI pool.

```sh
python -m examples.recordings.benchmarks.shared.import_recordings eeg work/recordings/eeg-2 \
  --cache work/recordings/cache --subject 2 --full \
  --channels work/recordings/pool/eeg-channels.txt

python -m examples.recordings.benchmarks.shared.import_recordings meg work/recordings/meg-2-0-3 \
  --cache work/recordings/cache --subject 2 --session 0 --task 3 --full \
  --channels work/recordings/pool/meg-channels.txt

python -m examples.recordings.benchmarks.shared.import_recordings fmri work/recordings/fmri-pool \
  --cache work/recordings/cache --subject all --all-rois
```

The EEG importer resamples each eligible chapter recording on its acquisition clock and retains its published timed-word annotations. The MEG importer creates a separate response stream for each continuous story stretch between word lists, with acquisition times preserved across stretches. Alice fMRI provides six region time courses at each of two sphere radii from 28 archive subjects, all of whom heard the same chapter.

The fMRI command above selects 10 mm by default. To prepare the 6 mm pool, add `--roi-radius 6` and use a separate output directory. The importer marks constant region series directly from the source, including the all-zero series at both radii for subject 33.

The [replay driver](../../benchmarks/reproduce.py) issues these commands for every run of every pool, as the [replication guide](reproduce.qvr.md#prepare-the-public-recordings) describes.

### Signal arrays and geometry

The full EEG and MEG importers commit the response media record to Lairs along with the digest of the signal and a relative path to an array under `signals/`. The array has one row per sample and one column per channel, and the coordinates in `times_s` are the times in (2). `read_signal(directory, run_id)` checks both that array and its geometry against the SHA-256 digests in the commit.

The importer uses the same representation for the optional multiregion fMRI response. When all response values are stored as arrays, the TSV response export has only a header.

The [source model](neural/meeg_models.qvr.md#the-source-model-for-eeg-and-meg) needs the position of each sensor in head coordinates. Alice EEG records a CapTrak coordinate system in meters and the offline average reference, and the geometry file retains the published electrode positions, fiducials, and cap placement scheme ([Alice EEG geometry and references](https://github.com/nemarDatasets/nm000180)). The MEG geometry file gives the coil position and basis read by MNE from the KIT header. It also records the static device-to-head transform computed from the recorded marker coils and the digitized landmarks, when those files are present ([MEG-MASC geometry](https://github.com/nemarDatasets/nm000229)).

The fMRI response file identifies each region by anatomical label and records its sphere radius. The region-of-interest archive provides the regional time courses as averages. The importer reads those averages and records their labels and radius. Since the archive gives no voxel-level data, the stored response leaves the voxel-level sampling operator unspecified.

[Parser readouts](parsers.qvr.md) describes the measures that are joined to these word tables, and the [behavioral](behavioral.qvr.md) and [neural](neural.qvr.md) guides describe the models that read both the measures and the responses.

## References

- Bhattasali, S., Brennan, J., Luh, W.-M., Franzluebbers, B., & Hale, J. (2020). The Alice datasets: fMRI & EEG observations of natural language comprehension. *Proceedings of the Twelfth Language Resources and Evaluation Conference*, 120–125. [aclanthology.org/2020.lrec-1.15](https://aclanthology.org/2020.lrec-1.15/)
- Futrell, R., Gibson, E., Tily, H. J., Blank, I., Vishnevetsky, A., Piantadosi, S. T., & Fedorenko, E. (2021). The Natural Stories corpus: A reading-time corpus of English texts containing rare syntactic constructions. *Language Resources and Evaluation*, 55(1), 63–77. [doi:10.1007/s10579-020-09503-7](https://doi.org/10.1007/s10579-020-09503-7)
- Gwilliams, L., Flick, G., Marantz, A., Pylkkänen, L., Poeppel, D., & King, J.-R. (2023). Introducing MEG-MASC a high-quality magneto-encephalography dataset for evaluating natural speech processing. *Scientific Data*, 10, 862. [doi:10.1038/s41597-023-02752-5](https://doi.org/10.1038/s41597-023-02752-5)
- Luke, S. G., & Christianson, K. (2018). The Provo Corpus: A large eye-tracking corpus with predictability norms. *Behavior Research Methods*, 50(2), 826–833. [doi:10.3758/s13428-017-0908-4](https://doi.org/10.3758/s13428-017-0908-4)
