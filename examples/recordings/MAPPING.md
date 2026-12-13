# Recording data in Layers

A self-paced reading response refers to a word, and an EEG sample refers to a time on the recording clock. We store both coordinates in Layers so that the parser and the response model can use the stimulus as it was presented.

```sh
python examples/recordings/import_recordings.py spr work/recordings/spr --cache work/recordings/cache
```

The first argument selects one of the five sources below, and the output directory must be new. The importer verifies each cached source against its SHA-256 digest. It reads BrainVision EEG and KIT MEG with MNE and resamples the selected channels with SciPy.

## Coordinates and responses

The table lists the selections used in the worked fits and the coordinates retained for each acquisition. For instance, the MEG export retains time in the original recording even though the example starts within it.

| Example | Stimulus coordinate | Response coordinate |
| --- | --- | --- |
| Self-paced reading | Natural Stories item 1, identified by its published word zones | Two complete reading records. Duration is the observed keypress interval in seconds. Each reveal time is the sum of the preceding intervals. |
| Eye tracking | Provo text 1 in the full published passage. All words become visible at trial onset. | The interest-area report identifies first-pass skips and observed first fixations. Gaze duration is the first-run dwell time in seconds, conditional on first-pass fixation. |
| EEG | Alice in Wonderland, participant `sub-001`, first 90 s of NEMAR `nm000180` v1.1.2 | Sensor 27 in microvolts, converted from 500 to 20 Hz. The word onsets and the sensor measurements use the same recording clock. |
| MEG | MEG-MASC `sub-01`, `ses-0`, `task-0` of NEMAR `nm000229` v1.0.2 | Axial gradiometer `MEG 001` in femtotesla, converted from 1000 to 20 Hz. The window starts 1 s before the first story word and ends at the earliest word-list annotation. |
| fMRI | Alice in Wonderland, scanner-relative word intervals in OpenNeuro `ds002322` 1.0.4 | The 10 mm left anterior temporal lobe ROI from participant 18. The source provides 362 successive volumes at 2 s intervals, starting 20 s into the scanner clock because the first ten volumes were omitted from this release. |

The Natural Stories and Provo source files are licensed under CC BY-NC-SA 4.0 and CC BY 4.0, respectively. Natural Stories RTs are observed responses. Their cumulative sum provides a derived presentation clock. Provo’s complete passage includes words that lack eligible interest-area rows. These words remain in the stimulus. An observed first-pass skip carries a binary response and a word anchor. First fixation time is recorded for fixated words when the source provides it. [Natural Stories source](https://github.com/languageMIT/naturalstories) · [Provo source](https://osf.io/sjefs/)

In the MEG example, some story sequences have gaps in their published timed word indices. The parser starts a new fragment at the first documented word after each gap. The original positions, sequence IDs, and acquisition times remain in the records. [EEG release](https://nemar.org/dataset/nm000180?v=v1.1.2) · [MEG release](https://nemar.org/dataset/nm000229?v=v1.0.2)

The fMRI word intervals and ROI series come from separate releases of the same experiment. The word table leaves contraction fragments untimed. The importer joins these fragments to their timed host for parsing. It retains one untimed full word at the preceding offset and one word with a reversed interval at its recorded onset. The word metadata records those two timing decisions. Alice EEG sentence annotations provide the sentence boundaries by lexical alignment. EEG times are kept on the EEG recording clock. The fMRI word table is CC0 and the ROI release is CC BY 4.0. [Word annotations](https://github.com/OpenNeuroDatasets/ds002322/blob/1.0.4/code/annotations.tsv) · [Author’s ROI release](https://sites.lsa.umich.edu/cnllab/2016/06/11/data-sharing-fmri-timecourses-story-listening/)

## Local repository

The importer writes one acquisition session per run. The session names its clock and links the stimulus and response streams. The source recording is an external media reference. The sample or word-level response values are in the local annotation layers. The session uses local pseudonyms for reader identities.

The expression holds the displayed or spoken words. Its segmentation records hold UTF-8 byte spans and acquisition-clock time spans. Word-identity annotations carry the source word ID and sentence position. Response annotations use a time anchor when the acquisition reports one and a token anchor when an observation is tied only to a word. Each time anchor names the session and the media stream. Nanosecond fields retain the source timing precision alongside the millisecond fields.

`recording.json` indexes the records and pins the local commit under `lairs/`. The response model and the TSV export both read that commit. `events.tsv` has one row per stimulus word per run, and `observations.tsv` has one row per measured response and channel. A behavioral row joins to an event by run and word ID. A sample joins to the run by time.
