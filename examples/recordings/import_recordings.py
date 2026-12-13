"""Import one of five public language recordings into Layers."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from collections.abc import Iterator
from difflib import SequenceMatcher
from hashlib import sha256
from pathlib import Path
import math
import re
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen
from zipfile import ZipFile

from layers_recordings import Observation, Recording, Word, write_layers


_NATURAL = (
    "https://raw.githubusercontent.com/languageMIT/naturalstories/"
    "4700daad696e942f5aba23c957a7423d0de66612/naturalstories_RTS"
)
_PROVO = "https://osf.io/sjefs/"
_PROVO_NORMS = "https://osf.io/download/e4a2m/"
_PROVO_EYE = "https://osf.io/download/a32be/"
_FMRI = "https://raw.githubusercontent.com/OpenNeuroDatasets/ds002322/1.0.4/code/annotations.tsv"
_FMRI_ROI = (
    "https://drive.usercontent.google.com/download?"
    "id=0By_8Ci8eoDI4Q3NwUEFPRExIeG8&export=download&confirm=t"
    "&resourcekey=0-ARwdq-glqHM9Eh_CjHWI3A"
)
_EEG_STEM = "sub-001/eeg/sub-001_task-alicelistening"
_MEG_STEM = "sub-01/ses-0/meg/sub-01_ses-0_task-0"
_EEG = f"https://data.nemar.org/nm000180/v1.1.2/{_EEG_STEM}"
_MEG = f"https://data.nemar.org/nm000229/v1.0.2/{_MEG_STEM}"
_END_SENTENCE = re.compile(r"[.!?][\"'’”)]*$")


def fetch(cache: Path, name: str, url: str, digest: str | None = None) -> Path:
    """Download a source artifact once and verify its SHA-256 when available."""
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / name

    def check(candidate):
        if digest is not None:
            with candidate.open("rb") as data:
                actual = sha256()
                while block := data.read(1024 * 1024):
                    actual.update(block)
            if actual.hexdigest() != digest:
                raise ValueError(
                    f"{candidate.name} failed the published SHA-256 check."
                )

    if path.is_file():
        check(path)
        return path
    request = Request(url, headers={"User-Agent": "QVR parser-linking data example"})
    with NamedTemporaryFile(dir=cache, delete=False) as output:
        temp = Path(output.name)
        try:
            with urlopen(request, timeout=60) as response:
                copyfileobj(response, output)
            output.close()
            check(temp)
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)
    return path


def table(
    path: Path, delimiter: str = "\t", encoding: str = "utf-8-sig"
) -> Iterator[dict[str, str]]:
    with path.open(encoding=encoding, newline="") as source:
        yield from csv.DictReader(source, delimiter=delimiter)


def _sentence_indices(forms: list[str]) -> list[tuple[str, int]]:
    sentence, position = 1, 1
    coordinates = []
    for form in forms:
        coordinates.append((str(sentence), position))
        if _END_SENTENCE.search(form):
            sentence += 1
            position = 1
        else:
            position += 1
    return coordinates


def _number(text: str | None) -> float | None:
    try:
        result = float(text)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def natural_stories(cache: Path, item: int, participants: int) -> list[Recording]:
    tokens_url = f"{_NATURAL}/all_stories.tok"
    times_url = f"{_NATURAL}/processed_RTs.tsv"
    tokens = fetch(
        cache,
        "natural-stories-tokens.tsv",
        tokens_url,
        "0e4e9bd4708aaa01d8bea342696bb83cedff679c09184545483f6f3f4ba8aca3",
    )
    reading_times = fetch(
        cache,
        "natural-stories-rts.tsv",
        times_url,
        "208ee6c451f3827734d5b2de32b91e2cf3bd76aa177c412cb426373fa7d50b22",
    )
    words = {
        int(row["zone"]): row["word"]
        for row in table(tokens)
        if int(row["item"]) == item
    }
    by_reader = defaultdict(dict)
    for row in table(reading_times):
        if int(row["item"]) == item:
            zone = int(row["zone"])
            if _number(row["RT"]) is not None:
                if zone not in words or row["word"] != words[zone]:
                    raise ValueError(
                        f"Reading time and stimulus differ at item {item}, zone {zone}."
                    )
                by_reader[row["WorkerId"]][zone] = float(row["RT"]) / 1000
    ordered_zones = sorted(words)
    coordinates = _sentence_indices([words[zone] for zone in ordered_zones])
    result = []
    for values in by_reader.values():
        if set(values) != set(words) or any(value <= 0 for value in values.values()):
            continue
        run_id = f"natural-stories-{item}-r{len(result) + 1:02}"
        events, observations = [], []
        time = 0.0
        for zone, (sentence, position) in zip(ordered_zones, coordinates, strict=True):
            duration = values[zone]
            word_id = str(zone)
            events.append(
                Word(word_id, words[zone], time, duration, sentence, position)
            )
            time += duration
            observations.append(
                Observation(f"rt-{zone}", time, duration, word_id, "reading_time")
            )
        result.append(
            Recording(
                run_id,
                "spr",
                "first word reveal; later reveals from cumulative keypress intervals",
                tokens_url,
                times_url,
                "CC-BY-NC-SA-4.0",
                events,
                observations,
                "second",
            )
        )
        if len(result) == participants:
            break
    if len(result) != participants:
        raise ValueError(
            f"Item {item} has only {len(result)} complete reading records."
        )
    return result


def provo(cache: Path, item: int, participants: int) -> list[Recording]:
    norms = fetch(
        cache,
        "provo-norms.csv",
        _PROVO_NORMS,
        "965fb72eab55f51e08fc1b5622638b85b1085976ff513e2a7bee4adbbd4e6489",
    )
    eye = fetch(
        cache,
        "provo-eye.csv",
        _PROVO_EYE,
        "38aedcb29bc9171009916eb2bcc2375729f104a2a1005c64a563da94b611b9e7",
    )
    text, coordinates = None, {}
    for row in table(norms, ",", "macroman"):
        if int(row["Text_ID"]) != item:
            continue
        text = row["Text"]
        coordinates[int(row["Word_Number"])] = (
            row["Sentence_Number"],
            int(row["Word_In_Sentence_Number"]),
        )
    if text is None:
        raise ValueError(f"Provo has no text {item}.")
    coordinates[1] = "1", 1
    forms = text.split()
    if set(coordinates) != set(range(1, len(forms) + 1)):
        raise ValueError(f"Text {item}'s word coordinates do not match the passage.")
    words = [
        Word(str(index), text, 0.0, 0.0, *coordinates[index])
        for index, text in enumerate(forms, 1)
    ]
    by_reader = {}
    for row in table(eye, ","):
        if _number(row["Text_ID"]) != item:
            continue
        reader = row["Participant_ID"]
        if reader not in by_reader:
            if len(by_reader) >= participants:
                continue
            by_reader[reader] = {}
        value = _number(row["Word_Number"])
        if value is None:
            continue
        word = int(value)
        if value != word:
            raise ValueError(f"Noninteger Provo word coordinate in text {item}.")
        if word not in coordinates or word in by_reader[reader]:
            raise ValueError(
                f"Provo has missing or repeated word coordinates in text {item}."
            )
        if _alignment_form(row["Word"]) != _alignment_form(forms[word - 1]):
            raise ValueError(
                f"Provo word and passage differ in text {item}, word {word}."
            )
        by_reader[reader][word] = row
    result = []
    for rows in by_reader.values():
        observations = []
        for word, row in sorted(rows.items()):
            skip = _number(row["IA_SKIP"])
            if skip not in {0, 1}:
                continue
            first_fix = _number(row["IA_FIRST_FIXATION_TIME"])
            onset = (
                first_fix / 1000 if first_fix is not None and first_fix >= 0 else None
            )
            observations.append(
                Observation(
                    f"fixation-{word}",
                    onset if skip == 0 else None,
                    float(1 - skip),
                    str(word),
                    "fixated",
                )
            )
            gaze = _number(row["IA_FIRST_RUN_DWELL_TIME"])
            if skip == 0 and gaze is not None and gaze > 0:
                observations.append(
                    Observation(
                        f"gaze-{word}", onset, gaze / 1000, str(word), "gaze_duration"
                    )
                )
        run_id = f"provo-{item}-r{len(result) + 1:02}"
        result.append(
            Recording(
                run_id,
                "eye",
                "passage trial onset; first fixation times from EyeLink",
                _PROVO_NORMS,
                _PROVO_EYE,
                "CC-BY-4.0",
                words,
                observations,
                "channel-specific",
            )
        )
    if len(result) != participants or any(not run.observations for run in result):
        raise ValueError(
            f"Text {item} lacks the requested {participants} usable eye records."
        )
    return result


def _neural_words(path: Path, modality: str, seconds: float) -> list[Word]:
    words = []
    fragments = {}

    for row in table(path):
        if row["trial_type"] != "word" or float(row["onset"]) >= seconds:
            continue
        if modality == "meg" and row["condition"] != "sentence":
            continue
        if modality == "eeg":
            identifier, sentence = row["word_index"], row["sentence_id"]
            position = int(row["position_in_sentence"])
            features = {
                key: row[key]
                for key in ("segment", "log_freq", "sound_power", "ngram_surprisal")
            }
        else:
            sequence = f"{row['story']}-{row['sequence_id']}"
            source_position = int(row["word_index"]) + 1
            identifier = f"{sequence}-{source_position}"
            fragment, previous, position = fragments.get(sequence, (0, 0, 0))
            if fragment == 0 or source_position != previous + 1:
                fragment += 1
                position = 0
            position += 1
            fragments[sequence] = fragment, source_position, position
            sentence = f"{sequence}-part-{fragment}"
            features = {key: row[key] for key in ("speech_rate", "voice", "sound_id")}
            features.update(
                {"source_sequence": sequence, "source_position": str(source_position)}
            )
        words.append(
            Word(
                identifier,
                row["word"],
                float(row["onset"]),
                float(row["duration"]),
                sentence,
                position,
                features,
            )
        )
    return words


def _sample_signal(
    raw, channel: str, seconds: float, scale: float, *, start_s: float = 0
) -> list[Observation]:
    from fractions import Fraction

    from scipy.signal import resample_poly

    target = 20
    frequency = raw.info["sfreq"]
    ratio = (Fraction(target) / Fraction(str(frequency))).limit_denominator()
    if not math.isclose(float(ratio) * frequency, target, abs_tol=1e-10):
        raise ValueError(
            f"The source sampling rate {frequency} cannot be converted to 20 Hz."
        )
    (signal,) = raw.get_data(
        picks=[channel], stop=min(raw.n_times, math.ceil(seconds * frequency))
    )
    values = resample_poly(signal, ratio.numerator, ratio.denominator) * scale
    return [
        Observation(f"sample-{index}", index / target, float(value), None, channel)
        for index, value in enumerate(values)
        if start_s <= index / target < seconds
    ]


def alice_eeg(cache: Path, seconds: float) -> list[Recording]:
    from mne.io import read_raw_brainvision

    base = _EEG_STEM.rsplit("/", 1)[-1]
    events_url, response = f"{_EEG}_events.tsv", f"{_EEG}_eeg.eeg"
    events = fetch(
        cache,
        f"{base}_events.tsv",
        events_url,
        "57347e7c0e5a0b8fac5b0cd6c6ce523fa251481214cd80bae256fd9aad45b540",
    )
    header = fetch(
        cache,
        f"{base}_eeg.vhdr",
        f"{_EEG}_eeg.vhdr",
        "86568dcbf992dd8942a048d460b71504d0fb09ac316412b090a1a85d6bc99efb",
    )
    fetch(
        cache,
        f"{base}_eeg.eeg",
        response,
        "e101562b63c01904cfe9637b84aa698bf01a8c90060e950a7ef4d6680b024da2",
    )
    fetch(
        cache,
        f"{base}_eeg.vmrk",
        f"{_EEG}_eeg.vmrk",
        "92784b05bc52b776d9248e3679585a86059b94fbd3714b09d5ac2359fe02c04a",
    )
    raw = read_raw_brainvision(header, preload=False, verbose="ERROR")
    words = _neural_words(events, "eeg", seconds)
    samples = _sample_signal(raw, "27", seconds, 1e6)
    return [
        Recording(
            "alice-eeg-sub001",
            "eeg",
            "recording sample zero; word onsets from the same EEG run",
            events_url,
            response,
            "CC-BY-4.0",
            words,
            samples,
            "microvolt",
            20,
        )
    ]


def masc_meg(cache: Path, seconds: float) -> list[Recording]:
    from mne.io import read_raw_kit

    base = _MEG_STEM.rsplit("/", 1)[-1]
    events_url, response = f"{_MEG}_events.tsv", f"{_MEG}_meg.con"
    events = fetch(
        cache,
        f"{base}_events.tsv",
        events_url,
        "8bdbdb3f630aa612c5667f501faccc38ac32be3c6ab08623e92f11878a4fb83c",
    )
    recording = fetch(
        cache,
        f"{base}_meg.con",
        response,
        "2b52436e880185d4f51195322a26b0848cf5243c9ded51dc30a1bd5dc5e1d018",
    )
    raw = read_raw_kit(recording, preload=False, verbose="ERROR")
    # Word-list trials are interleaved. Analyze the continuous first story stretch.
    rows = list(table(events))
    first_list = min(
        float(row["onset"]) for row in rows if row["condition"] == "word_list"
    )
    cutoff = min(seconds, first_list)
    words = _neural_words(events, "meg", cutoff)
    samples = _sample_signal(
        raw, "MEG 001", cutoff, 1e15, start_s=max(0.0, words[0].onset_s - 1)
    )

    return [
        Recording(
            "masc-meg-sub01-ses0-task0",
            "meg",
            "recording sample zero; word onsets from the same MEG run",
            events_url,
            response,
            "CC0-1.0",
            words,
            samples,
            "femtotesla",
            20,
        )
    ]


def _alignment_form(word: str) -> str:
    return "".join(char for char in word.casefold() if char.isalnum())


def _alice_timed_words(events: Path) -> list[tuple[str, dict]]:
    timed = []
    for i, row in enumerate(table(events), 1):
        start, stop = _number(row["Word Onset"]), _number(row["Word Offset"])
        if start is not None and stop is not None:
            fields = {**row, "start": start, "stop": stop}
            if stop < start:
                fields.update(
                    {"stop": start, "timing_status": "invalid offset; onset only"}
                )
            timed.append((str(i), fields))
            continue
        if start is not None or stop is not None or not timed:
            raise ValueError(f"Missing timing for Alice fMRI word {i}.")
        previous = timed[-1][1]
        fragment = row["Words"].lstrip("’'")
        if fragment in {"s", "d", "ll", "m", "re", "ve", "nt"}:
            suffix = "n't" if fragment == "nt" else "'" + fragment
            previous["Words"] += suffix
        elif fragment == "are":
            # This full word is in the published transcript without an interval.
            # Retain the word in the parser input at the preceding offset.
            timed.append(
                (
                    str(i),
                    {
                        **row,
                        "start": previous["stop"],
                        "stop": previous["stop"],
                        "timing_status": "untimed at preceding offset",
                    },
                )
            )
        else:
            raise ValueError(f"Unrecognized unaligned Alice fMRI token {i}.")
    return timed


def _alice_sentences(
    timed: list[tuple[str, dict]], eeg_events: Path
) -> list[tuple[str, int]]:
    pairs = list(table(eeg_events))
    eeg = [row for row in pairs if row["trial_type"] == "word"]
    align = SequenceMatcher(
        a=[_alignment_form(row["word"]) for row in eeg],
        b=[_alignment_form(row["Words"]) for _, row in timed],
        autojunk=False,
    )
    matching = {
        a + i: b + i for a, b, size in align.get_matching_blocks() for i in range(size)
    }
    if len(matching) < 0.85 * len(timed):
        raise ValueError(
            "The Alice chapter releases no longer match at most lexical positions."
        )
    ends = set()
    for i, row in enumerate(eeg[:-1]):
        if row["sentence_id"] == eeg[i + 1]["sentence_id"]:
            continue
        before = next(
            (matching[j] for j in range(i, max(-1, i - 4), -1) if j in matching), None
        )
        after = next(
            (matching[j] for j in range(i + 1, min(len(eeg), i + 5)) if j in matching),
            None,
        )
        if before is not None and after is not None and after > before:
            ends.add(after - 1)
    if len(ends) < 10:
        raise ValueError("Too few Alice sentence boundaries survive lexical alignment.")
    sentence, position = 1, 1
    result = []
    for i in range(len(timed)):
        result.append((str(sentence), position))
        if i in ends:
            sentence += 1
            position = 1
        else:
            position += 1
    return result


def alice_fmri(cache: Path, seconds: float | None) -> list[Recording]:
    events = fetch(
        cache,
        "alice-fmri-annotations.tsv",
        _FMRI,
        "6e25b0d85a1457a75c608f2a298dbef97172f83270eb35a82b43c92229d0e46c",
    )
    data = fetch(
        cache,
        "alice-fmri-roi.zip",
        _FMRI_ROI,
        "6f34cba9f4dc46c147dc736f20ed7b3c7cb3b655139aeece15d62df5b8120d2d",
    )
    eeg_events = fetch(
        cache,
        f"{_EEG_STEM.rsplit('/', 1)[-1]}_events.tsv",
        f"{_EEG}_events.tsv",
        "57347e7c0e5a0b8fac5b0cd6c6ce523fa251481214cd80bae256fd9aad45b540",
    )
    timed = _alice_timed_words(events)
    coords = _alice_sentences(timed, eeg_events)
    words = [
        Word(
            i,
            row["Words"],
            row["start"],
            row["stop"] - row["start"],
            sentence,
            position,
            {
                "log_freq": row["LogFreq"],
                "lexical": row["IsLex"],
                "timing_status": row.get("timing_status", "aligned"),
            },
        )
        for (i, row), (sentence, position) in zip(timed, coords, strict=True)
        if seconds is None or row["start"] < seconds
    ]
    with ZipFile(data) as archive:
        raw = archive.read("alice_data_shared/10mm/s18-timecourses.txt").decode("ascii")
    rows = [line.split() for line in raw.splitlines() if line.strip()]
    if len(rows) != 362 or any(len(row) != 6 for row in rows):
        raise ValueError(
            "The 10-mm sub-18 ROI table must contain 362 rows and six ROIs."
        )
    # The padded audio and word boundaries start in the scanner clock. The
    # published ROI table omitted the first ten 2-second volumes.
    observations = [
        Observation(f"volume-{i + 10}", 20.0 + 2 * i, float(row[0]), None, "LATL")
        for i, row in enumerate(rows)
        if seconds is None or 20.0 + 2 * i < seconds
    ]
    return [
        Recording(
            "alice-fmri-sub18",
            "fmri",
            "scanner's first volume; published ROI samples start at 20 s",
            _FMRI,
            _FMRI_ROI,
            "CC0-1.0",
            words,
            observations,
            "arbitrary",
            0.5,
            source_response_license="CC-BY-4.0",
        )
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("modality", choices=("spr", "eye", "eeg", "meg", "fmri"))
    parser.add_argument(
        "out", type=Path, help="new directory for the local Layers repository"
    )
    parser.add_argument(
        "--cache", required=True, type=Path, help="source download directory"
    )
    parser.add_argument(
        "--item", type=int, default=1, help="Natural Stories item or Provo text"
    )
    parser.add_argument(
        "--participants", type=int, default=2, help="number of reading records"
    )
    parser.add_argument(
        "--seconds", type=float, help="neural recording cutoff in seconds"
    )
    args = parser.parse_args()
    if args.participants < 1 or args.item < 1:
        parser.error("Choose positive item and participant counts.")
    if args.seconds is not None and not (
        math.isfinite(args.seconds) and args.seconds > 0
    ):
        parser.error("Choose a positive finite recording cutoff.")
    match args.modality:
        case "spr":
            recordings = natural_stories(args.cache, args.item, args.participants)
        case "eye":
            recordings = provo(args.cache, args.item, args.participants)
        case "eeg":
            recordings = alice_eeg(args.cache, args.seconds or 90.0)
        case "meg":
            recordings = masc_meg(args.cache, args.seconds or 90.0)
        case "fmri":
            recordings = alice_fmri(args.cache, args.seconds)
    commit = write_layers(args.out, recordings)
    for run in recordings:
        print(
            f"{run.run_id}\t{len(run.words)} words\t{len(run.observations)} observations"
        )
    print(f"Lairs commit {commit}")


if __name__ == "__main__":
    main()
