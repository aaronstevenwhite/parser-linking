"""Fetch five public language recordings and read their stimuli and responses for Layers."""

from __future__ import annotations

import csv
from collections import defaultdict
from collections.abc import Iterator
from difflib import SequenceMatcher
from fractions import Fraction
from hashlib import sha1, sha256
from pathlib import Path
import json
import math
import re
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen
from zipfile import ZipFile

import numpy as np
from scipy.signal import resample_poly

from examples.recordings.benchmarks.shared.layers_recordings import (
    Observation,
    Recording,
    SignalArray,
    Word,
)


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
_EEG = f"https://data.nemar.org/nm000180/v1.1.2/{_EEG_STEM}"
_NEMAR = {
    "eeg": (
        "nm000180",
        "v1.1.2",
        "18fff13edd212c48ddf83ad68077f04ab22627434aac672624e3059a9edf3a03",
    ),
    "meg": (
        "nm000229",
        "v1.0.2",
        "939ca2c4b352adb9e1916ccf817833eb130340cbc6e4a471bff531edb8fea35c",
    ),
}
ALICE_FMRI_RADII = (6, 10)
ALICE_FMRI_REGIONS = ("LATL", "RATL", "LPTL", "LIPL", "LPreM", "LIFG")
_END_SENTENCE = re.compile(r"[.!?][\"'’”)]*$")


def fetch(
    cache: Path, name: str, url: str, digest: str, *, algorithm: str = "sha256"
) -> Path:
    """Download a source artifact once and verify its release digest."""
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / name

    def check(candidate):
        if algorithm == "sha256":
            actual = sha256()
        elif algorithm == "git":
            actual = sha1(f"blob {candidate.stat().st_size}\0".encode("ascii"))
        else:
            raise ValueError(f"Unsupported source checksum: {algorithm}.")
        with candidate.open("rb") as data:
            while block := data.read(1024 * 1024):
                actual.update(block)
        if actual.hexdigest() != digest:
            raise ValueError(
                f"{candidate.name} failed the {algorithm} integrity check."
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


def nemar_manifest(cache: Path, modality: str) -> tuple[str, dict[str, dict]]:
    dataset, release, digest = _NEMAR[modality]
    root = f"https://data.nemar.org/{dataset}/{release}"
    file = fetch(
        cache, f"{dataset}-{release}-manifest.json", f"{root}/manifest.json", digest
    )
    return root, {
        entry["path"]: entry for entry in json.loads(file.read_text(encoding="utf-8"))
    }


def nemar_files(cache: Path, modality: str, paths: list[str]) -> dict[str, Path]:
    root, manifest = nemar_manifest(cache, modality)
    missing = [path for path in paths if path not in manifest]
    if missing:
        raise ValueError(
            f"The pinned {modality.upper()} release has no {', '.join(missing)}."
        )
    return {
        path: fetch(
            cache,
            path.rsplit("/", 1)[-1],
            f"{root}/{path}",
            manifest[path]["checksum"],
            algorithm=manifest[path]["checksum_algorithm"],
        )
        for path in paths
    }


def nemar_stem(modality: str, subject: int, session: int = 0, task: int = 0) -> str:
    if modality == "eeg":
        base = f"sub-{subject:03}"
        return f"{base}/eeg/{base}_task-alicelistening"
    base = f"sub-{subject:02}"
    return f"{base}/ses-{session}/meg/{base}_ses-{session}_task-{task}"


def nemar_url(modality: str, path: str) -> str:
    dataset, release, _ = _NEMAR[modality]
    return f"https://data.nemar.org/{dataset}/{release}/{path}"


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
                Word(
                    word_id=word_id,
                    word=words[zone],
                    onset_s=time,
                    duration_s=duration,
                    sentence_id=sentence,
                    position_in_sentence=position,
                )
            )
            time += duration
            observations.append(
                Observation(
                    observation_id=f"rt-{zone}",
                    time_s=time,
                    value=duration,
                    word_id=word_id,
                    channel="reading_time",
                )
            )
        result.append(
            Recording(
                run_id=run_id,
                modality="spr",
                clock="first word reveal; later reveals from cumulative keypress intervals",
                source_url=tokens_url,
                response_url=times_url,
                license="CC-BY-NC-SA-4.0",
                words=tuple(events),
                observations=tuple(observations),
                unit="second",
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
        Word(
            word_id=str(index),
            word=text,
            onset_s=0.0,
            duration_s=0.0,
            sentence_id=coordinates[index][0],
            position_in_sentence=coordinates[index][1],
        )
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
                    observation_id=f"fixation-{word}",
                    time_s=onset if skip == 0 else None,
                    value=float(1 - skip),
                    word_id=str(word),
                    channel="fixated",
                )
            )
            gaze = _number(row["IA_FIRST_RUN_DWELL_TIME"])
            if skip == 0 and gaze is not None and gaze > 0:
                observations.append(
                    Observation(
                        observation_id=f"gaze-{word}",
                        time_s=onset,
                        value=gaze / 1000,
                        word_id=str(word),
                        channel="gaze_duration",
                    )
                )
        run_id = f"provo-{item}-r{len(result) + 1:02}"
        result.append(
            Recording(
                run_id=run_id,
                modality="eye",
                clock="passage trial onset; first fixation times from EyeLink",
                source_url=_PROVO_NORMS,
                response_url=_PROVO_EYE,
                license="CC-BY-4.0",
                words=tuple(words),
                observations=tuple(observations),
                unit="channel-specific",
            )
        )
    if len(result) != participants or any(not run.observations for run in result):
        raise ValueError(
            f"Text {item} lacks the requested {participants} usable eye records."
        )
    return result


def _neural_words(
    path: Path, modality: str, seconds: float, *, start_s: float = 0.0
) -> list[Word]:
    words = []
    fragments = {}

    for row in table(path):
        if row["trial_type"] != "word" or not start_s <= float(row["onset"]) < seconds:
            continue
        if modality == "meg" and row["condition"] != "sentence":
            continue
        if modality == "eeg":
            identifier, sequence = row["word_index"], row["sentence_id"]
            source_position = int(row["position_in_sentence"])
            features = {
                key: row[key]
                for key in ("segment", "log_freq", "sound_power", "ngram_surprisal")
            }
        else:
            sequence = f"{row['story']}-{row['sequence_id']}"
            source_position = int(row["word_index"]) + 1
            identifier = f"{sequence}-{source_position}"
            features = {key: row[key] for key in ("speech_rate", "voice", "sound_id")}
            features.update(
                {"source_sequence": sequence, "source_position": str(source_position)}
            )
        fragment, previous, position = fragments.get(sequence, (0, 0, 0))
        if fragment == 0 or source_position != previous + 1:
            fragment += 1
            position = 0
        position += 1
        fragments[sequence] = fragment, source_position, position
        if modality == "eeg":
            sentence = sequence if fragment == 1 else f"{sequence}-part-{fragment}"
            if source_position != position:
                features["source_position"] = str(source_position)
        else:
            sentence = f"{sequence}-part-{fragment}"
        words.append(
            Word(
                word_id=identifier,
                word=row["word"],
                onset_s=float(row["onset"]),
                duration_s=float(row["duration"]),
                sentence_id=sentence,
                position_in_sentence=position,
                features=features,
            )
        )
    return words


def _sample_array(
    raw, channels: tuple[str, ...], seconds: float, scale: float, sample_hz: int
) -> tuple:
    frequency = raw.info["sfreq"]
    ratio = (Fraction(sample_hz) / Fraction(str(frequency))).limit_denominator()
    if not math.isclose(float(ratio) * frequency, sample_hz, abs_tol=1e-10):
        raise ValueError(
            f"The source sampling rate {frequency} cannot be converted to {sample_hz} Hz."
        )
    data = raw.get_data(
        picks=list(channels), stop=min(raw.n_times, math.ceil(seconds * frequency))
    )
    samples = resample_poly(data, ratio.numerator, ratio.denominator, axis=1).T * scale
    times = np.arange(len(samples)) / sample_hz
    keep = times < seconds
    return times[keep], samples[keep]


def _sample_observations(
    times, values, channel: str, sample_hz: int
) -> list[Observation]:
    return [
        Observation(
            observation_id=f"sample-{round(float(time) * sample_hz)}",
            time_s=float(time),
            value=float(value),
            word_id=None,
            channel=channel,
        )
        for time, value in zip(times, values[:, 0], strict=True)
    ]


def good_sensor_channels(channels_tsv: Path, modality: str) -> tuple[str, ...]:
    """Return published non-bad primary channels in acquisition order."""
    kind = {"eeg": "EEG", "meg": "MEGGRADAXIAL"}[modality]
    return tuple(
        row["name"]
        for row in table(channels_tsv)
        if row["type"] == kind and row["status"].casefold() != "bad"
    )


def _choose_channels(
    sidecar: Path, modality: str, requested: tuple[str, ...] | None
) -> tuple[str, ...]:
    available = good_sensor_channels(sidecar, modality)
    if not available:
        raise ValueError("The source sidecar does not report usable primary channels.")
    if requested is None:
        return available
    if set(requested).difference(available):
        raise ValueError(
            "The channel list includes missing or bad sensors for this recording."
        )
    return requested


def _geometry_sources(cache: Path, modality: str, paths: list[str]) -> list[dict]:
    _, manifest = nemar_manifest(cache, modality)
    return [
        {
            "url": nemar_url(modality, path),
            "checksum": manifest[path]["checksum"],
            "algorithm": manifest[path]["checksum_algorithm"],
        }
        for path in paths
        if path in manifest
    ]


def _eeg_geometry(cache: Path, stem: str, channels: tuple[str, ...]) -> dict:
    participant = stem.rsplit("_task-", 1)[0]
    electrodes = f"{participant}_space-CapTrak_electrodes.tsv"
    system = f"{participant}_space-CapTrak_coordsystem.json"
    metadata = f"{stem}_eeg.json"
    paths = [electrodes, system, metadata, f"{stem}_channels.tsv"]
    files = nemar_files(cache, "eeg", paths)
    coordinates = json.loads(files[system].read_text(encoding="utf-8"))
    sidecar = json.loads(files[metadata].read_text(encoding="utf-8"))
    if coordinates.get("EEGCoordinateUnits") != "m":
        raise ValueError("The Alice electrode positions must be recorded in meters.")
    positions = {
        row["name"]: [_number(row[c]) for c in ("x", "y", "z")]
        for row in table(files[electrodes])
    }
    return {
        "coordinate_frame": coordinates["EEGCoordinateSystem"],
        "coordinate_units": "m",
        "electrode_positions_m": {
            name: positions[name] for name in channels if name in positions
        },
        "head_fiducials_m": coordinates.get("AnatomicalLandmarkCoordinates", {}),
        "eeg_reference": sidecar.get("EEGReference"),
        "placement_scheme": sidecar.get("EEGPlacementScheme"),
        "acquisition_sample_hz": sidecar.get("SamplingFrequency"),
        "geometry_sources": _geometry_sources(cache, "eeg", paths),
    }


def _meg_geometry_paths(stem: str) -> tuple[str, str, str, str]:
    session = stem.rsplit("_task-", 1)[0]
    return (
        f"{stem}_markers.mrk",
        f"{session}_acq-ELP_headshape.pos",
        f"{session}_acq-HSP_headshape.pos",
        f"{session}_coordsystem.json",
    )


def _meg_geometry(
    cache: Path, stem: str, raw, channels: tuple[str, ...], paths: list[str]
) -> dict:
    selected = {entry["ch_name"]: entry for entry in raw.info["chs"]}
    registered = all(path in paths for path in _meg_geometry_paths(stem)[:3])
    trans = raw.info.get("dev_head_t") if registered else None
    return {
        "coordinate_frame": "mne-device",
        "coordinate_units": "m",
        "coil_loc": {
            name: [
                float(x) if math.isfinite(x) else None for x in selected[name]["loc"]
            ]
            for name in channels
        },
        "coil_type_fiff": {name: int(selected[name]["coil_type"]) for name in channels},
        "device_to_head": None if trans is None else trans["trans"].tolist(),
        "device_to_head_source": "KIT marker and digitizer fit"
        if trans is not None
        else None,
        "head_points_m": [
            {
                "kind_fiff": int(point["kind"]),
                "id_fiff": int(point["ident"]),
                "position_m": point["r"].tolist(),
            }
            for point in raw.info.get("dig") or []
        ],
        "acquisition_sample_hz": raw.info["sfreq"],
        "geometry_sources": _geometry_sources(
            cache, "meg", paths + [f"{stem}_channels.tsv"]
        ),
    }


def _eeg_name(subject: int) -> str:
    return f"alice-eeg-sub{subject:03}"


def _meg_name(subject: int, session: int, task: int) -> str:
    return f"masc-meg-sub{subject:02}-ses{session}-task{task}"


def meg_story_intervals(path: Path) -> list[tuple[float, float, float]]:
    """Keep the analysis intervals for all story stretches between word lists."""
    intervals = []
    condition = None
    start, preceding_end, latest_end = 0.0, 0.0, 0.0
    for row in table(path):
        current = row["condition"]
        if current not in {"sentence", "word_list"}:
            continue
        onset = float(row["onset"])
        end = onset + float(row["duration"])
        if current != condition:
            if condition == "sentence":
                intervals.append((start, max(preceding_end, start - 1), onset))
            condition, start, preceding_end = current, onset, latest_end
        latest_end = max(latest_end, end)
    if condition == "sentence":
        intervals.append((start, max(preceding_end, start - 1), latest_end + 1))
    return intervals


def stimulus_runs(
    cache: Path, modality: str, subject: int, session: int = 0, task: int = 0
) -> list[tuple[str, list[Word]]]:
    """Prepare exactly the lexical inputs used by the full neural imports."""
    stem = nemar_stem(modality, subject, session, task)
    path = f"{stem}_events.tsv"
    events = nemar_files(cache, modality, [path])[path]
    if modality == "eeg":
        return [(_eeg_name(subject), _neural_words(events, "eeg", math.inf))]
    name = _meg_name(subject, session, task)
    return [
        (f"{name}-story-{i:02}", words)
        for i, (first_word, _, end) in enumerate(meg_story_intervals(events), 1)
        if (words := _neural_words(events, "meg", end, start_s=first_word))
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


def alice_fmri(
    cache: Path,
    seconds: float | None,
    subject: int | str = 18,
    *,
    all_rois: bool = False,
    roi_radius: int = 10,
) -> list[Recording]:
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
            word_id=i,
            word=row["Words"],
            onset_s=row["start"],
            duration_s=row["stop"] - row["start"],
            sentence_id=sentence,
            position_in_sentence=position,
            features={
                "log_freq": row["LogFreq"],
                "lexical": row["IsLex"],
                "timing_status": row.get("timing_status", "aligned"),
            },
        )
        for (i, row), (sentence, position) in zip(timed, coords, strict=True)
        if seconds is None or row["start"] < seconds
    ]
    with ZipFile(data) as archive:
        roi_files = {
            int(match.group(1)): name
            for name in archive.namelist()
            if (
                match := re.fullmatch(
                    rf"alice_data_shared/{roi_radius}mm/s(\d+)-timecourses.txt", name
                )
            )
        }
        selected = sorted(roi_files) if subject == "all" else [int(subject)]
        if any(i not in roi_files for i in selected):
            raise ValueError(f"The Alice {roi_radius}-mm ROI archive has no subject {subject}.")
        return [
            _roi_recording(
                i,
                archive.read(roi_files[i]).decode("ascii"),
                seconds,
                words,
                all_rois=all_rois,
                roi_radius=roi_radius,
            )
            for i in selected
        ]


def _roi_recording(
    subject: int,
    table_text: str,
    seconds: float | None,
    words: list[Word],
    *,
    all_rois: bool,
    roi_radius: int,
) -> Recording:
    rows = [line.split() for line in table_text.splitlines() if line.strip()]
    if len(rows) != 362 or any(len(row) != 6 for row in rows):
        raise ValueError(
            f"The {roi_radius}-mm sub-{subject} ROI table must contain 362 rows and six ROIs."
        )
    amplitudes = [float(row[0]) for row in rows]
    status = "observed" if len(set(amplitudes)) > 1 else "constant"
    # The padded audio and word boundaries start in the scanner clock. The
    # published ROI table omitted the first ten 2-second volumes.
    observations = []
    signal = None
    if all_rois or roi_radius != 10:
        channels = ALICE_FMRI_REGIONS if all_rois else ("LATL",)
        values = np.asarray(rows, dtype=float)[:, : len(channels)]
        times = 20 + 2 * np.arange(len(rows), dtype=float)
        keep = times < (seconds if seconds is not None else math.inf)
        signal = SignalArray(
            times_s=times[keep],
            values=values[keep],
            channels=channels,
            geometry={
                "measurement": "BOLD region mean",
                "region_radius_mm": roi_radius,
                "region_labels": list(channels),
                "channel_status": {
                    name: "observed" if len(set(values[:, j])) > 1 else "constant"
                    for j, name in enumerate(channels)
                },
                "localizer_centers_mni": None,
                "geometry_sources": [
                    {"url": _FMRI_ROI, "role": "author ROI time-course archive"}
                ],
            },
        )
    else:
        observations = [
            Observation(
                observation_id=f"volume-{i + 10}",
                time_s=20.0 + 2 * i,
                value=value,
                word_id=None,
                channel="LATL",
                status=status,
            )
            for i, value in enumerate(amplitudes)
            if seconds is None or 20.0 + 2 * i < seconds
        ]
    return Recording(
        run_id=f"alice-fmri-sub{subject:02}",
        modality="fmri",
        clock="scanner's first volume; published ROI samples start at 20 s",
        source_url=_FMRI,
        response_url=_FMRI_ROI,
        license="CC0-1.0",
        words=tuple(words),
        observations=tuple(observations),
        unit="arbitrary",
        sample_hz=0.5,
        source_response_license="CC-BY-4.0",
        signal=signal,
    )
