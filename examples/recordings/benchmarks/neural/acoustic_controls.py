"""Align published stimulus audio to the sample clocks of Alice EEG and MEG-MASC."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import re
from tempfile import NamedTemporaryFile

import numpy as np
from scipy.io import wavfile

from examples.recordings.benchmarks.shared.import_recordings import (
    _NEMAR,
    nemar_files,
    nemar_manifest,
    nemar_stem,
    table,
)
from examples.recordings.benchmarks.shared.layers_artifacts import verify_artifact

ACOUSTIC_NAMES = ("acoustic_envelope", "acoustic_onset")
FILENAME = "acoustic-controls.npz"
SCHEMA = 1


@dataclass(frozen=True)
class Clock:
    run_id: str
    times_s: np.ndarray
    sample_hz: float


@dataclass(frozen=True)
class Clip:
    start_s: float
    sample_hz: float
    cumulative_energy: np.ndarray

    @property
    def end_s(self) -> float:
        return self.start_s + (len(self.cumulative_energy) - 1) / self.sample_hz

    def integral(self, times: np.ndarray) -> np.ndarray:
        count = len(self.cumulative_energy) - 1
        position = np.clip((times - self.start_s) * self.sample_hz, 0, count)
        whole = position.astype(np.int64)
        fraction = position - whole
        following = self.cumulative_energy[np.minimum(whole + 1, count)]
        before = self.cumulative_energy[whole]
        return (before + fraction * (following - before)) / self.sample_hz


def _digest(values: np.ndarray) -> str:
    return sha256(np.ascontiguousarray(values, dtype="<f8").tobytes()).hexdigest()


def _index(directory: Path) -> tuple[dict, str, tuple[int, int, int]]:
    index = json.loads((directory / "recording.json").read_text(encoding="utf-8"))
    if index.get("schema") != 1 or not index.get("runs"):
        raise ValueError(f"{directory} has no supported recording index.")
    modalities = {entry["modality"] for entry in index["runs"]}
    if len(modalities) != 1 or (modality := next(iter(modalities))) not in _NEMAR:
        raise ValueError(
            "Use one packed Alice EEG or MEG-MASC acquisition per directory."
        )
    ids = [entry["run_id"] for entry in index["runs"]]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{directory} contains duplicate run identifiers.")
    if modality == "eeg":
        pattern = r"alice-eeg-sub(\d+)"
    else:
        pattern = r"masc-meg-sub(\d+)-ses(\d+)-task(\d+)(?:-story-\d+)?"
    matches = [re.fullmatch(pattern, identity) for identity in ids]
    if any(match is None for match in matches):
        raise ValueError("Recording index has an invalid acquisition identity.")
    acquisitions = {tuple(map(int, match.groups())) for match in matches}
    if len(acquisitions) != 1:
        raise ValueError(
            "Acoustic controls require one original acquisition per directory."
        )
    capture = acquisitions.pop()
    if modality == "eeg":
        capture = capture[0], 0, 0
    return index, modality, capture


def _clock(run_id: str, times: np.ndarray, sample_hz: float) -> Clock:
    if (
        not np.isfinite(sample_hz)
        or sample_hz <= 0
        or times.ndim != 1
        or not len(times)
        or not np.isfinite(times).all()
        or times[0] < 0
        or not np.allclose(np.diff(times), 1 / sample_hz, atol=1e-8, rtol=0)
    ):
        raise ValueError(f"{run_id} has an invalid regular sample clock.")
    return Clock(run_id, times, sample_hz)


def _committed_clocks(
    directory: Path, index: dict, modality: str, capture: tuple[int, int, int]
) -> list[Clock]:
    from lairs.store import Repository

    records = Repository.open(directory / "lairs").content_at(index["lairs_commit"])
    stem = nemar_stem(modality, *capture)
    dataset, version, _ = _NEMAR[modality]
    source = f"https://data.nemar.org/{dataset}/{version}/{stem}"
    expected_response = source + ("_eeg.eeg" if modality == "eeg" else "_meg.con")
    clocks = []
    for entry in index["runs"]:
        response = records[entry["response"]]
        if (
            response.get("parentMediaRef") != entry["source_response"]
            or records[entry["source_response"]].get("externalUri") != expected_response
            or records[entry["stimulus"]].get("externalUri") != source + "_events.tsv"
        ):
            raise ValueError(
                f"{entry['run_id']} does not reference the declared pinned acquisition."
            )
        archive = verify_artifact(directory, response)
        sample_hz = response["signal"]["samplingFrequencyMilliHz"] / 1000
        # Only the pinned time axis is decoded. No sensor amplitude is read.
        with np.load(archive, allow_pickle=False) as arrays:
            clocks.append(_clock(entry["run_id"], arrays["times_s"], sample_hz))
    return clocks


def _clip(start: float, rate: float, waveform: np.ndarray) -> Clip:
    if (
        not np.isfinite(start)
        or not np.isfinite(rate)
        or rate <= 0
        or waveform.ndim not in (1, 2)
        or not waveform.size
        or not np.isfinite(waveform).all()
    ):
        raise ValueError("Invalid stimulus waveform or timing.")
    squares = np.square(waveform, dtype=np.float64)
    if squares.ndim == 2:
        squares = squares.mean(axis=1)
    memory = np.empty(len(squares) + 1)
    memory[0] = 0.0
    np.cumsum(squares, out=memory[1:])
    if memory[-1] <= 0:
        raise ValueError("The released stimulus audio is silent.")
    return Clip(start, rate, memory)


def _features(clips: list[Clip], clock: Clock) -> np.ndarray:
    # Use the preceding waveform at story boundaries. The window ending at t
    # integrates only audio before t, including fractional source samples.
    times = clock.times_s
    width = 1 / clock.sample_hz
    edges = times[:, None] - np.arange(3) * width
    energy = np.zeros_like(edges)
    for clip in clips:
        within = (times >= clip.start_s) & (times - 2 * width < clip.end_s)
        if within.any():
            energy[within] += clip.integral(edges[within])
    present = np.sqrt(np.maximum(energy[:, 0] - energy[:, 1], 0) / width)
    prior = np.sqrt(np.maximum(energy[:, 1] - energy[:, 2], 0) / width)
    return np.column_stack((present, np.maximum(present - prior, 0)))


def _source_fields(manifest: dict, paths: list[str]) -> list[dict]:
    return [
        {
            "path": path,
            "algorithm": manifest[path]["checksum_algorithm"],
            "digest": manifest[path]["checksum"],
        }
        for path in sorted(set(paths))
    ]


def _align_alice_waveform(recorded: Clip, original: Clip, first_word: float) -> dict:
    from scipy.signal import correlate

    # Search the stimulus envelope in the released audio auxiliary, before any
    # model is fit. The WAV begins shortly before its first annotated word.
    rate = 50
    first = max(0, int((first_word - 10.0) * rate))
    last = int(np.ceil(first_word * rate))
    n = int(min(40.0, original.end_s - 1.0, recorded.end_s - last / rate) * rate)
    if n < 100 or last < first:
        raise ValueError(
            "The Alice auxiliary channel has insufficient stimulus evidence."
        )
    x = _features([original], Clock("stimulus", np.arange(1, n + 1) / rate, rate))[:, 0]
    y = _features(
        [recorded], Clock("recording", np.arange(first + 1, last + n + 1) / rate, rate)
    )[:, 0]
    centered = x - x.mean()
    sums = np.r_[0.0, np.cumsum(y)]
    squares = np.r_[0.0, np.cumsum(y * y)]
    local_variance = np.maximum(
        squares[n:] - squares[:-n] - (sums[n:] - sums[:-n]) ** 2 / n, 0
    )
    denominator = np.linalg.norm(centered) * np.sqrt(local_variance)
    correlation = np.zeros_like(denominator)
    np.divide(
        correlate(y, centered, mode="valid"),
        denominator,
        out=correlation,
        where=denominator > 0,
    )
    best = int(np.argmax(correlation))
    if correlation[best] < 0.55:
        raise ValueError(
            "The Alice recording could not be verified against the released WAV."
        )
    gain = float((x @ y[best : best + n]) / (x @ x))
    return {
        "reference_envelope_correlation": float(correlation[best]),
        "reference_onset_s": (first + best) / rate,
        "reference_gain": gain,
    }


def _verify_alice_alias(recorded: Clip, original: Clip, first_word: float) -> dict:
    return _align_alice_waveform(recorded, original, first_word)


def _alice_inputs(cache: Path, stem: str):
    from mne.io import read_raw_brainvision

    paths = [
        f"{stem}{suffix}"
        for suffix in (
            "_eeg.eeg",
            "_eeg.vhdr",
            "_eeg.vmrk",
            "_eeg.json",
            "_channels.tsv",
            "_events.tsv",
        )
    ]
    sources = nemar_files(cache, "eeg", paths)
    raw = read_raw_brainvision(
        sources[f"{stem}_eeg.vhdr"], preload=False, verbose="ERROR"
    )
    channels = [
        row
        for row in table(sources[f"{stem}_channels.tsv"])
        if row["name"].strip().upper() in {"AUD", "AUX5"} and row["type"] == "MISC"
    ]
    channel = (
        channels[0]["name"]
        if len(channels) == 1 and channels[0]["status"].casefold() != "bad"
        else None
    )
    if channel is not None and channel not in raw.ch_names:
        raise ValueError(f"{stem} disagrees about the released auxiliary channel name.")
    metadata = json.loads(sources[f"{stem}_eeg.json"].read_text(encoding="utf-8"))
    rate = float(metadata["SamplingFrequency"])
    if not np.isclose(raw.info["sfreq"], rate, atol=1e-8, rtol=0):
        raise ValueError(f"{stem} disagrees about the shared EEG/AUD sample rate.")
    duration = raw.n_times / rate
    events = [
        row
        for row in table(sources[f"{stem}_events.tsv"])
        if row["trial_type"] == "word" and float(row["onset"]) < duration
    ]
    if not events or any(
        not np.isfinite(float(row["onset"])) or float(row["onset"]) < 0
        for row in events
    ):
        raise ValueError(f"{stem} has no usable time-stamped words.")
    return raw, rate, channel, events, paths


def _alice_clips(events: list[dict]) -> dict[str, dict[tuple[str, str], float]]:
    groups = {}
    for row in events:
        name = row["stim_file"]
        if PurePosixPath(name).name != name or not name.endswith(".wav"):
            raise ValueError("An Alice word does not identify a released stimulus WAV.")
        key = row["word_index"], row["word"].casefold()
        group = groups.setdefault(f"stimuli/{name}", {})
        if key in group:
            raise ValueError("The Alice word table repeats a stimulus word identifier.")
        group[key] = float(row["onset"])
    return groups


@lru_cache(maxsize=1)
def _alice_waveform_reference(cache: Path):
    # Subject 001's released MISC channel was verified against the exact WAV
    # bytes. No participant EEG channels enter the reference.
    stem = nemar_stem("eeg", 1)
    raw, rate, channel, events, paths = _alice_inputs(cache, stem)
    if channel is None:
        raise ValueError(
            "The prespecified Alice acoustic reference has no auxiliary channel."
        )
    (waveform,) = raw.get_data(picks=[channel])
    captured = _clip(0.0, rate, waveform)
    words = _alice_clips(events)
    waves = nemar_files(cache, "eeg", list(words))
    reference = {}
    for path, word_times in words.items():
        clip = _wav(waves[path])
        aligned = _align_alice_waveform(captured, clip, min(word_times.values()))
        start = aligned["reference_onset_s"]
        if (
            not start - 0.04
            <= min(word_times.values())
            <= max(word_times.values())
            < start + clip.end_s + 0.04
        ):
            raise ValueError(
                f"The reference audio alignment does not cover the words in {path}."
            )
        reference[path] = clip, aligned
    return reference, words, [*paths, *waves]


def _alice_release_wavs(cache: Path, events: list[dict], rate: float, reason: str):
    reference, ref_words, paths = _alice_waveform_reference(cache)
    target = _alice_clips(events)
    if target.keys() != reference.keys():
        raise ValueError(
            "Cannot align Alice WAVs without a word clock for every stimulus file."
        )
    clips, provenance = [], []
    for path, timed in target.items():
        clip, aligned = reference[path]
        paired = sorted(timed.keys() & ref_words[path].keys())
        if len(paired) < 20:
            raise ValueError(f"Too few matching timestamped words to align {path}.")
        shifts = np.asarray([timed[key] - ref_words[path][key] for key in paired])
        shift = float(np.median(shifts))
        tolerance = 2 / rate
        residual = float(np.max(np.abs(shifts - shift)))
        if residual > tolerance:
            raise ValueError(
                f"The matched words do not share a recording-clock offset for {path}."
            )
        start = aligned["reference_onset_s"] + shift
        transfer = Clip(
            start,
            clip.sample_hz,
            clip.cumulative_energy * aligned["reference_gain"] ** 2,
        )
        if (
            not start - tolerance
            <= min(timed.values())
            <= max(timed.values())
            < transfer.end_s + tolerance
        ):
            raise ValueError(
                f"The transferred waveform does not cover the timestamped words in {path}."
            )
        clips.append(transfer)
        provenance.append(
            {
                "path": path,
                "onset_s": start,
                "matched_words": len(paired),
                "maximum_clock_residual_s": residual,
                **aligned,
            }
        )
    ordered = sorted(clips, key=lambda clip: clip.start_s)
    if any(a.end_s > b.start_s + 2 / rate for a, b in zip(ordered, ordered[1:])):
        raise ValueError(
            "The aligned Alice stimulus WAVs overlap on the recording clock."
        )
    return (
        ordered,
        {
            "kind": "published WAVs aligned by matched words to the recorded stimulus",
            "auxiliary_status": reason,
            "reference_subject": 1,
            "units": "reference AUD channel amplitude",
            "clips": sorted(provenance, key=lambda entry: entry["onset_s"]),
        },
        paths,
    )


def _alice(
    cache: Path, stem: str, clocks: list[Clock]
) -> tuple[list[Clip], dict, list[str]]:
    raw, rate, channel, events, paths = _alice_inputs(cache, stem)
    duration = raw.n_times / rate
    if any(clock.times_s[-1] >= duration for clock in clocks):
        raise ValueError(f"{stem} has a sample outside its original recording clock.")
    if channel is None:
        reason = "no usable AUD or Aux5 in the published channel table"
    else:
        (waveform,) = raw.get_data(picks=[channel])
        if not np.isfinite(waveform).all():
            reason = "the recorded audio auxiliary contains invalid samples"
        elif not np.any(waveform != 0):
            reason = "the recorded audio auxiliary is silent"
        else:
            capture = _clip(0.0, rate, waveform)
            groups = _alice_clips(events)
            has_input = [
                np.diff(
                    capture.integral(
                        np.asarray([min(times.values()), max(times.values())])
                    )
                )[0]
                > 0
                for times in groups.values()
            ]
            if all(has_input):
                verification = {}
                if channel.strip().upper() == "AUX5":
                    reference = min(groups, key=lambda path: min(groups[path].values()))
                    file = nemar_files(cache, "eeg", [reference])[reference]
                    verification = _verify_alice_alias(
                        capture, _wav(file), min(groups[reference].values())
                    )
                    paths.append(reference)
                return (
                    [capture],
                    {
                        "kind": "synchronous AUD channel",
                        "channel": channel,
                        "onset_s": 0.0,
                        "source_sample_hz": rate,
                        "source_samples": int(raw.n_times),
                        "units": "AUD channel amplitude",
                        **verification,
                    },
                    paths,
                )
            reason = (
                "the recorded audio auxiliary lacks signal within a stimulus segment"
            )
    clips, provenance, reference_paths = _alice_release_wavs(
        cache, events, rate, reason
    )
    return clips, provenance, [*paths, *reference_paths]


def _canonical_wav(name: str, manifest: dict) -> str:
    posix = PurePosixPath(name)
    if posix.parent != PurePosixPath("stimuli/audio") or posix.suffix != ".wav":
        raise ValueError(f"Invalid stimulus WAV path: {name!r}.")
    alternate = (
        name.removesuffix(".0.wav") + ".wav" if name.endswith(".0.wav") else name
    )
    for path in (name, alternate):
        if path in manifest:
            return path
    spellings = {name.casefold(), alternate.casefold()}
    matches = [path for path in manifest if path.casefold() in spellings]
    if len(matches) == 1:
        return matches[0]
    raise ValueError(f"The pinned MEG release has no unique waveform for {name!r}.")


@lru_cache(maxsize=8)
def _wav(path: Path) -> Clip:
    rate, signal = wavfile.read(path)
    kind = signal.dtype.kind
    if kind in {"i", "u"}:
        info = np.iinfo(signal.dtype)
        waveform = signal.astype(np.float64)
        if kind == "u":
            scale = (info.max + 1) / 2
            waveform = (waveform - scale) / scale
        else:
            waveform /= max(-info.min, info.max)
    elif kind == "f":
        waveform = signal
    else:
        raise ValueError(f"Unsupported WAV sample encoding in {path.name}.")
    return _clip(0.0, float(rate), waveform)


def _masc(
    cache: Path, stem: str, clocks: list[Clock], manifest: dict
) -> tuple[list[Clip], dict, list[str]]:
    events_name, sidecar = f"{stem}_events.tsv", f"{stem}_meg.json"
    sources = nemar_files(cache, "meg", [events_name, sidecar])
    events = list(table(sources[events_name]))
    metadata = json.loads(sources[sidecar].read_text(encoding="utf-8"))
    rate = float(metadata["SamplingFrequency"])
    tolerance = 0.51 / rate
    stimulus = {}
    for row in events:
        if row["trial_type"] != "sound":
            continue
        sound_id = row["sound_id"]
        origin = float(row["onset"])
        if (
            sound_id in stimulus
            or not np.isfinite(origin)
            or origin < 0
            or float(row["start"]) != 0
            or abs(origin - int(row["sample"]) / rate) > tolerance
        ):
            raise ValueError(f"{stem} has an invalid or ambiguous sound-onset event.")
        stimulus[sound_id] = origin, _canonical_wav(row["sound"], manifest)
    if not stimulus:
        raise ValueError(f"{stem} releases no sound-onset events.")
    names = sorted({path for _, path in stimulus.values()})
    wavs = nemar_files(cache, "meg", names)
    sampled = {}
    for sound_id, (onset, path) in stimulus.items():
        waveform = _wav(wavs[path])
        sampled[sound_id] = Clip(onset, waveform.sample_hz, waveform.cumulative_energy)
    ordered = sorted(sampled.values(), key=lambda clip: clip.start_s)
    if any(a.end_s > b.start_s + tolerance for a, b in zip(ordered, ordered[1:])):
        raise ValueError(f"{stem} contains overlapping published stimulus WAVs.")
    checked = 0
    for row in events:
        if row["trial_type"] not in {"word", "phoneme"}:
            continue
        sound_id = row["sound_id"]
        if (
            sound_id not in sampled
            or _canonical_wav(row["sound"], manifest) != stimulus[sound_id][1]
        ):
            raise ValueError(
                f"{stem} has a linguistic event without its recorded stimulus."
            )
        clip = sampled[sound_id]
        onset, relative = float(row["onset"]), float(row["start"])
        if (
            not np.isfinite(onset)
            or not np.isfinite(relative)
            or abs(onset - (clip.start_s + relative)) > tolerance
            or abs(onset - int(row["sample"]) / rate) > tolerance
            or not clip.start_s - tolerance <= onset < clip.end_s + tolerance
        ):
            raise ValueError(
                f"{stem} has a linguistic onset off the published audio clock."
            )
        checked += 1
    for clock in clocks:
        start, stop = clock.times_s[[0, -1]]
        if not any(clip.start_s <= stop and clip.end_s > start for clip in ordered):
            raise ValueError(f"{clock.run_id} has no scheduled stimulus waveform.")
    return (
        ordered,
        {
            "kind": "scheduled stimulus WAVs",
            "acquisition_sample_hz": rate,
            "checked_word_and_phoneme_onsets": checked,
            "units": "normalized PCM amplitude",
            "clips": [
                {
                    "path": stimulus[key][1],
                    "onset_s": clip.start_s,
                    "sample_hz": clip.sample_hz,
                    "end_s": clip.end_s,
                }
                for key, clip in sorted(
                    sampled.items(), key=lambda item: item[1].start_s
                )
            ],
        },
        [events_name, sidecar, *names],
    )


def _clock_pins(clocks: list[Clock]) -> list[dict]:
    return [
        {
            "run_id": clock.run_id,
            "sample_hz": clock.sample_hz,
            "samples": len(clock.times_s),
            "sha256": _digest(clock.times_s),
        }
        for clock in clocks
    ]


def read_acoustic_controls(directory: Path, recordings=None) -> dict[str, np.ndarray]:
    """Read stimulus-only predictors in each decoded run's sample order."""
    index, modality, capture = _index(directory)
    if recordings is None:
        clocks = _committed_clocks(directory, index, modality, capture)
    else:
        supplied = {run.run_id: run for run in recordings}
        if set(supplied) != {entry["run_id"] for entry in index["runs"]}:
            raise ValueError("Supplied runs differ from the committed acquisition.")
        clocks = []
        for entry in index["runs"]:
            run = supplied[entry["run_id"]]
            if run.signal is None or run.modality != modality or run.sample_hz is None:
                raise ValueError(
                    f"{run.run_id} has no verified sampled response clock."
                )
            clocks.append(_clock(run.run_id, run.signal.times_s, run.sample_hz))
    with np.load(directory / FILENAME, allow_pickle=False) as data:
        meta = json.loads(data["metadata"].item())
        values = data["controls"]
    if (
        meta.get("schema") != SCHEMA
        or meta.get("modality") != modality
        or meta.get("acquisition") != list(capture)
        or meta.get("lairs_commit") != index["lairs_commit"]
        or meta.get("manifest_sha256") != _NEMAR[modality][2]
        or meta.get("columns") != list(ACOUSTIC_NAMES)
        or meta.get("clock") != _clock_pins(clocks)
        or values.shape
        != (sum(len(clock.times_s) for clock in clocks), len(ACOUSTIC_NAMES))
        or not np.isfinite(values).all()
        or (values < 0).any()
        or meta.get("control_sha256") != _digest(values)
    ):
        raise ValueError(
            f"{directory / FILENAME} does not match the committed acoustic inputs."
        )
    ends = np.cumsum([len(clock.times_s) for clock in clocks])
    return dict(
        zip(
            (clock.run_id for clock in clocks), np.split(values, ends[:-1]), strict=True
        )
    )


def prepare(directory: Path, cache: Path, *, replace: bool = False) -> Path:
    out = directory / FILENAME
    if out.exists() and not replace:
        read_acoustic_controls(directory)
        return out
    index, modality, capture = _index(directory)
    clocks = _committed_clocks(directory, index, modality, capture)
    stem = nemar_stem(modality, *capture)
    root, manifest = nemar_manifest(cache, modality)
    if modality == "eeg":
        clips, alignment, sources = _alice(cache, stem, clocks)
    else:
        clips, alignment, sources = _masc(cache, stem, clocks, manifest)
    separate = [_features(clips, clock) for clock in clocks]
    if any(
        not np.isfinite(array).all() or not np.any(array[:, 0] > 0)
        for array in separate
    ):
        raise ValueError(
            f"{stem} cannot supply a nonzero acoustic envelope for each interval."
        )
    controls = np.concatenate(separate)
    metadata = {
        "schema": SCHEMA,
        "lairs_commit": index["lairs_commit"],
        "modality": modality,
        "acquisition": list(capture),
        "source_base": root,
        "manifest_sha256": _NEMAR[modality][2],
        "sources": _source_fields(manifest, sources),
        "source_alignment": alignment,
        "columns": list(ACOUSTIC_NAMES),
        "clock": _clock_pins(clocks),
        "control_sha256": _digest(controls),
    }
    with NamedTemporaryFile(dir=directory, prefix=".acoustic-", delete=False) as tmp:
        staging = Path(tmp.name)
        try:
            np.savez_compressed(
                tmp, controls=controls, metadata=json.dumps(metadata, allow_nan=False)
            )
            tmp.close()
            staging.replace(out)
        finally:
            staging.unlink(missing_ok=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "directories", nargs="+", type=Path, help="decoded EEG or MEG acquisitions"
    )
    parser.add_argument(
        "--cache",
        type=Path,
        required=True,
        help="cache for pinned public stimulus files",
    )
    parser.add_argument(
        "--replace", action="store_true", help="replace existing acoustic sidecars"
    )
    args = parser.parse_args()
    for directory in args.directories:
        print(prepare(directory, args.cache, replace=args.replace), flush=True)


if __name__ == "__main__":
    main()
