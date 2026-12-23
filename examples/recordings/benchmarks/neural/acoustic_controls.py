"""Align published stimulus audio to the sample clocks of Alice EEG and MEG-MASC."""

from __future__ import annotations

import argparse
from functools import lru_cache
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from mne.io import read_raw_brainvision
import numpy as np

from examples.recordings.benchmarks.shared.public_recordings import (
    _NEMAR,
    nemar_files,
    nemar_manifest,
    nemar_stem,
    table,
)
from examples.recordings.benchmarks.neural.acoustic_features import (
    ACOUSTIC_NAMES,
    Clip,
    Clock,
    FILENAME,
    SCHEMA,
    _alice_clips,
    _alice_release_wavs,
    _align_alice_waveform,
    _clip,
    _clock_pins,
    _committed_clocks,
    _digest,
    _features,
    _index,
    _masc,
    _source_fields,
    _verify_alice_alias,
    _wav,
    read_acoustic_controls,
)


def _alice_inputs(cache: Path, stem: str):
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
        events, rate, reason, _alice_waveform_reference(cache)
    )
    return clips, provenance, [*paths, *reference_paths]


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
