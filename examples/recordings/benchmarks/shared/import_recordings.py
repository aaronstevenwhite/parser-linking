"""Import one of five public language recordings into Layers."""

from __future__ import annotations

import argparse
from pathlib import Path
import math

from mne.io import read_raw_brainvision, read_raw_kit
import numpy as np

from examples.recordings.benchmarks.shared.layers_recordings import (
    Recording,
    SignalArray,
    write_layers,
)
from examples.recordings.benchmarks.shared.public_recordings import (
    ALICE_FMRI_RADII,
    _choose_channels,
    _eeg_geometry,
    _eeg_name,
    _meg_geometry,
    _meg_geometry_paths,
    _meg_name,
    _neural_words,
    _sample_array,
    _sample_observations,
    alice_fmri,
    meg_story_intervals,
    natural_stories,
    nemar_files,
    nemar_manifest,
    nemar_stem,
    nemar_url,
    provo,
)


def alice_eeg(
    cache: Path,
    seconds: float | None,
    subject: int = 1,
    *,
    requested_channels: tuple[str, ...] | None = None,
    sample_hz: int = 20,
) -> list[Recording]:
    stem = nemar_stem("eeg", subject)
    events_path, response_path, header_path, marker_path, channel_path = (
        f"{stem}{suffix}"
        for suffix in (
            "_events.tsv",
            "_eeg.eeg",
            "_eeg.vhdr",
            "_eeg.vmrk",
            "_channels.tsv",
        )
    )
    files = nemar_files(
        cache,
        "eeg",
        [events_path, response_path, header_path, marker_path, channel_path],
    )
    raw = read_raw_brainvision(files[header_path], preload=False, verbose="ERROR")
    packed = seconds is None or requested_channels is not None
    channels = (
        _choose_channels(files[channel_path], "eeg", requested_channels)
        if packed
        else ("27",)
    )
    end = seconds if seconds is not None else raw.n_times / raw.info["sfreq"]
    words = _neural_words(files[events_path], "eeg", end)
    times, values = _sample_array(raw, channels, end, 1e6, sample_hz)
    signal = (
        SignalArray(times_s=times, values=values, channels=channels, geometry=_eeg_geometry(cache, stem, channels))
        if packed
        else None
    )
    samples = (
        [] if packed else _sample_observations(times, values, channels[0], sample_hz)
    )
    return [
        Recording(
            run_id=_eeg_name(subject),
            modality="eeg",
            clock="recording sample zero and word onsets from the EEG run",
            source_url=nemar_url("eeg", events_path),
            response_url=nemar_url("eeg", response_path),
            license="CC-BY-4.0",
            words=tuple(words),
            observations=tuple(samples),
            unit="microvolt",
            sample_hz=sample_hz,
            signal=signal,
        )
    ]


def masc_meg(
    cache: Path,
    seconds: float | None,
    subject: int = 1,
    session: int = 0,
    task: int = 0,
    *,
    requested_channels: tuple[str, ...] | None = None,
    sample_hz: int = 20,
) -> list[Recording]:

    stem = nemar_stem("meg", subject, session, task)
    events_path, response_path, channel_path = (
        f"{stem}_events.tsv",
        f"{stem}_meg.con",
        f"{stem}_channels.tsv",
    )
    files = nemar_files(cache, "meg", [events_path, response_path, channel_path])
    events = files[events_path]
    packed = seconds is None or requested_channels is not None
    raw, geometry_paths = _read_kit(cache, files[response_path], stem, packed)
    channels = (
        _choose_channels(files[channel_path], "meg", requested_channels)
        if packed
        else ("MEG 001",)
    )
    name = _meg_name(subject, session, task)
    ending = raw.n_times / raw.info["sfreq"]
    intervals = meg_story_intervals(events)
    if seconds is not None:
        intervals = intervals[:1]
        ending = min(seconds, ending)
    if not intervals:
        raise ValueError("The requested MEG release has no annotated story interval.")
    limit = min(intervals[-1][2], ending)
    times, values = _sample_array(raw, channels, limit, 1e15, sample_hz)
    geometry = (
        _meg_geometry(cache, stem, raw, channels, geometry_paths) if packed else {}
    )
    recordings = []
    for i, (first_word, start, stop) in enumerate(intervals, 1):
        stop = min(ending, stop)
        words = _neural_words(events, "meg", stop, start_s=first_word)
        if not words:
            continue
        keep = (times >= start) & (times < stop)
        interval_times, interval_values = times[keep], values[keep]
        signal = (
            SignalArray(times_s=interval_times, values=interval_values, channels=channels, geometry=geometry)
            if packed
            else None
        )
        samples = (
            []
            if packed
            else _sample_observations(
                interval_times, interval_values, channels[0], sample_hz
            )
        )
        recordings.append(
            Recording(
                run_id=f"{name}-story-{i:02}" if seconds is None else name,
                modality="meg",
                clock="recording sample zero and word onsets from the MEG run",
                source_url=nemar_url("meg", events_path),
                response_url=nemar_url("meg", response_path),
                license="CC0-1.0",
                words=tuple(words),
                observations=tuple(samples),
                unit="femtotesla",
                sample_hz=sample_hz,
                signal=signal,
                participant_id=f"masc-sub{subject:02}",
                acquisition_id=name,
            )
        )
    if not recordings:
        raise ValueError("The requested MEG interval has no timed story words.")
    return recordings


def _read_kit(cache: Path, data: Path, stem: str, geometry: bool):
    if not geometry:
        return read_raw_kit(data, preload=False, verbose="ERROR"), []
    _, manifest = nemar_manifest(cache, "meg")
    paths = [path for path in _meg_geometry_paths(stem) if path in manifest]
    source = nemar_files(cache, "meg", paths)
    mrk, elp, hsp, _ = _meg_geometry_paths(stem)
    kwargs = {}
    if mrk in source and elp in source and hsp in source:
        # FastSCAN .pos files use millimeters in the digitizer frame. MNE
        # accepts the landmark and head shape arrays in meters.
        kwargs = {
            "mrk": source[mrk],
            "elp": np.loadtxt(source[elp], comments="%") / 1_000,
            "hsp": np.loadtxt(source[hsp], comments="%") / 1_000,
        }
    return read_raw_kit(data, preload=False, verbose="ERROR", **kwargs), paths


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
    parser.add_argument(
        "--subject",
        help="numeric source participant ID, or all for the Alice fMRI archive",
    )
    parser.add_argument("--session", type=int, default=0, help="MEG session number")
    parser.add_argument("--task", type=int, default=0, help="MEG task number")
    parser.add_argument(
        "--full",
        action="store_true",
        help="resample the complete eligible EEG capture or all annotated MEG story intervals",
    )
    parser.add_argument(
        "--channels", type=Path, help="ordered EEG or MEG channel names, one per line"
    )
    parser.add_argument(
        "--sample-hz", type=int, default=20, help="output EEG or MEG sample rate"
    )
    parser.add_argument(
        "--all-rois", action="store_true", help="store all six fMRI regions"
    )
    parser.add_argument(
        "--roi-radius", type=int, choices=ALICE_FMRI_RADII,
        help="fMRI region radius in millimeters (default: 10)",
    )
    args = parser.parse_args()
    if args.participants < 1 or args.item < 1:
        parser.error("Choose positive item and participant counts.")
    if args.seconds is not None and not (
        math.isfinite(args.seconds) and args.seconds > 0
    ):
        parser.error("Choose a positive finite recording cutoff.")
    if (
        args.subject
        and args.subject != "all"
        and not (args.subject.isdecimal() and int(args.subject) > 0)
    ):
        parser.error("Choose a positive subject ID.")
    if args.subject and args.modality in {"spr", "eye"}:
        parser.error("Use item and participants for reading records.")
    if args.subject == "all" and args.modality != "fmri":
        parser.error("Use a numeric subject for each EEG or MEG run.")
    if args.full and args.modality not in {"eeg", "meg"}:
        parser.error("--full selects the no-cutoff EEG or MEG import.")
    if args.full and args.seconds is not None:
        parser.error("Use either a recording cutoff or the full recording.")
    if (
        args.session < 0
        or args.task < 0
        or ((args.session or args.task) and args.modality != "meg")
    ):
        parser.error("Nonnegative session and task numbers select a MEG recording.")
    end = None if args.full else args.seconds or 90.0
    if args.sample_hz < 1 or (
        (args.channels is not None or args.sample_hz != 20)
        and args.modality not in {"eeg", "meg"}
    ):
        parser.error(
            "Channel selection and sample rate apply to EEG or MEG recordings."
        )
    if (args.all_rois or args.roi_radius is not None) and args.modality != "fmri":
        parser.error("The ROI option applies only to fMRI recordings.")
    channels = None
    if args.channels is not None:
        channels = tuple(
            name.strip()
            for name in args.channels.read_text(encoding="utf-8").splitlines()
            if name.strip()
        )
        if not channels or len(set(channels)) != len(channels):
            parser.error("List each requested channel once.")
    match args.modality:
        case "spr":
            recordings = natural_stories(args.cache, args.item, args.participants)
        case "eye":
            recordings = provo(args.cache, args.item, args.participants)
        case "eeg":
            recordings = alice_eeg(
                args.cache,
                end,
                int(args.subject or 1),
                requested_channels=channels,
                sample_hz=args.sample_hz,
            )
        case "meg":
            recordings = masc_meg(
                args.cache,
                end,
                int(args.subject or 1),
                args.session,
                args.task,
                requested_channels=channels,
                sample_hz=args.sample_hz,
            )
        case "fmri":
            recordings = alice_fmri(
                args.cache,
                args.seconds,
                args.subject or 18,
                all_rois=args.all_rois,
                roi_radius=args.roi_radius or 10,
            )
    commit = write_layers(args.out, recordings)
    for run in recordings:
        if run.signal is None:
            count = f"{len(run.observations)} observations"
        else:
            count = f"{len(run.signal.times_s)} samples × {len(run.signal.channels)} channels"
        print(f"{run.run_id}\t{len(run.words)} words\t{count}")
    print(f"Lairs commit {commit}")


if __name__ == "__main__":
    main()
