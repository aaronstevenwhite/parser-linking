"""List eligible EEG and MEG recordings and fix the pool's channel order."""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory

from examples.recordings.benchmarks.shared.public_recordings import (
    good_sensor_channels,
    nemar_files,
    nemar_manifest,
    nemar_stem,
    stimulus_runs,
)

_EEG_EVENT = re.compile(r"sub-(\d+)/eeg/sub-\d+_task-alicelistening_events[.]tsv")
_MEG_EVENT = re.compile(
    r"sub-(\d+)/ses-(\d+)/meg/sub-\d+_ses-\d+_task-(\d+)_events[.]tsv"
)
_RESPONSE = {"eeg": "_eeg.eeg", "meg": "_meg.con"}
_LICENSE = {"eeg": "CC-BY-4.0", "meg": "CC0-1.0"}


def _subjects(text: str) -> set[int] | None:
    if text == "all":
        return None
    values = {int(x) for x in text.split(",")}
    if not values or min(values) < 1:
        raise ValueError("Specify positive source subject IDs.")
    return values


def _runs(
    cache: Path, modality: str, subjects: set[int] | None
) -> tuple[str, list[dict], tuple[str, ...]]:
    root, files = nemar_manifest(cache, modality)
    pattern = _EEG_EVENT if modality == "eeg" else _MEG_EVENT
    included = []
    for path in files:
        match = pattern.fullmatch(path)
        if match is None:
            continue
        identity = tuple(map(int, match.groups()))
        subject, session, task = identity if modality == "meg" else (identity[0], 0, 0)
        stem = nemar_stem(modality, subject, session, task)
        response = stem + _RESPONSE[modality]
        sidecar = stem + "_channels.tsv"
        required = [response, sidecar]
        if modality == "eeg":
            required += [stem + "_eeg.vhdr", stem + "_eeg.vmrk"]
        if any(name not in files for name in required):
            continue
        included.append((subject, session, task, path, response, sidecar))
    included.sort()
    eligible = sorted({subject for subject, *_ in included})
    if not eligible or (subjects is not None and not subjects.issubset(eligible)):
        raise ValueError(
            f"Some requested {modality.upper()} subjects lack the source files."
        )
    held_out = set(eligible[1::5])
    included = [row for row in included if subjects is None or row[0] in subjects]
    common = None
    inventory = {}
    rows = []
    for subject, session, task, events, response, channels in included:
        checksum = files[channels]["checksum"]
        if checksum not in inventory:
            path = nemar_files(cache, modality, [channels])[channels]
            inventory[checksum] = good_sensor_channels(path, modality)
        names = inventory[checksum]
        common = (
            names if common is None else tuple(name for name in common if name in names)
        )
        if subject == 1:
            partition = "development"
        elif subject in held_out:
            partition = "test"
        else:
            partition = "train"
        rows.append(
            {
                "modality": modality,
                "subject": subject,
                "session": session,
                "task": task,
                "participant_split": partition,
                "held_out_story": modality == "meg" and task == 3,
                "events_path": events,
                "response_path": response,
                "response_bytes": files[response]["size"],
                "channel_path": channels,
            }
        )
    if not common:
        raise ValueError(
            f"The selected {modality.upper()} recordings share no usable channels."
        )
    return root, rows, common


def _stimuli(directory: Path, cache: Path, row: dict) -> None:
    modality, subject, session, task = (
        row[key] for key in ("modality", "subject", "session", "task")
    )
    path = directory / f"{modality}-{subject}-{session}-{task}.tsv"
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t")
        writer.writerow(
            ("run_id", "word_id", "word", "sentence_id", "position_in_sentence")
        )
        for run_id, words in stimulus_runs(cache, modality, subject, session, task):
            writer.writerows(
                (
                    run_id,
                    word.word_id,
                    word.word,
                    word.sentence_id,
                    word.position_in_sentence,
                )
                for word in words
            )


def prepare(
    out: Path,
    cache: Path,
    eeg_subjects: set[int] | None,
    meg_subjects: set[int] | None,
    *,
    include_stimuli: bool,
) -> None:
    if out.exists():
        raise FileExistsError(f"Choose a new pool directory: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".recording-pool-", dir=out.parent) as temp:
        stage = Path(temp) / "pool"
        stage.mkdir()
        plan = {}
        tsv_rows = []
        for modality, subjects in (("eeg", eeg_subjects), ("meg", meg_subjects)):
            root, rows, channels = _runs(cache, modality, subjects)
            (stage / f"{modality}-channels.txt").write_text(
                "\n".join(channels) + "\n", encoding="utf-8"
            )
            plan[modality] = {
                "source_base": root,
                "license": _LICENSE[modality],
                "channels": channels,
                "runs": rows,
            }
            tsv_rows.extend(rows)
        with (stage / "runs.tsv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(
                stream, delimiter="\t", fieldnames=list(tsv_rows[0])
            )
            writer.writeheader()
            writer.writerows(tsv_rows)
        (stage / "pool.json").write_text(
            json.dumps(plan, indent=2) + "\n", encoding="utf-8"
        )
        if include_stimuli:
            stimuli = stage / "stimuli"
            stimuli.mkdir()
            for row in tsv_rows:
                _stimuli(stimuli, cache, row)
        stage.rename(out)
    for modality, selection in plan.items():
        print(
            f"{modality}\t{len(selection['runs'])} source recordings\t{len(selection['channels'])} channels"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument(
        "--eeg-subjects",
        default="all",
        type=_subjects,
        help="all or comma-separated IDs",
    )
    parser.add_argument(
        "--meg-subjects",
        default="all",
        type=_subjects,
        help="all or comma-separated IDs",
    )
    parser.add_argument(
        "--stimuli",
        action="store_true",
        help="also export words from the eligible annotated listening intervals",
    )
    args = parser.parse_args()
    prepare(
        args.out,
        args.cache,
        args.eeg_subjects,
        args.meg_subjects,
        include_stimuli=args.stimuli,
    )


if __name__ == "__main__":
    main()
