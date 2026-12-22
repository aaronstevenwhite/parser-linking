"""Verify the range and availability of each factorial cell by recording split."""

import argparse
import json
from pathlib import Path

import numpy as np

from examples.recordings.benchmarks.neural.compare_meeg_models import save_report
from examples.recordings.benchmarks.neural.factorial_predictors import measure_table
from examples.recordings.benchmarks.neural.fit_meeg_pool import (
    acquisition_identity,
    coverage,
    split_run,
)
from examples.recordings.benchmarks.shared.factorial_state import MEASURE_CELLS
from examples.recordings.benchmarks.shared.parser_features import read_events

CELLS = tuple(cell.id for cell in MEASURE_CELLS)


class CellRanges:
    def __init__(self):
        self.events = 0
        self.available = np.zeros(len(CELLS), dtype=int)
        self.nonzero = np.zeros(len(CELLS), dtype=int)
        self.low = np.full(len(CELLS), np.inf)
        self.high = np.full(len(CELLS), -np.inf)

    def extend(self, rows):
        values = np.asarray(rows[:, ::2])
        available = rows[:, 1::2] == 0
        self.events += len(rows)
        self.available += available.sum(axis=0)
        self.nonzero += (available & (values != 0)).sum(axis=0)
        self.low = np.minimum(
            self.low, np.min(values, axis=0, where=available, initial=np.inf)
        )
        self.high = np.maximum(
            self.high, np.max(values, axis=0, where=available, initial=-np.inf)
        )

    def result(self):
        cells = {}
        for i, name in enumerate(CELLS):
            count = int(self.available[i])
            low = float(self.low[i]) if count else None
            high = float(self.high[i]) if count else None
            kind = (
                "all_unavailable"
                if not count
                else ("constant" if low == high else "varying")
            )
            cells[name] = {
                "available": count,
                "unavailable": self.events - count,
                "min": low,
                "max": high,
                "nonzero": int(self.nonzero[i]),
                "kind": kind,
            }
        return {"events": self.events, "cells": cells}


def audit(directories, modality, selection, measures_root):
    """Use the fitter's acquisition identities and split assignments."""
    parts = {
        part: CellRanges() for part in ("all", "train", "development", "assessment")
    }
    assigned = {row["subject"]: row["participant_split"] for row in selection["runs"]}
    seen = set()
    for directory in directories:
        events, event_hash = read_events(directory / "events.tsv")
        values, receipt = measure_table(
            measures_root / directory.name, CELLS, event_hash
        )
        if values.keys() != {(event.run_id, event.word_id) for event in events}:
            raise ValueError(f"{directory}: measure rows disagree with word events.")
        run_ids = {event.run_id for event in events}
        acquisitions = {acquisition_identity(run, modality) for run in run_ids}
        if len(acquisitions) != 1 or run_ids & seen:
            raise ValueError(f"{directory}: expected one unique acquisition.")
        seen.update(run_ids)
        partitions = {split_run(run, assigned, modality) for run in run_ids}
        (part,) = partitions
        rows = np.asarray(list(values.values()))
        counts = {
            cell: int((rows[:, 2 * i + 1] == 0).sum()) for i, cell in enumerate(CELLS)
        }
        if receipt["words"] != len(rows) or counts != receipt["available_words"]:
            raise ValueError(
                f"{directory}: measure availability disagrees with its receipt."
            )
        parts["all"].extend(rows)
        parts[part].extend(rows)
    inventory = coverage(selection, seen, modality)
    if inventory["missing_subject_session_task"]:
        raise ValueError(f"The {modality} pool is incomplete.")
    return {
        f"{modality}/{part}": cell_range.result() for part, cell_range in parts.items()
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--eeg", nargs="+", type=Path, required=True)
    cli.add_argument("--meg", nargs="+", type=Path, required=True)
    cli.add_argument("--pool", type=Path, required=True)
    cli.add_argument("--measures-root", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    if len({path.name for path in (*args.eeg, *args.meg)}) != len(args.eeg) + len(
        args.meg
    ):
        cli.error("Use one directory per acquisition.")
    if args.output.exists():
        cli.error("Choose a new path for the audit.")
    pool = json.loads(args.pool.read_text())
    result = {}
    for modality in ("eeg", "meg"):
        result.update(
            audit(getattr(args, modality), modality, pool[modality], args.measures_root)
        )
    save_report(result, args.output)


if __name__ == "__main__":
    main()
