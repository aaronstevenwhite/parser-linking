"""Predictor columns and evidence times used in the listening examples."""

import csv
import json
from pathlib import Path

import numpy as np

from examples.recordings.benchmarks.shared.fit_recording import PARSER_CONTROLS, PARSER_MEASURES
from examples.recordings.benchmarks.shared.parser_features import file_hash

PRE_SCAN = ("parser_prefix_entropy", "parser_pending_predictions")
POST_SCAN = ("parser_update_nll", "parser_tag_entropy", "parser_parse_depth")
BASELINE = ("word_onset", "word_length", "word_duration", *PARSER_CONTROLS)
MEASURES = (*PARSER_MEASURES, *PRE_SCAN, *POST_SCAN)
LEXICAL = ("lexical_surprisal", "lexical_unavailable")


def lexical_table(directory: Path, events_hash: str):
    path = directory / "word_surprisal.tsv"
    if not path.exists():
        return {}, None
    metadata = json.loads(
        (directory / "word_surprisal_provenance.json").read_text(encoding="utf-8")
    )
    if (metadata["events_sha256"], metadata["features_sha256"]) != (
        events_hash,
        file_hash(path),
    ):
        raise ValueError(
            "The lexical scores do not belong to the verified event table."
        )
    result = {}
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            key = (row["run_id"], row["word_id"])
            values = tuple(float(row[column]) for column in LEXICAL)
            if key in result or not np.isfinite(values).all():
                raise ValueError(f"Repeated or nonfinite lexical scores for {key!r}.")
            result[key] = values
    return result, metadata


def anchor_times(words):
    onsets = np.asarray([word.onset_s for word in words])
    durations = np.asarray([word.duration_s for word in words])
    offsets = onsets + durations
    conditions = [word.features.get("timing_status", "aligned") for word in words]
    has_onset = np.asarray([not status.startswith("untimed") for status in conditions])
    has_offset = has_onset & np.asarray(
        [not status.startswith("invalid offset") for status in conditions]
    )
    starts = onsets.copy()
    for index, word in enumerate(words[1:], 1):
        if word.sentence_id == words[index - 1].sentence_id:
            if not has_offset[index - 1]:
                starts[index] = offsets[index]
            else:
                starts[index] = max(starts[index], offsets[index - 1])
    return (
        onsets,
        offsets,
        starts,
        has_onset,
        has_offset,
        has_offset & (starts < offsets),
    )
