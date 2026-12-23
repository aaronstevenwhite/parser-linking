"""Read recording events and write a parser's word-level readouts beside them."""

from __future__ import annotations

import csv
import hashlib
from io import StringIO
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

import didactic.api as dx

from examples.recordings.benchmarks.shared.mg_backends import Readout, parser_word


FIELDS = (
    "run_id",
    "word_id",
    "parser_merge_count",
    "parser_move_count",
    "parser_failed",
    "parser_search_truncated",
)
REQUIRED_EVENTS = {
    "run_id",
    "word_id",
    "word",
    "sentence_id",
    "position_in_sentence",
}


class Event(dx.Model):
    run_id: str
    word_id: str
    sentence_id: str
    position: int
    word: str


def read_events(path: Path) -> tuple[list[Event], str]:
    data = path.read_bytes()
    with StringIO(data.decode("utf-8"), newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        fields = reader.fieldnames or ()
        if missing := sorted(REQUIRED_EVENTS.difference(fields)):
            raise ValueError(f"{path}: missing event columns {', '.join(missing)}")
        events = [
            Event(
                run_id=row["run_id"],
                word_id=row["word_id"],
                sentence_id=row["sentence_id"],
                position=int(row["position_in_sentence"]),
                word=parser_word(row["word"]),
            )
            for row in reader
        ]
    if not events:
        raise ValueError(f"{path}: no word events")
    if any(not (row.run_id and row.word_id and row.sentence_id) for row in events):
        raise ValueError(f"{path}: empty run, word, or sentence identifier")
    if len({(row.run_id, row.word_id) for row in events}) != len(events):
        raise ValueError(f"{path}: repeated (run_id, word_id)")
    return events, hashlib.sha256(data).hexdigest()


def group_sentences(events: list[Event]) -> list[list[Event]]:
    groups = {}
    for row in events:
        groups.setdefault((row.run_id, row.sentence_id), []).append(row)
    for key, rows in groups.items():
        rows.sort(key=lambda row: row.position)
        positions = [row.position for row in rows]
        first = positions[0]
        if first not in (0, 1) or positions != list(range(first, first + len(rows))):
            raise ValueError(f"{key}: expected consecutive word positions from 0 or 1")
    return list(groups.values())


def terms(rows: list[Event]) -> tuple[str, ...]:
    return tuple(row.word for row in rows if row.word)


def file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_dataset(
    directory: Path,
    events,
    groups,
    predictions,
    backend_metadata,
    *,
    events_sha256: str,
) -> None:
    additional = tuple(backend_metadata.get("additional_measures", ()))
    keyed = {}
    for group in groups:
        observed = [event for event in group if event.word]
        computed = predictions.get(terms(group), ())
        if len(observed) != len(computed):
            raise ValueError("parser and event counts differ for a sentence")
        keyed.update(zip(observed, computed, strict=True))
        keyed.update(
            (event, Readout.unavailable(measures=additional))
            for event in group
            if not event.word
        )

    with NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        newline="",
        dir=directory,
        prefix=".parser_features.",
        delete=False,
    ) as stream:
        temporary = Path(stream.name)
        try:
            writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
            writer.writerow((*FIELDS, *additional))
            for event in events:
                result = keyed[event]
                if missing := [name for name in additional if name not in result.measures]:
                    raise ValueError(
                        f"parser readout for {(event.run_id, event.word_id)} lacks the "
                        f"declared measures {', '.join(missing)}"
                    )
                derived = tuple(result.measures[name] for name in additional)
                if not all(map(math.isfinite, derived)):
                    raise ValueError(
                        f"invalid parser measure for {(event.run_id, event.word_id)}"
                    )
                if not all(
                    math.isfinite(count) and count >= 0
                    for count in (result.merge, result.move)
                ):
                    raise ValueError(
                        f"invalid operation count for {(event.run_id, event.word_id)}"
                    )
                writer.writerow(
                    (
                        event.run_id,
                        event.word_id,
                        result.merge,
                        result.move,
                        int(result.failed),
                        int(result.truncated),
                        *derived,
                    )
                )
            stream.close()
            if file_hash(directory / "events.tsv") != events_sha256:
                raise ValueError(f"{directory}: events.tsv changed during parsing")
            metadata = {
                **backend_metadata,
                "events_sha256": events_sha256,
                "features_sha256": file_hash(temporary),
                "readouts": len(events),
                "failed_or_unavailable": sum(
                    result.failed for result in keyed.values()
                ),
                "truncated": sum(result.truncated for result in keyed.values()),
            }
            temporary.replace(directory / "parser_features.tsv")
        finally:
            temporary.unlink(missing_ok=True)
    (directory / "parser_provenance.json").write_text(
        json.dumps(metadata, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
