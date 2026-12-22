"""Join a trained parser's word-level readouts to recording events."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import hashlib
from io import StringIO
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

from examples.recordings.benchmarks.shared.mg_backends import Readout, parseport_readouts, parser_word, trf_readouts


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


@dataclass(frozen=True)
class Event:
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
                row["run_id"],
                row["word_id"],
                row["sentence_id"],
                int(row["position_in_sentence"]),
                parser_word(row["word"]),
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
    keyed = {}
    for group in groups:
        observed = [event for event in group if event.word]
        computed = predictions.get(terms(group), ())
        if len(observed) != len(computed):
            raise ValueError("parser and event counts differ for a sentence")
        keyed.update(zip(observed, computed, strict=True))
        keyed.update(
            (event, Readout.unavailable()) for event in group if not event.word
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
            additional = tuple(backend_metadata.get("additional_measures", ()))
            writer.writerow((*FIELDS, *additional))
            for event in events:
                result = keyed[event]
                derived = tuple(result.measures.get(name, 0.0) for name in additional)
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


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("datasets", type=Path, nargs="+")
    cli.add_argument("--backend", required=True, choices=("trf", "parseport"))
    cli.add_argument(
        "--rich", action="store_true",
        help="include FeatureMG frontier ages, revision, retrieval distance and availability",
    )
    cli.add_argument("--checkpoint", type=Path, required=True)
    cli.add_argument("--lexicon", type=Path)
    cli.add_argument("--cache", type=Path)
    cli.add_argument("--device", default="cpu", choices=("cpu", "cuda", "mps"))
    cli.add_argument("--threads", type=int, default=2)
    cli.add_argument("--batch-size", type=int, default=8)
    options = cli.parse_args()

    if options.threads < 1 or options.batch_size < 1:
        cli.error("--threads and --batch-size must be positive")
    if (options.backend == "trf") != (options.lexicon is not None):
        cli.error("--lexicon is required for the trf backend")
    if options.rich and options.backend != "trf":
        cli.error("--rich requires the trf backend")
    datasets = []
    sentences = {}
    for directory in options.datasets:
        events, digest = read_events(directory / "events.tsv")
        groups = group_sentences(events)
        sentences.update(
            {sentence: None for rows in groups if (sentence := terms(rows))}
        )
        datasets.append((directory, events, groups, digest))

    configuration = {
        "checkpoint": options.checkpoint,
        "cache": options.cache,
        "device": options.device,
        "threads": options.threads,
        "batch_size": options.batch_size,
    }
    if options.backend == "trf":
        predictions, metadata = trf_readouts(
            list(sentences), lexicon=options.lexicon, rich=options.rich, **configuration
        )
    else:
        predictions, metadata = parseport_readouts(list(sentences), **configuration)
    for directory, events, groups, digest in datasets:
        write_dataset(
            directory, events, groups, predictions, metadata, events_sha256=digest
        )
        print(f"{directory}: wrote {len(events)} readouts", flush=True)


if __name__ == "__main__":
    main()
