"""Extract the supported FeatureMG factorial measures at recording word cuts."""

from __future__ import annotations

import argparse
import csv
from functools import partial
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from examples.recordings.benchmarks.neural.factorial_native import (
    NATIVE_MEASURE_CELLS,
    NATIVE_MEASURE_DESIGN,
    NATIVE_QUEUE_CELLS,
    native_measure_values,
)
from examples.recordings.benchmarks.neural.factorial_predictors import unavailable_column
from examples.recordings.benchmarks.neural.factorial_retrieval import (
    RETRIEVAL_CELLS,
    RETRIEVAL_DESIGN,
    RetrievalReadouts,
)
from examples.recordings.benchmarks.neural.factorial_subproofs import (
    SUBPROOF_CELLS,
    SUBPROOF_DESIGN,
    observe_subproof_window,
)
from examples.recordings.benchmarks.shared.factorial_state import MEASURE_CELLS
from examples.recordings.benchmarks.shared.mg_backends import trf_readouts
from examples.recordings.benchmarks.shared.parser_features import (
    file_hash,
    group_sentences,
    read_events,
    terms,
)

CELLS = tuple(cell.id for cell in MEASURE_CELLS)


def write_measures(directory, dataset, rows, cells, receipts):
    events, event_hash, sentences = dataset
    keyed = {}
    for sentence in sentences:
        observed = [event for event in sentence if event.word]
        values = rows[terms(sentence)] if observed else ()
        keyed.update(zip(observed, values, strict=True))
    directory.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        "w", newline="", encoding="utf-8", dir=directory, delete=False
    ) as stream:
        staged = Path(stream.name)
        try:
            fields = tuple(
                field for cell in cells for field in (cell, unavailable_column(cell))
            )
            writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
            writer.writerow(("run_id", "word_id", *fields))
            available = dict.fromkeys(cells, 0)
            for event in events:
                record = keyed.get(event, {})
                output = [event.run_id, event.word_id]
                for name in cells:
                    value = record.get(name)
                    available[name] += int(value is not None)
                    output.extend((0.0 if value is None else value, int(value is None)))
                writer.writerow(output)
            stream.close()
            metadata = {
                **receipts,
                "events_sha256": event_hash,
                "features_sha256": file_hash(staged),
                "words": len(events),
                "available_words": available,
                "cells": cells,
                "anchor": "current_word_offset",
            }
            staged.replace(directory / "factorial_measures.tsv")
            (directory / "factorial_measures.json").write_text(
                json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8"
            )
        finally:
            staged.unlink(missing_ok=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("datasets", type=Path, nargs="+")
    cli.add_argument("--output-root", type=Path, required=True)
    cli.add_argument("--lexicon", type=Path, required=True)
    cli.add_argument("--checkpoint", type=Path, required=True)
    cli.add_argument("--cache", type=Path)
    cli.add_argument("--device", default="cpu", choices=("cpu", "cuda", "mps"))
    cli.add_argument("--threads", type=int, default=2)
    cli.add_argument("--batch-size", type=int, default=8)
    cli.add_argument("--outstanding", choices=("subproof", "queue"), default="subproof")
    cli.add_argument("--measure", nargs="+", choices=CELLS)
    args = cli.parse_args()
    if min(args.threads, args.batch_size) < 1:
        cli.error("Thread and batch counts must be positive.")
    if len({directory.name for directory in args.datasets}) != len(args.datasets):
        cli.error("Input directories must have distinct acquisition names.")
    from examples.recordings.benchmarks.neural.factorial_trace import (
        TRACE_MEASURE_CELLS,
        TRACE_MEASURE_DESIGN,
        TracedFeatureMG,
        trace_measure_values,
    )

    supported = set((*NATIVE_MEASURE_CELLS, *TRACE_MEASURE_CELLS, *RETRIEVAL_CELLS))
    if args.outstanding == "subproof":
        supported.update(SUBPROOF_CELLS)
    chosen = tuple(args.measure or (cell for cell in CELLS if cell in supported))
    if len(set(chosen)) != len(chosen) or set(chosen) - supported:
        cli.error("Choose distinct measures available under the declared carrier.")
    graph = tuple(
        cell
        for cell in chosen
        if args.outstanding == "subproof" and cell in SUBPROOF_CELLS
    )
    native = tuple(
        cell for cell in chosen if cell not in graph and cell in NATIVE_MEASURE_CELLS
    )
    trace = tuple(cell for cell in chosen if cell in TRACE_MEASURE_CELLS)
    retrieval = tuple(cell for cell in chosen if cell in RETRIEVAL_CELLS)
    reader = RetrievalReadouts() if retrieval else None

    def observe_window(parser, before, after, clock):
        values = observe_subproof_window(parser, before, after, clock) if graph else {}
        if reader is not None:
            values.update(reader.observe_window(parser, before, after, clock))
        return values

    dataset = {}
    unique = {}
    for directory in args.datasets:
        events, event_hash = read_events(directory / "events.tsv")
        sentences = group_sentences(events)
        dataset[directory] = events, event_hash, sentences
        unique.update(
            {fragment: None for group in sentences if (fragment := terms(group))}
        )

    rows = {}

    def record(fragment, evidence):
        snapshots = native_measure_values(evidence, native)
        traces = trace_measure_values(evidence, trace)
        combined = []
        for row, snapshot, recorded in zip(evidence, snapshots, traces, strict=True):
            window = row.get("factorial_trace", {})
            subproof = window.get("outstanding_subproof", {})
            combined.append(
                {
                    **snapshot,
                    **recorded,
                    **{cell: subproof.get(cell) for cell in graph},
                    **{cell: window.get(cell) for cell in retrieval},
                }
            )
        rows[fragment] = combined

    factory = None
    if trace or graph or retrieval:
        factory = partial(
            TracedFeatureMG,
            record_factorial_trace=True,
            factorial_successor_observer=None
            if reader is None
            else reader.observe_successor,
            factorial_window_observer=observe_window,
        )
    _, metadata = trf_readouts(
        list(unique),
        lexicon=args.lexicon,
        checkpoint=args.checkpoint,
        cache=args.cache,
        device=args.device,
        threads=args.threads,
        batch_size=args.batch_size,
        rich=bool(set(native) & set(NATIVE_QUEUE_CELLS)),
        scan_observer=record,
        parser_factory=factory,
    )
    metadata.update(
        unsupported_cells=sorted(set(CELLS) - supported),
        outstanding_carrier=args.outstanding,
        design={
            "native": NATIVE_MEASURE_DESIGN,
            "trace": TRACE_MEASURE_DESIGN,
            "outstanding": SUBPROOF_DESIGN if graph else NATIVE_MEASURE_DESIGN,
            "retrieval": RETRIEVAL_DESIGN,
        },
    )
    for directory, current in dataset.items():
        if file_hash(directory / "events.tsv") != current[1]:
            raise ValueError(f"{directory}: events changed during measure extraction.")
        write_measures(
            args.output_root / directory.name, current, rows, chosen, metadata
        )
    print(f"Extracted {len(chosen)} measure cells on {len(dataset)} acquisitions.")


if __name__ == "__main__":
    main()
