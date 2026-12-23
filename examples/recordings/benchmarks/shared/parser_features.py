"""Join a trained parser's word-level readouts to recording events."""

from __future__ import annotations

import argparse
from pathlib import Path

from examples.recordings.benchmarks.shared.parseport_backend import parseport_readouts
from examples.recordings.benchmarks.shared.trf_backend import trf_readouts
from examples.recordings.benchmarks.shared.parser_events import (
    group_sentences,
    read_events,
    terms,
    write_dataset,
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
