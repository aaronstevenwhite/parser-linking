"""Join a trained parser's word-level readouts to recording events.

This module holds what the two backend entries share: their common options,
the reading of each dataset's events, and the writing of the joined tables.
It imports neither backend, so each entry needs only its own parser's
dependencies.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping
from pathlib import Path

import didactic.api as dx

from examples.recordings.benchmarks.shared.mg_backends import Readout
from examples.recordings.benchmarks.shared.parser_events import (
    Event,
    group_sentences,
    read_events,
    terms,
    write_dataset,
)

type Json = str | int | float | bool | None | list[Json] | dict[str, Json]
type Predictions = dict[tuple[str, ...], list[Readout]]
type Backend = Callable[[list[tuple[str, ...]]], tuple[Predictions, Mapping[str, Json]]]


class Dataset(dx.Model):
    """The events of one recording directory, grouped by sentence."""

    directory: Path
    events: list[Event]
    groups: list[list[Event]]
    digest: str


class Options(dx.Model):
    """The options that both backends take."""

    datasets: list[Path]
    checkpoint: Path
    cache: Path | None
    device: str
    threads: int
    batch_size: int


def arguments(description: str) -> argparse.ArgumentParser:
    """Return a parser for the options that both backends take.

    Parameters
    ----------
    description : str
        The entry's description.

    Returns
    -------
    argparse.ArgumentParser
        The parser, to which an entry adds its own options.
    """
    cli = argparse.ArgumentParser(description=description)
    cli.add_argument("datasets", type=Path, nargs="+")
    cli.add_argument("--checkpoint", type=Path, required=True)
    cli.add_argument("--cache", type=Path)
    cli.add_argument("--device", default="cpu", choices=("cpu", "cuda", "mps"))
    cli.add_argument("--threads", type=int, default=2)
    cli.add_argument("--batch-size", type=int, default=8)
    return cli


def shared_options(cli: argparse.ArgumentParser, parsed: argparse.Namespace) -> Options:
    """Read and check the options that both backends take.

    Parameters
    ----------
    cli : argparse.ArgumentParser
        The parser that read the options, used to report a refusal.
    parsed : argparse.Namespace
        The parsed options.

    Returns
    -------
    Options
        The shared options.

    Raises
    ------
    SystemExit
        If the thread count or the batch size is not positive.
    """
    if parsed.threads < 1 or parsed.batch_size < 1:
        cli.error("--threads and --batch-size must be positive")
    return Options(
        datasets=list(parsed.datasets),
        checkpoint=parsed.checkpoint,
        cache=parsed.cache,
        device=parsed.device,
        threads=parsed.threads,
        batch_size=parsed.batch_size,
    )


def read_datasets(directories: list[Path]) -> tuple[list[Dataset], list[tuple[str, ...]]]:
    """Read the events of each dataset and collect the distinct sentences.

    Parameters
    ----------
    directories : list of Path
        The dataset directories, each holding an ``events.tsv``.

    Returns
    -------
    tuple of list of Dataset and list of tuple of str
        The datasets, and the distinct nonempty sentences in first-seen
        order.
    """
    datasets = []
    sentences: dict[tuple[str, ...], None] = {}
    for directory in directories:
        events, digest = read_events(directory / "events.tsv")
        groups = group_sentences(events)
        sentences.update({sentence: None for rows in groups if (sentence := terms(rows))})
        datasets.append(Dataset(directory=directory, events=events, groups=groups, digest=digest))
    return datasets, list(sentences)


def join(directories: list[Path], backend: Backend) -> None:
    """Read the datasets, run a backend on their sentences and write the tables.

    Parameters
    ----------
    directories : list of Path
        The dataset directories.
    backend : Backend
        The parser: it takes the distinct sentences and returns the readouts
        of each sentence and the backend's metadata.
    """
    datasets, sentences = read_datasets(directories)
    predictions, metadata = backend(sentences)
    for dataset in datasets:
        write_dataset(
            dataset.directory,
            dataset.events,
            dataset.groups,
            predictions,
            metadata,
            events_sha256=dataset.digest,
        )
        print(f"{dataset.directory}: wrote {len(dataset.events)} readouts", flush=True)
