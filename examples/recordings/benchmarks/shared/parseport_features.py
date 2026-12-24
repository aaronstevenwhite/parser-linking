"""Join the ParsePort parser's word-level readouts to recording events."""

from __future__ import annotations

from collections.abc import Mapping
from functools import partial

from examples.recordings.benchmarks.shared.parseport_backend import parseport_readouts
from examples.recordings.benchmarks.shared.parser_features import (
    Json,
    Options,
    Predictions,
    arguments,
    join,
    shared_options,
)


def readouts(sentences: list[tuple[str, ...]], *, options: Options) -> tuple[Predictions, Mapping[str, Json]]:
    """Run the ParsePort parser on the sentences.

    Parameters
    ----------
    sentences : list of tuple of str
        The distinct sentences of the datasets.
    options : Options
        The shared options.

    Returns
    -------
    tuple of Predictions and dict
        The readouts of each sentence and the backend's metadata.
    """
    return parseport_readouts(
        sentences,
        checkpoint=options.checkpoint,
        cache=options.cache,
        device=options.device,
        threads=options.threads,
        batch_size=options.batch_size,
    )


def main() -> None:
    """Read the options, run ParsePort and write each dataset's table."""
    cli = arguments(__doc__ or "")
    options = shared_options(cli, cli.parse_args())
    join(options.datasets, partial(readouts, options=options))


if __name__ == "__main__":
    main()
