"""Join the FeatureMG parser's word-level readouts to recording events."""

from __future__ import annotations

from collections.abc import Mapping
from functools import partial
from pathlib import Path

from examples.recordings.benchmarks.shared.parser_features import (
    Json,
    Options,
    Predictions,
    arguments,
    join,
    shared_options,
)
from examples.recordings.benchmarks.shared.trf_backend import trf_readouts


def readouts(
    sentences: list[tuple[str, ...]], *, options: Options, lexicon: Path, rich: bool
) -> tuple[Predictions, Mapping[str, Json]]:
    """Run FeatureMG on the sentences.

    Parameters
    ----------
    sentences : list of tuple of str
        The distinct sentences of the datasets.
    options : Options
        The shared options.
    lexicon : Path
        The FeatureMG lexicon.
    rich : bool
        Whether to add the frontier ages, revision, retrieval distance and
        availability measures.

    Returns
    -------
    tuple of Predictions and dict
        The readouts of each sentence and the backend's metadata.
    """
    return trf_readouts(
        sentences,
        lexicon=lexicon,
        rich=rich,
        checkpoint=options.checkpoint,
        cache=options.cache,
        device=options.device,
        threads=options.threads,
        batch_size=options.batch_size,
    )


def main() -> None:
    """Read the options, run FeatureMG and write each dataset's table."""
    cli = arguments(__doc__ or "")
    cli.add_argument("--lexicon", type=Path, required=True)
    cli.add_argument(
        "--rich", action="store_true",
        help="include FeatureMG frontier ages, revision, retrieval distance and availability",
    )
    parsed = cli.parse_args()
    options = shared_options(cli, parsed)
    join(options.datasets, partial(readouts, options=options, lexicon=parsed.lexicon, rich=parsed.rich))


if __name__ == "__main__":
    main()
