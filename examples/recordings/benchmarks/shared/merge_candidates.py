"""Assemble candidate shards after checking their exact ordered prefix plan."""

import argparse
import json
from math import isfinite
from os import link
from pathlib import Path
from tempfile import NamedTemporaryFile

from examples.recordings.benchmarks.shared.candidate_words import (
    contexts,
    prefix_shard,
    read_candidates,
)
from examples.recordings.benchmarks.shared.candidate_projections import (
    PROJECTIONS,
    grouped_projection,
)
from examples.recordings.benchmarks.shared.parser_features import file_hash


def merge(output, shards, observed, candidates, *, grouped_parser):
    """Merge streams atomically and preserve one common parser header."""
    if output.exists() or len(set(shards)) != len(shards):
        raise ValueError("Use distinct inputs and a new output path.")
    words = set(candidates)
    header = None
    groups = None
    count = 0
    with NamedTemporaryFile(
        "w", dir=output.parent, encoding="utf-8", delete=False
    ) as stream:
        temporary = Path(stream.name)
        try:
            for index, path in enumerate(shards):
                entries = prefix_shard(observed, len(shards), index)
                with path.open(encoding="utf-8") as shard:
                    if grouped_parser:
                        header_line = next(shard, "null")
                        current = json.loads(header_line)
                        if index == 0:
                            if (
                                not isinstance(current, dict)
                                or set(current.get("candidate_groups", ())) != words
                            ):
                                raise ValueError(f"{path}: invalid parser support.")
                            header = current
                            groups = set(header["candidate_groups"].values())
                            stream.write(header_line.rstrip("\n") + "\n")
                        elif current != header:
                            raise ValueError(f"{path}: parser headers disagree.")
                    for row, prefix in zip(shard, entries, strict=True):
                        value = json.loads(row)
                        if value["prefix"] != list(prefix):
                            raise ValueError(
                                f"{path}: candidate rows disagree with the shard's prefix plan."
                            )
                        if grouped_parser:
                            if header.get("representation") == "indexed-distributions":
                                if set(value["group_indices"]) != groups:
                                    raise ValueError(
                                        f"{path}: candidate groups differ."
                                    )
                                grouped_projection(
                                    value, header["candidate_groups"], "category"
                                )
                                outcomes = value["distributions"]
                            else:
                                if value["groups"].keys() != groups:
                                    raise ValueError(
                                        f"{path}: candidate groups differ."
                                    )
                                outcomes = value["groups"].values()
                            if any(
                                set(candidate) != set(PROJECTIONS)
                                for candidate in outcomes
                            ):
                                raise ValueError(
                                    f"{path}: candidate projections differ."
                                )
                        else:
                            scores = value["log_weights"]
                            if scores.keys() != words or not all(
                                map(isfinite, scores.values())
                            ):
                                raise ValueError(
                                    f"{path}: incomplete or nonfinite candidate weights."
                                )
                        stream.write(row.rstrip("\n") + "\n")
                        count += 1
            stream.close()
            link(temporary, output)
        finally:
            temporary.unlink(missing_ok=True)
    return count


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("datasets", type=Path, nargs="+")
    cli.add_argument("--candidates", type=Path, required=True)
    cli.add_argument(
        "--shards", type=Path, nargs="+", required=True, help="In index order."
    )
    cli.add_argument("--grouped-parser", action="store_true")
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    observed = contexts(args.datasets)
    words = read_candidates(args.candidates, observed)
    count = merge(
        args.output, args.shards, observed, words, grouped_parser=args.grouped_parser
    )
    print(json.dumps({"prefixes": count, "sha256": file_hash(args.output)}))


if __name__ == "__main__":
    main()
