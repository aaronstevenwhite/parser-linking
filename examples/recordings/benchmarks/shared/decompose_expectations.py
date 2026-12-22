"""Join finite-support language-model and parser expectations to recording events."""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Mapping
import csv
from dataclasses import replace
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

from examples.recordings.benchmarks.shared.candidate_projections import grouped_projection
from examples.recordings.benchmarks.shared.expectation_scores import score_grouped
from examples.recordings.benchmarks.shared.parser_features import (
    file_hash,
    group_sentences,
    read_events,
)

COLUMNS = (
    "matched_word_surprisal",
    "formal_belief_update",
    "conditional_lexical_surprisal",
    "expectations_unavailable",
)


def event_contexts(events):
    """Use the same normalized left context as the recording word scorer."""
    contexts = {}
    for sentence in group_sentences(events):
        prefix = []
        for event in sentence:
            if event.word:
                contexts[event] = (tuple(prefix), event.word)
                prefix.append(event.word)
    return contexts


def json_rows(path):
    with path.open(encoding="utf-8") as stream:
        yield from map(json.loads, stream)


def score_contexts(word_rows, parser_rows, wanted, projection, candidate_groups=None):
    """Compute scores once per unique prefix and observed word."""
    scores = {}
    seen = set()
    for words, parser in zip(word_rows, parser_rows, strict=True):
        prefix = tuple(words["prefix"])
        if tuple(parser["prefix"]) != prefix or prefix in seen:
            raise ValueError(
                "The two input streams must share unique prefixes in the same order."
            )
        seen.add(prefix)
        if prefix not in wanted:
            continue
        if candidate_groups is None:
            projected = {
                word: by_projection[projection]
                for word, by_projection in parser["candidates"].items()
            }
            groups = {word: word for word in projected}
        else:
            projected, groups = grouped_projection(parser, candidate_groups, projection)
        observed_scores = score_grouped(
            words["log_weights"], projected, groups, sorted(wanted[prefix])
        )
        truncated = bool(parser.get("search_truncated", False))
        scores.update(
            ((prefix, word), replace(score, search_truncated=truncated))
            for word, score in observed_scores.items()
        )
    if wanted.keys() - seen:
        raise ValueError(
            f"Candidate streams omit {len(wanted.keys() - seen)} observed prefixes."
        )
    return scores


def write_dataset(directory, contexts, events, event_digest, scores, provenance):
    directory.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        "w", newline="", encoding="utf-8", dir=directory, delete=False
    ) as stream:
        temporary = Path(stream.name)
        try:
            writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
            writer.writerow(("run_id", "word_id", *COLUMNS))
            for event in events:
                score = scores[contexts[event]] if event in contexts else None
                values = (
                    (score.word, score.formal, score.lexical, 0)
                    if score
                    else (0, 0, 0, 1)
                )
                writer.writerow((event.run_id, event.word_id, *values))
            stream.close()
            evaluated = [scores[key] for key in contexts.values()]
            metadata = {
                **provenance,
                "events_sha256": event_digest,
                "features_sha256": file_hash(temporary),
                "words": len(events),
                "unavailable": len(events) - len(contexts),
                "mean_unparsed_candidate_mass": (
                    math.fsum(score.unparsed_mass for score in evaluated)
                    / len(evaluated)
                    if evaluated
                    else None
                ),
                "mean_observed_unparsed_mass": (
                    math.fsum(score.observed_unparsed_mass for score in evaluated)
                    / len(evaluated)
                    if evaluated
                    else None
                ),
                "words_with_truncated_candidate_search": sum(
                    score.search_truncated for score in evaluated
                ),
            }
            temporary.replace(directory / "expectation_scores.tsv")
            (directory / "expectation_scores.json").write_text(
                json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8"
            )
        finally:
            temporary.unlink(missing_ok=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("datasets", type=Path, nargs="+")
    cli.add_argument("--word-weights", type=Path, required=True)
    cli.add_argument("--parser-probabilities", type=Path, required=True)
    cli.add_argument("--projection", required=True)
    cli.add_argument("--grouped-parser", action="store_true")
    cli.add_argument("--provenance", type=Path, required=True)
    cli.add_argument("--output-root", type=Path, required=True)
    args = cli.parse_args()

    provenance = json.loads(args.provenance.read_text(encoding="utf-8"))
    if not isinstance(provenance, Mapping) or any(
        not isinstance(provenance.get(key), str) or not provenance[key]
        for key in (
            "model",
            "revision",
            "parser",
            "parser_revision",
            "support",
            "protocol",
        )
    ):
        cli.error(
            "The provenance must name the model, revisions, parser, support, and scoring protocol."
        )
    if len({directory.name for directory in args.datasets}) != len(args.datasets):
        cli.error("Input directories must have distinct acquisition names.")
    provenance = {
        **provenance,
        "projection": args.projection,
        "word_weights_sha256": file_hash(args.word_weights),
        "parser_probabilities_sha256": file_hash(args.parser_probabilities),
    }
    datasets = []
    wanted = defaultdict(set)
    for directory in args.datasets:
        events, digest = read_events(directory / "events.tsv")
        contexts = event_contexts(events)
        for prefix, word in contexts.values():
            wanted[prefix].add(word)
        datasets.append((directory, contexts, events, digest))
    parser_rows = json_rows(args.parser_probabilities)
    header = next(parser_rows) if args.grouped_parser else None
    candidate_groups = header["candidate_groups"] if header is not None else None
    if header is not None:
        provenance["candidate_parser_policy"] = header.get("policy", "per-signature")
    scores = score_contexts(
        json_rows(args.word_weights),
        parser_rows,
        wanted,
        args.projection,
        candidate_groups,
    )
    if any(
        file_hash(path) != provenance[field]
        for path, field in (
            (args.word_weights, "word_weights_sha256"),
            (args.parser_probabilities, "parser_probabilities_sha256"),
        )
    ):
        raise ValueError("A candidate probability input changed during scoring.")
    for directory, contexts, events, digest in datasets:
        if file_hash(directory / "events.tsv") != digest:
            raise ValueError(f"{directory}: events.tsv changed during scoring.")
        write_dataset(
            args.output_root / directory.name,
            contexts,
            events,
            digest,
            scores,
            provenance,
        )
    print(f"Joined {sum(len(events) for _, _, events, _ in datasets)} word events.")


if __name__ == "__main__":
    main()
