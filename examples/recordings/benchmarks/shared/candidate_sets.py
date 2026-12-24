"""Collect the observed prefixes of recording events and store their candidate next words."""

from __future__ import annotations

from collections import defaultdict
import json

from examples.recordings.benchmarks.shared.decompose_expectations import event_contexts
from examples.recordings.benchmarks.shared.parser_events import read_events


def contexts(directories):
    result = defaultdict(set)
    for directory in directories:
        events, _ = read_events(directory / "events.tsv")
        for prefix, word in event_contexts(events).values():
            result[prefix].add(word)
    return result


def prefix_shard(observed, shards, shard_index):
    prefixes = sorted(observed)
    if not (1 <= shards <= len(prefixes) and 0 <= shard_index < shards):
        raise ValueError("Use a nonempty prefix shard and a zero-based shard index.")
    start = len(prefixes) * shard_index // shards
    stop = len(prefixes) * (shard_index + 1) // shards
    return prefixes[start:stop]


def write_candidates(path, observed):
    candidates = sorted({word for words in observed.values() for word in words})
    path.write_text(json.dumps(candidates, indent=2) + "\n", encoding="utf-8")


def read_candidates(path, observed):
    candidates = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(candidates, list)
        or not candidates
        or any(not isinstance(word, str) or not word for word in candidates)
        or candidates != sorted(set(candidates))
    ):
        raise ValueError("The candidate file must contain a sorted, unique word list.")
    absent = {word for words in observed.values() for word in words} - set(candidates)
    if absent:
        raise ValueError(f"The candidate file omits {len(absent)} observed types.")
    return candidates
