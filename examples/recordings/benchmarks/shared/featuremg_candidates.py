"""Project FeatureMG candidate scans onto categories, features and operations."""

from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import contextmanager
from hashlib import sha256
import json
import math
from os import link
from pathlib import Path
from tempfile import NamedTemporaryFile

from examples.recordings.benchmarks.shared.candidate_projections import PROJECTIONS, compact_groups
from examples.recordings.benchmarks.shared.candidate_words import (
    contexts,
    prefix_shard,
    read_candidates,
)
from examples.recordings.benchmarks.shared.parser_features import (
    file_hash,
    group_sentences,
    read_events,
    terms,
)


def encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def projection_keys(state):
    """Retain only nonlexical identities from a candidate scan."""
    from trf_tenure.feature_mg import feature

    features = tuple(state.events[-1]["features"])
    (category,) = (name for label, name in map(feature, features) if label == "cat")
    operations = []
    for event in reversed(state.events[:-1]):
        if event["operation"] == "scan":
            break
        operations.append(
            (
                event["operation"],
                event["path"],
                event.get("direction"),
                event.get("licensee"),
            )
        )
    return (
        encode(category),
        encode((category, features)),
        encode((category, features, tuple(reversed(operations)))),
    )


def distributions(branches):
    """Marginalize the retained scan weights using each declared projection."""
    if not branches:
        return {projection: {"unparsed": 1.0} for projection in PROJECTIONS}
    maximum = max(state.score for state in branches)
    weights = [math.exp(state.score - maximum) for state in branches]
    total = math.fsum(weights)
    projections = {name: defaultdict(float) for name in PROJECTIONS}
    for state, weight in zip(branches, weights, strict=True):
        for plane, key in zip(
            projections.values(), projection_keys(state), strict=True
        ):
            plane[key] += weight / total
    return dict(sorted(projections.items()))


def observed_proposals(directories, scorer):
    fragments = sorted(
        {
            fragment
            for path in directories
            for group in group_sentences(read_events(path / "events.tsv")[0])
            if (fragment := terms(group))
        }
    )
    proposals = {}
    for fragment, prepared in zip(fragments, scorer.chunks(fragments), strict=True):
        for stop, proposal in enumerate(prepared[0], 1):
            proposals.setdefault(fragment[:stop], proposal)
    return proposals


def category_forecast(parser, frontier, now, lexical_by_category):
    """Index retained forecasts by their attested feature bundle."""
    by_tag = defaultdict(list)
    limited = False
    for lexical in lexical_by_category.values():
        retained, _, truncated = parser.advance(frontier, "__candidate__", lexical, now)
        limited |= truncated
        for branch in retained:
            tag = parser.tag_ids[branch.events[-1]["features"]]
            by_tag[tag].append(branch)
    return by_tag, limited


@contextmanager
def static_guides(parser, categories):
    """Reuse the left-corner guide for candidate sets fixed across prefixes."""
    original = parser._next_scores
    guides = {id(lexical): original(lexical) for lexical in categories.values()}

    def guide(lexical):
        return guides[id(lexical)] if id(lexical) in guides else original(lexical)

    parser._next_scores = guide
    try:
        yield
    finally:
        parser._next_scores = original


def forecast_row(
    parser, signatures, categories, frontier, prefix, now, policy, compact
):
    outcomes = {}
    truncated = False
    forecast = {}
    by_branch = {}
    if policy == "category-forecast":
        forecast, truncated = category_forecast(parser, frontier, now, categories)
    for signature, group in signatures.items():
        if policy == "category-forecast":
            live = [branch for tag, _ in signature for branch in forecast.get(tag, ())]
            identity = tuple(map(id, live))
            if identity not in by_branch:
                by_branch[identity] = distributions(live)
            distribution = by_branch[identity]
        else:
            if signature:
                live, _, limited = parser.advance(
                    frontier, "__candidate__", dict(signature), now
                )
                truncated |= limited
            else:
                live = []
            distribution = distributions(live)
        outcomes[str(group)] = distribution
    return {
        "prefix": prefix,
        **(compact_groups(outcomes) if compact else {"groups": outcomes}),
        "search_truncated": truncated,
    }


def completed_prefixes(path, header, plan):
    """Check saved complete rows and discard an interrupted final write."""
    with path.open("rb+") as stream:
        if stream.readline() != (encode(header) + "\n").encode():
            raise ValueError("The saved forecast has different inputs.")
        done = 0
        while True:
            start = stream.tell()
            line = stream.readline()
            if not line:
                return done
            if not line.endswith(b"\n"):
                stream.truncate(start)
                return done
            if done >= len(plan) or tuple(json.loads(line)["prefix"]) != plan[done]:
                raise ValueError(
                    "The saved forecast disagrees with the shard's prefix plan."
                )
            done += 1


def append_forecasts(
    stream,
    parser,
    proposals,
    prefixes,
    signatures,
    categories,
    *,
    policy,
    compact,
    done,
):
    from trf_tenure.feature_mg import Clock, Hypothesis, Prediction

    initial = Clock(0, 0, 0, 0.0)
    frontiers = [[Hypothesis((Prediction(parser.start, (), (), initial),))]]
    previous = ()
    with static_guides(parser, categories):
        for number, prefix in enumerate(prefixes[done:], done + 1):
            shared = 0
            for left, right in zip(previous, prefix):
                if left != right:
                    break
                shared += 1
            del frontiers[shared + 1 :]
            for index in range(shared, len(prefix)):
                word = prefix[index]
                lexical = parser.lexical_scores(word, proposals[prefix[: index + 1]])
                now = Clock(0, index, 0, float(index))
                live, _, _ = parser.advance(frontiers[-1], word, lexical, now)
                if not live:
                    restart = Clock(0, index + 1, 0, float(index + 1))
                    live = [Hypothesis((Prediction(parser.start, (), (), restart),))]
                frontiers.append(live)
            previous = prefix
            now = Clock(0, len(prefix), 0, float(len(prefix)))
            row = forecast_row(
                parser,
                signatures,
                categories,
                frontiers[-1],
                prefix,
                now,
                policy,
                compact,
            )
            stream.write(encode(row) + "\n")
            stream.flush()
            if number % 100 == 0:
                print(f"Projected {number}/{len(prefixes)} prefixes.", flush=True)


def write_probabilities(
    output,
    prefixes,
    candidates,
    parser,
    proposals,
    *,
    policy,
    compact=False,
    resume_inputs=None,
):
    from trf_tenure.feature_mg import feature

    signatures = {}
    candidate_groups = {}
    for candidate in candidates:
        signature = tuple(sorted(parser.lexical_scores(candidate, None).items()))
        candidate_groups[candidate] = str(
            signatures.setdefault(signature, len(signatures))
        )
    categories = defaultdict(dict)
    if policy == "category-forecast":
        for signature in signatures:
            for tag, weight in signature:
                (category,) = (
                    name
                    for kind, name in map(feature, parser.tags[tag])
                    if kind == "cat"
                )
                categories[category][tag] = weight
    header = {"candidate_groups": candidate_groups, "policy": policy}
    if compact:
        header["representation"] = "indexed-distributions"
    if resume_inputs is None:
        partial = output
    else:
        partial = output.with_name(output.name + ".partial")
        header["inputs"] = resume_inputs
    if output.exists():
        raise FileExistsError(output)
    if partial == output or not partial.exists():
        with partial.open("x", encoding="utf-8") as stream:
            stream.write(encode(header) + "\n")
        done = 0
    else:
        done = completed_prefixes(partial, header, prefixes)
    with partial.open("a", encoding="utf-8") as stream:
        append_forecasts(
            stream,
            parser,
            proposals,
            prefixes,
            signatures,
            categories,
            policy=policy,
            compact=compact,
            done=done,
        )
    if partial != output:
        link(partial, output)
        partial.unlink()


def proposal_inputs(datasets, checkpoint, lexicon, support):
    inventory = [(path.name, file_hash(path / "events.tsv")) for path in datasets]
    return {
        "inventory_sha256": sha256(encode(inventory).encode()).hexdigest(),
        "checkpoint_sha256": file_hash(checkpoint),
        "lexicon_sha256": file_hash(lexicon),
        "support_sha256": file_hash(support),
    }


def write_proposals(output, values, inputs):
    receipt = output.with_suffix(".receipt.json")
    if output.exists() or receipt.exists():
        raise ValueError("Choose a new path for the shared proposals.")
    with NamedTemporaryFile(
        "w", encoding="utf-8", dir=output.parent, delete=False
    ) as stream:
        staged = Path(stream.name)
        try:
            for prefix, tags in sorted(values.items()):
                rows = (
                    None
                    if tags is None
                    else [(tag, float(value)) for tag, value in tags.items()]
                )
                stream.write(encode([prefix, rows]) + "\n")
            stream.close()
            link(staged, output)
        finally:
            staged.unlink(missing_ok=True)
    record = dict(inputs, sha256=file_hash(output), prefixes=len(values))
    with receipt.open("x", encoding="utf-8") as stream:
        json.dump(record, stream, indent=2, allow_nan=False)
        stream.write("\n")


def read_proposals(path, inputs):
    receipt = json.loads(path.with_suffix(".receipt.json").read_text(encoding="utf-8"))
    if any(receipt.get(key) != value for key, value in inputs.items()) or receipt[
        "sha256"
    ] != file_hash(path):
        raise ValueError(
            "Shared proposals differ from the declared recordings and parser."
        )
    suggestions = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            prefix, rows = json.loads(line)
            key = tuple(prefix)
            if key in suggestions:
                raise ValueError("The proposal artifact repeats a prefix.")
            suggestions[key] = (
                None if rows is None else {tuple(tag): weight for tag, weight in rows}
            )
    if len(suggestions) != receipt["prefixes"]:
        raise ValueError("The proposal artifact has the wrong number of prefixes.")
    return suggestions


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("datasets", type=Path, nargs="+")
    cli.add_argument("--candidates", type=Path, required=True)
    cli.add_argument("--lexicon", type=Path, required=True)
    cli.add_argument("--checkpoint", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--cache", type=Path)
    cli.add_argument("--device", default="cpu", choices=("cpu", "cuda", "mps"))
    cli.add_argument("--threads", type=int, default=2)
    cli.add_argument("--batch-size", type=int, default=8)
    cli.add_argument(
        "--policy",
        choices=("category-forecast", "per-signature"),
        default="category-forecast",
    )
    cli.add_argument("--compact", action="store_true")
    cli.add_argument("--resume", action="store_true")
    cli.add_argument("--proposals", type=Path)
    cli.add_argument("--proposals-only", action="store_true")
    cli.add_argument("--shards", type=int, default=1)
    cli.add_argument("--shard-index", type=int, default=0)
    args = cli.parse_args()
    if min(args.threads, args.batch_size) < 1:
        cli.error("Thread and batch counts must be positive.")

    if args.proposals_only and (
        args.proposals is not None
        or args.resume
        or args.shards != 1
        or args.shard_index != 0
    ):
        cli.error("Make one proposal file from the full corpus.")
    if args.resume and args.proposals is None:
        cli.error("--resume requires a verified --proposals file.")

    import torch
    from trf_tenure.feature_mg import FeatureMG
    from trf_tenure.feature_stimuli import LexicalProposals
    from trf_tenure.io import read_json
    from trf_tenure.train import load_checkpoint

    torch.set_num_threads(args.threads)
    observed = contexts(args.datasets)
    candidates = read_candidates(args.candidates, observed)
    parser = FeatureMG(
        read_json(args.lexicon),
        beam=12,
        expansions=24,
        epsilon_steps=36,
        weighted_guide=True,
        cache_deductions=True,
    )
    inputs = None
    if args.proposals is not None or args.proposals_only or args.resume:
        inputs = proposal_inputs(
            args.datasets, args.checkpoint, args.lexicon, args.candidates
        )
    if args.proposals is None:
        model = load_checkpoint(args.checkpoint, dev=args.device, cache=args.cache)
        scorer = LexicalProposals(
            model,
            parser,
            top_tags=32,
            pos_backoff=16,
            predictor_batch_size=args.batch_size,
            predictor_word_budget=480,
        )
        proposals = observed_proposals(args.datasets, scorer)
    else:
        proposals = read_proposals(args.proposals, inputs)
    if args.proposals_only:
        write_proposals(args.output, proposals, inputs)
        return
    if args.resume:
        inputs = {**inputs, "proposals_sha256": file_hash(args.proposals)}
    write_probabilities(
        args.output,
        prefix_shard(observed, args.shards, args.shard_index),
        candidates,
        parser,
        proposals,
        policy=args.policy,
        compact=args.compact,
        resume_inputs=inputs if args.resume else None,
    )


if __name__ == "__main__":
    main()
