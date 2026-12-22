"""Build a common candidate vocabulary and pinned left-context word scores."""

from __future__ import annotations

import argparse
from collections import defaultdict
from copy import copy
from hashlib import sha256
import inspect
from itertools import batched, chain
import json
from math import log
from os import link
from pathlib import Path
from tempfile import NamedTemporaryFile

from examples.recordings.benchmarks.shared.decompose_expectations import event_contexts
from examples.recordings.benchmarks.shared.parser_features import file_hash, read_events
from examples.recordings.benchmarks.shared.word_surprisal import (
    MODELS,
    beginning_token,
    load_scoring_model,
    select_model,
)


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


def word_tokens(tokenizer, candidate, *, initial):
    return tokenizer.encode(
        candidate if initial else " " + candidate, add_special_tokens=False
    )


def token_paths(choices, *, split_aliases):
    paths = defaultdict(list)
    for word, tokens in choices.items():
        if not tokens:
            raise ValueError(f"No tokens for candidate {word!r}.")
        paths[tuple(tokens)].append(word)
    if not split_aliases and len(paths) != len(choices):
        raise ValueError("The tokenizer conflates words on the candidate support.")
    return paths


def _can_reuse_prefix(model):
    # Cache continuation is verified for these decoder families. A
    # length-dependent RoPE scale could change already cached keys.
    config = model.config
    if model.training or getattr(config, "model_type", None) not in {"gpt2", "olmo2"}:
        return False
    rope = getattr(config, "rope_parameters", None) or getattr(
        config, "rope_scaling", None
    )
    return not rope or (
        isinstance(rope, dict) and rope.get("rope_type", rope.get("type")) == "default"
    )


def _full_attention_cache(result, cache_argument, prefix_length):
    try:
        from transformers.cache_utils import DynamicCache, DynamicLayer
    except ImportError:
        return None

    cache = getattr(result, cache_argument, None)
    if (
        type(cache) is DynamicCache
        and not getattr(cache, "offloading", False)
        and cache.layers
        and all(
            type(layer) is DynamicLayer
            and layer.keys is not None
            and layer.values is not None
            and layer.keys.ndim == layer.values.ndim == 4
            and layer.keys.shape[0] == layer.values.shape[0] == 1
            and layer.keys.shape[-2] == layer.values.shape[-2] == prefix_length
            for layer in cache.layers
        )
    ):
        return cache
    return None


def _fork_prefix_cache(cache, batch_size):
    # Full dynamic layers append by assigning new concatenated tensors.
    # Their prefix slices can share read-only storage between candidates
    # and batches. The copied layer objects keep subsequent appends local.
    branch = copy(cache)
    branch.layers = [copy(layer) for layer in cache.layers]
    for layer in branch.layers:
        layer.keys = layer.keys.expand(batch_size, -1, -1, -1)
        layer.values = layer.values.expand(batch_size, -1, -1, -1)
    return branch


def candidate_weights(
    model, prefix, choices, *, batch_size, device, reuse_prefix_cache=False
):
    """Score candidate token sequences under one left-context prefix.

    Shared one-token candidates use a single forward pass. Remaining
    candidates are batched by admitted token length. Prefix cache reuse is
    optional for supported decoder configurations. The resulting scores
    require finite-support normalization to define a word distribution.
    """
    import torch

    parameters = inspect.signature(model.forward).parameters
    selective = "logits_to_keep" in parameters
    cache_argument = next(
        (name for name in ("cache", "past_key_values") if name in parameters), None
    )
    limit = getattr(model.config, "max_position_embeddings", None)

    def forward(tokens, keep, *, prefill=False, past=None):
        length = tokens.shape[1] + (len(prefix) if past is not None else 0)
        if limit is not None and length > limit:
            raise ValueError("A candidate exceeds the model context window.")
        args = {"input_ids": tokens, "use_cache": prefill or past is not None}
        if past is not None:
            args[cache_argument] = past
        if selective:
            args["logits_to_keep"] = keep
        with torch.inference_mode():
            return model(**args)

    weights = {}
    continuations = defaultdict(list)
    for word, tokens in choices.items():
        if not tokens:
            raise ValueError(f"No tokens for candidate {word!r}.")
        if len(tokens) == 1:
            weights[word] = tokens[0]
        else:
            continuations[len(tokens)].append((word, tokens))

    prefix_ids = torch.tensor([prefix], device=device)
    prefix_cache = None
    if (
        reuse_prefix_cache
        and continuations
        and cache_argument is not None
        and _can_reuse_prefix(model)
    ):
        prefetched = forward(prefix_ids, 1, prefill=True)
        prefix_cache = _full_attention_cache(prefetched, cache_argument, len(prefix))
        if prefix_cache is not None:
            initial = prefetched.logits[0, -1].float().log_softmax(dim=-1)
    if prefix_cache is None:
        initial = forward(prefix_ids, 1).logits[0, -1].float().log_softmax(dim=-1)

    if weights:
        weights = dict(
            zip(weights, initial[list(weights.values())].tolist(), strict=True)
        )
    for size, group in sorted(continuations.items()):
        for batch in batched(group, batch_size):
            if prefix_cache is None:
                inputs = [prefix + tokens[:-1] for _, tokens in batch]
                past = None
            else:
                inputs = [tokens[:-1] for _, tokens in batch]
                past = _fork_prefix_cache(prefix_cache, len(batch))
            inputs = torch.tensor(inputs, device=device)
            targets = torch.tensor([tokens[1:] for _, tokens in batch], device=device)
            prediction = (
                forward(inputs, size - 1, past=past).logits[:, 1 - size :].float()
            )
            rest = prediction.gather(
                -1, targets.to(prediction.device)[..., None]
            ).squeeze(-1)
            rest = (rest - prediction.logsumexp(dim=-1)).sum(dim=1)
            first = initial[[tokens[0] for _, tokens in batch]]
            weights.update(
                zip((word for word, _ in batch), (first + rest).tolist(), strict=True)
            )
            del past
    return dict(sorted(weights.items()))


def masked_candidate_weights(model, prefix, choices, *, mask, batch_size, device):
    """Score each distinct left context and mask once."""
    import torch

    token_queries = defaultdict(lambda: defaultdict(set))
    for word, tokens in choices.items():
        if not tokens:
            raise ValueError(f"No tokens for candidate {word!r}.")
        for stop, token in enumerate(tokens):
            token_queries[stop][tuple(tokens[:stop])].add(token)
    weights = {}
    limit = getattr(model.config, "max_position_embeddings", None)
    for stop, queries in sorted(token_queries.items()):
        if limit is not None and len(prefix) + stop + 1 > limit:
            raise ValueError("A candidate exceeds the model context window.")
        for batch in batched(queries, batch_size):
            inputs = torch.tensor(
                [prefix + list(stem) + [mask] for stem in batch], device=device
            )
            rows, targets, next_stems = [], [], []
            for index, stem in enumerate(batch):
                for token in sorted(queries[stem]):
                    rows.append(index)
                    targets.append(token)
                    next_stems.append((*stem, token))
            with torch.inference_mode():
                logits = model(input_ids=inputs).logits[:, -1].float()
                values = logits[rows, targets] - logits.logsumexp(-1)[rows]
            weights.update(zip(next_stems, values.tolist(), strict=True))
    return {
        word: sum(weights[tuple(tokens[:end])] for end in range(1, len(tokens) + 1))
        for word, tokens in sorted(choices.items())
    }


def write_model_weights(
    path,
    prefixes,
    candidates,
    selected,
    *,
    cache,
    device,
    batch_size,
    objective,
    reuse_prefix_cache=False,
    split_aliases=False,
    dtype=None,
):
    import torch
    import transformers

    tokenizer, model, input_device = load_scoring_model(
        selected, objective=objective, cache=cache, device=device, dtype=dtype
    )
    if objective == "causal":
        scorer = candidate_weights
        settings = {"reuse_prefix_cache": reuse_prefix_cache}
        beginning = beginning_token(tokenizer)
    else:
        scorer, settings = masked_candidate_weights, {"mask": tokenizer.mask_token_id}
        beginning = tokenizer.cls_token_id
        if beginning is None or settings["mask"] is None:
            raise ValueError(
                "The masked protocol requires a classification and a mask token."
            )
    choices = {
        initial: {
            word: word_tokens(tokenizer, word, initial=initial) for word in candidates
        }
        for initial in (False, True)
    }
    unique = {
        initial: token_paths(tokens, split_aliases=split_aliases)
        for initial, tokens in choices.items()
    }
    if split_aliases:
        print(
            "Shared token paths at the start and inside a sentence:",
            len(candidates) - len(unique[True]),
            len(candidates) - len(unique[False]),
            flush=True,
        )
    representatives = {
        initial: {words[0]: list(path) for path, words in paths.items()}
        for initial, paths in unique.items()
    }
    prefix_tokens = []
    with NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, delete=False
    ) as output:
        temporary = Path(output.name)
        try:
            for index, prefix in enumerate(prefixes, 1):
                actual_prefix = tokenizer.encode(
                    " ".join(prefix), add_special_tokens=False
                )
                separable = list(
                    chain.from_iterable(
                        choices[position == 0][word]
                        for position, word in enumerate(prefix)
                    )
                )
                if actual_prefix != separable:
                    raise ValueError(
                        f"Tokenization crosses word boundaries in {prefix!r}."
                    )
                prefix_tokens.append(len(actual_prefix))
                weights = scorer(
                    model,
                    [beginning, *actual_prefix],
                    representatives[not prefix],
                    batch_size=batch_size,
                    device=input_device,
                    **settings,
                )
                if split_aliases:
                    weights = dict(
                        sorted(
                            (word, weights[words[0]] - log(len(words)))
                            for words in unique[not prefix].values()
                            for word in words
                        )
                    )
                output.write(
                    json.dumps(
                        {"prefix": prefix, "log_weights": weights}, allow_nan=False
                    )
                    + "\n"
                )
                if index % 100 == 0:
                    print(f"Scored {index}/{len(prefixes)} prefixes.", flush=True)
            output.close()
            link(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
    backend = getattr(tokenizer, "backend_tokenizer", None)
    return {
        "model": selected.repository,
        "revision": selected.revision,
        "objective": objective,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "tokenizer_class": type(tokenizer).__name__,
        "tokenizer_vocab_sha256": sha256(
            json.dumps(tokenizer.get_vocab(), sort_keys=True).encode()
        ).hexdigest(),
        "tokenizer_backend_sha256": (
            None if backend is None else sha256(backend.to_str().encode()).hexdigest()
        ),
        "boundary_token_id": beginning,
        "mask_token_id": settings.get("mask"),
        "prefixes": len(prefixes),
        "maximum_context_words": max(map(len, prefixes)),
        "maximum_context_tokens": max(prefix_tokens),
        "maximum_candidate_tokens": max(
            len(path) for paths in unique.values() for path in paths
        ),
        "candidates": len(candidates),
        "aliased_initial_paths": len(candidates) - len(unique[True]),
        "aliased_noninitial_paths": len(candidates) - len(unique[False]),
        "split_token_aliases": split_aliases,
        "reuse_prefix_cache_requested": reuse_prefix_cache,
        "batch_size": batch_size,
        "device": device,
        "input_device": str(input_device),
        "dtype_requested": dtype,
        "dtype": str(model.dtype),
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("support", "weights"))
    cli.add_argument("datasets", type=Path, nargs="+")
    cli.add_argument("--candidates", type=Path, required=True)
    cli.add_argument("--output", type=Path)
    cli.add_argument("--receipt", type=Path)
    cli.add_argument("--model", choices=MODELS)
    cli.add_argument("--repository")
    cli.add_argument("--revision")
    cli.add_argument("--objective", choices=("causal", "masked"), default="causal")
    cli.add_argument("--cache", type=Path)
    cli.add_argument("--device", default="cpu", choices=("cpu", "cuda", "mps", "auto"))
    cli.add_argument("--dtype", choices=("float32", "float16", "bfloat16", "auto"))
    cli.add_argument("--batch-size", type=int, default=32)
    cli.add_argument(
        "--reuse-prefix-cache",
        action="store_true",
        help="Reuse common prefix states for supported causal decoders.",
    )
    cli.add_argument(
        "--split-token-aliases",
        action="store_true",
        help="Divide the mass of a shared token path equally among its word forms.",
    )
    cli.add_argument("--shards", type=int, default=1)
    cli.add_argument("--shard-index", type=int, default=0)
    args = cli.parse_args()
    if args.reuse_prefix_cache and (
        args.stage != "weights" or args.objective != "causal"
    ):
        cli.error("--reuse-prefix-cache applies to causal weight scoring.")
    if args.split_token_aliases and args.stage != "weights":
        cli.error("--split-token-aliases applies to weight scoring.")
    if args.receipt is not None and args.stage != "weights":
        cli.error("--receipt applies to weight scoring.")
    observed = contexts(args.datasets)
    if args.stage == "support":
        if args.candidates.exists():
            cli.error("Choose a new path for the candidate file.")
        write_candidates(args.candidates, observed)
        print(f"Locked support from {len(observed)} unique prefixes.")
    else:
        if args.output is None or args.batch_size < 1:
            cli.error("Weight scoring needs --output and a positive batch size.")
        if args.output.exists() or (
            args.receipt is not None
            and (
                args.receipt.exists() or args.receipt.resolve() == args.output.resolve()
            )
        ):
            cli.error("Choose new, distinct paths for weights and their receipt.")
        if args.model is not None and args.objective != "causal":
            cli.error("Built-in checkpoints use the causal protocol.")
        try:
            selected = select_model(args.model, args.repository, args.revision)
        except ValueError as error:
            cli.error(str(error))
        receipt = write_model_weights(
            args.output,
            prefix_shard(observed, args.shards, args.shard_index),
            read_candidates(args.candidates, observed),
            selected,
            cache=args.cache,
            device=args.device,
            batch_size=args.batch_size,
            objective=args.objective,
            reuse_prefix_cache=args.reuse_prefix_cache,
            split_aliases=args.split_token_aliases,
            dtype=args.dtype,
        )
        if args.receipt is not None:
            receipt.update(
                weight_sha256=file_hash(args.output),
                support_sha256=file_hash(args.candidates),
                shard_index=args.shard_index,
                shards=args.shards,
            )
            with args.receipt.open("x", encoding="utf-8") as stream:
                json.dump(receipt, stream, indent=2, allow_nan=False)
                stream.write("\n")


if __name__ == "__main__":
    main()
