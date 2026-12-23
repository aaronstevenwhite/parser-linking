"""Score observed words with a pinned causal language model."""

from __future__ import annotations

import argparse
from itertools import batched
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoModelForMaskedLM, AutoTokenizer

from examples.recordings.benchmarks.shared.parser_events import group_sentences, read_events, terms
from examples.recordings.benchmarks.shared.word_scores import (
    beginning_token,
    DEFAULT_MODEL,
    MODELS,
    score_batch,
    select_model,
    subwords,
    write_surprisal,
)


def load_scoring_model(selected, *, objective, cache, device, dtype=None):
    tokenizer = AutoTokenizer.from_pretrained(
        selected.repository, revision=selected.revision, cache_dir=cache
    )
    loader = AutoModelForCausalLM if objective == "causal" else AutoModelForMaskedLM
    placement = {"device_map": "auto"} if device == "auto" else {}
    if dtype is not None:
        placement["dtype"] = dtype
    model = loader.from_pretrained(
        selected.repository, revision=selected.revision, cache_dir=cache, **placement
    ).eval()
    if device != "auto":
        model = model.to(device)
    input_device = (
        model.get_input_embeddings().weight.device if device == "auto" else device
    )
    if str(input_device) == "meta":
        raise ValueError(
            "Automatic placement must keep the input embeddings on a device."
        )
    return tokenizer, model, input_device


def word_surprisal(
    sentences, *, cache, device, threads, batch_size, selected=DEFAULT_MODEL, dtype=None
):
    torch.set_num_threads(threads)
    tokenizer, model, input_device = load_scoring_model(
        selected, objective="causal", cache=cache, device=device, dtype=dtype
    )
    boundary = beginning_token(tokenizer)
    output = {}
    for batch in batched(sentences, batch_size):
        measures = score_batch(
            model,
            [
                subwords(
                    tokenizer, sentence, audit_boundaries=selected != DEFAULT_MODEL
                )
                for sentence in batch
            ],
            bos=boundary,
            device=input_device,
        )
        output.update(zip(batch, measures, strict=True))
    return output


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("datasets", nargs="+", type=Path)
    cli.add_argument("--model", choices=tuple(MODELS))
    cli.add_argument("--repository")
    cli.add_argument("--revision")
    cli.add_argument("--cache", type=Path)
    cli.add_argument("--device", default="cpu", choices=("cpu", "cuda", "mps", "auto"))
    cli.add_argument("--dtype", choices=("float32", "float16", "bfloat16", "auto"))
    cli.add_argument("--threads", type=int, default=2)
    cli.add_argument("--batch-size", type=int, default=8)
    cli.add_argument("--output-root", type=Path)
    args = cli.parse_args()
    if args.threads < 1 or args.batch_size < 1:
        cli.error("--threads and --batch-size must be positive")
    if args.output_root is not None and len({item.name for item in args.datasets}) != len(
        args.datasets
    ):
        cli.error("Use unique acquisition directory names with --output-root.")
    try:
        if args.repository is None and args.revision is None and args.model is None:
            selected = DEFAULT_MODEL
        else:
            selected = select_model(args.model, args.repository, args.revision)
    except ValueError as error:
        cli.error(str(error))
    datasets = []
    sentences = {}
    for directory in args.datasets:
        events, digest = read_events(directory / "events.tsv")
        groups = group_sentences(events)
        sentences.update(
            {sentence: None for rows in groups if (sentence := terms(rows))}
        )
        datasets.append((directory, events, groups, digest))
    measures = word_surprisal(
        list(sentences),
        cache=args.cache,
        device=args.device,
        threads=args.threads,
        batch_size=args.batch_size,
        selected=selected,
        dtype=args.dtype,
    )
    for directory, events, groups, digest in datasets:
        write_surprisal(
            directory, events, groups, measures, digest, selected=selected,
            output=None if args.output_root is None else args.output_root / directory.name,
        )
        print(f"{directory}: scored {len(events)} word events", flush=True)


if __name__ == "__main__":
    main()
