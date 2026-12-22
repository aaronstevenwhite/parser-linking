"""Score observed words with a pinned causal language model."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from itertools import batched, chain
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

from examples.recordings.benchmarks.shared.parser_features import (
    file_hash,
    group_sentences,
    read_events,
    terms,
)

GPT2_MODEL = "openai-community/gpt2"
GPT2_REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"


@dataclass(frozen=True)
class ModelRevision:
    repository: str
    revision: str
    beginning: str


MODELS = {
    "gpt2": ModelRevision(GPT2_MODEL, GPT2_REVISION, "GPT-2 beginning-of-stream token"),
    "olmo2-1b": ModelRevision(
        "allenai/OLMo-2-0425-1B",
        "a1847dff35000b4271fa70afc5db10fd29fedbdf",
        "tokenizer beginning-of-stream token",
    ),
    "olmo3-7b": ModelRevision(
        "allenai/Olmo-3-1025-7B",
        "a81bae42db3975be1671e27b9c9a56da1a9f980f",
        "end-of-document token used at the sentence boundary",
    ),
}
DEFAULT_MODEL = MODELS["gpt2"]


def select_model(model, repository, revision):
    if model is not None:
        if repository is not None or revision is not None:
            raise ValueError("Use a built-in model or a repository and revision.")
        return MODELS[model]
    if repository and re.fullmatch(r"[0-9a-f]{40}", revision or ""):
        return ModelRevision(
            repository, revision, "tokenizer BOS, or EOS when BOS is absent"
        )
    raise ValueError("Provide --model or --repository and its 40-character --revision.")


def load_scoring_model(selected, *, objective, cache, device, dtype=None):
    from transformers import AutoModelForCausalLM, AutoModelForMaskedLM, AutoTokenizer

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


def subwords(tokenizer, sentence, *, audit_boundaries=False):
    words = [
        tokenizer.encode(word if i == 0 else " " + word, add_special_tokens=False)
        for i, word in enumerate(sentence)
    ]
    if audit_boundaries and list(chain.from_iterable(words)) != tokenizer.encode(
        " ".join(sentence), add_special_tokens=False
    ):
        raise ValueError("Word boundaries change the tokenizer's sentence encoding.")
    return words


def score_batch(model, wordpieces, *, bos, device):
    import torch

    pieces = [list(chain.from_iterable(sentence)) for sentence in wordpieces]
    if any(not segment for sentence in wordpieces for segment in sentence):
        raise ValueError("A word has no subtokens.")
    width = max(map(len, pieces))
    limit = getattr(model.config, "max_position_embeddings", None)
    if limit is not None and width > limit:
        raise ValueError("A sentence exceeds the language model context window.")
    context = torch.full((len(pieces), width), bos, dtype=torch.long, device=device)
    targets = context.clone()
    valid = torch.zeros_like(context)
    for row, tokens in enumerate(pieces):
        targets[row, : len(tokens)] = torch.as_tensor(tokens, device=device)
        context[row, 1 : len(tokens)] = targets[row, : len(tokens) - 1]
        valid[row, : len(tokens)] = 1
    with torch.inference_mode():
        logits = model(
            input_ids=context, attention_mask=valid, use_cache=False
        ).logits.float()
        subtoken_nll = logits.logsumexp(dim=-1) - logits.gather(
            -1, targets.to(logits.device)[..., None]
        ).squeeze(-1)
    return [
        [
            float(segment.sum())
            for segment in row[: len(tokens)].split(list(map(len, sentence)))
        ]
        for row, tokens, sentence in zip(subtoken_nll, pieces, wordpieces, strict=True)
    ]


def beginning_token(tokenizer):
    token = tokenizer.bos_token_id
    if token is None:
        token = tokenizer.eos_token_id
    if token is None:
        raise ValueError("The tokenizer has no stream boundary token.")
    return token


def word_surprisal(
    sentences, *, cache, device, threads, batch_size, selected=DEFAULT_MODEL, dtype=None
):
    import torch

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


def write_surprisal(
    directory, events, groups, measures, digest, *, selected=DEFAULT_MODEL, output=None
):
    destination = directory if output is None else output
    destination.mkdir(parents=True, exist_ok=True)
    joined = {}
    for rows in groups:
        observed = [event for event in rows if event.word]
        current = measures.get(terms(rows), ())
        joined.update(zip(observed, current, strict=True))
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="", dir=destination, delete=False
    ) as stream:
        temporary = Path(stream.name)
        try:
            table = csv.writer(stream, delimiter="\t", lineterminator="\n")
            table.writerow(
                ("run_id", "word_id", "lexical_surprisal", "lexical_unavailable")
            )
            for event in events:
                table.writerow(
                    (
                        event.run_id,
                        event.word_id,
                        joined.get(event, 0.0),
                        int(event not in joined),
                    )
                )
            stream.close()
            if file_hash(directory / "events.tsv") != digest:
                raise ValueError(f"{directory}: events.tsv changed during scoring")
            provenance = {
                "model": selected.repository,
                "revision": selected.revision,
                "units": "nats",
                "context": "normalized words earlier in the same observed sentence",
                "beginning": selected.beginning,
                "available": "current_word",
                "events_sha256": digest,
                "features_sha256": file_hash(temporary),
                "words": len(events),
                "unavailable": len(events) - len(joined),
            }
            temporary.replace(destination / "word_surprisal.tsv")
        finally:
            temporary.unlink(missing_ok=True)
    (destination / "word_surprisal_provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n", encoding="utf-8"
    )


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
