"""Score observed words with a pinned causal language model."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from itertools import batched, chain
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from examples.recordings.shared.parser_features import file_hash, group_sentences, read_events, terms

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
    if width > model.config.max_position_embeddings:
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
            -1, targets[..., None]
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
    sentences, *, cache, device, threads, batch_size, selected=DEFAULT_MODEL
):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(threads)
    tokenizer = AutoTokenizer.from_pretrained(
        selected.repository, cache_dir=cache, revision=selected.revision
    )
    boundary = beginning_token(tokenizer)
    model = (
        AutoModelForCausalLM.from_pretrained(
            selected.repository, cache_dir=cache, revision=selected.revision
        )
        .eval()
        .to(device)
    )
    output = {}
    for batch in batched(sentences, batch_size):
        measures = score_batch(
            model,
            [
                subwords(tokenizer, sentence, audit_boundaries=selected != DEFAULT_MODEL)
                for sentence in batch
            ],
            bos=boundary,
            device=device,
        )
        output.update(zip(batch, measures, strict=True))
    return output


def write_surprisal(directory, events, groups, measures, digest, *, selected=DEFAULT_MODEL):
    joined = {}
    for rows in groups:
        observed = [event for event in rows if event.word]
        current = measures.get(terms(rows), ())
        joined.update(zip(observed, current, strict=True))
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="", dir=directory, delete=False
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
            temporary.replace(directory / "word_surprisal.tsv")
        finally:
            temporary.unlink(missing_ok=True)
    (directory / "word_surprisal_provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n", encoding="utf-8"
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("datasets", nargs="+", type=Path)
    cli.add_argument("--model", choices=tuple(MODELS), default="gpt2")
    cli.add_argument("--cache", type=Path)
    cli.add_argument("--device", default="cpu", choices=("cpu", "cuda", "mps"))
    cli.add_argument("--threads", type=int, default=2)
    cli.add_argument("--batch-size", type=int, default=8)
    args = cli.parse_args()
    if args.threads < 1 or args.batch_size < 1:
        cli.error("--threads and --batch-size must be positive")
    datasets = []
    sentences = {}
    for directory in args.datasets:
        events, digest = read_events(directory / "events.tsv")
        groups = group_sentences(events)
        sentences.update(
            {sentence: None for rows in groups if (sentence := terms(rows))}
        )
        datasets.append((directory, events, groups, digest))
    selected = MODELS[args.model]
    measures = word_surprisal(
        list(sentences),
        cache=args.cache,
        device=args.device,
        threads=args.threads,
        batch_size=args.batch_size,
        selected=selected,
    )
    for directory, events, groups, digest in datasets:
        write_surprisal(directory, events, groups, measures, digest, selected=selected)
        print(f"{directory}: scored {len(events)} word events", flush=True)


if __name__ == "__main__":
    main()
