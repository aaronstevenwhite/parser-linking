"""Score each observed word under GPT-2 given its left context."""

from __future__ import annotations

import argparse
import csv
from itertools import batched, chain
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from examples.recordings.shared.parser_features import file_hash, group_sentences, read_events, terms

GPT2_MODEL = "openai-community/gpt2"
GPT2_REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"


def subwords(tokenizer, sentence):
    return [
        tokenizer.encode(word if i == 0 else " " + word, add_special_tokens=False)
        for i, word in enumerate(sentence)
    ]


def score_batch(model, wordpieces, *, bos, device):
    import torch

    pieces = [list(chain.from_iterable(sentence)) for sentence in wordpieces]
    if any(not segment for sentence in wordpieces for segment in sentence):
        raise ValueError("A word has no GPT-2 subtokens.")
    width = max(map(len, pieces))
    if width > model.config.max_position_embeddings:
        raise ValueError("A sentence exceeds the GPT-2 context window.")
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


def word_surprisal(sentences, *, cache, device, threads, batch_size):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(threads)
    tokenizer = AutoTokenizer.from_pretrained(
        GPT2_MODEL, cache_dir=cache, revision=GPT2_REVISION
    )
    model = (
        AutoModelForCausalLM.from_pretrained(
            GPT2_MODEL, cache_dir=cache, revision=GPT2_REVISION
        )
        .eval()
        .to(device)
    )
    output = {}
    for batch in batched(sentences, batch_size):
        measures = score_batch(
            model,
            [subwords(tokenizer, sentence) for sentence in batch],
            bos=tokenizer.bos_token_id,
            device=device,
        )
        output.update(zip(batch, measures, strict=True))
    return output


def write_surprisal(directory, events, groups, measures, digest):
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
                "model": GPT2_MODEL,
                "revision": GPT2_REVISION,
                "units": "nats",
                "context": "normalized words earlier in the same observed sentence",
                "beginning": "GPT-2 beginning-of-stream token",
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
    measures = word_surprisal(
        list(sentences),
        cache=args.cache,
        device=args.device,
        threads=args.threads,
        batch_size=args.batch_size,
    )
    for directory, events, groups, digest in datasets:
        write_surprisal(directory, events, groups, measures, digest)
        print(f"{directory}: scored {len(events)} word events", flush=True)


if __name__ == "__main__":
    main()
