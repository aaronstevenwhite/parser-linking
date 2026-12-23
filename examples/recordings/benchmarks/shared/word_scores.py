"""Score words with a pinned language model and write per-word surprisal beside recording events."""

from __future__ import annotations

import csv
from itertools import chain
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

import didactic.api as dx
import torch

from examples.recordings.benchmarks.shared.parser_events import file_hash, terms


GPT2_MODEL = "openai-community/gpt2"
GPT2_REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"


class ModelRevision(dx.Model):
    repository: str
    revision: str
    beginning: str


MODELS = {
    "gpt2": ModelRevision(
        repository=GPT2_MODEL, revision=GPT2_REVISION, beginning="GPT-2 beginning-of-stream token"
    ),
    "olmo2-1b": ModelRevision(
        repository="allenai/OLMo-2-0425-1B",
        revision="a1847dff35000b4271fa70afc5db10fd29fedbdf",
        beginning="tokenizer beginning-of-stream token",
    ),
    "olmo3-7b": ModelRevision(
        repository="allenai/Olmo-3-1025-7B",
        revision="a81bae42db3975be1671e27b9c9a56da1a9f980f",
        beginning="end-of-document token used at the sentence boundary",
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
            repository=repository,
            revision=revision,
            beginning="tokenizer BOS, or EOS when BOS is absent",
        )
    raise ValueError("Provide --model or --repository and its 40-character --revision.")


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
