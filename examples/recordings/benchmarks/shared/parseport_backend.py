"""Read word-level operation counts from the ParsePort MG parser."""

from __future__ import annotations

from itertools import batched
from pathlib import Path
import shutil
import tarfile
from tempfile import TemporaryDirectory

import torch
from transformers import AutoTokenizer, BartConfig, BartForConditionalGeneration

from examples.recordings.benchmarks.shared.mg_backends import Readout, _digest, parseport_tree


PARSEPORT_ARCHIVE = "https://dhstatic.hum.uu.nl/mg-parser/model.tar.gz"
PARSEPORT_SHA256 = "132aeec58b4d6fb42eb70e6f0d5f4a6e5214348b8f6ff8b7cd0e05fcccb37da2"
BART_MODEL = "facebook/bart-base"
BART_REVISION = "aadd2ab0ae0c8268c7c9693540e9904811f36177"


def _parseport_model(checkpoint, cache, device):
    if _digest(checkpoint) != PARSEPORT_SHA256:
        raise ValueError("local archive does not match the documented ParsePort model")
    configuration = BartConfig.from_pretrained(
        BART_MODEL, cache_dir=cache, revision=BART_REVISION
    )
    tokenizer = AutoTokenizer.from_pretrained(
        BART_MODEL, cache_dir=cache, revision=BART_REVISION
    )
    model = BartForConditionalGeneration(configuration)
    with TemporaryDirectory(prefix="parseport-") as directory:
        weights = Path(directory) / "weights.th"
        with tarfile.open(checkpoint, "r:gz") as archive:
            member = archive.getmember("weights.th")
            if not member.isfile():
                raise ValueError("expected the ParsePort model state dict")
            source = archive.extractfile(member)
            if source is None:
                raise ValueError("the ParsePort state dict cannot be read from the archive")
            with source, weights.open("wb") as target:
                shutil.copyfileobj(source, target)
        state = torch.load(weights, map_location="cpu", weights_only=True, mmap=True)
        if not all(key.startswith("bart.") for key in state):
            raise ValueError("unexpected name in the released ParsePort state dict")
        model.load_state_dict(
            {key.removeprefix("bart."): value for key, value in state.items()},
            strict=True,
        )
    return model.eval().to(device), tokenizer


def parseport_readouts(sentences, *, checkpoint, cache, device, threads, batch_size):
    torch.set_num_threads(threads)
    model, tokenizer = _parseport_model(checkpoint, cache, device)
    trained_width = model.config.max_position_embeddings
    prefixes = list(dict.fromkeys(
        sentence[:i] for sentence in sentences for i in range(1, len(sentence) + 1)
    ))
    readouts: dict[tuple[str, ...], Readout] = {}
    with torch.inference_mode():
        for batch in batched(prefixes, batch_size):
            encoded = tokenizer(
                [" ".join(prefix) for prefix in batch],
                padding=True,
                return_tensors="pt",
            )
            if encoded.input_ids.shape[-1] > trained_width:
                raise ValueError("observed prefix exceeds the ParsePort encoder limit")
            sequences = model.generate(
                **encoded.to(device),
                num_beams=1,
                do_sample=False,
                max_new_tokens=trained_width - 1,
                forced_eos_token_id=None,
            ).cpu()
            for prefix, sequence, tree in zip(
                batch,
                sequences.tolist(),
                tokenizer.batch_decode(sequences, skip_special_tokens=True),
                strict=True,
            ):
                truncated = model.config.eos_token_id not in sequence[1:]
                readouts[prefix] = (
                    Readout.unavailable(truncated=True)
                    if truncated
                    else parseport_tree(tree, prefix)
                )
    return {
        sentence: [readouts[sentence[:i]] for i in range(1, len(sentence) + 1)]
        for sentence in sentences
    }, {
        "formalism": "minimalist algebra",
        "parser": "Utrecht ParsePort BART-base",
        "checkpoint": PARSEPORT_ARCHIVE,
        "checkpoint_sha256": PARSEPORT_SHA256,
        "tokenizer": BART_MODEL,
        "tokenizer_revision": BART_REVISION,
        "evidence": "through the current word",
        "operations": "total Merge and Move in the generated term for the current prefix",
        "term_checks": "operator arity, balanced brackets, and lexical multiset",
        "tokenization": "casefolded words with edge punctuation removed",
    }
