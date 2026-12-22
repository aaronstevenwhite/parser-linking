"""Read out observed-prefix predictions from two trained MG parsers."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from hashlib import file_digest
from itertools import batched
from pathlib import Path
import re
import shutil
import tarfile
from tempfile import TemporaryDirectory


PARSEPORT_ARCHIVE = "https://dhstatic.hum.uu.nl/mg-parser/model.tar.gz"
PARSEPORT_SHA256 = "132aeec58b4d6fb42eb70e6f0d5f4a6e5214348b8f6ff8b7cd0e05fcccb37da2"
BART_MODEL = "facebook/bart-base"
BART_REVISION = "aadd2ab0ae0c8268c7c9693540e9904811f36177"

TRF_MEASURES = {
    "parser_update_nll": ("update_nll", "current_word"),
    "parser_prefix_entropy": ("prefix_entropy", "previous_word"),
    "parser_tag_entropy": ("tag_entropy", "current_word"),
    "parser_pending_predictions": ("queue", "previous_word"),
    "parser_parse_depth": ("parse_depth", "current_word"),
}


@dataclass(frozen=True)
class Readout:
    merge: float
    move: float
    failed: bool = False
    truncated: bool = False
    measures: dict[str, float] = field(default_factory=dict)

    @classmethod
    def unavailable(cls, *, truncated: bool = False) -> Readout:
        return cls(0.0, 0.0, failed=True, truncated=truncated)


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def parser_word(word: str) -> str:
    word = re.sub(r"^[^\w']+|[^\w']+$", "", word.casefold().replace("’", "'"))
    return word if any(character.isalnum() for character in word) else ""


def trf_readouts(
    sentences, *, lexicon, checkpoint, cache, device, threads, batch_size,
    rich=False, scan_observer=None, parser_factory=None,
):
    import torch
    from trf_tenure.feature_mg import FeatureMG
    from trf_tenure.feature_stimuli import LexicalProposals, parse_aligned_words
    from trf_tenure.io import read_json
    from trf_tenure.train import load_checkpoint

    from examples.recordings.benchmarks.neural.state_readouts import NATIVE_MEASURES, native_readouts

    additional = {
        name: {"source_field": source, "available": horizon}
        for name, (source, horizon) in TRF_MEASURES.items()
    }
    torch.set_num_threads(threads)
    build_parser = FeatureMG if parser_factory is None else parser_factory
    parser = build_parser(
        read_json(lexicon),
        beam=12,
        expansions=24,
        epsilon_steps=36,
        weighted_guide=True,
        cache_deductions=True,
    )
    model = load_checkpoint(checkpoint, dev=device, cache=cache)
    scorer = LexicalProposals(
        model,
        parser,
        top_tags=32,
        pos_backoff=16,
        predictor_batch_size=batch_size,
        predictor_word_budget=480,
    )
    chunks = [list(sentence) for sentence in sentences]
    predictions = {}
    for sentence, proposals in zip(chunks, scorer.chunks(chunks), strict=True):
        # These coordinates order scans. Recording time enters only at the response model.
        positions = [
            {"word": word, "onset": float(index), "offset": float(index)}
            for index, word in enumerate(sentence)
        ]
        options = {"state_summaries": True, "dependency_readouts": True} if rich else {}
        if scan_observer is not None:
            options["scan_alternatives"] = True
        rows, _ = parse_aligned_words(
            parser,
            positions,
            sentence,
            pause_seconds=float("inf"),
            max_words=len(sentence),
            sentence_ends={len(sentence) - 1},
            prepared_proposals=[proposals],
            **options,
        )
        if scan_observer is not None:
            scan_observer(tuple(sentence), rows)
        rich_values = native_readouts(rows) if rich else ({} for _ in rows)
        predictions[tuple(sentence)] = [
            trf_readout(row, extra=extra) for row, extra in zip(rows, rich_values, strict=True)
        ]
    if rich:
        additional.update({
            name: {"source_field": source, "available": horizon, "unit": unit}
            for name, (source, horizon, unit) in NATIVE_MEASURES.items()
        })
    return predictions, {
        "formalism": "minimalist grammar",
        "parser": "trf-tenure FeatureMG",
        "encoder": model.spec.get("encoder"),
        "encoder_revision": model.spec.get("revision"),
        "checkpoint_sha256": _digest(checkpoint),
        "lexicon_sha256": _digest(lexicon),
        "evidence": "through the current word",
        "operations": "beam-weighted expected Merge and Move counts at the current scan",
        "additional_measures": additional,
        "tokenization": "casefolded words with edge punctuation removed",
        "beam": 12,
        "expansions": 24,
        "epsilon_steps": 36,
        "tag_shortlist": 32,
        "pos_backoff": 16,
    }


def trf_readout(row, *, extra=None) -> Readout:
    truncated = bool(row["search_truncated"])
    failed = bool(row["parse_failure"])
    # The pre-scan beam can still be observed if the current scan fails.
    measures = {
        name: float(row[source]) if row[source] is not None else 0.0
        for name, (source, _) in TRF_MEASURES.items()
    }
    return Readout(
        0.0 if failed else float(row["merge_count"]),
        0.0 if failed else float(row["move_count"]),
        failed=failed,
        truncated=truncated,
        measures=measures if extra is None else {**measures, **extra},
    )


_PARTS = re.compile(r"\(|\)|[^()\s]+")
_LEXICAL = re.compile(r"[^\W_]+")
_SILENT = re.compile(r"\[[^\[\]]+\]")
_ARITY = {"merge1": 2, "merge2": 2, "move1": 1, "move2": 1}


def parseport_tree(text: str, words: tuple[str, ...]) -> Readout:
    """Count operations when a generated term is balanced and covers the input words."""
    stack = []
    leaves = Counter()
    merge, move, roots = 0, 0, 0
    for token in _PARTS.findall(text):
        if token == "(":
            if stack:
                stack[-1][1] += 1
            else:
                roots += 1
            stack.append([[], 0])
        elif not stack:
            return Readout.unavailable()
        elif token == ")":
            labels, children = stack.pop()
            if not labels:
                return Readout.unavailable()
            if children:
                operation, *modifiers = labels[0].split("+")
                if (
                    len(labels) != 1
                    or not modifiers
                    or _ARITY.get(operation) != children
                ):
                    return Readout.unavailable()
                merge += operation.startswith("merge")
                move += operation.startswith("move")
            else:
                for label in labels:
                    if not _SILENT.fullmatch(label):
                        leaves.update(_LEXICAL.findall(label.casefold()))
        else:
            if stack[-1][1]:
                return Readout.unavailable()
            stack[-1][0].append(token)
    expected = Counter(part for word in words for part in _LEXICAL.findall(word))
    if stack or roots != 1 or leaves != expected:
        return Readout.unavailable()
    return Readout(float(merge), float(move))


def _parseport_model(checkpoint, cache, device):
    import torch
    from transformers import AutoTokenizer, BartConfig, BartForConditionalGeneration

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
            with archive.extractfile(member) as source, weights.open("wb") as target:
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
    import torch

    torch.set_num_threads(threads)
    model, tokenizer = _parseport_model(checkpoint, cache, device)
    trained_width = model.config.max_position_embeddings
    prefixes = dict.fromkeys(
        sentence[:i] for sentence in sentences for i in range(1, len(sentence) + 1)
    )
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
                prefixes[prefix] = (
                    Readout.unavailable(truncated=True)
                    if truncated
                    else parseport_tree(tree, prefix)
                )
    return {
        sentence: [prefixes[sentence[:i]] for i in range(1, len(sentence) + 1)]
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
