"""Read word-level FeatureMG readouts from a trained TRF parser."""

from __future__ import annotations

import torch
from trf_tenure.feature_mg import FeatureMG
from trf_tenure.feature_stimuli import LexicalProposals, parse_aligned_words
from trf_tenure.io import read_json
from trf_tenure.train import load_checkpoint

from examples.recordings.benchmarks.neural.state_readouts import NATIVE_MEASURES, native_readouts
from examples.recordings.benchmarks.shared.mg_backends import TRF_MEASURES, _digest, trf_readout


def trf_readouts(
    sentences, *, lexicon, checkpoint, cache, device, threads, batch_size,
    rich=False, scan_observer=None, parser_factory=None,
):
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
