"""Read retrieval competition at a retained FeatureMG Merge with a mover."""

from math import exp, fsum, log1p

from examples.recordings.benchmarks.shared.factorial_state import (
    MEASURE_CELLS,
    RetrievalEvidence,
    RetrievalTarget,
    evaluate,
)

RETRIEVAL_CELLS = tuple(cell.id for cell in MEASURE_CELLS if cell.block == "retrieval")
RETRIEVAL_DESIGN = {
    "event": "FeatureMG merge_mover in the focused prediction",
    "candidates": "all movers held by the focused prediction before that rule",
    "cue": "category requested by the Merge selector",
    "recency_log_age_weight": 1,
    "matching_logit_bonus": 1,
    "aggregation": "sum over retrievals at one scan, then average over retained branches",
}


def retrieval_evidence(parser, prediction, head, direction, child, slot, clock):
    """Read the actual selector and mover slot from a successful rule application."""
    if not 0 <= slot < len(prediction.movers) or direction not in (0, 1):
        raise ValueError("Invalid FeatureMG mover retrieval.")
    realized = prediction.movers[slot]
    selector_kind = ("left", "right")[direction]
    target_edges = parser.nodes[realized.cursor]
    categories = [
        category
        for (kind, category), destination in parser.nodes[prediction.cursor].items()
        if kind == selector_kind
        and destination == head
        and target_edges.get(("cat", category)) == child
    ]
    if len(categories) != 1:
        raise ValueError("A Merge with a mover must identify a unique selector cue.")
    category = categories[0]
    candidates = []
    for index, mover in enumerate(prediction.movers):
        age = clock.word - mover.born.word
        if age < 0:
            raise ValueError("A retrieved mover cannot have been born after the scan.")
        recency = -RETRIEVAL_DESIGN["recency_log_age_weight"] * log1p(age)
        match = ("cat", category) in parser.nodes[mover.cursor]
        grammar = recency + RETRIEVAL_DESIGN["matching_logit_bonus"] * int(match)
        candidates.append(
            RetrievalTarget(id=str(index), recency_logit=recency, grammar_logit=grammar)
        )
    return RetrievalEvidence(targets=tuple(candidates), realized=str(slot))


class RetrievalReadouts:
    def __init__(self):
        self.events = {}

    def observe_successor(
        self, parser, state, pred, op, head, label, child, slot, now, successor
    ):
        if op == "merge_mover":
            event = successor.events[-1]
            evidence = retrieval_evidence(parser, pred, head, label, child, slot, now)
            self.events[id(event)] = (
                event,
                {cell: evaluate(cell, evidence) for cell in RETRIEVAL_CELLS},
            )

    def observe_window(self, parser, before_beam, live_beam, clock):
        try:
            if not live_beam:
                return dict.fromkeys(RETRIEVAL_CELLS)
            best = max(state.score for state in live_beam)
            weights = [exp(state.score - best) for state in live_beam]
            total = fsum(weights)
            values = {cell: [] for cell in RETRIEVAL_CELLS}
            for state, weight in zip(live_beam, weights, strict=True):
                segment, _ = parser.scan_operations(state)
                for event in segment:
                    if event["operation"] == "merge_mover":
                        captured, measured = self.events[id(event)]
                        if captured is not event:
                            raise ValueError(
                                "Retrieval evidence disagrees with the retained branch."
                            )
                        for cell, score in measured.items():
                            values[cell].append(weight * score / total)
            return {cell: fsum(terms) for cell, terms in values.items()}
        finally:
            self.events.clear()
