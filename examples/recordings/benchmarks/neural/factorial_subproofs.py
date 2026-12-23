"""Measure outstanding completion dependencies in raw FeatureMG scan beams."""

from __future__ import annotations

from collections.abc import Mapping
from math import exp, fsum, isfinite
from types import MappingProxyType

import didactic.api as dx


AGGREGATES = ("total_load", "critical_path", "width")
WEIGHTS = ("unit", "footprint")
SUBPROOF_CELLS = tuple(
    f"outstanding.{aggregate}.{weight}.{contrast}"
    for aggregate in AGGREGATES
    for weight in WEIGHTS
    for contrast in ("level", "change")
)
SUBPROOF_DESIGN = {
    "carrier": "Pending Prediction paths and their still-open structural ancestors.",
    "precedence": "A pending child subproof must complete before its parent can complete.",
    "footprint": (
        "The set of overt positions already scanned under a structural path, "
        "in branch-local word coordinates. A pending leaf has an empty footprint."
    ),
    "level": "Mean after the scan under normalized scores of the retained live beam.",
    "change": (
        "The level after the scan minus the level on its immediately preceding beam, "
        "with separate score normalization at each cut."
    ),
    "boundary": (
        "A segment's first successful scan has levels. Changes require two observed "
        "cuts in the same segment. Failed scans have neither levels nor changes."
    ),
    "unit_width_equivalence": "Unit width equals the number of pending predictions on each branch.",
    "footprint_width_equivalence": (
        "Footprint width equals the branch-local admitted word count on an unfinished "
        "branch and zero on a completed branch. Incomparable nodes have disjoint footprints, "
        "and the open root contains every admitted position."
    ),
}

ProofPath = tuple[int, ...]


class SubproofGraph(dx.Model):
    """The rooted completion tree at a word boundary, or an empty tree.

    Parameters
    ----------
    boundary : int
        The word boundary.
    footprints : Mapping[ProofPath, frozenset[int]]
        The word positions under each proof path, keyed by path.
    """

    boundary: int
    footprints: Mapping[ProofPath, frozenset[int]] = dx.field(opaque=True)

    @property
    def precedence(self) -> tuple[tuple[ProofPath, ProofPath], ...]:
        return tuple((path, path[:-1]) for path in self.footprints if path)


def _path(value) -> ProofPath:
    if not isinstance(value, tuple) or any(
        type(index) is not int or index not in (0, 1) for index in value
    ):
        raise ValueError("Expected a binary FeatureMG proof path")
    return value


def subproof_graph(hypothesis, boundary: int) -> SubproofGraph:
    """Project a retained hypothesis at its branch-local admitted-word count."""
    if type(boundary) is not int or boundary < 0:
        raise ValueError("The admitted-word count must be a nonnegative integer")
    pending = {_path(prediction.path) for prediction in hypothesis.queue}
    if len(pending) != len(hypothesis.queue):
        raise ValueError("Repeated FeatureMG prediction paths")
    ancestors = {path[:depth] for path in pending for depth in range(len(path))}
    if pending & ancestors:
        raise ValueError("Expected pending predictions at incomparable proof paths")
    footprints = {path: set() for path in sorted(pending | ancestors)}

    known = set(pending)
    structural = {}
    admitted = 0
    for event in hypothesis.events:
        path = _path(event["path"])
        if path in known:
            raise ValueError("A FeatureMG proof path occurs more than once")
        known.add(path)
        operation = event["operation"]
        if operation.startswith(("merge", "move")):
            structural[path] = operation
        elif operation == "scan":
            position = event["position"]
            if type(position) is not int or position != admitted:
                raise ValueError(
                    "The hypothesis does not preserve its local scan positions"
                )
            for depth in range(len(path)):
                prefix = path[:depth]
                if prefix in footprints:
                    footprints[prefix].add(position)
            admitted += 1
        elif operation != "epsilon":
            raise ValueError(f"Unknown FeatureMG proof operation {operation!r}")

    if admitted != boundary:
        raise ValueError("The hypothesis does not belong to the specified word cut")
    if ancestors - structural.keys():
        raise ValueError("A pending subproof is missing a structural ancestor")
    for path in footprints:
        if path and path[-1] == 1 and structural[path[:-1]].startswith("move"):
            raise ValueError("A FeatureMG Move node has no right child")

    return SubproofGraph(
        boundary=boundary,
        footprints=MappingProxyType(
            {path: frozenset(positions) for path, positions in footprints.items()}
        ),
    )


def _aggregates(graph: SubproofGraph, mode: str) -> tuple[int, int, int]:
    weights = {
        path: 1 if mode == "unit" else len(positions)
        for path, positions in graph.footprints.items()
    }
    best_child_path = {}
    child_width_sum = {}
    for path in sorted(weights, key=len, reverse=True):
        # A chain extends one child chain. An antichain takes the node itself
        # or the union of antichains from its mutually incomparable children.
        longest = weights[path] + best_child_path.get(path, 0)
        width = max(weights[path], child_width_sum.get(path, 0))
        if not path:
            return sum(weights.values()), longest, width
        parent = path[:-1]
        best_child_path[parent] = max(best_child_path.get(parent, 0), longest)
        child_width_sum[parent] = child_width_sum.get(parent, 0) + width
    return 0, 0, 0


def _beam_means(beam, boundary: int) -> dict[tuple[str, str], float]:
    scores = [state.score for state in beam]
    if not all(isfinite(score) for score in scores):
        raise ValueError("A retained FeatureMG hypothesis must have a finite score")
    top = max(scores)
    masses = [exp(score - top) for score in scores]
    total = fsum(masses)
    graphs = [subproof_graph(state, boundary) for state in beam]
    means = {}
    for weight in WEIGHTS:
        branch_aggregates = [_aggregates(graph, weight) for graph in graphs]
        for column, aggregate in enumerate(AGGREGATES):
            means[aggregate, weight] = (
                fsum(
                    mass * values[column]
                    for mass, values in zip(masses, branch_aggregates, strict=True)
                )
                / total
            )
    return means


def subproof_measure_values(
    before_beam, live_beam, word: int
) -> dict[str, float | None]:
    """Return the twelve registry cells at a scan with branch-local index word."""
    if type(word) is not int or word < 0:
        raise ValueError("Expected a nonnegative branch-local FeatureMG word index")
    if not live_beam:
        return dict.fromkeys(SUBPROOF_CELLS)
    after = _beam_means(live_beam, word + 1)
    before = _beam_means(before_beam, word) if word and before_beam else None
    values = {}
    for aggregate in AGGREGATES:
        for weight in WEIGHTS:
            stem = f"outstanding.{aggregate}.{weight}"
            key = (aggregate, weight)
            values[f"{stem}.level"] = after[key]
            values[f"{stem}.change"] = (
                None if before is None else after[key] - before[key]
            )
    return values


def observe_subproof_window(parser, before_beam, live_beam, clock):
    """Callback for TracedFeatureMG's raw scan-window observer."""
    return {
        "outstanding_subproof": subproof_measure_values(
            before_beam, live_beam, clock.word
        )
    }
