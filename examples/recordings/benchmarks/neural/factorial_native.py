"""Project FeatureMG scan alternatives onto the preceding word's lexical features.

The two laws condition on the retained beams immediately after the preceding and
current scans. Both describe the preceding scan. A current alternative inherits
that scan's features from its parent in the previous beam.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
import json
from math import exp, fsum, isfinite

from examples.recordings.benchmarks.shared.factorial_state import (
    CELLS_BY_ID,
    MEASURE_CELLS,
    Alternative,
    Posterior,
    RevisionEvidence,
    UncertaintyEvidence,
    evaluate,
)


NATIVE_SCAN_CELLS = tuple(
    cell.id for cell in MEASURE_CELLS if cell.block in {"uncertainty", "revision"}
)


def _category(features: tuple[str, ...]) -> str:
    categories = tuple(
        feature
        for feature in features
        if feature[0] not in "=+-" and not feature.endswith("=")
    )
    if len(categories) != 1:
        raise ValueError(
            f"Expected one category in a FeatureMG feature bundle: {features!r}"
        )
    return categories[0]


def _scan_features(row: Mapping) -> tuple[str, ...]:
    value = row["features"]
    if not isinstance(value, (tuple, list)) or not all(
        isinstance(feature, str) and feature for feature in value
    ):
        raise ValueError(f"Invalid FeatureMG scan features: {value!r}")
    return tuple(value)


def _posterior(
    boundary: int, features: Sequence[tuple[str, ...]], log_mass: Sequence[float]
) -> Posterior:
    if not all(isfinite(score) or score == -float("inf") for score in log_mass):
        raise ValueError(
            "FeatureMG scan log masses must be finite or negative infinity"
        )
    maximum = max(log_mass)
    if not isfinite(maximum):
        raise ValueError("A FeatureMG beam must have positive total mass")
    masses = {}
    for bundle, score in zip(features, log_mass, strict=True):
        masses.setdefault(bundle, []).append(exp(score - maximum))
    return Posterior(
        boundary=boundary,
        alternatives=tuple(
            Alternative(
                fine_id=json.dumps(bundle, separators=(",", ":")),
                coarse_id=_category(bundle),
                mass=fsum(weights),
            )
            for bundle, weights in masses.items()
        ),
    )


def _costs(previous: Posterior, current: Posterior) -> tuple[dict, dict]:
    """Coarse distance is one between categories. Fine leaves within a category are 0.5 apart."""
    coarse = {}
    fine = {}
    for before in previous.alternatives:
        for after in current.alternatives:
            category_pair = before.coarse_id, after.coarse_id
            leaf_pair = before.fine_id, after.fine_id
            cross_category = before.coarse_id != after.coarse_id
            coarse[category_pair] = float(cross_category)
            fine[leaf_pair] = (
                1.0 if cross_category else 0.5 * (before.fine_id != after.fine_id)
            )
    return coarse, fine


def scan_measure_evidence(
    previous_row: Mapping | None,
    current_row: Mapping,
    boundary: int,
    *,
    with_transport_costs: bool = True,
) -> tuple[UncertaintyEvidence, RevisionEvidence] | None:
    """Form evidence at an adjacent pair of word boundaries in one parser segment."""
    if (
        previous_row is None
        or previous_row.get("parse_failure")
        or current_row.get("parse_failure")
        or current_row.get("parser_restart")
        or current_row.get("prefix_segment_start")
    ):
        return None
    previous_index = previous_row.get("source_index")
    current_index = current_row.get("source_index")
    if (
        previous_index is not None
        and current_index is not None
        and current_index != previous_index + 1
    ):
        return None
    previous = previous_row.get("scan_alternatives")
    current = current_row.get("scan_alternatives")
    if not previous or not current:
        return None
    parents = [row["parent"] for row in current]
    if any(parent is None for parent in parents):
        if all(parent is None for parent in parents):
            return None
        raise ValueError("FeatureMG scan alternatives mix linked and unlinked parents")
    if any(
        type(parent) is not int or not 0 <= parent < len(previous) for parent in parents
    ):
        raise ValueError("A FeatureMG parent index is outside the previous beam")
    features = [_scan_features(row) for row in previous]
    before = _posterior(boundary - 1, features, [row["log_mass"] for row in previous])
    after = _posterior(
        boundary,
        [features[parent] for parent in parents],
        [row["log_mass"] for row in current],
    )
    coarse_costs, fine_costs = _costs(before, after) if with_transport_costs else (None, None)
    return UncertaintyEvidence(current=after, previous=before), RevisionEvidence(
        previous=before, current=after, coarse_costs=coarse_costs, fine_costs=fine_costs
    )


def _transport(evidence: RevisionEvidence, resolution: str) -> float:
    # The distance is a tree metric. Each edge carries the mass imbalance below
    # that edge. Category and leaf edges have length 0.25 in the fine tree.
    def imbalance(level: str) -> float:
        before = evidence.previous.probabilities(level)
        after = evidence.current.probabilities(level)
        return fsum(
            abs(before.get(key, 0.0) - after.get(key, 0.0))
            for key in before.keys() | after.keys()
        )

    coarse = imbalance("coarse")
    return (
        0.5 * coarse if resolution == "coarse" else 0.25 * (coarse + imbalance("fine"))
    )


def scan_measure_values(
    rows: Iterable[Mapping], measures: Iterable[str] | None = None
) -> list[dict[str, float | None]]:
    """Evaluate native scan measures in row order. None marks unavailable evidence."""
    requested = NATIVE_SCAN_CELLS if measures is None else tuple(measures)
    unsupported = set(requested).difference(NATIVE_SCAN_CELLS)
    if unsupported:
        raise ValueError(
            f"FeatureMG scan alternatives do not identify {sorted(unsupported)!r}"
        )
    result = []
    previous = None
    for boundary, current in enumerate(rows, start=1):
        evidence = scan_measure_evidence(
            previous, current, boundary, with_transport_costs=False
        )
        if evidence is None:
            result.append(dict.fromkeys(requested))
        else:
            uncertainty, revision = evidence
            values = {}
            for cell in requested:
                if CELLS_BY_ID[cell].block == "uncertainty":
                    value = evaluate(cell, uncertainty)
                elif cell.endswith(".ot"):
                    value = _transport(revision, cell.split(".")[1])
                else:
                    value = evaluate(cell, revision)
                values[cell] = value
            result.append(values)
        previous = current
    return result


NATIVE_QUEUE_CELLS = (
    "outstanding.total_load.unit.level",
    "outstanding.total_load.unit.change",
    "persistence.open.sum.word",
    "persistence.open.sum.step",
    "persistence.open.max.step",
)

NATIVE_MEASURE_CELLS = (*NATIVE_QUEUE_CELLS, *NATIVE_SCAN_CELLS)
NATIVE_MEASURE_DESIGN = {
    "support": "Normalized FeatureMG retained-beam weights at each evidence cut.",
    "queue_carrier": "Native pending Prediction entries; nested Mover entries do not count as queue commitments.",
    "queue_level_and_age_cut": "After the current successful scan.",
    "queue_change": "Expected queue size after less before the current scan within the same parser segment.",
    "queue_word_clock": "Number of admitted words. The native parser opens predictions before admitting the word at that scan; the after-scan cut adds one word to each still-open age.",
    "queue_step_clock": "The native state step counter after the current scan. Prediction ages inherit the native birth clock.",
    "scan_carrier": "The preceding word's lexical category (coarse) or full scan feature bundle (fine).",
    "scan_comparison": "Feature masses after the preceding scan versus the current scan's parent-projected feature masses.",
    "scan_transport": "Category mismatch costs 1. Distinct bundles within a category cost 0.5.",
}


def _queue_field(row: Mapping, field: str) -> float | None:
    raw = row.get(field)
    if raw is None:
        return None
    value = float(raw)
    if not isfinite(value) or value < 0:
        raise ValueError(f"Invalid FeatureMG state summary for {field!r}: {raw!r}")
    return value


def queue_measure_values(
    rows: Iterable[Mapping], measures: Iterable[str] | None = None
) -> list[dict[str, float | None]]:
    """Read pending-prediction load and open ages from native state summaries."""
    requested = NATIVE_QUEUE_CELLS if measures is None else tuple(measures)
    unsupported = set(requested).difference(NATIVE_QUEUE_CELLS)
    if unsupported:
        raise ValueError(
            f"FeatureMG queue summaries do not identify {sorted(unsupported)!r}"
        )
    result = []
    for row in rows:
        if row.get("parse_failure"):
            result.append(dict.fromkeys(requested))
            continue
        before = None if row.get("parser_restart") else _queue_field(row, "queue")
        after = _queue_field(row, "post_queue")
        word = _queue_field(row, "post_queue_word_age")
        values = {
            "outstanding.total_load.unit.level": after,
            "outstanding.total_load.unit.change": after - before
            if after is not None and before is not None
            else None,
            "persistence.open.sum.word": word + after
            if word is not None and after is not None
            else None,
            "persistence.open.sum.step": _queue_field(row, "post_queue_sum_age"),
            "persistence.open.max.step": _queue_field(row, "post_queue_max_age"),
        }
        result.append({cell: values[cell] for cell in requested})
    return result


def native_measure_values(
    rows: Iterable[Mapping], measures: Iterable[str] | None = None
) -> list[dict[str, float | None]]:
    """Compute the supported FeatureMG factorial measures without crossing gaps."""
    requested = NATIVE_MEASURE_CELLS if measures is None else tuple(measures)
    unsupported = set(requested).difference(NATIVE_MEASURE_CELLS)
    if unsupported:
        raise ValueError(
            f"Native FeatureMG readouts do not identify {sorted(unsupported)!r}"
        )
    rows = tuple(rows)
    queue = tuple(cell for cell in requested if cell in NATIVE_QUEUE_CELLS)
    scan = tuple(cell for cell in requested if cell in NATIVE_SCAN_CELLS)
    queue_values = queue_measure_values(rows, queue) if queue else ({} for _ in rows)
    scan_values = scan_measure_values(rows, scan) if scan else ({} for _ in rows)
    return [
        before | after for before, after in zip(queue_values, scan_values, strict=True)
    ]
