"""Record FeatureMG's terminal closures and adopted proof nodes on retained derivations."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from math import exp, fsum

from trf_tenure.feature_mg import FeatureMG

from examples.recordings.benchmarks.shared.factorial_state import (
    ClockPoint,
    Lifetime,
    PersistenceEvidence,
    evaluate,
)


TRACE_PERSISTENCE_CELLS = (
    "persistence.open.max.word",
    "persistence.resolved.sum.word",
    "persistence.resolved.sum.step",
    "persistence.resolved.max.word",
    "persistence.resolved.max.step",
)
TRACE_TRANSITION_CELLS = (
    "transition.introduced.endpoint.unit",
    "transition.introduced.endpoint.footprint",
    "transition.introduced.trace.unit",
    "transition.introduced.trace.footprint",
    "transition.withdrawn.endpoint.unit",
    "transition.withdrawn.endpoint.footprint",
    "transition.withdrawn.trace.unit",
    "transition.withdrawn.trace.footprint",
)
TRACE_MEASURE_CELLS = (*TRACE_PERSISTENCE_CELLS, *TRACE_TRANSITION_CELLS)
TRACE_MEASURE_DESIGN = {
    "support": "Expectations under the retained after-scan derivations. Each derivation is compared to its own earlier cut.",
    "lifetime_id": "The queue prediction's proof path with its trailing head-continuation edges removed.",
    "opening": "Each prediction uses the parser's born clock, including a mover's original birth clock if selected by Merge.",
    "resolution": "A scan or epsilon terminal discharges a pending prediction. The parser-step window identifies closures before measuring age on either clock.",
    "word_clock": "A scan admits the current word. Other operations occur before admission and do not advance the word clock.",
    "transition_carrier": "Adopted Merge and Move proof nodes on an individual retained derivation, identified by proof path.",
    "transition_footprint": "The span of admitted word positions at scan leaves dominated by the adopted node.",
    "structural_equivalences": {
        "transition.introduced.trace.unit": "transition.introduced.endpoint.unit",
    },
    "structural_zero": [
        "transition.introduced.trace.footprint",
        *TRACE_TRANSITION_CELLS[4:],
    ],
}


def _lifetime_id(path: tuple[int, ...]) -> str:
    last = len(path)
    while last and path[last - 1] == 0:
        last -= 1
    return "".join(map(str, path[:last])) or "root"


def _opened(prediction) -> ClockPoint:
    return ClockPoint(word=prediction.born.word, step=prediction.born.step)


def _window(events):
    if events[-1]["operation"] != "scan":
        raise ValueError("A retained after-scan derivation must end in a scan")
    first = len(events) - 1
    while first and events[first - 1]["operation"] != "scan":
        first -= 1
    previous_step = events[first - 1]["step"] if first else 0
    return previous_step, events[first:]


def _persistence(state, previous, current, closures):
    open_lifetimes = tuple(
        Lifetime(id=_lifetime_id(pred.path), opened=_opened(pred)) for pred in state.queue
    )
    open_word = evaluate(
        "persistence.open.max.word",
        PersistenceEvidence(current=current, lifetimes=open_lifetimes, previous=previous),
    )
    word = []
    step = []
    for lifetime in closures:
        closed = lifetime.closed
        if not previous.step < closed.step <= current.step:
            raise ValueError(
                "A terminal closure falls outside the current parser-step window"
            )
        word.append(closed.word - lifetime.opened.word)
        step.append(closed.step - lifetime.opened.step)
    return (
        open_word,
        sum(word),
        sum(step),
        max(word, default=0),
        max(step, default=0),
    )


def _transitions(segment):
    scan_path = segment[-1]["path"]
    nodes = [
        event["path"]
        for event in segment[:-1]
        if event["operation"].startswith(("merge", "move"))
    ]
    if len(set(nodes)) != len(nodes):
        raise ValueError("Merge and Move nodes must have distinct proof paths")
    # The current scan adds the only new admitted leaf. An adopted node in this
    # segment cannot have a previously scanned descendant. Its endpoint span
    # is one exactly when it dominates the new leaf. Its trace span is zero.
    span = sum(scan_path[: len(node)] == node for node in nodes)
    return len(nodes), span, len(nodes), 0, 0, 0, 0, 0


def _read_window(state, now, closures):
    previous_step, segment = _window(state.events)
    previous = ClockPoint(word=now.word, step=previous_step)
    current = ClockPoint(word=now.word + 1, step=state.steps)
    just_resolved = tuple(
        closures[id(event)]
        for event in segment
        if event["operation"] in {"scan", "epsilon"}
    )
    return (
        *_persistence(state, previous, current, just_resolved),
        *_transitions(segment),
    )


def _average_window(beam, now, closures):
    if not beam:
        return dict.fromkeys(TRACE_MEASURE_CELLS)
    maximum = max(state.score for state in beam)
    weights = [exp(state.score - maximum) for state in beam]
    norm = fsum(weights)
    rows = [_read_window(state, now, closures) for state in beam]
    columns = zip(*rows, strict=True)
    return {
        cell: fsum(
            weight * value for weight, value in zip(weights, values, strict=True)
        )
        / norm
        for cell, values in zip(TRACE_MEASURE_CELLS, columns, strict=True)
    }


class TracedFeatureMG(FeatureMG):
    """Attach optional trace measurements to the original FeatureMG scan rows."""

    def __init__(
        self,
        *args,
        record_factorial_trace=False,
        factorial_successor_observer=None,
        factorial_window_observer=None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.record_factorial_trace = record_factorial_trace
        self.factorial_successor_observer = factorial_successor_observer
        self.factorial_window_observer = factorial_window_observer
        self._trace_rows = None
        self._terminal_closures = None

    def parse(self, tokens, **kwargs):
        if not self.record_factorial_trace:
            return super().parse(tokens, **kwargs)
        self._trace_rows = []
        try:
            rows, proof = super().parse(tokens, **kwargs)
            for row, trace in zip(rows, self._trace_rows, strict=True):
                row["factorial_trace"] = trace
            return rows, proof
        finally:
            self._trace_rows = None

    def advance(self, beam, word, lexical, clock):
        if self._trace_rows is None or word is None:
            return super().advance(beam, word, lexical, clock)
        closures = {}
        self._terminal_closures = closures
        try:
            results = super().advance(beam, word, lexical, clock)
        finally:
            self._terminal_closures = None
        retained = results[0]
        values = _average_window(retained, clock, closures)
        if self.factorial_window_observer is not None:
            extra = self.factorial_window_observer(self, beam, retained, clock)
            if extra:
                collisions = values.keys() & extra.keys()
                if collisions:
                    raise ValueError(
                        f"Repeated factorial trace measure IDs: {sorted(collisions)}"
                    )
                values.update(extra)
        self._trace_rows.append(values)
        return results

    def _advance(self, state, pred, op, head, label, child, slot, score, now, token):
        successors = super()._advance(
            state, pred, op, head, label, child, slot, score, now, token
        )
        closures = self._terminal_closures
        if closures is None:
            yield from successors
            return
        observer = self.factorial_successor_observer
        lifetime = None
        if op in {"scan", "epsilon"}:
            closed = ClockPoint(word=now.word + (op == "scan"), step=now.step)
            lifetime = Lifetime(id=_lifetime_id(pred.path), opened=_opened(pred), closed=closed)
        elif observer is None:
            yield from successors
            return
        for successor in successors:
            if lifetime is not None:
                closures[id(successor.events[-1])] = lifetime
            if observer is not None:
                observer(
                    self, state, pred, op, head, label, child, slot, now, successor
                )
            yield successor


def trace_measure_values(
    rows: Iterable[Mapping], measures: Iterable[str] | None = None
) -> list[dict[str, float | None]]:
    """Read trace values from scan rows, omitting contrasts through parser resets."""
    requested = TRACE_MEASURE_CELLS if measures is None else tuple(measures)
    unsupported = set(requested).difference(TRACE_MEASURE_CELLS)
    if unsupported:
        raise ValueError(f"FeatureMG traces do not identify {sorted(unsupported)!r}")
    result = []
    for row in rows:
        trace = {} if row.get("parse_failure") else row.get("factorial_trace", {})
        result.append(
            {
                cell: None
                if row.get("parser_restart") and cell != "persistence.open.max.word"
                else trace.get(cell)
                for cell in requested
            }
        )
    return result
