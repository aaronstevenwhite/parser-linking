"""Factorial parser measures for explicitly represented parser-state evidence."""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from itertools import product
from math import exp, fsum, inf, isfinite, log
from types import MappingProxyType

import didactic.api as dx
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix


class UnavailableMeasure(ValueError):
    """The input lacks information needed to evaluate a measure."""


class MeasureCell(dx.Model):
    id: str
    block: str
    factors: tuple[tuple[str, ...], ...]
    requirements: frozenset[str]


# Order is part of the registry. Within a block, the last factor varies fastest.
_FACTORS = {
    "outstanding": (
        ("aggregate", ("total_load", "critical_path", "width")),
        ("weight", ("unit", "footprint")),
        ("contrast", ("level", "change")),
    ),
    "transition": (
        ("direction", ("introduced", "withdrawn")),
        ("evidence", ("endpoint", "trace")),
        ("weight", ("unit", "footprint")),
    ),
    "persistence": (
        ("status", ("open", "resolved")),
        ("aggregate", ("sum", "max")),
        ("clock", ("word", "step")),
    ),
    "uncertainty": (
        ("resolution", ("coarse", "fine")),
        ("entropy", ("shannon", "min_entropy")),
        ("contrast", ("level", "reduction")),
    ),
    "revision": (
        ("resolution", ("coarse", "fine")),
        ("distance", ("js", "ot")),
    ),
    "retrieval": (
        ("kernel", ("recency", "grammar")),
        ("readout", ("surprisal", "entropy")),
    ),
}
_REQUIREMENTS = {
    "outstanding": ("commitment_snapshot",),
    "transition": ("adjacent_commitment_snapshots", "stable_commitment_ids"),
    "persistence": ("commitment_lifetimes", "current_clock_cut"),
    "uncertainty": ("posterior",),
    "revision": ("adjacent_posteriors", "shared_hypothesis_ids"),
    "retrieval": ("eligible_retrieval_targets",),
}
_FACTOR_REQUIREMENTS = {
    ("outstanding", "aggregate", "critical_path"): "known_commitment_precedence",
    ("outstanding", "aggregate", "width"): "known_commitment_precedence",
    ("outstanding", "weight", "footprint"): "observed_commitment_footprints",
    ("outstanding", "contrast", "change"): "adjacent_commitment_snapshots",
    ("transition", "evidence", "trace"): "complete_ordered_transition_trace",
    ("transition", "weight", "footprint"): "observed_affected_footprints",
    ("persistence", "status", "resolved"): "predecessor_clock_cut",
    ("persistence", "clock", "word"): "word_boundary_coordinates",
    ("persistence", "clock", "step"): "parser_step_coordinates",
    ("uncertainty", "resolution", "coarse"): "coarse_projection",
    ("uncertainty", "contrast", "reduction"): "adjacent_posteriors",
    ("revision", "resolution", "coarse"): "coarse_projection",
    ("revision", "distance", "ot"): "transport_costs",
    ("retrieval", "kernel", "recency"): "recency_logits",
    ("retrieval", "kernel", "grammar"): "grammar_logits",
    ("retrieval", "readout", "surprisal"): "realized_target",
}


def _measure_cells() -> tuple[MeasureCell, ...]:
    cells = []
    for block, axes in _FACTORS.items():
        for levels in product(*(choices for _, choices in axes)):
            factors = tuple((name, value) for (name, _), value in zip(axes, levels))
            requirements = set(_REQUIREMENTS[block])
            for name, value in factors:
                requirement = _FACTOR_REQUIREMENTS.get((block, name, value))
                if requirement is not None:
                    requirements.add(requirement)
            cells.append(
                MeasureCell(
                    id=".".join((block, *levels)),
                    block=block,
                    factors=factors,
                    requirements=frozenset(requirements),
                )
            )
    return tuple(cells)


MEASURE_CELLS = _measure_cells()
CELLS_BY_ID = MappingProxyType({cell.id: cell for cell in MEASURE_CELLS})


def _coordinate(value: int, label: str) -> None:
    if type(value) is not int or value < 0:
        raise ValueError(f"{label} must be a nonnegative integer")


def _identity(value: str, label: str) -> None:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{label} must be a nonempty string")


def _adjacent(previous: int, current: int) -> None:
    if current != previous + 1:
        raise ValueError(
            "The predecessor must be the immediately preceding word boundary"
        )


class Commitment(dx.Model):
    id: str
    # Positions are zero based. None means the footprint was not observed.
    footprint: frozenset[int] | None = None

    @dx.model_validator()
    def _validate(self) -> Commitment:
        """Check the identifier and the footprint positions.

        Returns
        -------
        Commitment
            This record, once every check has passed.

        Raises
        ------
        ValueError
            If a nonempty identifier or a nonnegative integer position is missing.
        """
        _identity(self.id, "Commitment ID")
        if self.footprint is not None:
            for coordinate in self.footprint:
                _coordinate(coordinate, "Footprint position")
        return self


def _check_footprint(commitment: Commitment, boundary: int) -> None:
    if commitment.footprint is not None and any(
        position >= boundary for position in commitment.footprint
    ):
        raise ValueError("A commitment footprint extends beyond the observed prefix")


def _weight(commitment: Commitment, mode: str) -> int:
    if mode == "unit":
        return 1
    if commitment.footprint is None:
        raise UnavailableMeasure(
            f"Observed footprint is unavailable for {commitment.id}"
        )
    return len(commitment.footprint)


class _DAG(dx.Model):
    successors: tuple[tuple[int, ...], ...]
    order: tuple[int, ...]


def _edges(precedence: tuple[tuple[str, ...], ...]) -> tuple[tuple[str, str], ...]:
    """Read each precedence entry as a (predecessor, successor) pair.

    Parameters
    ----------
    precedence
        Entries naming a predecessor and a successor commitment ID.

    Returns
    -------
    tuple[tuple[str, str], ...]
        The entries as pairs.

    Raises
    ------
    ValueError
        If an entry does not hold exactly two commitment IDs.
    """
    pairs = []
    for entry in precedence:
        if len(entry) != 2:
            raise ValueError("A precedence edge names exactly two commitments")
        pairs.append((entry[0], entry[1]))
    return tuple(pairs)


def _dag(ids: tuple[str, ...], edges: tuple[tuple[str, str], ...]) -> _DAG:
    index = {key: i for i, key in enumerate(ids)}
    successors: list[set[int]] = [set() for _ in ids]
    indegree = [0] * len(ids)
    for left, right in edges:
        if left not in index or right not in index:
            raise ValueError(
                "A precedence edge references a commitment outside its snapshot"
            )
        source, target = index[left], index[right]
        if target not in successors[source]:
            successors[source].add(target)
            indegree[target] += 1
    adjacency = tuple(tuple(sorted(targets)) for targets in successors)
    ready = deque(i for i, count in enumerate(indegree) if count == 0)
    order = []
    while ready:
        source = ready.popleft()
        order.append(source)
        for target in adjacency[source]:
            indegree[target] -= 1
            if indegree[target] == 0:
                ready.append(target)
    if len(order) != len(ids):
        raise ValueError("Commitment precedence must be acyclic")
    return _DAG(successors=adjacency, order=tuple(order))


class Snapshot(dx.Model):
    """Commitments at a word boundary and, when known, their precedence DAG."""

    boundary: int
    commitments: tuple[Commitment, ...]
    # An empty tuple asserts no precedence. None means precedence is unavailable.
    # Each entry is a (predecessor, successor) pair of commitment IDs.
    precedence: tuple[tuple[str, ...], ...] | None = None

    @dx.model_validator()
    def _validate(self) -> Snapshot:
        """Check the boundary, the commitment identifiers, the footprints, and acyclic precedence.

        Returns
        -------
        Snapshot
            This record, once every check has passed.

        Raises
        ------
        ValueError
            If the boundary is not a nonnegative integer, identifiers repeat, a footprint extends past the boundary, a precedence edge is malformed or names an unknown commitment, or precedence is cyclic.
        """
        _coordinate(self.boundary, "Word boundary")
        ids = tuple(commitment.id for commitment in self.commitments)
        if len(set(ids)) != len(ids):
            raise ValueError("A snapshot contains repeated commitment IDs")
        for commitment in self.commitments:
            _check_footprint(commitment, self.boundary)
        if self.precedence is not None:
            _dag(ids, _edges(self.precedence))
        return self

    @dx.computed
    def _order(self) -> _DAG | None:
        """Return the precedence DAG, or None when precedence is unavailable.

        Returns
        -------
        _DAG | None
            Successor lists and a topological order over the commitments.

        Raises
        ------
        ValueError
            If precedence is malformed or cyclic.
        """
        if self.precedence is None:
            return None
        ids = tuple(commitment.id for commitment in self.commitments)
        return _dag(ids, _edges(self.precedence))


class OutstandingEvidence(dx.Model):
    current: Snapshot
    previous: Snapshot | None = None


def _critical_path(order: _DAG, weights: tuple[int, ...]) -> int:
    best = list(weights)
    for vertex in order.order:
        for successor in order.successors[vertex]:
            best[successor] = max(best[successor], best[vertex] + weights[successor])
    return max(best, default=0)


class _Edge(dx.Model):
    """An arc of the flow network and the position of its reverse arc.

    Parameters
    ----------
    target : int
        The vertex the arc enters.
    reverse : int
        The index of the reverse arc in the target's arc list.
    """

    target: int
    reverse: int


def _arc(
    arcs: list[list[_Edge]], residual: list[list[int]], source: int, target: int, capacity: int
) -> None:
    arcs[source].append(_Edge(target=target, reverse=len(arcs[target])))
    residual[source].append(capacity)
    arcs[target].append(_Edge(target=source, reverse=len(arcs[source]) - 1))
    residual[target].append(0)


def _max_flow(
    graph: list[list[_Edge]], residual: list[list[int]], source: int, sink: int, upper: int
) -> int:
    total = 0
    while total < upper:
        predecessor: list[tuple[int, int] | None] = [None] * len(graph)
        predecessor[source] = (source, -1)
        ready = deque([source])
        while ready and predecessor[sink] is None:
            vertex = ready.popleft()
            for index, edge in enumerate(graph[vertex]):
                if residual[vertex][index] and predecessor[edge.target] is None:
                    predecessor[edge.target] = (vertex, index)
                    ready.append(edge.target)
        if predecessor[sink] is None:
            break
        path = []
        vertex = sink
        amount = upper - total
        while vertex != source:
            step = predecessor[vertex]
            assert step is not None
            parent, index = step
            edge = graph[parent][index]
            amount = min(amount, residual[parent][index])
            path.append((parent, index, edge))
            vertex = parent
        for parent, index, edge in path:
            residual[parent][index] -= amount
            residual[edge.target][edge.reverse] += amount
        total += amount
    return total


def _width(order: _DAG, weights: tuple[int, ...]) -> int:
    """Weighted Dilworth reduction, with the transitive edges routed through the DAG."""
    n = len(weights)
    total = sum(weights)
    source, sink = 3 * n, 3 * n + 1
    graph: list[list[_Edge]] = [[] for _ in range(3 * n + 2)]
    residual: list[list[int]] = [[] for _ in range(3 * n + 2)]

    # Left and right capacities are the vertex multiplicities in a Dilworth
    # matching. An intermediate DAG routes every strict comparison without
    # creating one edge per comparable pair or replicating weighted vertices.
    for vertex, weight in enumerate(weights):
        _arc(graph, residual, source, vertex, weight)
        _arc(graph, residual, 2 * n + vertex, sink, weight)
        _arc(graph, residual, n + vertex, 2 * n + vertex, total)
        for target in order.successors[vertex]:
            _arc(graph, residual, vertex, n + target, total)
            _arc(graph, residual, n + vertex, n + target, total)
    return total - _max_flow(graph, residual, source, sink, total)


def _outstanding(snapshot: Snapshot, aggregate: str, weight: str) -> int:
    weights = tuple(_weight(commitment, weight) for commitment in snapshot.commitments)
    if aggregate == "total_load":
        return sum(weights)
    if not weights:
        return 0
    if snapshot._order is None:
        raise UnavailableMeasure("Commitment precedence is unavailable")
    if aggregate == "critical_path":
        return _critical_path(snapshot._order, weights)
    return _width(snapshot._order, weights)


class TransitionEvent(dx.Model):
    direction: str
    commitment: Commitment

    @dx.model_validator()
    def _validate(self) -> TransitionEvent:
        """Check that the event introduces or withdraws a commitment.

        Returns
        -------
        TransitionEvent
            This record, once every check has passed.

        Raises
        ------
        ValueError
            If the direction is neither introduced nor withdrawn.
        """
        if self.direction not in ("introduced", "withdrawn"):
            raise ValueError(
                "A transition event must introduce or withdraw a commitment"
            )
        return self


class TransitionEvidence(dx.Model):
    previous: Snapshot
    current: Snapshot
    # None cannot certify transitions that cancel within the boundary.
    trace: tuple[TransitionEvent, ...] | None = None

    @dx.model_validator()
    def _validate(self) -> TransitionEvidence:
        """Check adjacency and that the trace reproduces the current commitment identifiers.

        Returns
        -------
        TransitionEvidence
            This record, once every check has passed.

        Raises
        ------
        ValueError
            If the snapshots are not adjacent word boundaries, a trace event introduces an active or withdraws an inactive commitment, a footprint extends past the current boundary, or the trace does not end at the current identifiers.
        """
        _adjacent(self.previous.boundary, self.current.boundary)
        if self.trace is None:
            return self
        active = {commitment.id for commitment in self.previous.commitments}
        for event in self.trace:
            item = event.commitment
            _check_footprint(item, self.current.boundary)
            if event.direction == "introduced":
                if item.id in active:
                    raise ValueError(
                        "The trace introduces an already active commitment"
                    )
                active.add(item.id)
            else:
                if item.id not in active:
                    raise ValueError("The trace withdraws an inactive commitment")
                active.remove(item.id)
        if active != {commitment.id for commitment in self.current.commitments}:
            raise ValueError(
                "The trace does not reproduce the current active commitment IDs"
            )
        return self


def _transition(
    evidence: TransitionEvidence, direction: str, kind: str, mode: str
) -> int:
    if kind == "trace":
        if evidence.trace is None:
            raise UnavailableMeasure(
                "A complete ordered transition trace is unavailable"
            )
        return sum(
            _weight(event.commitment, mode)
            for event in evidence.trace
            if event.direction == direction
        )
    before = evidence.previous.commitments
    after = evidence.current.commitments
    selected, other = (after, before) if direction == "introduced" else (before, after)
    other_ids = {commitment.id for commitment in other}
    return sum(
        _weight(commitment, mode)
        for commitment in selected
        if commitment.id not in other_ids
    )


class ClockPoint(dx.Model):
    word: int | None = None
    step: int | None = None

    @dx.model_validator()
    def _validate(self) -> ClockPoint:
        """Check that each supplied coordinate is a nonnegative integer.

        Returns
        -------
        ClockPoint
            This record, once every check has passed.

        Raises
        ------
        ValueError
            If a coordinate is not a nonnegative integer.
        """
        for clock in ("word", "step"):
            position = getattr(self, clock)
            if position is not None:
                _coordinate(position, clock)
        return self

    def on(self, clock: str) -> int:
        position = getattr(self, clock)
        if position is None:
            raise UnavailableMeasure(f"The {clock} coordinate is unavailable")
        return position


class Lifetime(dx.Model):
    """A commitment occurrence on the supplied clocks, over [opened, closed)."""

    id: str
    opened: ClockPoint
    closed: ClockPoint | None = None

    @dx.model_validator()
    def _validate(self) -> Lifetime:
        """Check the identifier and that the lifetime closes no earlier than it opens.

        Returns
        -------
        Lifetime
            This record, once every check has passed.

        Raises
        ------
        ValueError
            If the identifier is empty or the lifetime closes before it opens.
        """
        _identity(self.id, "Lifetime ID")
        if self.closed is not None:
            _clock_order(
                self.opened, self.closed, "A commitment closes before it opens"
            )
        return self


def _clock_order(earlier: ClockPoint, later: ClockPoint, message: str) -> None:
    for clock in ("word", "step"):
        first, last = getattr(earlier, clock), getattr(later, clock)
        if first is not None and last is not None and last < first:
            raise ValueError(message)


class PersistenceEvidence(dx.Model):
    current: ClockPoint
    lifetimes: tuple[Lifetime, ...]
    previous: ClockPoint | None = None

    @dx.model_validator()
    def _validate(self) -> PersistenceEvidence:
        """Check that lifetime identifiers are unique and the clock cuts are ordered.

        Returns
        -------
        PersistenceEvidence
            This record, once every check has passed.

        Raises
        ------
        ValueError
            If lifetime identifiers repeat or the predecessor cut is later than the current cut.
        """
        lifetimes = self.lifetimes
        if len({lifetime.id for lifetime in lifetimes}) != len(lifetimes):
            raise ValueError("Lifetime occurrence IDs must be unique")
        if self.previous is not None:
            _clock_order(
                self.previous,
                self.current,
                "The predecessor clock cut is later than the current cut",
            )
        return self


def _persistence(
    evidence: PersistenceEvidence, status: str, aggregate: str, clock: str
) -> int:
    if status == "resolved" and evidence.previous is None:
        raise UnavailableMeasure("The predecessor clock cut is unavailable")
    points = [evidence.current]
    if evidence.previous is not None:
        points.append(evidence.previous)
    for lifetime in evidence.lifetimes:
        points.append(lifetime.opened)
        if lifetime.closed is not None:
            points.append(lifetime.closed)
    # Terminal membership follows event order even when several events share
    # one word boundary. The requested clock determines only the age.
    order = "step" if all(point.step is not None for point in points) else clock
    cut = evidence.current.on(order)
    previous = (
        evidence.previous.on(order)
        if status == "resolved" and evidence.previous is not None
        else None
    )
    ages = []
    for lifetime in evidence.lifetimes:
        opened = lifetime.opened.on(order)
        if opened > cut:
            continue
        closed = None if lifetime.closed is None else lifetime.closed.on(order)
        if status == "open" and (closed is None or cut < closed):
            ages.append(evidence.current.on(clock) - lifetime.opened.on(clock))
        elif previous is not None and closed is not None and previous < closed <= cut:
            ages.append(lifetime.closed.on(clock) - lifetime.opened.on(clock))
    return sum(ages) if aggregate == "sum" else max(ages, default=0)


class Alternative(dx.Model):
    fine_id: str
    coarse_id: str | None
    mass: float

    @dx.model_validator()
    def _validate(self) -> Alternative:
        """Check the identifiers and that the mass is finite and nonnegative.

        Returns
        -------
        Alternative
            This record, once every check has passed.

        Raises
        ------
        ValueError
            If an identifier is empty or the mass is not finite and nonnegative.
        """
        _identity(self.fine_id, "Fine hypothesis ID")
        if self.coarse_id is not None:
            _identity(self.coarse_id, "Coarse hypothesis ID")
        if not isfinite(self.mass) or self.mass < 0:
            raise ValueError("Posterior masses must be finite and nonnegative")
        return self


class Posterior(dx.Model):
    """A finite law over the supplied support, with an optional coarse projection."""

    boundary: int
    alternatives: tuple[Alternative, ...]

    @dx.model_validator()
    def _validate(self) -> Posterior:
        """Check the boundary, the hypothesis identifiers, and the total mass.

        Returns
        -------
        Posterior
            This record, once every check has passed.

        Raises
        ------
        ValueError
            If the boundary is invalid, fine identifiers repeat, or no alternative has positive mass.
        """
        _coordinate(self.boundary, "Posterior word boundary")
        alternatives = self.alternatives
        if len({alternative.fine_id for alternative in alternatives}) != len(
            alternatives
        ):
            raise ValueError("A posterior contains repeated fine hypothesis IDs")
        if not any(alternative.mass > 0 for alternative in alternatives):
            raise ValueError("A posterior needs positive total mass")
        return self

    def probabilities(self, resolution: str) -> dict[str, float]:
        maximum = max(alternative.mass for alternative in self.alternatives)
        masses: dict[str, list[float]] = {}
        for alternative in self.alternatives:
            if alternative.mass == 0:
                continue
            key = alternative.fine_id if resolution == "fine" else alternative.coarse_id
            if key is None:
                raise UnavailableMeasure(
                    "A positive-mass hypothesis lacks a coarse projection"
                )
            masses.setdefault(key, []).append(alternative.mass / maximum)
        pooled = {key: fsum(weights) for key, weights in masses.items()}
        total = fsum(pooled.values())
        return {key: mass / total for key, mass in pooled.items() if mass > 0}


class UncertaintyEvidence(dx.Model):
    current: Posterior
    previous: Posterior | None = None


def _coarse_alignment(previous: Posterior, current: Posterior) -> None:
    old = {row.fine_id: row.coarse_id for row in previous.alternatives}
    for alternative in current.alternatives:
        before = old.get(alternative.fine_id)
        after = alternative.coarse_id
        if before is not None and after is not None and before != after:
            raise ValueError("A shared fine hypothesis changes its coarse projection")


def _entropy(probabilities: Mapping[str, float], method: str) -> float:
    if method == "min_entropy":
        return -log(max(probabilities.values()))
    return fsum(-p * log(p) for p in probabilities.values() if p > 0)


class RevisionEvidence(dx.Model):
    """The posteriors at two adjacent word boundaries, with optional transport costs.

    Parameters
    ----------
    previous : Posterior
        The posterior at the earlier boundary.
    current : Posterior
        The posterior at the next boundary.
    coarse_costs : Mapping[tuple[str, str], float] | None
        The cost of moving mass between coarse identifiers, keyed by pair.
    fine_costs : Mapping[tuple[str, str], float] | None
        The cost of moving mass between fine identifiers, keyed by pair.
    """

    previous: Posterior
    current: Posterior
    coarse_costs: Mapping[tuple[str, str], float] | None = dx.field(default=None, opaque=True)
    fine_costs: Mapping[tuple[str, str], float] | None = dx.field(default=None, opaque=True)

    @dx.model_validator()
    def _validate(self) -> RevisionEvidence:
        """Check that the two posteriors are at adjacent boundaries.

        Returns
        -------
        RevisionEvidence
            This record, once the check has passed.

        Raises
        ------
        ValueError
            If the current boundary does not immediately follow the previous one.
        """
        _adjacent(self.previous.boundary, self.current.boundary)
        return self


def _js(previous: Mapping[str, float], current: Mapping[str, float]) -> float:
    # Compute the log mixture from the summed mass so halving a subnormal
    # probability cannot turn it into zero.
    terms = []
    log_two = log(2.0)
    for key in previous.keys() | current.keys():
        p, q = previous.get(key, 0.0), current.get(key, 0.0)
        log_mixture = log(p + q) - log_two
        if p > 0:
            terms.append(0.5 * p * (log(p) - log_mixture))
        if q > 0:
            terms.append(0.5 * q * (log(q) - log_mixture))
    # The exact divergence is nonnegative. Roundoff can reverse the sign for
    # almost identical distributions.
    return max(0.0, fsum(terms))


def _transport(
    previous: Mapping[str, float],
    current: Mapping[str, float],
    costs: Mapping[tuple[str, str], float] | None,
) -> float:
    if costs is None:
        raise UnavailableMeasure("Transport costs are unavailable at this resolution")
    objective = []
    for origin in previous:
        for destination in current:
            pair = (origin, destination)
            if pair not in costs:
                raise UnavailableMeasure(f"Transport cost is unavailable for {pair!r}")
            cost = costs[pair]
            if not isfinite(cost) or cost < 0:
                raise ValueError("Transport costs must be finite and nonnegative")
            objective.append(cost)
    left, right = len(previous), len(current)
    variables = left * right
    rows = np.r_[
        np.repeat(np.arange(left), right), left + np.tile(np.arange(right), left)
    ]
    columns = np.tile(np.arange(variables), 2)
    constraints = coo_matrix(
        (np.ones(2 * variables), (rows, columns)), shape=(left + right, variables)
    ).tocsr()
    result = linprog(
        objective,
        A_eq=constraints,
        b_eq=tuple(previous.values()) + tuple(current.values()),
        bounds=(0, None),
        method="highs",
    )
    if not result.success:
        raise RuntimeError(f"Optimal transport did not converge: {result.message}")
    return float(result.fun)


class RetrievalTarget(dx.Model):
    id: str
    recency_logit: float | None
    grammar_logit: float | None

    @dx.model_validator()
    def _validate(self) -> RetrievalTarget:
        """Check the identifier and that each logit is finite or negative infinity.

        Returns
        -------
        RetrievalTarget
            This record, once every check has passed.

        Raises
        ------
        ValueError
            If the identifier is empty or a logit is positive infinity or not a number.
        """
        _identity(self.id, "Retrieval target ID")
        for logit in (self.recency_logit, self.grammar_logit):
            if logit is not None and logit != -inf and not isfinite(logit):
                raise ValueError("Retrieval logits must be finite or negative infinity")
        return self


class RetrievalEvidence(dx.Model):
    """Eligible targets and, when observed, the target that was retrieved."""

    targets: tuple[RetrievalTarget, ...]
    realized: str | None = None

    @dx.model_validator()
    def _validate(self) -> RetrievalEvidence:
        """Check that target identifiers are unique and the realized target is eligible.

        Returns
        -------
        RetrievalEvidence
            This record, once every check has passed.

        Raises
        ------
        ValueError
            If target identifiers repeat or the realized target is not among them.
        """
        targets = self.targets
        ids = {target.id for target in targets}
        if len(ids) != len(targets):
            raise ValueError("Eligible target IDs must be unique")
        if self.realized is not None and self.realized not in ids:
            raise ValueError("The realized target is outside the eligible target set")
        return self


def _retrieval(evidence: RetrievalEvidence, kernel: str, readout: str) -> float:
    logits = {}
    attribute = f"{kernel}_logit"
    for target in evidence.targets:
        logit = getattr(target, attribute)
        if logit is None:
            raise UnavailableMeasure(
                f"The {kernel} logit is unavailable for {target.id}"
            )
        logits[target.id] = logit
    maximum = max(logits.values(), default=-inf)
    if maximum == -inf:
        raise UnavailableMeasure("The retrieval kernel assigns no positive mass")
    shifted = {key: value - maximum for key, value in logits.items()}
    weights = {key: exp(value) for key, value in shifted.items()}
    total = fsum(weights.values())
    log_total = log(total)
    if readout == "surprisal":
        if evidence.realized is None:
            raise UnavailableMeasure("The realized retrieval target is unavailable")
        return log_total - shifted[evidence.realized]
    return fsum(
        weight / total * (log_total - shifted[key])
        for key, weight in weights.items()
        if weight > 0
    )


Evidence = (
    OutstandingEvidence
    | TransitionEvidence
    | PersistenceEvidence
    | UncertaintyEvidence
    | RevisionEvidence
    | RetrievalEvidence
)


def evaluate(cell_id: str, evidence: Evidence) -> int | float:
    """Evaluate one planned cell or raise UnavailableMeasure for missing evidence."""
    cell = CELLS_BY_ID[cell_id]
    levels = tuple(value for _, value in cell.factors)
    if cell.block == "outstanding" and isinstance(evidence, OutstandingEvidence):
        aggregate, mode, contrast = levels
        current = _outstanding(evidence.current, aggregate, mode)
        if contrast == "level":
            return current
        if evidence.previous is None:
            raise UnavailableMeasure(
                "The predecessor commitment snapshot is unavailable"
            )
        _adjacent(evidence.previous.boundary, evidence.current.boundary)
        return current - _outstanding(evidence.previous, aggregate, mode)
    if cell.block == "transition" and isinstance(evidence, TransitionEvidence):
        return _transition(evidence, *levels)
    if cell.block == "persistence" and isinstance(evidence, PersistenceEvidence):
        return _persistence(evidence, *levels)
    if cell.block == "uncertainty" and isinstance(evidence, UncertaintyEvidence):
        resolution, method, contrast = levels
        current = _entropy(evidence.current.probabilities(resolution), method)
        if contrast == "level":
            return current
        if evidence.previous is None:
            raise UnavailableMeasure("The predecessor posterior is unavailable")
        _adjacent(evidence.previous.boundary, evidence.current.boundary)
        if resolution == "coarse":
            _coarse_alignment(evidence.previous, evidence.current)
        return _entropy(evidence.previous.probabilities(resolution), method) - current
    if cell.block == "revision" and isinstance(evidence, RevisionEvidence):
        resolution, method = levels
        if resolution == "coarse":
            _coarse_alignment(evidence.previous, evidence.current)
        previous = evidence.previous.probabilities(resolution)
        current = evidence.current.probabilities(resolution)
        if method == "js":
            return _js(previous, current)
        costs = evidence.coarse_costs if resolution == "coarse" else evidence.fine_costs
        return _transport(previous, current, costs)
    if cell.block == "retrieval" and isinstance(evidence, RetrievalEvidence):
        return _retrieval(evidence, *levels)
    raise TypeError(f"{cell_id} requires evidence for the {cell.block} block")
