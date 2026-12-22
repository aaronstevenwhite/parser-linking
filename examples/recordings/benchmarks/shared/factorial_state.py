"""Factorial parser measures for explicitly represented parser-state evidence."""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass, field
from itertools import product
from math import exp, fsum, inf, isfinite, log
from types import MappingProxyType


class UnavailableMeasure(ValueError):
    """The input lacks information needed to evaluate a measure."""


@dataclass(frozen=True, slots=True)
class MeasureCell:
    id: str
    block: str
    factors: tuple[tuple[str, str], ...]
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
                    ".".join((block, *levels)), block, factors, frozenset(requirements)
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


@dataclass(frozen=True, slots=True)
class Commitment:
    id: str
    # Positions are zero based. None means the footprint was not observed.
    footprint: frozenset[int] | None = None

    def __post_init__(self) -> None:
        _identity(self.id, "Commitment ID")
        if self.footprint is not None:
            footprint = frozenset(self.footprint)
            for coordinate in footprint:
                _coordinate(coordinate, "Footprint position")
            object.__setattr__(self, "footprint", footprint)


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


@dataclass(frozen=True, slots=True)
class _DAG:
    successors: tuple[tuple[int, ...], ...]
    order: tuple[int, ...]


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
    return _DAG(adjacency, tuple(order))


@dataclass(frozen=True, slots=True)
class Snapshot:
    """Commitments at a word boundary and, when known, their precedence DAG."""

    boundary: int
    commitments: tuple[Commitment, ...]
    # An empty tuple asserts no precedence. None means precedence is unavailable.
    precedence: tuple[tuple[str, str], ...] | None = None
    _order: _DAG | None = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        _coordinate(self.boundary, "Word boundary")
        commitments = tuple(self.commitments)
        ids = tuple(commitment.id for commitment in commitments)
        if len(set(ids)) != len(ids):
            raise ValueError("A snapshot contains repeated commitment IDs")
        for commitment in commitments:
            _check_footprint(commitment, self.boundary)
        object.__setattr__(self, "commitments", commitments)
        precedence = None if self.precedence is None else tuple(self.precedence)
        object.__setattr__(self, "precedence", precedence)
        object.__setattr__(
            self, "_order", None if precedence is None else _dag(ids, precedence)
        )


@dataclass(frozen=True, slots=True)
class OutstandingEvidence:
    current: Snapshot
    previous: Snapshot | None = None


def _critical_path(order: _DAG, weights: tuple[int, ...]) -> int:
    best = list(weights)
    for vertex in order.order:
        for successor in order.successors[vertex]:
            best[successor] = max(best[successor], best[vertex] + weights[successor])
    return max(best, default=0)


@dataclass(slots=True)
class _Edge:
    target: int
    capacity: int
    reverse: int


def _arc(graph: list[list[_Edge]], source: int, target: int, capacity: int) -> None:
    graph[source].append(_Edge(target, capacity, len(graph[target])))
    graph[target].append(_Edge(source, 0, len(graph[source]) - 1))


def _max_flow(graph: list[list[_Edge]], source: int, sink: int, upper: int) -> int:
    total = 0
    while total < upper:
        predecessor: list[tuple[int, int] | None] = [None] * len(graph)
        predecessor[source] = (source, -1)
        ready = deque([source])
        while ready and predecessor[sink] is None:
            vertex = ready.popleft()
            for index, edge in enumerate(graph[vertex]):
                if edge.capacity and predecessor[edge.target] is None:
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
            amount = min(amount, edge.capacity)
            path.append(edge)
            vertex = parent
        for edge in path:
            edge.capacity -= amount
            graph[edge.target][edge.reverse].capacity += amount
        total += amount
    return total


def _width(order: _DAG, weights: tuple[int, ...]) -> int:
    """Weighted Dilworth reduction, with the transitive edges routed through the DAG."""
    n = len(weights)
    total = sum(weights)
    source, sink = 3 * n, 3 * n + 1
    graph: list[list[_Edge]] = [[] for _ in range(3 * n + 2)]

    # Left and right capacities are the vertex multiplicities in a Dilworth
    # matching. An intermediate DAG routes every strict comparison without
    # creating one edge per comparable pair or replicating weighted vertices.
    for vertex, weight in enumerate(weights):
        _arc(graph, source, vertex, weight)
        _arc(graph, 2 * n + vertex, sink, weight)
        _arc(graph, n + vertex, 2 * n + vertex, total)
        for target in order.successors[vertex]:
            _arc(graph, vertex, n + target, total)
            _arc(graph, n + vertex, n + target, total)
    return total - _max_flow(graph, source, sink, total)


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


@dataclass(frozen=True, slots=True)
class TransitionEvent:
    direction: str
    commitment: Commitment

    def __post_init__(self) -> None:
        if self.direction not in ("introduced", "withdrawn"):
            raise ValueError(
                "A transition event must introduce or withdraw a commitment"
            )


@dataclass(frozen=True, slots=True)
class TransitionEvidence:
    previous: Snapshot
    current: Snapshot
    # None cannot certify transitions that cancel within the boundary.
    trace: tuple[TransitionEvent, ...] | None = None

    def __post_init__(self) -> None:
        _adjacent(self.previous.boundary, self.current.boundary)
        if self.trace is None:
            return
        trace = tuple(self.trace)
        active = {commitment.id for commitment in self.previous.commitments}
        for event in trace:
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
        object.__setattr__(self, "trace", trace)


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


@dataclass(frozen=True, slots=True)
class ClockPoint:
    word: int | None = None
    step: int | None = None

    def __post_init__(self) -> None:
        for clock in ("word", "step"):
            position = getattr(self, clock)
            if position is not None:
                _coordinate(position, clock)

    def on(self, clock: str) -> int:
        position = getattr(self, clock)
        if position is None:
            raise UnavailableMeasure(f"The {clock} coordinate is unavailable")
        return position


@dataclass(frozen=True, slots=True)
class Lifetime:
    """A commitment occurrence on the supplied clocks, over [opened, closed)."""

    id: str
    opened: ClockPoint
    closed: ClockPoint | None = None

    def __post_init__(self) -> None:
        _identity(self.id, "Lifetime ID")
        if self.closed is not None:
            _clock_order(
                self.opened, self.closed, "A commitment closes before it opens"
            )


def _clock_order(earlier: ClockPoint, later: ClockPoint, message: str) -> None:
    for clock in ("word", "step"):
        first, last = getattr(earlier, clock), getattr(later, clock)
        if first is not None and last is not None and last < first:
            raise ValueError(message)


@dataclass(frozen=True, slots=True)
class PersistenceEvidence:
    current: ClockPoint
    lifetimes: tuple[Lifetime, ...]
    previous: ClockPoint | None = None

    def __post_init__(self) -> None:
        lifetimes = tuple(self.lifetimes)
        if len({lifetime.id for lifetime in lifetimes}) != len(lifetimes):
            raise ValueError("Lifetime occurrence IDs must be unique")
        if self.previous is not None:
            _clock_order(
                self.previous,
                self.current,
                "The predecessor clock cut is later than the current cut",
            )
        object.__setattr__(self, "lifetimes", lifetimes)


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


@dataclass(frozen=True, slots=True)
class Alternative:
    fine_id: str
    coarse_id: str | None
    mass: float

    def __post_init__(self) -> None:
        _identity(self.fine_id, "Fine hypothesis ID")
        if self.coarse_id is not None:
            _identity(self.coarse_id, "Coarse hypothesis ID")
        if not isfinite(self.mass) or self.mass < 0:
            raise ValueError("Posterior masses must be finite and nonnegative")


@dataclass(frozen=True, slots=True)
class Posterior:
    """A finite law over the supplied support, with an optional coarse projection."""

    boundary: int
    alternatives: tuple[Alternative, ...]

    def __post_init__(self) -> None:
        _coordinate(self.boundary, "Posterior word boundary")
        alternatives = tuple(self.alternatives)
        if len({alternative.fine_id for alternative in alternatives}) != len(
            alternatives
        ):
            raise ValueError("A posterior contains repeated fine hypothesis IDs")
        if not any(alternative.mass > 0 for alternative in alternatives):
            raise ValueError("A posterior needs positive total mass")
        object.__setattr__(self, "alternatives", alternatives)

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


@dataclass(frozen=True, slots=True)
class UncertaintyEvidence:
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


@dataclass(frozen=True, slots=True)
class RevisionEvidence:
    previous: Posterior
    current: Posterior
    coarse_costs: Mapping[tuple[str, str], float] | None = None
    fine_costs: Mapping[tuple[str, str], float] | None = None

    def __post_init__(self) -> None:
        _adjacent(self.previous.boundary, self.current.boundary)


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
    try:
        import numpy as np
        from scipy.optimize import linprog
        from scipy.sparse import coo_matrix
    except ImportError as exc:
        raise UnavailableMeasure("Optimal transport requires SciPy") from exc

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


@dataclass(frozen=True, slots=True)
class RetrievalTarget:
    id: str
    recency_logit: float | None
    grammar_logit: float | None

    def __post_init__(self) -> None:
        _identity(self.id, "Retrieval target ID")
        for logit in (self.recency_logit, self.grammar_logit):
            if logit is not None and logit != -inf and not isfinite(logit):
                raise ValueError("Retrieval logits must be finite or negative infinity")


@dataclass(frozen=True, slots=True)
class RetrievalEvidence:
    """Eligible targets and, when observed, the target that was retrieved."""

    targets: tuple[RetrievalTarget, ...]
    realized: str | None = None

    def __post_init__(self) -> None:
        targets = tuple(self.targets)
        ids = {target.id for target in targets}
        if len(ids) != len(targets):
            raise ValueError("Eligible target IDs must be unique")
        if self.realized is not None and self.realized not in ids:
            raise ValueError("The realized target is outside the eligible target set")
        object.__setattr__(self, "targets", targets)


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
