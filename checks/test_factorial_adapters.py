"""Check the FeatureMG measure adapters against the factorial measure registry.

The adapters compute several registry cells by their own arithmetic: the
critical path and width of a completion tree by a recursion over the tree, the
two transport cells by a closed form for a tree metric, the transition cells
by structural equivalences, and the resolved persistence cells from a
parser-step window. Each check builds the registry's own evidence for random
inputs and requires the adapter to return the value that ``evaluate`` returns.
"""

import importlib
import importlib.util
import random
import sys
from types import ModuleType, SimpleNamespace
import unittest

from examples.recordings.benchmarks.neural import factorial_native as native
from examples.recordings.benchmarks.neural import factorial_subproofs as subproofs
from examples.recordings.benchmarks.shared import factorial_state as state


def _register_parser_base() -> None:
    """Provide the FeatureMG base class when its package is not installed.

    The trace adapter subclasses FeatureMG, which belongs to a package without
    a public release. The functions under test do not use the base class, so
    an empty class stands in for it when the package cannot be found.
    """
    if importlib.util.find_spec("trf_tenure") is not None:
        return
    package = ModuleType("trf_tenure")
    package.__path__ = []
    parser = ModuleType("trf_tenure.feature_mg")
    parser.FeatureMG = type("FeatureMG", (), {})
    package.feature_mg = parser
    sys.modules["trf_tenure"] = package
    sys.modules["trf_tenure.feature_mg"] = parser


_register_parser_base()
trace = importlib.import_module("examples.recordings.benchmarks.neural.factorial_trace")

CATEGORIES = ("d", "v", "n")
SELECTORS = ("=d", "=v", "+k", "-wh")


def _label(path: tuple[int, ...]) -> str:
    """Name a proof path as a commitment ID.

    Parameters
    ----------
    path : tuple[int, ...]
        A binary proof path.

    Returns
    -------
    str
        A nonempty ID that differs for every path.
    """
    return "node:" + "".join(map(str, path))


def _random_hypothesis(rng: random.Random) -> tuple[SimpleNamespace, int]:
    """Draw a FeatureMG hypothesis with a random rooted completion tree.

    Internal nodes are Merge nodes with two daughters or Move nodes with a
    left daughter only. A leaf is a pending prediction, a scan, or an epsilon
    terminal. Events are listed in prefix order, so scan positions increase
    from left to right.

    Parameters
    ----------
    rng : random.Random
        The source of randomness.

    Returns
    -------
    tuple[SimpleNamespace, int]
        The hypothesis, with ``queue`` and ``events``, and the number of words
        it has admitted.
    """
    queue = []
    events = []
    admitted = 0

    def grow(path: tuple[int, ...]) -> None:
        nonlocal admitted
        kind = rng.choice(
            ("merge", "move", "pending", "scan", "epsilon")
            if len(path) < 5
            else ("pending", "scan", "epsilon")
        )
        if kind == "merge":
            events.append({"path": path, "operation": "merge_new"})
            grow(path + (0,))
            grow(path + (1,))
        elif kind == "move":
            events.append({"path": path, "operation": "move"})
            grow(path + (0,))
        elif kind == "pending":
            queue.append(SimpleNamespace(path=path))
        elif kind == "scan":
            events.append({"path": path, "operation": "scan", "position": admitted})
            admitted += 1
        else:
            events.append({"path": path, "operation": "epsilon"})

    grow(())
    return SimpleNamespace(queue=queue, events=events), admitted


def _snapshot(graph: subproofs.SubproofGraph) -> state.Snapshot:
    """Express a completion tree as a registry commitment snapshot.

    Each node is a commitment weighted by its footprint, and each node must
    complete before its mother.

    Parameters
    ----------
    graph : SubproofGraph
        The completion tree at a word boundary.

    Returns
    -------
    Snapshot
        The commitments and their precedence.
    """
    commitments = tuple(
        state.Commitment(id=_label(path), footprint=positions)
        for path, positions in graph.footprints.items()
    )
    precedence = tuple(
        (_label(path), _label(path[:-1])) for path in graph.footprints if path
    )
    return state.Snapshot(boundary=graph.boundary, commitments=commitments, precedence=precedence)


def _random_bundle(rng: random.Random) -> tuple[str, ...]:
    """Draw a FeatureMG feature bundle with one category.

    Parameters
    ----------
    rng : random.Random
        The source of randomness.

    Returns
    -------
    tuple[str, ...]
        Zero to two selector or licensing features followed by a category.
    """
    selectors = rng.sample(SELECTORS, rng.randint(0, 2))
    return (*selectors, rng.choice(CATEGORIES))


def _random_beams(rng: random.Random) -> tuple[dict, dict]:
    """Draw two adjacent scan rows of one parser segment.

    Parameters
    ----------
    rng : random.Random
        The source of randomness.

    Returns
    -------
    tuple[dict, dict]
        The preceding and the current scan rows, each with scan alternatives.
        A current alternative names its parent in the preceding beam.
    """
    previous = [
        {"features": list(_random_bundle(rng)), "log_mass": rng.uniform(-4.0, 0.0)}
        for _ in range(rng.randint(1, 6))
    ]
    current = [
        {"parent": rng.randrange(len(previous)), "log_mass": rng.uniform(-4.0, 0.0)}
        for _ in range(rng.randint(1, 6))
    ]
    return {"scan_alternatives": previous}, {"scan_alternatives": current}


def _random_derivation(rng: random.Random) -> list[dict]:
    """Draw the events of one complete derivation in parser-step order.

    Every node is adopted before its daughters, and the derivation has at
    least one scan.

    Parameters
    ----------
    rng : random.Random
        The source of randomness.

    Returns
    -------
    list[dict]
        Events with a proof path, an operation, and a parser step.
    """
    while True:
        events = []

        def grow(path: tuple[int, ...]) -> None:
            kind = rng.choice(
                ("merge", "move", "scan", "epsilon")
                if len(path) < 5
                else ("scan", "epsilon")
            )
            if kind == "merge":
                events.append({"path": path, "operation": "merge_new"})
                grow(path + (0,))
                grow(path + (1,))
            elif kind == "move":
                events.append({"path": path, "operation": "move"})
                grow(path + (0,))
            else:
                events.append({"path": path, "operation": kind})

        grow(())
        if any(event["operation"] == "scan" for event in events):
            for step, event in enumerate(events, start=1):
                event["step"] = step
            return events


def _dominated(node: tuple[int, ...], events: list[dict]) -> frozenset[int]:
    """Return the admitted word positions of the scans below a node.

    Parameters
    ----------
    node : tuple[int, ...]
        A proof path.
    events : list[dict]
        Events in parser-step order. The k-th scan admits position k - 1.

    Returns
    -------
    frozenset[int]
        The positions of scans whose path extends ``node``.
    """
    scans = [event["path"] for event in events if event["operation"] == "scan"]
    return frozenset(
        position
        for position, path in enumerate(scans)
        if path[: len(node)] == node
    )


def _transition_evidence(
    events: list[dict], first: int, last: int
) -> state.TransitionEvidence:
    """Build the registry evidence for the window between two scans.

    Parameters
    ----------
    events : list[dict]
        The derivation's events in parser-step order.
    first : int
        The number of events through the preceding scan, or zero.
    last : int
        The number of events through the current scan.

    Returns
    -------
    TransitionEvidence
        The adopted Merge and Move nodes before and after the window, each
        weighted by the scanned positions it dominates, with the ordered
        introductions inside the window.
    """

    def snapshot(prefix: list[dict]) -> state.Snapshot:
        boundary = sum(event["operation"] == "scan" for event in prefix)
        commitments = tuple(
            state.Commitment(id=_label(event["path"]), footprint=_dominated(event["path"], prefix))
            for event in prefix
            if event["operation"].startswith(("merge", "move"))
        )
        return state.Snapshot(boundary=boundary, commitments=commitments)

    introductions = tuple(
        state.TransitionEvent(
            direction="introduced",
            commitment=state.Commitment(
                id=_label(event["path"]), footprint=_dominated(event["path"], events[:index])
            ),
        )
        for index, event in enumerate(events[first:last], start=first)
        if event["operation"].startswith(("merge", "move"))
    )
    return state.TransitionEvidence(
        previous=snapshot(events[:first]), current=snapshot(events[:last]), trace=introductions
    )


class AdapterRegistryAgreementTest(unittest.TestCase):
    def test_completion_tree_aggregates_equal_the_registry_level_cells(self):
        rng = random.Random(20261221)
        trees = 0
        while trees < 300:
            hypothesis, admitted = _random_hypothesis(rng)
            graph = subproofs.subproof_graph(hypothesis, admitted)
            trees += bool(graph.footprints)
            evidence = state.OutstandingEvidence(current=_snapshot(graph))
            for weight in subproofs.WEIGHTS:
                aggregates = subproofs._aggregates(graph, weight)
                for column, aggregate in enumerate(subproofs.AGGREGATES):
                    cell = f"outstanding.{aggregate}.{weight}.level"
                    with self.subTest(cell=cell, footprints=dict(graph.footprints)):
                        self.assertEqual(
                            aggregates[column], state.evaluate(cell, evidence)
                        )

    def test_transport_closed_form_equals_the_registry_optimal_transport(self):
        rng = random.Random(1221)
        for _ in range(200):
            previous, current = _random_beams(rng)
            evidence = native.scan_measure_evidence(previous, current, 3)
            self.assertIsNotNone(evidence)
            _, revision = evidence
            for resolution in ("coarse", "fine"):
                cell = f"revision.{resolution}.ot"
                with self.subTest(cell=cell, previous=previous, current=current):
                    self.assertAlmostEqual(
                        native._transport(revision, resolution),
                        state.evaluate(cell, revision),
                        delta=1e-9,
                    )

    def test_window_transitions_equal_the_registry_transition_cells(self):
        rng = random.Random(2112)
        windows = 0
        for _ in range(200):
            events = _random_derivation(rng)
            ends = [
                index + 1
                for index, event in enumerate(events)
                if event["operation"] == "scan"
            ]
            for first, last in zip([0, *ends[:-1]], ends, strict=True):
                values = trace._transitions(events[first:last])
                evidence = _transition_evidence(events, first, last)
                for cell, value in zip(
                    trace.TRACE_TRANSITION_CELLS, values, strict=True
                ):
                    with self.subTest(cell=cell, events=events[:last]):
                        self.assertEqual(value, state.evaluate(cell, evidence))
                windows += 1
        self.assertGreater(windows, 200)

    def test_window_persistence_equals_the_registry_persistence_cells(self):
        rng = random.Random(1812)
        for _ in range(300):
            word = rng.randint(0, 6)
            before = rng.randint(0, 20)
            after = before + rng.randint(1, 6)
            previous = state.ClockPoint(word=word, step=before)
            current = state.ClockPoint(word=word + 1, step=after)
            closures = []
            for index in range(rng.randint(0, 5)):
                closed_step = rng.randint(before + 1, after)
                closed_word = rng.choice((word, word + 1))
                opened = state.ClockPoint(
                    word=rng.randint(0, closed_word),
                    step=rng.randint(0, closed_step),
                )
                closed = state.ClockPoint(word=closed_word, step=closed_step)
                closures.append(state.Lifetime(id=f"closed:{index}", opened=opened, closed=closed))
            queue = [
                SimpleNamespace(
                    path=(1,) * (depth + 1),
                    born=SimpleNamespace(
                        word=rng.randint(0, word + 1), step=rng.randint(0, after)
                    ),
                )
                for depth in range(rng.randint(0, 4))
            ]
            values = trace._persistence(
                SimpleNamespace(queue=queue), previous, current, tuple(closures)
            )
            open_lifetimes = tuple(
                state.Lifetime(
                    id=f"open:{index}",
                    opened=state.ClockPoint(word=item.born.word, step=item.born.step),
                )
                for index, item in enumerate(queue)
            )
            evidence = state.PersistenceEvidence(
                current=current, lifetimes=(*closures, *open_lifetimes), previous=previous
            )
            for cell, value in zip(trace.TRACE_PERSISTENCE_CELLS, values, strict=True):
                with self.subTest(cell=cell, closures=closures, queue=queue):
                    self.assertEqual(value, state.evaluate(cell, evidence))


if __name__ == "__main__":
    unittest.main()
