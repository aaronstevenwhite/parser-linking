from collections import Counter
from itertools import combinations
from math import inf, log
import random
from types import SimpleNamespace
import unittest

from examples.recordings.benchmarks.neural.factorial_retrieval import retrieval_evidence
from examples.recordings.benchmarks.shared import factorial_state as state


def commitment(key, *positions):
    return state.Commitment(key, frozenset(positions))


class RetrievalCueTest(unittest.TestCase):
    def test_selector_cue_uses_grammar_without_removing_competitors(self):
        parser = SimpleNamespace(
            nodes={
                1: {("left", 5): 3},
                2: {("cat", 5): 4},
                8: {("cat", 6): 9},
            }
        )
        movers = (
            SimpleNamespace(cursor=2, born=SimpleNamespace(word=1)),
            SimpleNamespace(cursor=8, born=SimpleNamespace(word=1)),
        )
        observation = retrieval_evidence(
            parser,
            SimpleNamespace(cursor=1, movers=movers),
            3,
            0,
            4,
            0,
            SimpleNamespace(word=2),
        )
        self.assertEqual(tuple(target.id for target in observation.targets), ("0", "1"))
        self.assertAlmostEqual(
            state.evaluate("retrieval.recency.surprisal", observation), log(2)
        )
        self.assertLess(
            state.evaluate("retrieval.grammar.surprisal", observation), log(2)
        )

    def test_resolution_uses_step_order_before_measuring_word_age(self):
        evidence = state.PersistenceEvidence(
            state.ClockPoint(word=3, step=7),
            (
                state.Lifetime(
                    "silent",
                    state.ClockPoint(word=0, step=1),
                    state.ClockPoint(word=2, step=6),
                ),
            ),
            state.ClockPoint(word=2, step=5),
        )
        self.assertEqual(state.evaluate("persistence.resolved.sum.word", evidence), 2)


class FactorialMeasuresTest(unittest.TestCase):
    def setUp(self):
        self.previous = state.Snapshot(
            3,
            (commitment("a", 0), commitment("d", 1), commitment("e", 0, 1, 2)),
            (("a", "d"),),
        )
        self.current = state.Snapshot(
            4,
            (
                commitment("a", 0, 1),
                commitment("b", 2),
                commitment("c", 3),
                commitment("d", 0, 3),
            ),
            (("a", "b"), ("b", "c")),
        )
        self.prior = state.Posterior(
            3,
            (
                state.Alternative("a", "red", 1),
                state.Alternative("b", "red", 1),
                state.Alternative("c", "blue", 2),
            ),
        )
        self.posterior = state.Posterior(
            4,
            (
                state.Alternative("a", "red", 3),
                state.Alternative("b", "red", 1),
                state.Alternative("c", "blue", 0),
            ),
        )
        self.scored = set()

    def assert_cells(self, block, evidence, expected):
        for key, value in expected.items():
            ident = f"{block}.{key}"
            with self.subTest(cell=ident):
                actual = state.evaluate(ident, evidence)
                if isinstance(value, float):
                    self.assertAlmostEqual(actual, value, places=12)
                else:
                    self.assertEqual(actual, value)
                self.scored.add(ident)

    def test_every_cell(self):
        self.assertEqual(
            Counter(cell.block for cell in state.MEASURE_CELLS),
            dict(
                outstanding=12,
                transition=8,
                persistence=8,
                uncertainty=8,
                revision=4,
                retrieval=4,
            ),
        )
        self.assertEqual(len(state.MEASURE_CELLS), len(state.CELLS_BY_ID))
        self.assert_cells(
            "outstanding",
            state.OutstandingEvidence(self.current, self.previous),
            {
                "total_load.unit.level": 4,
                "total_load.unit.change": 1,
                "total_load.footprint.level": 6,
                "total_load.footprint.change": 1,
                "critical_path.unit.level": 3,
                "critical_path.unit.change": 1,
                "critical_path.footprint.level": 4,
                "critical_path.footprint.change": 1,
                "width.unit.level": 2,
                "width.unit.change": 0,
                "width.footprint.level": 4,
                "width.footprint.change": 0,
            },
        )
        events = (
            state.TransitionEvent("introduced", commitment("x", 0, 1, 2, 3)),
            state.TransitionEvent("introduced", commitment("b", 2)),
            state.TransitionEvent("withdrawn", commitment("e", 0, 1, 2, 3)),
            state.TransitionEvent("introduced", commitment("c", 3)),
            state.TransitionEvent("withdrawn", commitment("x", 1, 3)),
        )
        self.assert_cells(
            "transition",
            state.TransitionEvidence(self.previous, self.current, events),
            {
                "introduced.endpoint.unit": 2,
                "introduced.endpoint.footprint": 2,
                "withdrawn.endpoint.unit": 1,
                "withdrawn.endpoint.footprint": 3,
                "introduced.trace.unit": 3,
                "introduced.trace.footprint": 6,
                "withdrawn.trace.unit": 2,
                "withdrawn.trace.footprint": 6,
            },
        )
        at = state.ClockPoint
        self.assert_cells(
            "persistence",
            state.PersistenceEvidence(
                current=at(4, 12),
                previous=at(3, 8),
                lifetimes=(
                    state.Lifetime("a", at(2, 3)),
                    state.Lifetime("b", at(4, 11)),
                    state.Lifetime("c", at(0, 1), at(4, 9)),
                    state.Lifetime("d", at(3, 7), at(4, 12)),
                    state.Lifetime("e", at(1, 2), at(3, 7)),
                    state.Lifetime("f", at(5, 13)),
                ),
            ),
            {
                "open.sum.word": 2,
                "open.max.word": 2,
                "open.sum.step": 10,
                "open.max.step": 9,
                "resolved.sum.word": 5,
                "resolved.max.word": 4,
                "resolved.sum.step": 13,
                "resolved.max.step": 8,
            },
        )
        h = -0.75 * log(0.75) - 0.25 * log(0.25)
        self.assert_cells(
            "uncertainty",
            state.UncertaintyEvidence(self.posterior, self.prior),
            {
                "coarse.shannon.level": 0.0,
                "coarse.shannon.reduction": log(2),
                "coarse.min_entropy.level": 0.0,
                "coarse.min_entropy.reduction": log(2),
                "fine.shannon.level": h,
                "fine.shannon.reduction": 1.5 * log(2) - h,
                "fine.min_entropy.level": -log(0.75),
                "fine.min_entropy.reduction": log(2) + log(0.75),
            },
        )
        self.assert_cells(
            "revision",
            state.RevisionEvidence(
                self.prior,
                self.posterior,
                coarse_costs={("red", "red"): 0.0, ("blue", "red"): 3.0},
                fine_costs={
                    (row, col): abs(ord(row) - ord(col))
                    for row in "abc"
                    for col in "ab"
                },
            ),
            {
                "coarse.js": 0.25 * log(2 / 3) + 0.25 * log(2) + 0.5 * log(4 / 3),
                "coarse.ot": 1.5,
                "fine.js": 0.125 * log(0.5) + 0.25 * log(2) + 0.375 * log(1.5),
                "fine.ot": 1.0,
            },
        )
        self.assert_cells(
            "retrieval",
            state.RetrievalEvidence(
                (
                    state.RetrievalTarget("a", log(3), 0.0),
                    state.RetrievalTarget("b", 0.0, log(3)),
                    state.RetrievalTarget("c", -inf, -inf),
                ),
                realized="b",
            ),
            {
                "recency.surprisal": log(4),
                "recency.entropy": h,
                "grammar.surprisal": -log(0.75),
                "grammar.entropy": h,
            },
        )
        self.assertEqual(self.scored, set(state.CELLS_BY_ID))

    def test_weighted_flow_matches_exhaustive_small_dags(self):
        rng = random.Random(29)
        n = 7
        for _ in range(50):
            weights = tuple(rng.randrange(5) for _ in range(n))
            edges = {(i, j) for i, j in combinations(range(n), 2) if rng.random() < 0.3}
            reachable = set(edges)
            for k in range(n):
                reachable |= {
                    (i, j)
                    for i, j in combinations(range(n), 2)
                    if (i, k) in reachable and (k, j) in reachable
                }
            size = max(
                sum(weights[i] for i in subset)
                for r in range(n + 1)
                for subset in combinations(range(n), r)
                if not any(pair in reachable for pair in combinations(subset, 2))
            )
            snapshot = state.Snapshot(
                4,
                tuple(commitment(str(i), *range(w)) for i, w in enumerate(weights)),
                tuple((str(i), str(j)) for i, j in sorted(edges)),
            )
            self.assertEqual(
                state.evaluate(
                    "outstanding.width.footprint.level",
                    state.OutstandingEvidence(snapshot),
                ),
                size,
            )

    def test_large_integer_weights_do_not_require_copies(self):
        n = 600
        # Direct unit tests can exercise weights larger than an actual observation prefix.
        dag = state._dag(
            tuple(map(str, range(n))), tuple((str(i - 1), str(i)) for i in range(1, n))
        )
        weights = tuple(2**45 + i for i in range(n))
        self.assertEqual(state._critical_path(dag, weights), sum(weights))
        self.assertEqual(state._width(dag, weights), max(weights))

    def test_empty_and_signed_measures(self):
        current = state.Snapshot(4, (), ())
        evidence = state.OutstandingEvidence(current, self.previous)
        self.assertEqual(
            state.evaluate("outstanding.width.footprint.level", evidence), 0
        )
        self.assertEqual(
            state.evaluate("outstanding.critical_path.unit.change", evidence), -2
        )
        at = state.ClockPoint
        persistence = state.PersistenceEvidence(at(4, 5), (), at(3, 3))
        self.assertEqual(state.evaluate("persistence.open.max.step", persistence), 0)
        self.assertEqual(
            state.evaluate("persistence.resolved.sum.word", persistence), 0
        )
        self.assertEqual(
            state.evaluate(
                "outstanding.total_load.unit.level", state.OutstandingEvidence(current)
            ),
            0,
        )

    def test_incomplete_or_inconsistent_evidence_is_rejected(self):
        a = commitment("a", 0)
        with self.assertRaisesRegex(ValueError, "acyclic"):
            state.Snapshot(1, (a,), (("a", "a"),))
        with self.assertRaisesRegex(ValueError, "outside"):
            state.Snapshot(1, (a,), (("a", "unknown"),))
        with self.assertRaisesRegex(ValueError, "observed prefix"):
            state.Snapshot(0, (a,), ())
        unknown = state.OutstandingEvidence(state.Snapshot(1, (state.Commitment("a"),)))
        with self.assertRaisesRegex(state.UnavailableMeasure, "footprint"):
            state.evaluate("outstanding.total_load.footprint.level", unknown)
        with self.assertRaisesRegex(state.UnavailableMeasure, "precedence"):
            state.evaluate("outstanding.width.unit.level", unknown)
        with self.assertRaisesRegex(state.UnavailableMeasure, "predecessor"):
            state.evaluate("outstanding.total_load.unit.change", unknown)
        with self.assertRaisesRegex(ValueError, "immediately preceding"):
            state.evaluate(
                "outstanding.total_load.unit.change",
                state.OutstandingEvidence(self.current, state.Snapshot(1, (a,))),
            )
        with self.assertRaisesRegex(ValueError, "does not reproduce"):
            state.TransitionEvidence(self.previous, self.current, ())
        with self.assertRaisesRegex(state.UnavailableMeasure, "complete ordered"):
            state.evaluate(
                "transition.introduced.trace.unit",
                state.TransitionEvidence(self.previous, self.current),
            )
        with self.assertRaisesRegex(state.UnavailableMeasure, "step coordinate"):
            state.evaluate(
                "persistence.open.sum.step",
                state.PersistenceEvidence(state.ClockPoint(word=1), ()),
            )
        with self.assertRaisesRegex(state.UnavailableMeasure, "coarse projection"):
            state.evaluate(
                "uncertainty.coarse.shannon.level",
                state.UncertaintyEvidence(
                    state.Posterior(1, (state.Alternative("candidate", None, 2.0),))
                ),
            )
        with self.assertRaisesRegex(state.UnavailableMeasure, "Transport costs"):
            state.evaluate(
                "revision.fine.ot", state.RevisionEvidence(self.prior, self.posterior)
            )
        with self.assertRaisesRegex(state.UnavailableMeasure, "realized"):
            state.evaluate(
                "retrieval.grammar.surprisal",
                state.RetrievalEvidence((state.RetrievalTarget("a", 0.0, 0.0),)),
            )

    def test_retrieval_surprisal_survives_probability_underflow(self):
        evidence = state.RetrievalEvidence(
            (
                state.RetrievalTarget("old", -1200.0, -inf),
                state.RetrievalTarget("new", 1300.0, 0.0),
            ),
            "old",
        )
        self.assertEqual(state.evaluate("retrieval.recency.surprisal", evidence), 2500)
        self.assertEqual(state.evaluate("retrieval.grammar.surprisal", evidence), inf)
        self.assertEqual(state.evaluate("retrieval.grammar.entropy", evidence), 0)


if __name__ == "__main__":
    unittest.main()
