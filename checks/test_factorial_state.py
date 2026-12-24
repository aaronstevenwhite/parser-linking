from collections import Counter
from itertools import combinations
from math import inf, log
import random
from types import SimpleNamespace
import unittest

import didactic.api as dx

from examples.recordings.benchmarks.neural.factorial_retrieval import retrieval_evidence
from examples.recordings.benchmarks.shared import factorial_state as state


def commitment(key, *positions):
    return state.Commitment(id=key, footprint=frozenset(positions))


def at(word, step):
    return state.ClockPoint(word=word, step=step)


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
            current=state.ClockPoint(word=3, step=7),
            lifetimes=(
                state.Lifetime(
                    id="silent",
                    opened=state.ClockPoint(word=0, step=1),
                    closed=state.ClockPoint(word=2, step=6),
                ),
            ),
            previous=state.ClockPoint(word=2, step=5),
        )
        self.assertEqual(state.evaluate("persistence.resolved.sum.word", evidence), 2)


class FactorialMeasuresTest(unittest.TestCase):
    def setUp(self):
        self.previous = state.Snapshot(
            boundary=3,
            commitments=(commitment("a", 0), commitment("d", 1), commitment("e", 0, 1, 2)),
            precedence=(("a", "d"),),
        )
        self.current = state.Snapshot(
            boundary=4,
            commitments=(
                commitment("a", 0, 1),
                commitment("b", 2),
                commitment("c", 3),
                commitment("d", 0, 3),
            ),
            precedence=(("a", "b"), ("b", "c")),
        )
        self.prior = state.Posterior(
            boundary=3,
            alternatives=(
                state.Alternative(fine_id="a", coarse_id="red", mass=1),
                state.Alternative(fine_id="b", coarse_id="red", mass=1),
                state.Alternative(fine_id="c", coarse_id="blue", mass=2),
            ),
        )
        self.posterior = state.Posterior(
            boundary=4,
            alternatives=(
                state.Alternative(fine_id="a", coarse_id="red", mass=3),
                state.Alternative(fine_id="b", coarse_id="red", mass=1),
                state.Alternative(fine_id="c", coarse_id="blue", mass=0),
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
            state.OutstandingEvidence(current=self.current, previous=self.previous),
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
            state.TransitionEvent(direction="introduced", commitment=commitment("x", 0, 1, 2, 3)),
            state.TransitionEvent(direction="introduced", commitment=commitment("b", 2)),
            state.TransitionEvent(direction="withdrawn", commitment=commitment("e", 0, 1, 2, 3)),
            state.TransitionEvent(direction="introduced", commitment=commitment("c", 3)),
            state.TransitionEvent(direction="withdrawn", commitment=commitment("x", 1, 3)),
        )
        self.assert_cells(
            "transition",
            state.TransitionEvidence(previous=self.previous, current=self.current, trace=events),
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
        self.assert_cells(
            "persistence",
            state.PersistenceEvidence(
                current=at(4, 12),
                previous=at(3, 8),
                lifetimes=(
                    state.Lifetime(id="a", opened=at(2, 3)),
                    state.Lifetime(id="b", opened=at(4, 11)),
                    state.Lifetime(id="c", opened=at(0, 1), closed=at(4, 9)),
                    state.Lifetime(id="d", opened=at(3, 7), closed=at(4, 12)),
                    state.Lifetime(id="e", opened=at(1, 2), closed=at(3, 7)),
                    state.Lifetime(id="f", opened=at(5, 13)),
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
            state.UncertaintyEvidence(current=self.posterior, previous=self.prior),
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
                previous=self.prior,
                current=self.posterior,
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
                targets=(
                    state.RetrievalTarget(id="a", recency_logit=log(3), grammar_logit=0.0),
                    state.RetrievalTarget(id="b", recency_logit=0.0, grammar_logit=log(3)),
                    state.RetrievalTarget(id="c", recency_logit=-inf, grammar_logit=-inf),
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
                boundary=4,
                commitments=tuple(commitment(str(i), *range(w)) for i, w in enumerate(weights)),
                precedence=tuple((str(i), str(j)) for i, j in sorted(edges)),
            )
            self.assertEqual(
                state.evaluate(
                    "outstanding.width.footprint.level", state.OutstandingEvidence(current=snapshot)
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
        current = state.Snapshot(boundary=4, commitments=(), precedence=())
        evidence = state.OutstandingEvidence(current=current, previous=self.previous)
        self.assertEqual(
            state.evaluate("outstanding.width.footprint.level", evidence), 0
        )
        self.assertEqual(
            state.evaluate("outstanding.critical_path.unit.change", evidence), -2
        )
        persistence = state.PersistenceEvidence(current=at(4, 5), lifetimes=(), previous=at(3, 3))
        self.assertEqual(state.evaluate("persistence.open.max.step", persistence), 0)
        self.assertEqual(
            state.evaluate("persistence.resolved.sum.word", persistence), 0
        )
        self.assertEqual(
            state.evaluate(
                "outstanding.total_load.unit.level", state.OutstandingEvidence(current=current)
            ),
            0,
        )

    def test_incomplete_or_inconsistent_evidence_is_rejected(self):
        a = commitment("a", 0)
        with self.assertRaisesRegex(dx.ValidationError, "acyclic"):
            state.Snapshot(boundary=1, commitments=(a,), precedence=(("a", "a"),))
        with self.assertRaisesRegex(dx.ValidationError, "outside"):
            state.Snapshot(boundary=1, commitments=(a,), precedence=(("a", "unknown"),))
        with self.assertRaisesRegex(dx.ValidationError, "observed prefix"):
            state.Snapshot(boundary=0, commitments=(a,), precedence=())
        unknown = state.OutstandingEvidence(
            current=state.Snapshot(boundary=1, commitments=(state.Commitment(id="a"),))
        )
        with self.assertRaisesRegex(state.UnavailableMeasure, "footprint"):
            state.evaluate("outstanding.total_load.footprint.level", unknown)
        with self.assertRaisesRegex(state.UnavailableMeasure, "precedence"):
            state.evaluate("outstanding.width.unit.level", unknown)
        with self.assertRaisesRegex(state.UnavailableMeasure, "predecessor"):
            state.evaluate("outstanding.total_load.unit.change", unknown)
        with self.assertRaisesRegex(ValueError, "immediately preceding"):
            state.evaluate(
                "outstanding.total_load.unit.change",
                state.OutstandingEvidence(
                    current=self.current, previous=state.Snapshot(boundary=1, commitments=(a,))
                ),
            )
        with self.assertRaisesRegex(dx.ValidationError, "does not reproduce"):
            state.TransitionEvidence(previous=self.previous, current=self.current, trace=())
        with self.assertRaisesRegex(state.UnavailableMeasure, "complete ordered"):
            state.evaluate(
                "transition.introduced.trace.unit",
                state.TransitionEvidence(previous=self.previous, current=self.current),
            )
        with self.assertRaisesRegex(state.UnavailableMeasure, "step coordinate"):
            state.evaluate(
                "persistence.open.sum.step",
                state.PersistenceEvidence(current=state.ClockPoint(word=1), lifetimes=()),
            )
        with self.assertRaisesRegex(state.UnavailableMeasure, "coarse projection"):
            state.evaluate(
                "uncertainty.coarse.shannon.level",
                state.UncertaintyEvidence(
                    current=state.Posterior(
                        boundary=1,
                        alternatives=(
                            state.Alternative(fine_id="candidate", coarse_id=None, mass=2.0),
                        ),
                    )
                ),
            )
        with self.assertRaisesRegex(state.UnavailableMeasure, "Transport costs"):
            state.evaluate(
                "revision.fine.ot", state.RevisionEvidence(previous=self.prior, current=self.posterior)
            )
        with self.assertRaisesRegex(state.UnavailableMeasure, "realized"):
            state.evaluate(
                "retrieval.grammar.surprisal",
                state.RetrievalEvidence(
                    targets=(state.RetrievalTarget(id="a", recency_logit=0.0, grammar_logit=0.0),)
                ),
            )

    def test_revision_evidence_needs_adjacent_boundaries(self):
        alternatives = (state.Alternative(fine_id="a", coarse_id="red", mass=1.0),)
        adjacent = state.RevisionEvidence(
            previous=state.Posterior(boundary=1, alternatives=alternatives),
            current=state.Posterior(boundary=2, alternatives=alternatives),
        )
        self.assertEqual((adjacent.previous.boundary, adjacent.current.boundary), (1, 2))
        for later in (1, 3):
            with self.assertRaisesRegex(dx.ValidationError, "immediately preceding"):
                state.RevisionEvidence(
                    previous=state.Posterior(boundary=1, alternatives=alternatives),
                    current=state.Posterior(boundary=later, alternatives=alternatives),
                )

    def test_retrieval_surprisal_survives_probability_underflow(self):
        evidence = state.RetrievalEvidence(
            targets=(
                state.RetrievalTarget(id="old", recency_logit=-1200.0, grammar_logit=-inf),
                state.RetrievalTarget(id="new", recency_logit=1300.0, grammar_logit=0.0),
            ),
            realized="old",
        )
        self.assertEqual(state.evaluate("retrieval.recency.surprisal", evidence), 2500)
        self.assertEqual(state.evaluate("retrieval.grammar.surprisal", evidence), inf)
        self.assertEqual(state.evaluate("retrieval.grammar.entropy", evidence), 0)


if __name__ == "__main__":
    unittest.main()
