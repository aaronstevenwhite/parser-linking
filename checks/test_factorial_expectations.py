"""Checks for the matched expectation and parser-measure comparison inputs."""

import csv
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from examples.recordings.benchmarks.neural.factorial_predictors import (
    expectation_table,
    measure_table,
    verify_projections,
)
from examples.recordings.benchmarks.shared.candidate_projections import PROJECTIONS, compact_groups
from examples.recordings.benchmarks.shared.decompose_expectations import score_contexts
from examples.recordings.benchmarks.shared import expectation_scores
from examples.recordings.benchmarks.shared.expectation_scores import (
    log_sum,
    normalize,
    score_expectations,
)
from examples.recordings.benchmarks.shared.merge_candidates import merge
from examples.recordings.benchmarks.shared.parser_features import file_hash


def shifted_log_sum(shifted_terms, delta):
    """Return a log-sum that lowers the result for one list of terms.

    Parameters
    ----------
    shifted_terms : list[float]
        The terms whose log-sum is lowered.
    delta : float
        The amount subtracted from that log-sum, in nats.

    Returns
    -------
    Callable[[list[float]], float]
        A replacement for ``log_sum`` that agrees with it on every other list.
    """

    def replacement(terms):
        total = log_sum(terms)
        return total - delta if terms == shifted_terms else total

    return replacement


class ExpectationScoresTest(unittest.TestCase):
    def test_unambiguous_category_and_within_category_probability(self):
        words = {"oak": math.log(0.25), "elm": math.log(0.5), "run": math.log(0.25)}
        outcomes = {"oak": {"n": 1}, "elm": {"n": 1}, "run": {"v": 1}}
        score = score_expectations(words, outcomes, "oak")
        self.assertAlmostEqual(score.word, -math.log(0.25))
        self.assertAlmostEqual(score.formal, -math.log(0.75))
        self.assertAlmostEqual(score.lexical, -math.log(1 / 3))

    def test_ambiguity_and_coarsening(self):
        words = {"watch": 0.0, "look": 0.0, "seen": -math.inf}
        outcomes = {
            "watch": {"verb": 0.5, "noun": 0.5},
            "look": {"verb": 1.0},
            "seen": {"verb": 1.0},
        }
        fine = score_expectations(words, outcomes, "watch")
        coarse = score_expectations(
            words, dict.fromkeys(words, {"lexical": 1}), "watch"
        )
        self.assertAlmostEqual(fine.word, math.log(2))
        self.assertAlmostEqual(fine.formal, 0.5 * math.log(4 / 3))
        self.assertAlmostEqual(fine.formal + fine.lexical, coarse.lexical)
        self.assertEqual(coarse.formal, 0)

    def test_grouped_parser_counts_all_candidate_mass(self):
        words = [{"prefix": ["the"], "log_weights": {"oak": 0, "elm": 0, "runs": 0}}]
        parser = [
            {
                "prefix": ["the"],
                "groups": {
                    "trees": {"category": {"n": 1}},
                    "verbs": {"category": {"v": 1}},
                },
            }
        ]
        wanted = {("the",): {"oak", "elm"}}
        groups = {"oak": "trees", "elm": "trees", "runs": "verbs"}
        scores = score_contexts(words, parser, wanted, "category", groups)
        self.assertEqual(len(scores), 2)
        self.assertAlmostEqual(scores[("the",), "elm"].formal, -math.log(2 / 3))
        self.assertEqual(scores[("the",), "oak"], scores[("the",), "elm"])

    def test_compact_forecasts_keep_mass_for_each_word(self):
        weights = [{"prefix": [], "log_weights": {"elm": 0, "oak": -1, "rain": -3}}]
        groups = {"elm": "tree", "oak": "other_tree", "rain": "event"}
        noun = {projection: {"noun": 1.0} for projection in PROJECTIONS}
        event = {projection: {"unparsed": 1.0} for projection in PROJECTIONS}
        expanded = {"tree": noun, "other_tree": noun, "event": event}
        compact = compact_groups(expanded)
        self.assertEqual(len(compact["distributions"]), 2)
        wanted = {(): {"elm", "oak", "rain"}}
        for projection in PROJECTIONS:
            full = score_contexts(
                weights,
                [{"prefix": [], "groups": expanded}],
                wanted,
                projection,
                groups,
            )
            indexed = score_contexts(
                weights, [{"prefix": [], **compact}], wanted, projection, groups
            )
            for key, score in full.items():
                self.assertAlmostEqual(indexed[key].word, score.word)
                self.assertAlmostEqual(indexed[key].formal, score.formal)
                self.assertAlmostEqual(indexed[key].lexical, score.lexical)
                self.assertAlmostEqual(indexed[key].unparsed_mass, score.unparsed_mass)

    def test_merge_retains_the_compact_forecast_header(self):
        header = (
            '{"candidate_groups":{"elm":"trees"},'
            '"representation":"indexed-distributions"}\n'
        )
        observations = {(): {"elm"}, ("the",): {"elm"}}
        compact = compact_groups(
            {"trees": {name: {"noun": 1.0} for name in PROJECTIONS}}
        )
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            shards = [root / f"shard-{i}.jsonl" for i in range(2)]
            rows = [json.dumps({"prefix": prefix, **compact}) + "\n" for prefix in observations]
            for shard, row in zip(shards, rows, strict=True):
                shard.write_text(header + row, encoding="utf-8")
            output = root / "forecast.jsonl"
            self.assertEqual(
                merge(output, shards, observations, ["elm"], grouped_parser=True), 2
            )
            self.assertEqual(output.read_bytes(), (header + "".join(rows)).encode())

    def test_rejects_missing_support_malformed_distributions_and_impossible_words(self):
        with self.assertRaisesRegex(ValueError, "supports differ"):
            score_expectations({"w": 0}, {"a": {"noun": 1}}, "w")
        with self.assertRaisesRegex(ValueError, "Invalid parser distribution"):
            score_expectations({"w": 0}, {"w": {"noun": 0.5}}, "w")
        with self.assertRaisesRegex(ValueError, "positive candidate mass"):
            score_expectations(
                {"w": 0, "x": -math.inf},
                {
                    "w": {"noun": 1},
                    "x": {"noun": 1},
                },
                "x",
            )


    def test_decomposition_tolerance_is_absolute_at_high_surprisal(self):
        # The observed word has 40 nats and is alone in its group, which puts
        # equal mass on two parser outcomes that no other word shares. Each
        # outcome's prior then equals the word's joint mass, so lowering both
        # priors by delta raises the formal score by delta while the clipped
        # lexical terms stay at zero.
        weights = {"w": -40.0, "x": 0.0}
        outcomes = {"w": {"a": 0.5, "b": 0.5}, "x": {"c": 1.0}}
        prior = [normalize(weights)["w"] + math.log(0.5)]
        for delta, accepted in ((5e-9, True), (3e-8, False)):
            with self.subTest(delta=delta):
                with mock.patch.object(
                    expectation_scores,
                    "log_sum",
                    side_effect=shifted_log_sum(prior, delta),
                ):
                    if accepted:
                        score = score_expectations(weights, outcomes, "w")
                        self.assertAlmostEqual(score.word, 40.0, delta=1e-12)
                        self.assertAlmostEqual(
                            score.formal + score.lexical - score.word,
                            delta,
                            delta=1e-12,
                        )
                    else:
                        with self.assertRaisesRegex(ValueError, "disagrees"):
                            score_expectations(weights, outcomes, "w")


class PredictorTableTest(unittest.TestCase):
    def write_table(self, directory, stem, columns, values):
        path = directory / (stem + ".tsv")
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream, delimiter="\t")
            writer.writerow(("run_id", "word_id", *columns))
            writer.writerow(("r", "w", *values))
        (directory / (stem + ".json")).write_text(
            json.dumps(
                {
                    "features_sha256": file_hash(path),
                    "events_sha256": "events",
                }
            ),
            encoding="utf-8",
        )

    def test_pairing_scores_and_digests(self):
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root)
            columns = (
                "matched_word_surprisal",
                "formal_belief_update",
                "conditional_lexical_surprisal",
                "expectations_unavailable",
            )
            self.write_table(directory, "expectation_scores", columns, (3, 2, 1, 0))
            self.assertEqual(
                expectation_table(directory, "events")[0][("r", "w")], (3, 2, 1, 0)
            )
            with self.assertRaisesRegex(ValueError, "digests disagree"):
                expectation_table(directory, "different")
            self.write_table(directory, "expectation_scores", columns, (3, 1, 1, 0))
            with self.assertRaisesRegex(ValueError, "invalid decomposition"):
                expectation_table(directory, "events")

    def test_decomposition_bound_is_absolute_at_high_surprisal(self):
        columns = (
            "matched_word_surprisal",
            "formal_belief_update",
            "conditional_lexical_surprisal",
            "expectations_unavailable",
        )
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root)
            self.write_table(
                directory, "expectation_scores", columns, (40.0, 30.000000005, 10.0, 0)
            )
            self.assertEqual(len(expectation_table(directory, "events")[0]), 1)
            self.write_table(
                directory, "expectation_scores", columns, (40.0, 30.00000003, 10.0, 0)
            )
            with self.assertRaisesRegex(ValueError, "invalid decomposition"):
                expectation_table(directory, "events")

    def test_nested_projections_preserve_the_word_law(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            dataset = root / "recording"
            dataset.mkdir()
            events = dataset / "events.tsv"
            events.write_text("run_id\tword_id\nr\tw\n", encoding="utf-8")
            columns = (
                "matched_word_surprisal",
                "formal_belief_update",
                "conditional_lexical_surprisal",
                "expectations_unavailable",
            )

            def write(projection, scores):
                directory = root / projection / dataset.name
                directory.mkdir(parents=True, exist_ok=True)
                self.write_table(directory, "expectation_scores", columns, scores)
                path = directory / "expectation_scores.json"
                metadata = json.loads(path.read_text())
                for key in (
                    "model",
                    "revision",
                    "parser",
                    "parser_revision",
                    "support",
                    "protocol",
                    "word_weights_sha256",
                    "parser_probabilities_sha256",
                ):
                    metadata[key] = "shared"
                metadata.update(projection=projection, events_sha256=file_hash(events))
                path.write_text(json.dumps(metadata))

            write("category", (3, 1, 2, 0))
            write("features", (3, 2, 1, 0))
            write("operations", (3, 3, 0, 0))
            self.assertEqual(verify_projections(dataset, root), 1)
            write("operations", (3, 1, 2, 0))
            with self.assertRaisesRegex(ValueError, "invalid coarsening"):
                verify_projections(dataset, root)

    def test_unavailable_value_requires_a_zero_amplitude(self):
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root)
            self.write_table(
                directory, "factorial_measures", ("cell", "cell.unavailable"), (0, 1)
            )
            self.assertEqual(
                measure_table(directory, ("cell",), "events")[0][("r", "w")], (0, 1)
            )
            self.write_table(
                directory, "factorial_measures", ("cell", "cell.unavailable"), (1, 1)
            )
            with self.assertRaisesRegex(ValueError, "unavailable measure has a value"):
                measure_table(directory, ("cell",), "events")


if __name__ == "__main__":
    unittest.main()
