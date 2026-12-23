"""Check committed trial ranges, dense observations, and held-out split membership."""

import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from scipy.special import expit

from examples.recordings.benchmarks.behavioral.behavior_benchmark import BehaviorScores, Prediction, _splits
from examples.recordings.benchmarks.behavioral.behavior_data import EVENT_COLUMNS, StimulusWord, _record, read_benchmark


class BehaviorBenchmarkTest(unittest.TestCase):
    def setUp(self):
        self.words = [
            StimulusWord(run="natural-stories-1", ordinal=1, form="There", sentence="1", within=1),
            StimulusWord(run="natural-stories-2", ordinal=1, form="Here", sentence="1", within=1),
            StimulusWord(run="natural-stories-9", ordinal=1, form="Now", sentence="1", within=1),
        ]
        self.data = {
            "participants": np.asarray([0, 1, 2, 2]),
            "stimuli": np.asarray([0, 2, 0, 1]),
            "groups": np.asarray([1, 7, 8]),
            "y_a": np.asarray([0.2, 0.4, 0.3, 0.5]),
            "y_b": np.full(4, np.nan),
            "time_s": np.asarray([0.2, 0.4, 0.3, 0.5]),
        }
        self.protocol = {
            "items": {"validation": [9], "assessment": [2]},
            "reader_buckets": {
                "train": list(range(6)),
                "validation": [6, 7],
                "assessment": [8, 9],
            },
        }

    def test_assessment_requires_both_a_new_story_and_a_new_reader(self):
        folds = _splits(self.words, self.data, self.protocol, self.data["y_a"])
        self.assertEqual(folds["train"].tolist(), [True, False, False, False])
        self.assertEqual(folds["validation"].tolist(), [False, True, False, False])
        self.assertEqual(folds["refit"].tolist(), [True, True, False, False])
        self.assertEqual(folds["assessment"].tolist(), [False, False, False, True])
        self.assertEqual(folds["reader_holdout"].tolist(), [False, False, True, False])

    def test_scoring_program_returns_per_observation_values(self):
        scores = BehaviorScores()
        durations = np.asarray([1.0, 2.0])
        density = scores.contributions(Prediction(target=durations, center=np.log(durations), variance=1.0))
        np.testing.assert_allclose(
            density, -0.5 * np.log(2 * np.pi) - np.log(durations)
        )
        with self.assertRaisesRegex(ValueError, "InvalidObservation"):
            scores.contributions(Prediction(target=np.asarray([1.0, 0.0]), center=np.zeros(2), variance=1.0))
        with self.assertRaisesRegex(ValueError, "InvalidParameters"):
            scores.contributions(Prediction(target=durations, center=np.log(durations), variance=0.0))

        fixated = np.asarray([1, 0])
        mass = scores.contributions(Prediction(target=fixated, center=np.log([1.0, 3.0]), variance=None))
        np.testing.assert_allclose(mass, np.log([0.5, 0.25]))

        lags = scores.lags(np.asarray([0, 0, 1, 1]), np.asarray([2.0, 3.0, 5.0, 7.0]))
        np.testing.assert_array_equal(lags, [[2, 3, 5, 7], [0, 2, 0, 5], [0, 0, 0, 0]])

        nodes, weights = np.polynomial.hermite.hermgauss(9)
        means, scale = np.asarray([-2.0, 0.0, 3.0]), 1.25
        expected = expit(means[:, None] + np.sqrt(2.0) * scale * nodes) @ weights
        np.testing.assert_allclose(
            scores.reader_probability(means, scale), expected / np.sqrt(np.pi),
            rtol=1e-14, atol=1e-14,
        )

    def test_read_roundtrip_and_artifact_integrity(self):
        with TemporaryDirectory() as tmp:
            stage = Path(tmp)
            with (stage / "events.tsv").open(
                "w", newline="", encoding="utf-8"
            ) as stream:
                writer = csv.writer(stream, delimiter="\t")
                writer.writerow(EVENT_COLUMNS)
                writer.writerows(
                    (w.run, w.ordinal, w.form, w.sentence, w.within) for w in self.words
                )
            np.savez_compressed(stage / "responses.npz", **self.data)
            (stage / "split.json").write_text(
                json.dumps(self.protocol), encoding="utf-8"
            )
            commit = _record("spr", stage, self.words, self.data)
            corpus, words, data, settings, _, snapshot = read_benchmark(stage)
            self.assertEqual(snapshot, commit)
            self.assertEqual(
                (corpus, words, settings), ("spr", self.words, self.protocol)
            )
            np.testing.assert_array_equal(data["y_a"], self.data["y_a"])
            with (stage / "responses.npz").open("ab") as stream:
                stream.write(b"changed")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                read_benchmark(stage)
