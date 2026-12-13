"""Check the QVR scoring programs and the acquisition clock used by the examples."""

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "recordings"


class RecordingModelsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(EXAMPLES))
        try:
            import fit_recording
        finally:
            sys.path.pop(0)
        cls.fit_recording = fit_recording
        cls.qvr = fit_recording.QVR()

    def test_fit_refuses_parser_tables_from_a_different_input(self):
        module = self.fit_recording
        word = SimpleNamespace(
            word_id="w1", sentence_id="s1", position_in_sentence=1, word="had"
        )
        recording = SimpleNamespace(run_id="r1", words=[word])
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            events = directory / "events.tsv"
            header = "run_id\tword_id\tsentence_id\tposition_in_sentence\tword\tonset_s\tduration_s\n"
            events.write_text(
                header + "r1\tw1\ts1\t1\thad\t0.1\t0.2\n", encoding="utf-8"
            )
            features = directory / "parser_features.tsv"
            fields = (
                "run_id",
                "word_id",
                *module.PARSER_CONTROLS,
                *module.PARSER_MEASURES,
            )
            feature_text = "\t".join(fields) + "\nr1\tw1\t0\t0\t2.0\t0.0\n"
            features.write_text(feature_text, encoding="utf-8")
            provenance = {
                "events_sha256": module.file_hash(events),
                "features_sha256": module.file_hash(features),
            }
            (directory / "parser_provenance.json").write_text(
                json.dumps(provenance), encoding="utf-8"
            )
            result, _ = module.read_parser_features(directory, [recording])
            self.assertEqual(result[("r1", "w1")], (0.0, 0.0, 2.0, 0.0))

            word.word = "has"
            with self.assertRaisesRegex(ValueError, "match the words"):
                module.read_parser_features(directory, [recording])
            word.word = "had"
            features.write_text(feature_text.replace("2.0", "1.0"), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "match the digests"):
                module.read_parser_features(directory, [recording])

    def test_scores_and_predictions_use_the_same_model(self):
        x = np.linspace(-1, 1, 48).reshape(24, 2)
        shaped = np.sin(np.arange(24))
        for family, values in (
            ("duration", np.exp(0.4 + 0.2 * shaped)),
            ("fixation", np.arange(24) % 3 == 0),
            ("amplitude", 1e-12 * (0.2 + shaped)),
        ):
            with self.subTest(family=family):
                expected, report = self.fit_recording.fit(
                    self.qvr, family, x, values, ["x0", "x1"], 18, 2.0
                )
                self.assertEqual(expected.shape, values.shape)
                self.assertTrue(np.isfinite(report["heldout_mean_log_density"]))

    def test_source_ridge_matches_the_sensor_level_normal_equations(self):
        sys.path.insert(0, str(EXAMPLES))
        try:
            from fit_meeg_pool import Moments, Run, coefficients
        finally:
            sys.path.pop(0)
        design = np.asarray([[1.0, 2.0], [1.0, 0.0], [0.0, 1.0]])
        known = np.asarray([[0.5, -0.6], [0.9, 0.2]])
        first = np.asarray([[1.0, 0.7], [0.1, 1.0], [0.1, -0.1]])
        second = np.asarray([[1.0, 0.1], [0.8, 0.2], [0.3, 1.0]])
        records = []
        system = []
        targets = []
        for field in (first, second):
            response = design @ known @ field.T
            run = Run("run", "train", design, response, field, np.eye(3), np.ones(3), 2)
            records.append(
                Moments(
                    run,
                    design.T @ design,
                    design.T @ response,
                    (response**2).sum(axis=0),
                    field,
                    len(design),
                )
            )
            system.append(np.kron(design, field))
            targets.append(response.ravel())
        estimate, _ = coefficients(records, (0, 1), 0.03, 1, 0.2)
        a = np.concatenate(system)
        y = np.concatenate(targets)
        expected = np.linalg.solve(
            a.T @ a + 6 * np.diag([0.03, 0.03, 0.2, 0.2]),
            a.T @ y,
        ).reshape(estimate.shape)
        np.testing.assert_allclose(estimate, expected, atol=1e-8)

    def test_pool_counts_acquisitions_instead_of_story_segments(self):
        sys.path.insert(0, str(EXAMPLES))
        try:
            from fit_meeg_pool import coverage, read_runs
        finally:
            sys.path.pop(0)
        selection = {
            "runs": [
                {"subject": 1, "session": 0, "task": 0},
                {"subject": 2, "session": 0, "task": 3},
            ]
        }
        segments = ["masc-meg-sub01-ses00-task00-story-1", "masc-meg-sub01-ses00-task00-story-2"]
        self.assertEqual(
            coverage(selection, segments, "meg"),
            {
                "planned_acquisitions": 2,
                "supplied_acquisitions": 1,
                "supplied_segments": 2,
                "missing_subject_session_task": [(2, 0, 3)],
            },
        )
        with self.assertRaisesRegex(ValueError, "outside the pool manifest"):
            coverage(selection, [*segments, "masc-meg-sub03-ses00-task03"], "meg")
        with self.assertRaisesRegex(ValueError, "196 acquisitions"):
            read_runs([], selection, "meg", require_full=True)

    def test_parser_counts_start_at_the_word_offset(self):
        design, names = self.fit_recording.neural_design(
            np.asarray([0.0]),
            np.asarray([0.3]),
            np.asarray([0.1, 0.4]),
            np.ones((1, len(self.fit_recording.PREDICTORS))),
            self.qvr,
            fmri=False,
        )
        onset = names.index("word_onset@0.1s")
        parser = names.index("parser_merge_count@0.1s")
        np.testing.assert_allclose(design[:, onset], [1.0, 0.0])
        np.testing.assert_allclose(design[:, parser], [0.0, 1.0])


if __name__ == "__main__":
    unittest.main()
