"""Check the QVR scoring programs and the acquisition clock used by the examples."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from examples.recordings.benchmarks.neural.meeg_pool import (
    Moments,
    Run,
    calibrate_acquisitions,
    coefficients,
    coverage,
    pooled_calibration_scale,
    read_runs,
)
from examples.recordings.benchmarks.shared import fit_recording


def heldout_mean_log_density(family, design, values, cutoff, report):
    """Score the held-out rows of a fit directly from the likelihood formulas.

    The design is standardized by the training mean and standard deviation,
    with constant training columns set to zero, and the linear predictor is
    formed from the reported intercept and coefficients. A duration is scored
    by the log-normal density over seconds, a fixation by the Bernoulli log
    mass with log odds equal to the predictor, and an amplitude by the normal
    density of the standardized signal less the log of the training standard
    deviation. The residual scale is the root mean squared training residual
    of the modeled response.

    Parameters
    ----------
    family : str
        One of ``"duration"``, ``"fixation"`` and ``"amplitude"``.
    design : numpy.ndarray
        The unstandardized design, one row per observation.
    values : numpy.ndarray
        The observations in their recorded units.
    cutoff : int
        The number of leading training rows.
    report : dict
        The fit report, with ``intercept`` and ``coefficients``.

    Returns
    -------
    float
        The mean log density of the held-out observations, in nats.

    Raises
    ------
    ValueError
        If the family is not one of the three likelihoods.
    """
    mean = design[:cutoff].mean(axis=0)
    spread = design[:cutoff].std(axis=0)
    x = np.where(spread > 0, (design - mean) / np.where(spread > 0, spread, 1.0), 0.0)
    eta = report["intercept"] + x @ np.asarray(list(report["coefficients"].values()))
    held = slice(cutoff, None)
    if family == "fixation":
        y = values.astype(float)
        terms = y[held] * eta[held] - np.logaddexp(0.0, eta[held])
        return float(terms.mean())
    if family == "duration":
        response = np.log(values)
        jacobian = -np.log(values[held])
    elif family == "amplitude":
        center = values[:cutoff].mean()
        units = values[:cutoff].std()
        response = (values - center) / units
        jacobian = -np.log(units)
    else:
        raise ValueError(f"Unknown likelihood family {family!r}.")
    sigma = np.sqrt(np.mean((response[:cutoff] - eta[:cutoff]) ** 2))
    terms = (
        -0.5 * np.log(2 * np.pi)
        - np.log(sigma)
        - (response[held] - eta[held]) ** 2 / (2 * sigma**2)
        + jacobian
    )
    return float(terms.mean())


class RecordingModelsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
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
                np.testing.assert_allclose(
                    report["heldout_mean_log_density"],
                    heldout_mean_log_density(family, x, values, 18, report),
                    rtol=1e-10,
                    atol=0.0,
                )

    def test_source_ridge_matches_the_sensor_level_normal_equations(self):
        design = np.asarray([[1.0, 2.0], [1.0, 0.0], [0.0, 1.0]])
        known = np.asarray([[0.5, -0.6], [0.9, 0.2]])
        first = np.asarray([[1.0, 0.7], [0.1, 1.0], [0.1, -0.1]])
        second = np.asarray([[1.0, 0.1], [0.8, 0.2], [0.3, 1.0]])
        records = []
        system = []
        targets = []
        for field in (first, second):
            response = design @ known @ field.T
            run = Run(identity="run", partition="train", design=design, response=response, field=field, reference=np.eye(3), scale=np.ones(3), word_count=2)
            records.append(
                Moments(
                    run=run,
                    gram=design.T @ design,
                    cross=design.T @ response,
                    squares=(response**2).sum(axis=0),
                    calibrated_field=field,
                    size=len(design),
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
        def unreachable_geometry(*_):
            self.fail("The inventory refusal must come before any forward model.")

        with self.assertRaisesRegex(ValueError, "196 acquisitions"):
            read_runs(
                [],
                selection,
                "meg",
                source_grid=unreachable_geometry,
                lead_field=unreachable_geometry,
                require_full=True,
            )

    def test_meg_scale_uses_all_calibration_windows_in_an_acquisition(self):
        pooled = pooled_calibration_scale(
            [(10, np.asarray([1e-16, 3.0])), (30, np.asarray([4.0, 3.0]))]
        )
        np.testing.assert_allclose(pooled, [np.sqrt(12.0), 3.0])

    def test_meg_segments_are_divided_by_their_acquisition_scale(self):
        def segment(identity, response, scale):
            unit = np.ones((1, 1))
            return Run(
                identity=identity,
                partition="train",
                design=None,
                response=response,
                field=unit,
                reference=unit,
                scale=np.asarray([scale]),
                word_count=1,
            )

        first = np.asarray([[2.0], [-4.0]])
        second = np.asarray([[6.0], [3.0]])
        other = np.asarray([[5.0], [1.0]])
        runs = [
            segment("story-1", first, 1.0),
            segment("story-2", second, 3.0),
            segment("other", other, 2.0),
        ]
        calibrate_acquisitions(runs, {"acquisition": [(10, 0), (30, 1)]})
        # Pooled over 10 and 30 calibration samples: sqrt((10 + 30 * 9) / 40).
        pooled = np.sqrt(7.0)
        for run, raw in zip(runs[:2], (first, second), strict=True):
            np.testing.assert_allclose(run.scale, [pooled])
            np.testing.assert_allclose(run.response * run.scale, raw)
            np.testing.assert_allclose(run.response, raw / pooled)
        np.testing.assert_array_equal(runs[2].response, other)
        np.testing.assert_array_equal(runs[2].scale, [2.0])
        flat = [segment("flat", first, 0.0)]
        with self.assertRaisesRegex(ValueError, "unusable calibration channel"):
            calibrate_acquisitions(flat, {"acquisition": [(10, 0)]})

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
