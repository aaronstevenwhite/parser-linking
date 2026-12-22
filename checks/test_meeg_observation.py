"""Check source coefficients and autoregressive densities in sensor coordinates."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.stats import multivariate_normal, multivariate_t

from examples.recordings.benchmarks.neural.compare_meeg_models import parser_gain_scores
from examples.recordings.benchmarks.neural.fit_meeg_pool import PEAKS, Moments, prepare_design
from examples.recordings.benchmarks.neural.innovation_scale import InnovationScale, Trace
from examples.recordings.benchmarks.neural.neural_predictors import BASELINE, MEASURES
from examples.recordings.benchmarks.neural.observation_fit import (
    Observation,
    SourceRegression,
    ar2_observation,
    innovations,
)


class ObservationFitTest(unittest.TestCase):
    def test_restart_sensitive_columns_can_wait_for_word_offset(self):
        word = SimpleNamespace(
            word_id="w1",
            word="near",
            features={},
            onset_s=0.0,
            duration_s=0.3,
        )
        recording = SimpleNamespace(run_id="r", words=[word])
        columns = BASELINE[3:] + MEASURES
        readout = np.zeros(len(columns))
        readout[columns.index("parser_prefix_entropy")] = 2.0
        paired = {("r", "w1"): readout}
        times = np.asarray([0.15, 0.4])
        column = (BASELINE + MEASURES).index("parser_prefix_entropy") * len(PEAKS)
        legacy = prepare_design(recording, paired, {}, times)
        timed = prepare_design(recording, paired, {}, times, expectation_at_offset=True)
        self.assertGreater(legacy[0, column], 0.0)
        np.testing.assert_allclose(timed[:, column], [0.0, 2.0])
        augmented = {key: np.r_[values, 1e6, 2e6] for key, values in paired.items()}
        with_optional = prepare_design(
            recording, augmented, {}, times, expectation_at_offset=True
        )
        np.testing.assert_array_equal(timed, with_optional)

    def test_ar1_scores_the_same_joint_density_as_the_stationary_covariance(self):
        rho = 0.6
        sigma = 0.3
        y = np.asarray([0.1, 0.3, -0.2, 0.5])
        transformed = innovations(y, rho)
        observer = Observation(rho, np.ones(1), 0.5 * np.log1p(-(rho**2)))
        record = Moments(
            SimpleNamespace(identity="segment"),
            np.zeros((1, 1)),
            np.zeros((1, 1)),
            np.asarray([transformed @ transformed]),
            np.ones((1, 1)),
            len(y),
        )
        time = np.arange(len(y))
        covariance = sigma**2 / (1 - rho**2) * rho ** abs(time[:, None] - time)
        actual = observer.score((np.zeros((1, 1)), np.asarray([sigma])), [record], (0,))
        self.assertAlmostEqual(
            actual["segment"] * len(y),
            multivariate_normal.logpdf(
                y,
                mean=np.zeros(len(y)),
                cov=covariance,
            ),
        )

    def test_ar2_stationary_filter_matches_dense_gaussian_density(self):
        y = np.asarray([[0.1], [0.3], [-0.2], [0.5]])
        observer = ar2_observation(0.5, 0.2, 1)
        filtered = observer.filter(y).ravel()
        whitening = observer.filter(np.eye(len(y)))
        covariance = np.linalg.inv(whitening.T @ whitening)
        observed = Moments(
            SimpleNamespace(identity="segment"),
            np.zeros((1, 1)),
            np.zeros((1, 1)),
            np.asarray([filtered @ filtered]),
            np.ones((1, 1)),
            len(y),
        )
        result = observer.score((np.zeros((1, 1)), np.ones(1)), [observed], (0,))
        self.assertAlmostEqual(
            result["segment"] * len(y),
            multivariate_normal.logpdf(
                y.ravel(),
                mean=np.zeros(len(y)),
                cov=covariance,
            ),
        )
        self.assertAlmostEqual(covariance[0, 0], covariance[-1, -1])
        self.assertAlmostEqual(covariance[0, 1], covariance[-2, -1])

    def test_segment_student_score_matches_dense_multivariate_student(self):
        y = np.asarray([0.1, 0.3, -0.2, 0.5])
        observer = ar2_observation(0.5, 0.2, 1)
        observer.degrees_of_freedom = 8.0
        filtered = observer.filter(y)
        whitening = observer.filter(np.eye(len(y)))
        covariance = np.linalg.inv(whitening.T @ whitening)
        observed = Moments(
            SimpleNamespace(identity="segment"),
            np.zeros((1, 1)),
            np.zeros((1, 1)),
            np.asarray([filtered @ filtered]),
            np.ones((1, 1)),
            len(y),
        )
        result = observer.score((np.zeros((1, 1)), np.ones(1)), [observed], (0,))
        self.assertAlmostEqual(
            result["segment"] * len(y),
            multivariate_t.logpdf(
                y,
                loc=np.zeros(len(y)),
                shape=covariance,
                df=8.0,
            ),
        )

    def test_parser_gain_can_shrink_back_to_the_identical_baseline(self):
        observer = Observation(0.0, np.ones(1), 0.0)
        sensor = np.ones((1, 1))
        y = np.asarray([1.0, 2.0, 3.0])
        x = np.column_stack((y, [1.0, -1.0, 1.0]))
        record = Moments(
            SimpleNamespace(identity="run"),
            x.T @ x,
            (x.T @ y)[:, None],
            np.asarray([y @ y]),
            sensor,
            len(x),
        )
        base = np.ones((1, 1)), np.ones(1)
        added = np.asarray([[1.1], [1.0]]), np.full(1, 10.0)
        gain, scores = parser_gain_scores(observer, [record], (0, 1), base, added, None)
        self.assertEqual(gain, 0.0)
        self.assertEqual(scores, observer.score(base, [record], (0,)))

    def test_time_varying_scale_scores_the_density_of_the_same_innovations(self):
        observer = Observation(0.0, np.ones(1), 0.0)
        residual = np.asarray([1.0, 3.0])
        log_scale = np.log([2.0, 4.0])
        trace = Trace("segment", np.eye(2), residual**2, 1.0)
        scorer = InnovationScale(observer, np.ones(1))
        scores = scorer.score((log_scale, 0.0), [trace], (0, 1))
        covariance = np.diag(np.exp(log_scale))
        expected = multivariate_normal.logpdf(
            residual, mean=np.zeros(2), cov=covariance
        )
        self.assertAlmostEqual(scores["segment"] * len(residual), expected)
        observer.degrees_of_freedom = 8.0
        scores = scorer.score((log_scale, 0.0), [trace], (0, 1))
        expected = multivariate_t.logpdf(
            residual, loc=np.zeros(2), shape=covariance, df=8.0
        )
        self.assertAlmostEqual(scores["segment"] * len(residual), expected)

    def test_grouped_weighted_fit_matches_expanded_sensor_equations(self):
        design = np.asarray([[1.0, 2.0], [0.0, 1.0], [-1.0, 0.5]])
        field = np.asarray([[0.1, 1.0], [1.0, -0.3]])
        initial = np.asarray([[0.1, 0.8], [-0.4, 1.0]])
        precision, penalty = np.asarray([1.0, 0.2]), np.asarray([0.3, 1.5])
        records, matrix, targets = [], [], []
        for x, y in (
            (design, design @ initial @ field.T),
            (-design, -design @ initial @ field.T + 0.02),
        ):
            records.append(
                Moments(None, x.T @ x, x.T @ y, (y * y).sum(axis=0), field, len(x))
            )
            matrix.append(
                np.kron(x, field) * np.sqrt(np.tile(precision, len(x)))[:, None]
            )
            targets.append((y * np.sqrt(precision)).ravel())
        actual, _ = SourceRegression(records, (0, 1), precision).fit(penalty)
        a, y = np.concatenate(matrix), np.concatenate(targets)
        expected = np.linalg.solve(
            a.T @ a + 6 * np.diag(np.repeat(penalty, 2)), a.T @ y
        )
        np.testing.assert_allclose(actual.ravel(), expected, atol=1e-8)
        center = np.asarray([[0.4, -0.3], [1.0, 0.7]])
        anchored, _ = SourceRegression(records, (0, 1), precision).fit(
            penalty, center=center
        )
        prior = 6 * np.diag(np.repeat(penalty, 2))
        analytical = np.linalg.solve(a.T @ a + prior, a.T @ y + prior @ center.ravel())
        np.testing.assert_allclose(anchored.ravel(), analytical, atol=1e-8)
        with patch(
            "examples.recordings.benchmarks.neural.observation_fit.cg",
            return_value=(np.zeros(4), 400),
        ):
            fallback, _ = SourceRegression(records, (0, 1), precision).fit(penalty)
        np.testing.assert_allclose(fallback.ravel(), expected, atol=1e-8)


if __name__ == "__main__":
    unittest.main()
