"""Check source coefficients and autoregressive densities in sensor coordinates."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.stats import multivariate_normal, multivariate_t

from examples.recordings.benchmarks.neural.meeg_comparison import (
    parser_gain_scores,
    release_designs,
)
from examples.recordings.benchmarks.neural.meeg_pool import PEAKS, Moments, Run, prepare_design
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
        observer = Observation(rho=rho, precision=np.ones(1), log_initial_jacobian=0.5 * np.log1p(-(rho**2)))
        record = Moments(
            run=SimpleNamespace(identity="segment"),
            gram=np.zeros((1, 1)),
            cross=np.zeros((1, 1)),
            squares=np.asarray([transformed @ transformed]),
            calibrated_field=np.ones((1, 1)),
            size=len(y),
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
            run=SimpleNamespace(identity="segment"),
            gram=np.zeros((1, 1)),
            cross=np.zeros((1, 1)),
            squares=np.asarray([filtered @ filtered]),
            calibrated_field=np.ones((1, 1)),
            size=len(y),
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
        observer = ar2_observation(0.5, 0.2, 1).with_(degrees_of_freedom=8.0)
        filtered = observer.filter(y)
        whitening = observer.filter(np.eye(len(y)))
        covariance = np.linalg.inv(whitening.T @ whitening)
        observed = Moments(
            run=SimpleNamespace(identity="segment"),
            gram=np.zeros((1, 1)),
            cross=np.zeros((1, 1)),
            squares=np.asarray([filtered @ filtered]),
            calibrated_field=np.ones((1, 1)),
            size=len(y),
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
        observer = Observation(rho=0.0, precision=np.ones(1), log_initial_jacobian=0.0)
        sensor = np.ones((1, 1))
        y = np.asarray([1.0, 2.0, 3.0])
        x = np.column_stack((y, [1.0, -1.0, 1.0]))
        record = Moments(
            run=SimpleNamespace(identity="run"),
            gram=x.T @ x,
            cross=(x.T @ y)[:, None],
            squares=np.asarray([y @ y]),
            calibrated_field=sensor,
            size=len(x),
        )
        base = np.ones((1, 1)), np.ones(1)
        added = np.asarray([[1.1], [1.0]]), np.full(1, 10.0)
        gain, scores = parser_gain_scores(observer, [record], (0, 1), base, added, None)
        self.assertEqual(gain, 0.0)
        self.assertEqual(scores, observer.score(base, [record], (0,)))

    def test_time_varying_scale_scores_the_density_of_the_same_innovations(self):
        observer = Observation(rho=0.0, precision=np.ones(1), log_initial_jacobian=0.0)
        residual = np.asarray([1.0, 3.0])
        log_scale = np.log([2.0, 4.0])
        trace = Trace(identity="segment", design=np.eye(2), energy=residual**2, training_precision=1.0)
        scorer = InnovationScale(observer, np.ones(1))
        scores = scorer.score((log_scale, 0.0), [trace], (0, 1))
        covariance = np.diag(np.exp(log_scale))
        expected = multivariate_normal.logpdf(
            residual, mean=np.zeros(2), cov=covariance
        )
        self.assertAlmostEqual(scores["segment"] * len(residual), expected)
        scorer = InnovationScale(observer.with_(degrees_of_freedom=8.0), np.ones(1))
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
                Moments(run=None, gram=x.T @ x, cross=x.T @ y, squares=(y * y).sum(axis=0), calibrated_field=field, size=len(x))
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


def segment(identity: str, design: np.ndarray | None, response: np.ndarray) -> Run:
    """Return a one-channel segment with a unit field, reference and scale.

    Parameters
    ----------
    identity : str
        The segment.
    design : np.ndarray | None
        Its predictors, or ``None`` once released.
    response : np.ndarray
        Its response, one row per sample.

    Returns
    -------
    Run
        The segment in the training partition.
    """
    unit = np.ones((response.shape[1], response.shape[1]))
    return Run(
        identity=identity,
        partition="train",
        design=design,
        response=response,
        field=unit,
        reference=unit,
        scale=np.ones(response.shape[1]),
        word_count=1,
    )


class ReleasedDesignTest(unittest.TestCase):
    def test_only_released_runs_are_replaced(self):
        response = np.zeros((4, 1))
        kept = segment("b", np.ones((4, 2)), response)
        runs = [segment("a", np.ones((4, 2)), response), kept]
        released = {"a": runs[0].with_(design=None)}
        release_designs(runs, released)
        self.assertIs(runs[0], released["a"])
        self.assertIsNone(runs[0].design)
        self.assertIs(runs[1], kept)

    def test_a_copy_that_still_holds_its_design_is_refused(self):
        response = np.zeros((4, 1))
        original = segment("a", np.ones((4, 2)), response)
        runs = [original]
        with self.assertRaisesRegex(ValueError, "still holds its design"):
            release_designs(runs, {"a": segment("a", np.ones((4, 2)), response)})
        self.assertIs(runs[0], original)


class SpatialWhiteningTest(unittest.TestCase):
    def test_the_spatial_order_two_model_whitens_the_sensors(self):
        generator = np.random.default_rng(0)
        mixing = np.asarray([[1.0, 0.0, 0.0], [0.8, 0.6, 0.0], [0.3, 0.4, 0.9]])
        runs = [
            segment(str(index), None, generator.standard_normal((400, 3)) @ mixing.T)
            for index in range(2)
        ]
        spatial = Observation.estimate_order_two(runs, "ar2_spatial")
        plain = Observation.estimate_order_two(runs, "ar2")
        self.assertIsNone(plain.sensor_transform)
        transform = spatial.sensor_transform
        assert transform is not None
        # The transform is the inverse of a lower-triangular factor times a
        # diagonal scaling, so it is lower triangular and its log Jacobian is
        # the log of its determinant.
        np.testing.assert_allclose(np.triu(transform, 1), 0.0, atol=1e-12)
        np.testing.assert_allclose(
            spatial.log_sensor_jacobian, np.log(np.abs(np.linalg.det(transform))), rtol=1e-10
        )
        np.testing.assert_allclose(spatial.precision, np.ones(3))
        # The sensors are correlated, so whitening reduces the correlation of
        # the filtered responses between the first two sensors.
        filtered = np.concatenate([spatial.filter(run.response) for run in runs])
        before = np.corrcoef(filtered.T)[0, 1]
        after = np.corrcoef((filtered @ transform.T).T)[0, 1]
        self.assertGreater(before, 0.6)
        self.assertLess(abs(after), 0.5 * before)


if __name__ == "__main__":
    unittest.main()
