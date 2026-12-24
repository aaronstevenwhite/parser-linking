"""The regional scores use stationary AR(1) with one reset per listener."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import multivariate_normal

from examples.recordings.benchmarks.neural.fit_fmri_pool import (
    RegionFit,
    ar1_innovations,
    coefficients,
    log_density,
    validation_score,
)


def test_ar1_score_agrees_with_the_dense_gaussian():
    rho = -0.4
    sigma = 0.7
    design = np.array([[-1.0], [0.0], [2.0], [1.0]])
    observations = np.array([1.5, 1.0, 0.7, 1.1])
    model = RegionFit(
        center=1.2, mean=np.array([0.0]), scale=np.array([1.0]), weights=np.array([-0.3]), innovation_scale=sigma, columns=(0,), autoregression=rho
    )
    distance = np.abs(
        np.arange(len(observations))[:, None] - np.arange(len(observations))
    )
    covariance = sigma**2 / (1.0 - rho**2) * rho**distance
    expected = multivariate_normal.logpdf(
        observations, mean=1.2 - 0.3 * design[:, 0], cov=covariance
    )
    assert log_density(model, design, observations) * len(
        observations
    ) == pytest.approx(expected)


def test_training_and_validation_do_not_link_two_listeners():
    design = np.arange(5, dtype=np.float64).reshape(-1, 1)
    first = ("first", design, np.array([1.0, 1.2, 1.7, 2.2, 2.1]))
    second = ("second", design, np.array([-1.0, -0.8, -0.7, -0.4, 0.1]))
    fit = coefficients([first, second], (0,), 0.1, 0.1)
    reverse = coefficients([second, first], (0,), 0.1, 0.1)
    assert fit.autoregression == pytest.approx(reverse.autoregression)
    assert fit.weights == pytest.approx(reverse.weights)
    each = [log_density(fit, x, y) for _, x, y in (first, second)]
    assert validation_score(fit, [first, second]) == pytest.approx(np.mean(each))
    transformed = ar1_innovations(second[2], fit.autoregression)
    assert transformed[0] == pytest.approx(
        np.sqrt(1.0 - fit.autoregression**2) * second[2][0]
    )
