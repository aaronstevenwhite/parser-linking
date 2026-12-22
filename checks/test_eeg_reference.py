"""The pooled EEG fit keeps the dimension of the reference range."""

import numpy as np
import pytest

from examples.recordings.benchmarks.neural.sensor_geometry import (
    average_reference,
    average_reference_basis,
)


def test_helmert_coordinates_are_an_isometry_of_the_reference_range():
    basis = average_reference_basis(3)
    values = np.array([[1.0, 2.0, 4.0], [13.0, 14.0, 16.0]])
    assert basis.shape == (3, 2)
    assert basis.T @ basis == pytest.approx(np.eye(2))
    assert basis @ basis.T == pytest.approx(average_reference(3))
    coordinates = values @ basis
    assert coordinates[0] == pytest.approx(coordinates[1])
    assert coordinates @ basis.T == pytest.approx(values @ average_reference(3))
