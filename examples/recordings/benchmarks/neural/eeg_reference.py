"""Project EEG channels onto the range of the average reference."""

import numpy as np
from scipy.linalg import helmert


def average_reference(channels: int) -> np.ndarray:
    return np.eye(channels) - np.full((channels, channels), 1.0 / channels)


def average_reference_basis(channels: int) -> np.ndarray:
    """Return orthonormal columns spanning the average-reference range."""
    if channels < 2:
        raise ValueError("The average-reference range needs at least two electrodes.")
    return helmert(channels, full=False).T
