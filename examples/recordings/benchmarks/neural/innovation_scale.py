"""Estimate stimulus-dependent innovation scale at a fixed source mean."""

import didactic.api as dx
import numpy as np
from scipy.linalg import solve
from scipy.special import gammaln

from examples.recordings.benchmarks.neural.meeg_pool import PEAKS


class Trace(dx.Model):
    """The residual energy of one segment with the design of its scale model.

    Parameters
    ----------
    identity : str
        The segment.
    design : np.ndarray
        An intercept column and the envelope of each predictor, one row per sample.
    energy : np.ndarray
        The squared standardized residual at each sample, averaged over channels.
    training_precision : float
        The weight of the segment in the training fit.
    """

    identity: str
    design: np.ndarray = dx.field(opaque=True)
    energy: np.ndarray = dx.field(opaque=True)
    training_precision: float


class InnovationScale:
    def __init__(self, observation, sigma):
        self.observation = observation
        self.sigma = sigma

    def trace(self, row, standardization, controls, coefficients):
        mean, scale = standardization
        design = (row.run.design - mean) / scale
        current = design[:, controls] @ coefficients
        sensor = self.observation.filter(row.run.response)
        if self.observation.sensor_transform is not None:
            sensor = sensor @ self.observation.sensor_transform.T
        residual = sensor - self.observation.filter(current) @ row.calibrated_field.T
        energy = ((residual / self.sigma) ** 2).mean(axis=1)
        envelope = design.reshape(len(design), -1, len(PEAKS)).mean(axis=2)
        design = np.column_stack((np.ones(len(design)), envelope))
        weights = self.observation.segment_precision
        return Trace(
            identity=row.run.identity,
            design=design,
            energy=energy,
            training_precision=1.0 if weights is None else weights.get(row.run.identity, 1.0),
        )

    def score(self, model, rows, columns):
        beta, calibration = model
        observer = self.observation
        count = len(self.sigma)
        df = observer.degrees_of_freedom
        common = observer.log_sensor_jacobian / count - np.log(self.sigma).mean()
        scores = {}
        for row in rows:
            adjustment = np.clip(row.design[:, columns] @ beta + calibration, -6.0, 6.0)
            weighted_energy = np.dot(np.exp(-adjustment), row.energy)
            n = len(row.energy)
            if df is None:
                density = -0.5 * (np.log(2 * np.pi) + weighted_energy / n)
            else:
                dimension = n * count
                density = (
                    gammaln((df + dimension) / 2)
                    - gammaln(df / 2)
                    - dimension / 2 * np.log(df * np.pi)
                    - (df + dimension) / 2 * np.log1p(weighted_energy * count / df)
                ) / dimension
            scores[row.identity] = float(
                density
                + common
                - 0.5 * adjustment.mean()
                + observer.log_initial_jacobian / n
            )
        return scores


class ScaleRegression:
    def __init__(self, rows, columns):
        self.rows = rows
        self.columns = columns
        self.total = sum(len(row.energy) * row.training_precision for row in rows)
        size = len(columns)
        self.gram = np.zeros((size, size))
        self.target = np.zeros(size)
        self.training = []
        for row in rows:
            design = row.design[:, columns]
            response = np.log(np.maximum(row.energy, 1e-12))
            precision = row.training_precision
            self.gram += precision * (design.T @ design)
            self.target += precision * (design.T @ response)
            self.training.append((design, row.energy, precision))

    def fit(self, penalties, initial=None):
        diagonal = np.r_[0.0, self.total * np.asarray(penalties[1:])]
        beta = solve(self.gram + np.diag(diagonal), self.target, assume_a="pos")
        second_moment = 0.0
        for design, energy, precision in self.training:
            exponent = np.exp(-np.clip(design @ beta, -6.0, 6.0))
            second_moment += precision * np.dot(energy, exponent)
        return beta, float(np.log(second_moment / self.total))
