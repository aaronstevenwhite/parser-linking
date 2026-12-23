"""Source-constrained Gaussian fits with diagonal or autoregressive noise."""

from __future__ import annotations

import didactic.api as dx
import numpy as np
from scipy.linalg import solve, solve_discrete_lyapunov, solve_triangular
from scipy.sparse.linalg import LinearOperator, cg
from scipy.special import gammaln

from examples.recordings.benchmarks.neural.meeg_pool import Moments, error


class Observation(dx.Model):
    """An autoregressive sensor noise model with optional spatial and Student-t terms.

    Parameters
    ----------
    rho : float
        The first autoregressive coefficient.
    precision : np.ndarray
        The relative precision of each channel.
    log_initial_jacobian : float
        The log Jacobian of the stationary filter on the first samples.
    second : float | None
        The second autoregressive coefficient of an AR(2) model.
    initial : np.ndarray | None
        The whitening of the first two samples of an AR(2) model.
    sensor_transform : np.ndarray | None
        The spatial whitening applied to filtered sensor values.
    log_sensor_jacobian : float
        The log Jacobian of the spatial whitening.
    degrees_of_freedom : float | None
        The degrees of freedom of a Student-t segment likelihood.
    segment_precision : dict[str, float] | None
        The training weight of each segment under the Student-t likelihood.
    """

    rho: float
    precision: np.ndarray = dx.field(opaque=True)
    log_initial_jacobian: float
    second: float | None = None
    initial: np.ndarray | None = dx.field(default=None, opaque=True)
    sensor_transform: np.ndarray | None = dx.field(default=None, opaque=True)
    log_sensor_jacobian: float = 0.0
    degrees_of_freedom: float | None = None
    segment_precision: dict[str, float] | None = None

    @property
    def coefficients(self):
        return [self.rho] if self.second is None else [self.rho, self.second]

    def filter(self, values):
        if self.second is None:
            return innovations(values, self.rho)
        if len(values) < 2:
            raise ValueError("An AR(2) segment needs at least two samples.")
        transformed = np.empty_like(values)
        transformed[:2] = self.initial @ values[:2]
        transformed[2:] = (
            values[2:] - self.rho * values[1:-1] - self.second * values[:-2]
        )
        return transformed

    @classmethod
    def estimate(cls, runs, kind):
        channel_count = runs[0].response.shape[1]
        if kind == "independent":
            return cls(rho=0.0, precision=np.ones(channel_count), log_initial_jacobian=0.0)
        if kind in ("ar2", "ar2_spatial", "ar2_student"):
            return cls.estimate_order_two(runs, kind)
        if kind != "ar1":
            raise ValueError(f"Unknown observation model {kind}.")
        ac = []
        for run in runs:
            before, after = run.response[:-1], run.response[1:]
            power = np.einsum("ij,ij->j", before, before)
            cross = np.einsum("ij,ij->j", before, after)
            ac.append(
                np.divide(cross, power, out=np.zeros_like(cross), where=power > 0)
            )
        rho = float(np.clip(np.median(ac), -0.98, 0.98))
        variance = np.median(
            [np.mean(innovations(run.response, rho) ** 2, axis=0) for run in runs],
            axis=0,
        )
        precision = conservative_precision(variance)
        return cls(rho=rho, precision=precision, log_initial_jacobian=float(0.5 * np.log1p(-(rho**2))))

    @classmethod
    def estimate_order_two(cls, runs, kind):
        lags = [[], []]
        for run in runs:
            y = run.response
            power = np.einsum("ij,ij->j", y, y)
            for lag, estimates in enumerate(lags, 1):
                cross = np.einsum("ij,ij->j", y[:-lag], y[lag:])
                estimates.append(
                    np.divide(cross, power, out=np.zeros_like(cross), where=power > 0)
                )
        first, second = map(float, (np.median(lag) for lag in lags))
        first = float(np.clip(first, -0.995, 0.995))
        reflection = float(np.clip((second - first**2) / (1 - first**2), -0.97, 0.97))
        observer = ar2_observation(
            first * (1 - reflection), reflection, runs[0].response.shape[1]
        )
        energies = np.asarray(
            [np.mean(observer.filter(run.response) ** 2, axis=0) for run in runs]
        )
        variance = np.median(energies, axis=0)
        observer = observer.with_(precision=conservative_precision(variance))
        if kind == "ar2_spatial":
            return observer.with_spatial_covariance(runs, np.sqrt(variance))
        if kind == "ar2_student":
            degrees_of_freedom = 8.0
            relative_energy = (energies / variance).mean(axis=1)
            return observer.with_(
                degrees_of_freedom=degrees_of_freedom,
                segment_precision={
                    run.identity: student_precision(
                        run.response.size, energy, degrees_of_freedom
                    )
                    for run, energy in zip(runs, relative_energy, strict=True)
                },
            )
        return observer

    def with_spatial_covariance(self, runs, scale) -> Observation:
        """Return this model with a spatial whitening estimated from the runs.

        Parameters
        ----------
        runs : Sequence[Run]
            The training runs.
        scale : np.ndarray
            The innovation scale of each channel.

        Returns
        -------
        Observation
            This model with the sensor transform, its log Jacobian, and unit
            channel precision.
        """
        # Bound leverage in the training covariance estimate. The fitted
        # likelihood still evaluates every recorded observation unmodified.
        covariance = np.zeros((len(scale), len(scale)))
        for run in runs:
            values = np.clip(self.filter(run.response) / scale, -6.0, 6.0)
            covariance += values.T @ values / len(values)
        empirical_scale = np.sqrt(np.diag(covariance))
        correlation = covariance / (empirical_scale[:, None] * empirical_scale)
        factor = np.linalg.cholesky(0.8 * correlation + 0.2 * np.eye(len(scale)))
        return self.with_(
            sensor_transform=solve_triangular(factor, np.diag(1.0 / scale), lower=True),
            log_sensor_jacobian=float(-np.log(factor.diagonal()).sum() - np.log(scale).sum()),
            precision=np.ones(len(scale)),
        )

    def moments(self, runs, basis, mean, scale, *, release_design=False):
        projected = {}
        output = {}
        for run in runs:
            key = (id(run.field), id(run.reference), id(run.scale))
            if key not in projected:
                field = (run.reference.T @ run.field @ basis) / run.scale[:, None]
                projected[key] = (
                    field
                    if self.sensor_transform is None
                    else self.sensor_transform @ field
                )
            design = self.filter((run.design - mean) / scale)
            response = self.filter(run.response)
            if self.sensor_transform is not None:
                response = response @ self.sensor_transform.T
            output[run.identity] = Moments(
                run=run.with_(design=None) if release_design else run,
                gram=design.T @ design,
                cross=design.T @ response,
                squares=np.einsum("ij,ij->j", response, response),
                calibrated_field=projected[key],
                size=len(design),
            )
        return output

    def score(self, model, rows, columns):
        weights, sigma = model
        if self.degrees_of_freedom is not None:
            return {
                row.run.identity: self.student_score(row, columns, weights, sigma)
                for row in rows
            }
        return {
            row.run.identity: float(
                (
                    -0.5 * error(row, columns, weights) / (row.size * sigma**2)
                    - np.log(sigma)
                    - 0.5 * np.log(2 * np.pi)
                ).mean()
                + self.log_initial_jacobian / row.size
                + self.log_sensor_jacobian / len(sigma)
            )
            for row in rows
        }

    def student_score(self, row, columns, weights, sigma):
        df = self.degrees_of_freedom
        dimension = row.size * len(sigma)
        energy = np.sum(error(row, columns, weights) / sigma**2)
        density = (
            gammaln((df + dimension) / 2.0)
            - gammaln(df / 2.0)
            - dimension / 2.0 * np.log(df * np.pi)
            - row.size * np.log(sigma).sum()
            - (df + dimension) / 2.0 * np.log1p(energy / df)
        )
        return float(density / dimension + self.log_initial_jacobian / row.size)


def student_precision(dimension, mean_energy, df):
    return float((df + dimension) / (df + dimension * mean_energy))


def conservative_precision(variance):
    if not np.isfinite(variance).all() or (variance <= 0).any():
        raise ValueError(
            "Training recordings need positive innovation variance in each channel."
        )
    reference = np.median(variance)
    return reference / np.clip(variance, reference / 20.0, reference * 20.0)


def ar2_observation(first, second, channel_count):
    transition = np.asarray([[first, second], [1.0, 0.0]])
    unit_innovation = np.asarray([[1.0, 0.0], [0.0, 0.0]])
    factor = np.linalg.cholesky(solve_discrete_lyapunov(transition, unit_innovation))
    return Observation(
        rho=first,
        precision=np.ones(channel_count),
        log_initial_jacobian=float(-np.log(factor.diagonal()).sum()),
        second=second,
        initial=solve_triangular(factor, np.eye(2), lower=True),
    )


def innovations(values, rho):
    """Apply the stationary AR(1) innovation filter, including its first row."""
    if rho == 0.0:
        return values
    transformed = np.empty_like(values)
    transformed[0] = np.sqrt(1.0 - rho**2) * values[0]
    transformed[1:] = values[1:] - rho * values[:-1]
    return transformed


def standardization(runs):
    total = sum(len(run.design) for run in runs)
    mean = sum(run.design.sum(axis=0) for run in runs) / total
    second = sum(np.einsum("ij,ij->j", run.design, run.design) for run in runs) / total
    scale = np.sqrt(np.maximum(second - mean**2, 0.0))
    scale[scale < 1e-10] = 1.0
    return mean, scale


class SourceRegression:
    """The training quadratic stays fixed while development selects the prior."""

    def __init__(
        self, rows, columns, precision, lag_count=None, segment_precision=None
    ):
        self.roughness = None
        if lag_count is not None:
            difference = np.diff(np.eye(lag_count), n=2, axis=0)
            self.roughness = difference.T @ difference
        self.dense = None
        self.segment_precision = segment_precision
        self.rows = rows
        self.columns = columns
        self.total = sum(row.size for row in rows)
        grouped = {}
        self.target = 0.0
        index = np.ix_(columns, columns)
        for row in rows:
            field = row.calibrated_field
            key = id(field)
            weight = self.noise_weight(row)
            gram = row.gram[index] * weight
            if key in grouped:
                grouped[key][0] += gram
            else:
                grouped[key] = [gram, field.T @ (precision[:, None] * field)]
            self.target += weight * (
                row.cross[list(columns)] @ (precision[:, None] * field)
            )
        self.grams = np.stack([pair[0] for pair in grouped.values()])
        self.fields = np.stack([pair[1] for pair in grouped.values()])
        self.diagonal = np.einsum(
            "gi,gj->ij",
            self.grams.diagonal(axis1=1, axis2=2),
            self.fields.diagonal(axis1=1, axis2=2),
        )

    def noise_weight(self, row):
        if self.segment_precision is None:
            return 1.0
        return self.segment_precision[row.run.identity]

    def regularized_weights(self, values):
        if self.roughness is None:
            return values
        lagged = values.reshape(-1, len(self.roughness), values.shape[1])
        return values + (self.roughness @ lagged).reshape(values.shape)

    def fit(self, penalties, initial=None, center=None):
        prior = self.total * np.asarray(penalties, dtype=float)[:, None]
        diagonal = self.diagonal + prior
        shape = self.target.shape
        if self.roughness is not None:
            lag_count = len(self.roughness)
            diagonal += (
                prior
                * np.tile(self.roughness.diagonal(), shape[0] // lag_count)[:, None]
            )

        def product(vector):
            weights = vector.reshape(shape)
            return (
                prior * self.regularized_weights(weights)
                + ((self.grams @ weights) @ self.fields).sum(axis=0)
            ).ravel()

        target = self.target
        if center is not None:
            target = target + prior * self.regularized_weights(center)

        dimension = self.target.size
        operator = LinearOperator(
            (dimension, dimension), matvec=product, dtype=np.float64
        )
        preconditioner = LinearOperator(
            (dimension, dimension),
            matvec=lambda v: v / diagonal.ravel(),
            dtype=np.float64,
        )
        solution, status = cg(
            operator,
            target.ravel(),
            x0=None if initial is None else initial.ravel(),
            M=preconditioner,
            rtol=1e-7,
            maxiter=400,
        )
        if status > 0 and dimension <= 3072:
            solution = self.solve_dense(prior, dimension, target)
        elif status:
            raise RuntimeError(
                f"The group-regularized source solve failed (status {status})."
            )
        weights = solution.reshape(shape)
        squares = sum(
            self.noise_weight(row) * error(row, self.columns, weights)
            for row in self.rows
        )
        variance = squares / self.total
        return weights, np.maximum(np.sqrt(variance), 1e-8)

    def solve_dense(self, prior, dimension, target):
        if self.dense is None:
            self.dense = sum(
                np.kron(gram, field)
                for gram, field in zip(self.grams, self.fields, strict=True)
            )
        matrix = self.dense.copy()
        source_count = self.target.shape[1]
        diagonal = np.repeat(prior.ravel(), source_count)
        matrix.flat[:: dimension + 1] += diagonal
        if self.roughness is not None:
            lag_count = len(self.roughness)
            for first in range(0, dimension, lag_count * source_count):
                block = slice(first, first + lag_count * source_count)
                matrix[block, block] += np.kron(
                    prior[first // source_count, 0] * self.roughness,
                    np.eye(source_count),
                )
        return solve(matrix, target.ravel(), assume_a="pos")
