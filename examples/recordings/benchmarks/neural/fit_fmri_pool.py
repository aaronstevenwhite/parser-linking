"""Compare parser predictors in the complete Alice regional time courses."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

import didactic.api as dx
import numpy as np
from scipy.linalg import expm

from examples.recordings.benchmarks.shared.fit_recording import (
    PARSER_CONTROLS,
    PARSER_MEASURES,
    QVR,
    read_parser_features,
)
from examples.recordings.benchmarks.shared.public_recordings import (
    ALICE_FMRI_RADII,
    ALICE_FMRI_REGIONS,
)
from examples.recordings.benchmarks.shared.layers_recordings import read_layers
from examples.recordings.benchmarks.neural.neural_predictors import (
    BASELINE,
    LEXICAL,
    MEASURES,
    POST_SCAN,
    PRE_SCAN,
    anchor_times,
    lexical_table,
)

PENALTIES = (0.0001, 0.001, 0.01, 0.1, 1.0, 10.0)
# These listener assignments were set before scoring the full pool.
DEVELOPMENT = {"18", "24", "31", "38", "45"}
ASSESSMENT = {"22", "28", "36", "43", "49"}
CALIBRATION = 20
ARCHIVE_SUBJECTS = {
    18,
    22,
    23,
    24,
    26,
    28,
    30,
    31,
    33,
    35,
    36,
    37,
    38,
    39,
    40,
    41,
    42,
    43,
    44,
    45,
    46,
    47,
    48,
    49,
    50,
    51,
    52,
    53,
}


def fitted_kernel():
    """Return the vascular impulse response and its running integral.

    Returns
    -------
    tuple of np.ndarray
        The sample times, the peak-scaled response, and its trapezoidal
        running integral.

    Raises
    ------
    ValueError
        If the vascular model refuses the response, naming its problem.
    """
    model = QVR(Path(__file__).resolve().parents[2] / "src" / "recordings" / "neural" / "neural_models.qvr.md")
    coefficients = np.asarray(model.evaluate("vascular").value)
    dynamics, drive, readout = coefficients[:4], coefficients[4], coefficients[5]
    step = 0.02
    advance = expm(step * dynamics)
    grid = np.arange(0.0, 32.0 + step / 2, step)
    states = np.empty((len(grid), len(drive)))
    states[0] = drive
    for index in range(1, len(grid)):
        states[index] = advance @ states[index - 1]
    result = model.evaluate(
        "vascular_kernel",
        states=states,
        readout=readout,
        widths=np.diff(grid, prepend=grid[0]),
        predecessors=np.maximum(0, np.arange(len(grid)) - 1),
    ).value
    names = {constructor.id: constructor.name for constructor in model.module.constructors}
    if names[result.constructor] != "std.data:Ok":
        problem = result.fields[0]
        raise ValueError(
            f"The vascular model gave no usable impulse response: {names[problem.constructor]}."
        )
    raw, response, integral = np.asarray(result.fields[0])
    return grid, response, integral


def design(words, times, readouts, lexical_readouts, kernel):
    grid, response, integral = kernel
    onsets, offsets, starts, use_onset, use_offset, use_interval = anchor_times(words)
    durations = offsets - onsets
    control = readouts[:, : len(PARSER_CONTROLS)]
    count = readouts[
        :, len(PARSER_CONTROLS) : len(PARSER_CONTROLS) + len(PARSER_MEASURES)
    ]
    before = readouts[:, 4 : 4 + len(PRE_SCAN)]
    after = readouts[:, 4 + len(PRE_SCAN) :]
    length = np.log1p([len(word.word) for word in words])
    lexical = np.column_stack((length, durations, control))
    on_kernel = np.interp(
        times[:, None] - onsets[None, use_onset], grid, response, left=0.0, right=0.0
    )
    off_kernel = np.interp(
        times[:, None] - offsets[None, use_offset], grid, response, left=0.0, right=0.0
    )
    interval_kernel = np.interp(
        times[:, None] - starts[None, use_interval], grid, integral, left=0.0
    ) - np.interp(
        times[:, None] - offsets[None, use_interval], grid, integral, left=0.0
    )
    return np.column_stack(
        (
            on_kernel.sum(axis=1),
            off_kernel @ lexical[use_offset],
            off_kernel @ count[use_offset],
            interval_kernel @ before[use_interval],
            off_kernel @ after[use_offset],
            off_kernel @ lexical_readouts[use_offset],
        )
    )


def model_arrays(directory, regions, *, roi_radius, require_full):
    recordings = read_layers(directory)
    features, provenance = read_parser_features(
        directory, recordings, extra=(*PRE_SCAN, *POST_SCAN)
    )
    lexical, lexical_metadata = lexical_table(directory, provenance["events_sha256"])
    if lexical_metadata is not None and features.keys() != lexical.keys():
        raise ValueError("The lexical scores must match all parsed words.")
    groups = {
        region: {"train": [], "development": [], "assessment": []} for region in regions
    }
    excluded = {region: [] for region in regions}
    kernel = fitted_kernel()
    designs = {}
    supplied = set()
    for recording in recordings:
        match = re.fullmatch(r"alice-fmri-sub(\d+)", recording.run_id)
        if not match or recording.modality != "fmri":
            raise ValueError(f"Expected the Alice fMRI pool, found {recording.run_id}.")
        radius = (
            10
            if recording.signal is None
            else recording.signal.geometry.get("region_radius_mm")
        )
        if roi_radius != radius:
            raise ValueError(
                f"{recording.run_id} does not contain {roi_radius}-mm regions."
            )
        subject = match[1]
        if int(subject) in supplied:
            raise ValueError(f"The fMRI pool lists subject {subject} twice.")
        supplied.add(int(subject))
        target = (
            "assessment"
            if subject in ASSESSMENT
            else "development"
            if subject in DEVELOPMENT
            else "train"
        )
        measures = np.asarray(
            [features[recording.run_id, word.word_id] for word in recording.words]
        )
        lexical_readouts = (
            np.asarray(
                [lexical[recording.run_id, word.word_id] for word in recording.words]
            )
            if lexical
            else np.empty((len(recording.words), 0))
        )
        stimulus_digest = sha256(
            measures.tobytes()
            + lexical_readouts.tobytes()
            + repr(recording.words).encode()
        ).digest()
        for region in regions:
            rows = sorted(
                (row for row in recording.observations if row.channel == region),
                key=lambda row: row.time_s,
            )
            signal = np.asarray([row.value for row in rows])
            times = np.asarray([row.time_s for row in rows])
            if len(times) != 362:
                raise ValueError(
                    f"{recording.run_id} needs its complete 362-volume {region} series."
                )
            scale = signal[:CALIBRATION].std()
            if scale == 0:
                excluded[region].append(recording.run_id)
                continue
            key = sha256(times.tobytes() + stimulus_digest).digest()
            if key not in designs:
                designs[key] = design(
                    recording.words, times, measures, lexical_readouts, kernel
                )
            groups[region][target].append(
                (
                    recording.run_id,
                    designs[key][CALIBRATION:],
                    (signal[CALIBRATION:] - signal[:CALIBRATION].mean()) / scale,
                )
            )
    for region, partition in groups.items():
        if any(not rows for rows in partition.values()):
            raise ValueError(
                f"The {region} analysis needs training, development, and assessment listeners."
            )
    if not supplied <= ARCHIVE_SUBJECTS:
        raise ValueError(
            f"Subjects outside the Alice ROI release: {sorted(supplied - ARCHIVE_SUBJECTS)}."
        )
    missing = sorted(ARCHIVE_SUBJECTS - supplied)
    if require_full and missing:
        raise ValueError(f"The Alice ROI pool is missing subjects {missing}.")
    return groups, excluded, provenance, lexical_metadata, missing


def combine(rows):
    return np.concatenate([row[1] for row in rows]), np.concatenate(
        [row[2] for row in rows]
    )


class RegionFit(dx.Model):
    """A fitted region model with the standardization of its design columns.

    Parameters
    ----------
    center : float
        The intercept.
    mean : np.ndarray
        The training mean of each selected column.
    scale : np.ndarray
        The training scale of each selected column.
    weights : np.ndarray
        The coefficient of each selected column.
    innovation_scale : float
        The scale of the autoregressive innovations.
    columns : tuple[int, ...]
        The selected design columns.
    autoregression : float
        The first-order autoregressive coefficient.
    """

    center: float
    mean: np.ndarray = dx.field(opaque=True)
    scale: np.ndarray = dx.field(opaque=True)
    weights: np.ndarray = dx.field(opaque=True)
    innovation_scale: float
    columns: tuple[int, ...]
    autoregression: float


def ar1_innovations(values, autoregression):
    """Whiten one continuous series with a stationary first observation."""
    innovations = np.empty_like(values, dtype=np.float64)
    innovations[0] = np.sqrt(1.0 - autoregression**2) * values[0]
    innovations[1:] = values[1:] - autoregression * values[:-1]
    return innovations


def coefficients(rows, width, baseline_penalty, grammar_penalty):
    x, y = combine(rows)
    x = x[:, width]
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale == 0] = 1.0
    center = y.mean()
    controls = min(
        len(width),
        len(BASELINE)
        + int(any(index >= len(BASELINE) + len(MEASURES) for index in width))
        * len(LEXICAL),
    )
    penalties = np.r_[
        np.full(controls, baseline_penalty),
        np.full(len(width) - controls, grammar_penalty),
    ]
    normalized = [
        ((design[:, width] - mean) / scale, values) for _, design, values in rows
    ]
    standardized = np.concatenate([design for design, _ in normalized])
    initial_weights = np.linalg.solve(
        standardized.T @ standardized + len(y) * np.diag(penalties),
        standardized.T @ (y - center),
    )
    residuals = [
        values - center - design @ initial_weights for design, values in normalized
    ]
    consecutive = sum(residual[1:] @ residual[:-1] for residual in residuals)
    energy = sum(
        residual[1:] @ residual[1:] + residual[:-1] @ residual[:-1]
        for residual in residuals
    )
    autoregression = 2.0 * consecutive / energy if energy else 0.0
    if not np.isfinite(autoregression) or abs(autoregression) >= 1.0:
        raise ValueError(
            "The fitted regional noise is outside the stationary AR(1) range."
        )

    design = np.concatenate(
        [
            ar1_innovations(
                np.column_stack((np.ones(len(values)), predictors)), autoregression
            )
            for predictors, values in normalized
        ]
    )
    response = np.concatenate(
        [ar1_innovations(values, autoregression) for _, values in normalized]
    )
    estimate = np.linalg.solve(
        design.T @ design + len(y) * np.diag(np.r_[0.0, penalties]),
        design.T @ response,
    )
    innovation_scale = np.sqrt(np.mean((response - design @ estimate) ** 2))
    if not np.isfinite(innovation_scale) or innovation_scale <= 0.0:
        raise ValueError("The fitted regional noise has no positive innovation scale.")
    return RegionFit(
        center=float(estimate[0]),
        mean=mean,
        scale=scale,
        weights=estimate[1:],
        innovation_scale=float(innovation_scale),
        columns=tuple(width),
        autoregression=float(autoregression),
    )


def log_density(model, x, y):
    expected = (
        model.center
        + ((x[:, model.columns] - model.mean) / model.scale) @ model.weights
    )
    innovations = ar1_innovations(y - expected, model.autoregression)
    jacobian = 0.5 * np.log1p(-(model.autoregression**2))
    log_scores = (
        -0.5 * (innovations / model.innovation_scale) ** 2
        - np.log(model.innovation_scale)
        - 0.5 * np.log(2 * np.pi)
    )
    return float((log_scores.sum() + jacobian) / len(y))


def validation_score(model, rows):
    """Evaluate each listener as a separate time series."""
    sizes = [len(y) for _, _, y in rows]
    scores = [log_density(model, x, y) for _, x, y in rows]
    return float(np.average(scores, weights=sizes))


def fit_region(groups, excluded, lexical_metadata, *, assessment):
    learning, validation = groups["train"], groups["development"]
    baseline = tuple(range(len(BASELINE)))
    counts = tuple(range(len(BASELINE), len(BASELINE) + len(PARSER_MEASURES)))
    measures = tuple(range(len(BASELINE), len(BASELINE) + len(MEASURES)))
    lex = tuple(
        range(
            len(BASELINE) + len(MEASURES), len(BASELINE) + len(MEASURES) + len(LEXICAL)
        )
    )
    families = (
        {"baseline": baseline, "lexical_baseline": baseline + lex}
        if lexical_metadata
        else {"baseline": baseline}
    )
    models = {}
    selected = {}
    for family, control_columns in families.items():
        base_penalty = max(
            PENALTIES,
            key=lambda p: validation_score(
                coefficients(learning, control_columns, p, p), validation
            ),
        )
        prefix = "" if family == "baseline" else "lexical_"
        candidates = {family: (), f"{prefix}state_measures": measures}
        if family == "baseline":
            candidates["counts"] = counts
        for name, grammar_columns in candidates.items():
            columns = control_columns + grammar_columns
            grammar_penalty = (
                max(
                    PENALTIES,
                    key=lambda p: validation_score(
                        coefficients(learning, columns, base_penalty, p), validation
                    ),
                )
                if grammar_columns
                else base_penalty
            )
            selected[name] = {"baseline": base_penalty, "grammar": grammar_penalty}
            models[name] = coefficients(
                learning + validation if assessment else learning,
                columns,
                base_penalty,
                grammar_penalty,
            )
    learning = learning + validation if assessment else learning
    evaluation = groups["assessment"] if assessment else validation
    return {
        "split": "assessment" if assessment else "development",
        "training_listeners": [row[0] for row in learning],
        "evaluation_listeners": [row[0] for row in evaluation],
        "calibration_volumes": CALIBRATION,
        "excluded_constant": excluded,
        "selected_penalties": selected,
        "heldout_mean_log_density": {
            name: float(np.mean([log_density(model, x, y) for _, x, y in evaluation]))
            for name, model in models.items()
        },
        "noise": {
            name: {
                "family": "AR(1)",
                "autoregression": model.autoregression,
                "innovation_scale": model.innovation_scale,
            }
            for name, model in models.items()
        },
        "coefficients": {
            name: dict(
                zip(
                    ((*BASELINE, *MEASURES, *LEXICAL)[i] for i in model.columns),
                    model.weights.tolist(),
                    strict=True,
                )
            )
            for name, model in models.items()
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "directory", type=Path, help="The complete Alice fMRI Layers pool."
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--assessment",
        action="store_true",
        help="Apply the development-selected model to reserved listeners.",
    )
    selector = parser.add_mutually_exclusive_group()
    selector.add_argument("--region", choices=ALICE_FMRI_REGIONS, default="LATL")
    selector.add_argument(
        "--all-regions",
        action="store_true",
        help="Fit each of the six published region time courses.",
    )
    parser.add_argument("--roi-radius", type=int, choices=ALICE_FMRI_RADII, default=10)
    parser.add_argument(
        "--require-full",
        action="store_true",
        help="Require all subjects in the regional release.",
    )
    args = parser.parse_args()

    regions = ALICE_FMRI_REGIONS if args.all_regions else (args.region,)
    groups, excluded, provenance, lexical, missing = model_arrays(
        args.directory,
        regions,
        roi_radius=args.roi_radius,
        require_full=args.require_full,
    )
    reports = {
        region: fit_region(
            groups[region], excluded[region], lexical, assessment=args.assessment
        )
        for region in regions
    }
    metadata = {
        "parser": provenance,
        "lexical": lexical,
        "roi_radius_mm": args.roi_radius,
        "archive_subjects": len(ARCHIVE_SUBJECTS),
        "missing_subjects": missing,
    }
    result = metadata | (
        {"regions": reports}
        if args.all_regions
        else reports[args.region] | {"region": args.region}
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                roi: report["heldout_mean_log_density"]
                for roi, report in reports.items()
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
