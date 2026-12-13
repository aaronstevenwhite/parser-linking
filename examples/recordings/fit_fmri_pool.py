"""Compare parser predictors for the complete public Alice LATL listener pool."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.linalg import expm

from fit_recording import PARSER_CONTROLS, PARSER_MEASURES, QVR, read_parser_features
from layers_recordings import read_layers
from neural_predictors import (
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


def fitted_kernel():
    model = QVR("neural_models.qvr.md")
    coefficients = np.asarray(model.evaluate("vascular").value)
    dynamics, drive, readout = coefficients[:4], coefficients[4], coefficients[5]
    step = 0.02
    advance = expm(step * dynamics)
    grid = np.arange(0.0, 32.0 + step / 2, step)
    state = drive.copy()
    response = np.empty(len(grid))
    for index in range(len(grid)):
        response[index] = readout @ state
        state = advance @ state
    height = np.max(response)
    if height <= 0 or not np.isfinite(response).all():
        raise ValueError(
            "The vascular model must give a finite positive impulse response."
        )
    response /= height
    integral = cumulative_trapezoid(response, grid, initial=0.0)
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


def model_arrays(directory):
    recordings = read_layers(directory)
    features, provenance = read_parser_features(
        directory, recordings, extra=(*PRE_SCAN, *POST_SCAN)
    )
    lexical, lexical_metadata = lexical_table(directory, provenance["events_sha256"])
    if lexical_metadata is not None and features.keys() != lexical.keys():
        raise ValueError("The lexical scores must match all parsed words.")
    groups = {"train": [], "development": [], "assessment": []}
    excluded = []
    kernel = fitted_kernel()
    designs = {}
    for recording in recordings:
        match = re.fullmatch(r"alice-fmri-sub(\d+)", recording.run_id)
        if not match or recording.modality != "fmri":
            raise ValueError(f"Expected the Alice fMRI pool, found {recording.run_id}.")
        subject = match[1]
        target = (
            "assessment"
            if subject in ASSESSMENT
            else "development"
            if subject in DEVELOPMENT
            else "train"
        )
        rows = sorted(
            (row for row in recording.observations if row.channel == "LATL"),
            key=lambda row: row.time_s,
        )
        signal = np.asarray([row.value for row in rows])
        times = np.asarray([row.time_s for row in rows])
        if len(times) != 362:
            raise ValueError(
                f"{recording.run_id} needs its complete 362-volume LATL series."
            )
        scale = signal[:CALIBRATION].std()
        if scale == 0:
            excluded.append(recording.run_id)
            continue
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
        key = sha256(
            times.tobytes()
            + measures.tobytes()
            + lexical_readouts.tobytes()
            + repr(recording.words).encode()
        ).digest()
        if key not in designs:
            designs[key] = design(
                recording.words, times, measures, lexical_readouts, kernel
            )
        groups[target].append(
            (
                recording.run_id,
                designs[key][CALIBRATION:],
                (signal[CALIBRATION:] - signal[:CALIBRATION].mean()) / scale,
            )
        )
    if any(not rows for rows in groups.values()):
        raise ValueError(
            "The pooled analysis needs training, development, and assessment listeners."
        )
    return groups, excluded, provenance, lexical_metadata


def combine(rows):
    return np.concatenate([row[1] for row in rows]), np.concatenate(
        [row[2] for row in rows]
    )


def coefficients(rows, width, baseline_penalty, grammar_penalty):
    x, y = combine(rows)
    x = x[:, width]
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale == 0] = 1.0
    x = (x - mean) / scale
    center = y.mean()
    controls = min(
        len(width),
        len(BASELINE)
        + int(any(index >= len(BASELINE) + len(MEASURES) for index in width))
        * len(LEXICAL),
    )
    prior = np.r_[
        np.full(controls, baseline_penalty),
        np.full(len(width) - controls, grammar_penalty),
    ]
    weights = np.linalg.solve(x.T @ x + len(y) * np.diag(prior), x.T @ (y - center))
    sigma = np.sqrt(np.mean((y - center - x @ weights) ** 2))
    return center, mean, scale, weights, sigma, width


def log_density(model, x, y):
    center, mean, scale, weights, sigma, width = model
    expected = center + ((x[:, width] - mean) / scale) @ weights
    return (
        -0.5 * ((y - expected) / sigma) ** 2 - np.log(sigma) - 0.5 * np.log(2 * np.pi)
    ).mean()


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
    args = parser.parse_args()

    groups, excluded, provenance, lexical_metadata = model_arrays(args.directory)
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
    dev_x, dev_y = combine(validation)
    models = {}
    selected = {}
    for family, control_columns in families.items():
        base_penalty = max(
            PENALTIES,
            key=lambda p: log_density(
                coefficients(learning, control_columns, p, p), dev_x, dev_y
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
                    key=lambda p: log_density(
                        coefficients(learning, columns, base_penalty, p), dev_x, dev_y
                    ),
                )
                if grammar_columns
                else base_penalty
            )
            selected[name] = {"baseline": base_penalty, "grammar": grammar_penalty}
            models[name] = coefficients(
                learning + validation if args.assessment else learning,
                columns,
                base_penalty,
                grammar_penalty,
            )
    learning = learning + validation if args.assessment else learning
    evaluation = groups["assessment"] if args.assessment else validation
    result = {
        "split": "assessment" if args.assessment else "development",
        "training_listeners": [row[0] for row in learning],
        "evaluation_listeners": [row[0] for row in evaluation],
        "calibration_volumes": CALIBRATION,
        "excluded_constant": excluded,
        "parser": provenance,
        "lexical": lexical_metadata,
        "selected_penalties": selected,
        "heldout_mean_log_density": {
            name: float(np.mean([log_density(model, x, y) for _, x, y in evaluation]))
            for name, model in models.items()
        },
        "coefficients": {
            name: dict(
                zip(
                    ((*BASELINE, *MEASURES, *LEXICAL)[i] for i in model[5]),
                    model[3].tolist(),
                    strict=True,
                )
            )
            for name, model in models.items()
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {k: v for k, v in result.items() if k not in ("parser", "coefficients")},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
