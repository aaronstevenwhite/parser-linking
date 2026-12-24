"""Run a pilot fit for one word-level or sampled recording in Layers."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
import torch

from quivers.continuous.tensor_backend import TensorBackend
from quivers.qiec.program_runtime import run_program

from examples.examples.benchmarks.qvr_modules import load_example
from examples.recordings.benchmarks.shared.layers_recordings import read_layers
from examples.recordings.benchmarks.shared.mg_backends import parser_word
from examples.recordings.benchmarks.shared.parser_events import Event, file_hash, read_events

RECORDING_MODELS = Path(__file__).resolve().parents[2] / "src" / "recordings" / "shared" / "recording_models.qvr.md"
PARSER_MEASURES = ("parser_merge_count", "parser_move_count")
PARSER_CONTROLS = ("parser_failed", "parser_search_truncated")
LAG_STEP = 0.01
PREDICTORS = (
    "word_onset",
    "word_length",
    "word_duration",
    *PARSER_CONTROLS,
    *PARSER_MEASURES,
)


def read_parser_features(directory: Path, recordings, *, extra=()) -> tuple[dict, dict]:
    path = directory / "parser_features.tsv"
    provenance = json.loads(
        (directory / "parser_provenance.json").read_text(encoding="utf-8")
    )
    events, digest = read_events(directory / "events.tsv")
    expected = [
        Event(
            run_id=run.run_id,
            word_id=word.word_id,
            sentence_id=word.sentence_id,
            position=word.position_in_sentence,
            word=parser_word(word.word),
        )
        for run in recordings
        for word in run.words
    ]
    if events != expected:
        raise ValueError(
            "The parser input must match the words and boundaries in the Lairs snapshot."
        )
    if (digest, file_hash(path)) != (
        provenance["events_sha256"],
        provenance["features_sha256"],
    ):
        raise ValueError(
            "The parser tables must match the digests in parser_provenance.json."
        )
    columns = (*PARSER_CONTROLS, *PARSER_MEASURES, *extra)
    records = {}
    with path.open(newline="", encoding="utf-8") as stream:
        rows = csv.DictReader(stream, delimiter="\t")
        required = {"run_id", "word_id", *columns}
        if not required <= set(rows.fieldnames or []):
            raise ValueError(f"{path} needs columns {', '.join(sorted(required))}.")
        for row in rows:
            key = row["run_id"], row["word_id"]
            values = tuple(float(row[name]) for name in columns)
            if key in records or not np.isfinite(values).all():
                raise ValueError(f"Repeated or nonfinite parser record {key!r}.")
            records[key] = values
    if records.keys() != {(event.run_id, event.word_id) for event in events}:
        raise ValueError("The parser output must have one row per stimulus word.")
    return records, provenance


class QVR:
    def __init__(self, source=RECORDING_MODELS):
        torch.set_num_threads(1)
        self.module = load_example(source)
        self.backend = TensorBackend()

    def dtype(self, value):
        """Return the tensor type of a program argument.

        Parameters
        ----------
        value : array_like
            The argument.

        Returns
        -------
        torch.dtype
            ``bool`` for Boolean values, ``int64`` for integers, and ``float64``
            otherwise.
        """
        kind = np.asarray(value).dtype.kind
        if kind == "b":
            return torch.bool
        if kind in "iu":
            return torch.int64
        return torch.float64

    def evaluate(self, name, **data):
        tensors = {
            key: torch.as_tensor(value, dtype=self.dtype(value))
            for key, value in data.items()
        }
        return run_program(
            self.module, name, data=tensors, sites={}, distributions=self.backend
        )


def kernels(qvr, fmri):
    if fmri:
        length = 32.0
        lags = np.arange(round(length / LAG_STEP) + 1) * LAG_STEP
        values = np.asarray(qvr.evaluate("hemodynamic", lags=lags).value)
        return length, {"hrf": values}
    length = 0.8
    lags = np.arange(round(length / LAG_STEP) + 1) * LAG_STEP
    tables = {}
    for delay in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6):
        shifted = lags - delay
        result = qvr.evaluate("triangle", lags=shifted, peak=0.1, end=0.2)
        tables[f"{delay + 0.1:.1f}s"] = np.asarray(result.value)
    return length, tables


def neural_design(onsets, offsets, times, marks, qvr, *, fmri):
    support, tables = kernels(qvr, fmri)
    design = np.empty((len(times), marks.shape[1], len(tables)))
    for anchors, features in ((onsets, slice(0, 1)), (offsets, slice(1, None))):
        order = np.flatnonzero(np.isfinite(anchors))
        order = order[np.argsort(anchors[order], kind="stable")]
        anchors = anchors[order]
        amplitudes = marks[order, features]
        for first in range(0, len(times), 256):
            block = times[first : first + 256]
            left = np.searchsorted(anchors, block[0] - support)
            right = np.searchsorted(anchors, block[-1], side="right")
            lag = block[:, None] - anchors[None, left:right]
            valid = (lag >= 0) & (lag <= support)
            indices = np.rint(np.clip(lag, 0, support) / LAG_STEP).astype(int)
            for column, table in enumerate(tables.values()):
                design[first : first + len(block), features, column] = (
                    np.where(valid, table[indices], 0.0) @ amplitudes[left:right]
                )
    names = [f"{name}@{kernel}" for name in PREDICTORS for kernel in tables]
    return design.reshape(len(times), -1), names


def fit_coefficients(design, response, penalty, binary):
    augmented = np.column_stack((np.ones(len(design)), design))
    regularizer = np.r_[0.0, np.full(design.shape[1], penalty)]
    if not binary:
        return np.linalg.solve(
            augmented.T @ augmented + np.diag(regularizer), augmented.T @ response
        )
    if len(set(response)) != 2:
        raise ValueError("The training portion must contain both fixation outcomes.")

    def objective(coef):
        logits = augmented @ coef
        error = expit(logits) - response
        loss = (np.logaddexp(0, logits) - response * logits).sum()
        return loss + 0.5 * np.dot(
            regularizer, coef**2
        ), augmented.T @ error + regularizer * coef

    result = minimize(
        objective, np.zeros(augmented.shape[1]), jac=True, method="L-BFGS-B"
    )
    if not result.success:
        raise RuntimeError(f"Fixation fit failed: {result.message}")
    return result.x


def fit(qvr, outcome, design, values, names, cutoff, penalty):
    training = design[:cutoff]
    mean = training.mean(axis=0)
    spread = training.std(axis=0)
    x = (design - mean) / np.where(spread > 0, spread, 1.0)
    x[:, spread == 0] = 0
    if outcome == "duration":
        response = np.log(values)
    elif outcome == "amplitude":
        center = values[:cutoff].mean()
        units = values[:cutoff].std()
        if units <= 0:
            raise ValueError("The training signal has constant amplitude.")
        response = (values - center) / units
    else:
        response = values

    binary = outcome == "fixation"
    coef = fit_coefficients(x[:cutoff], response[:cutoff], penalty, binary)
    expected = coef[0] + x @ coef[1:]
    data = {
        "x": x[cutoff:],
        "y": response[cutoff:],
        "weights": coef[1:],
        "intercept": coef[0],
    }
    if binary:
        data["y"] = values[cutoff:].astype(bool)
        predicted = expit(expected)
    else:
        sigma = float(np.sqrt(np.mean((response[:cutoff] - expected[:cutoff]) ** 2)))
        if not np.isfinite(sigma) or sigma <= 0:
            raise ValueError("The training residual scale must be finite and positive.")
        data["scale"] = sigma
        if outcome == "duration":
            data["y"] = values[cutoff:]
            predicted = np.exp(expected)
        else:
            predicted = center + units * expected

    # Score in chunks to keep the size of each finite QVR observation family bounded.
    log_density = 0.0
    for first in range(0, len(data["y"]), 512):
        batch = data | {key: data[key][first : first + 512] for key in ("x", "y")}
        result = qvr.evaluate(outcome, **batch)
        np.testing.assert_allclose(
            np.asarray(result.value),
            expected[cutoff + first : cutoff + first + len(batch["y"])],
            atol=1e-8,
            rtol=1e-8,
        )
        log_density += float(result.log_joint)
    if outcome == "amplitude":
        # Undo the change of variables for the likelihood of the recorded samples.
        log_density -= (len(response) - cutoff) * np.log(units)
    if not np.isfinite(log_density):
        raise ValueError("The held-out data have a nonfinite log density.")
    return predicted, {
        "heldout_mean_log_density": log_density / (len(response) - cutoff),
        "coefficients": dict(zip(names, coef[1:].tolist(), strict=True)),
        "intercept": float(coef[0]),
    }


def prepare(recording, features, outcome, channel, qvr):
    words = {word.word_id: word for word in recording.words}
    marks = np.asarray(
        [
            (
                1.0,
                np.log1p(len(word.word)),
                float(word.duration_s or 0.0),
                *features[recording.run_id, word.word_id],
            )
            for word in words.values()
        ]
    )
    counts = Counter(
        row.channel for row in recording.observations if row.value is not None
    )
    if channel is None:
        if len(counts) != 1:
            raise ValueError(
                f"Specify --channel. Observed values by channel: {dict(counts)}."
            )
        channel = next(iter(counts))
    observations = [
        row
        for row in recording.observations
        if row.channel == channel and row.value is not None and np.isfinite(row.value)
    ]
    values = np.asarray([row.value for row in observations], dtype=float)
    if len(values) < 30:
        raise ValueError(
            f"At least 30 observations are needed for {recording.run_id}/{channel}."
        )
    if outcome == "amplitude":
        order = np.argsort([row.time_s for row in observations], kind="stable")
        observations = [observations[index] for index in order]
        times = np.asarray([row.time_s for row in observations], dtype=float)
        onsets = np.asarray([word.onset_s for word in words.values()], dtype=float)
        if (
            not np.isfinite(onsets).all()
            or not np.isfinite(times).all()
            or np.any(np.diff(times) <= 0)
        ):
            raise ValueError(
                "Neural samples need unique increasing times and finite onsets."
            )
        timing = [
            word.features.get("timing_status", "aligned") for word in words.values()
        ]
        timed = np.asarray([not status.startswith("untimed") for status in timing])
        has_offset = np.asarray(
            [not status.startswith("invalid offset") for status in timing]
        )
        durations = np.asarray(
            [word.duration_s for word in words.values()], dtype=float
        )
        if not np.isfinite(durations).all() or np.any(durations < 0):
            raise ValueError(
                "Timed spoken words need nonnegative durations for offset anchoring."
            )
        design, names = neural_design(
            onsets[timed],
            np.where(has_offset, onsets + durations, np.nan)[timed],
            times,
            marks[timed],
            qvr,
            fmri=recording.modality.lower() == "fmri",
        )
        return observations, design, values[order], names, channel

    if outcome == "duration" and np.any(values <= 0):
        raise ValueError("A duration channel must contain positive values in seconds.")
    if outcome == "fixation" and not np.isin(values, (0.0, 1.0)).all():
        raise ValueError("A fixation channel must contain zeros and ones.")
    positions = {word_id: index for index, word_id in enumerate(words)}
    order = sorted(
        range(len(values)), key=lambda index: positions[observations[index].word_id]
    )
    observations = [observations[index] for index in order]
    aligned = marks[[positions[row.word_id] for row in observations]]
    # Keep the current word's duration in the response.
    fields = [1, 3, 4, 5, 6]
    return (
        observations,
        aligned[:, fields],
        values[order],
        [PREDICTORS[index] for index in fields],
        channel,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "dataset",
        type=Path,
        help="Prepared directory containing lairs/ and parser_features.tsv.",
    )
    parser.add_argument(
        "--outcome", choices=("duration", "fixation", "amplitude"), required=True
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--run", help="Select a run. By default use the first prepared run."
    )
    parser.add_argument(
        "--channel", help="Select an outcome from the Layers recording."
    )
    parser.add_argument(
        "--holdout",
        type=float,
        default=0.2,
        help="Fraction of observations held out at the end.",
    )
    parser.add_argument("--penalty", type=float, default=10.0)
    args = parser.parse_args()
    if not 0 < args.holdout < 0.5 or not np.isfinite(args.penalty) or args.penalty <= 0:
        parser.error(
            "--holdout must be in (0, 0.5) and --penalty must be positive and finite."
        )
    recordings = read_layers(args.dataset)
    matches = (
        recordings[:1]
        if args.run is None
        else [row for row in recordings if args.run == row.run_id]
    )
    if len(matches) != 1:
        parser.error(
            "Select one of the prepared runs with --run: "
            + ", ".join(row.run_id for row in recordings)
        )
    recording = matches[0]
    features, provenance = read_parser_features(args.dataset, recordings)
    qvr = QVR()
    rows, design, response, names, channel = prepare(
        recording, features, args.outcome, args.channel, qvr
    )
    cutoff = len(rows) - max(1, round(len(rows) * args.holdout))
    baseline_columns = [
        i for i, name in enumerate(names) if name.split("@")[0] not in PARSER_MEASURES
    ]
    baseline_names = [names[i] for i in baseline_columns]
    baseline_predictions, baseline = fit(
        qvr,
        args.outcome,
        design[:, baseline_columns],
        response,
        baseline_names,
        cutoff,
        args.penalty,
    )
    full_predictions, full = fit(
        qvr, args.outcome, design, response, names, cutoff, args.penalty
    )
    args.output.mkdir(parents=True, exist_ok=True)
    report = {
        "run_id": recording.run_id,
        "modality": recording.modality,
        "channel": channel,
        "outcome": args.outcome,
        "parser_provenance": provenance,
        "training_rows": cutoff,
        "heldout_rows": len(rows) - cutoff,
        "parser_failure_words": sum(
            features[recording.run_id, word.word_id][0] for word in recording.words
        ),
        "parser_truncated_words": sum(
            features[recording.run_id, word.word_id][1] for word in recording.words
        ),
        "baseline": baseline,
        "parser_model": full,
        "heldout_log_density_difference": full["heldout_mean_log_density"]
        - baseline["heldout_mean_log_density"],
    }
    (args.output / "fit.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    with (args.output / "predictions.tsv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.writer(stream, delimiter="\t")
        writer.writerow(
            (
                "observation_id",
                "word_id",
                "time_s",
                "heldout",
                "observed",
                "baseline",
                "with_parser",
            )
        )
        for i, row in enumerate(rows):
            writer.writerow(
                (
                    row.observation_id,
                    row.word_id,
                    row.time_s,
                    int(i >= cutoff),
                    response[i],
                    baseline_predictions[i],
                    full_predictions[i],
                )
            )
    print(
        json.dumps(
            {k: v for k, v in report.items() if k not in ("baseline", "parser_model")},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
