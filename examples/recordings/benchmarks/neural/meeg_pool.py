"""Read the Alice EEG or MEG-MASC story pool and fit source-constrained response models to it."""

from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import re

import didactic.api as dx
import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.sparse.linalg import LinearOperator, cg

from examples.recordings.benchmarks.shared.fit_recording import (
    PARSER_CONTROLS,
    PARSER_MEASURES,
    QVR,
    read_parser_features,
)
from examples.recordings.benchmarks.shared.layers_recordings import read_layers
from examples.recordings.benchmarks.neural.neural_predictors import (
    MEASURES,
    PRE_SCAN,
    POST_SCAN,
    anchor_times,
    lexical_table,
)
from examples.recordings.benchmarks.neural.eeg_reference import average_reference_basis


REGULARIZATION = (0.0001, 0.001, 0.01, 0.1, 1.0)
PEAKS = np.arange(1, 8) * 0.1
SUPPORT = 0.8
GRID = np.linspace(0, SUPPORT, 81)
TRIANGLES = np.stack([np.maximum(0, 1 - np.abs(GRID - peak) / 0.1) for peak in PEAKS])
PRIMITIVES = cumulative_trapezoid(TRIANGLES, GRID, axis=1, initial=0.0)
GROUPS = ("train", "development", "assessment")
RELEASE_ACQUISITIONS = {"eeg": 39, "meg": 196}
RELEASE_SEGMENTS = {"eeg": 39, "meg": 3381}


class Run(dx.Model):
    """One recorded segment with its design, calibrated response, and forward field.

    Parameters
    ----------
    identity : str
        The segment.
    partition : str
        The planned partition: train, development, or assessment.
    design : np.ndarray | None
        The predictors, one row per sample; ``None`` once released.
    response : np.ndarray
        The referenced sensor response divided by the calibration scale.
    field : np.ndarray
        The forward field of the source grid.
    reference : np.ndarray
        The sensor reference projection.
    scale : np.ndarray
        The calibration scale of each channel.
    word_count : int
        The number of words in the segment.
    """

    identity: str
    partition: str
    design: np.ndarray | None = dx.field(opaque=True)
    response: np.ndarray = dx.field(opaque=True)
    field: np.ndarray = dx.field(opaque=True)
    reference: np.ndarray = dx.field(opaque=True)
    scale: np.ndarray = dx.field(opaque=True)
    word_count: int


class Moments(dx.Model):
    """The sufficient statistics of one segment under a standardized design.

    Parameters
    ----------
    run : Run
        The segment.
    gram : np.ndarray
        The Gram matrix of the filtered design.
    cross : np.ndarray
        The cross product of the filtered design and response.
    squares : np.ndarray
        The squared norm of the filtered response in each channel.
    calibrated_field : np.ndarray
        The projected forward field divided by the calibration scale.
    size : int
        The number of samples.
    """

    run: Run = dx.field(opaque=True)
    gram: np.ndarray = dx.field(opaque=True)
    cross: np.ndarray = dx.field(opaque=True)
    squares: np.ndarray = dx.field(opaque=True)
    calibrated_field: np.ndarray = dx.field(opaque=True)
    size: int


def acquisition_identity(identity, modality):
    if modality == "eeg":
        match = re.fullmatch(r"alice-eeg-sub(\d+)", identity)
        if match is not None:
            return int(match[1]), 0, 0
    else:
        match = re.fullmatch(
            r"masc-meg-sub(\d+)-ses(\d+)-task(\d+)(?:-story-\d+)?", identity
        )
        if match is not None:
            return tuple(map(int, match.groups()))
    raise ValueError(f"{identity} is not a {modality.upper()} acquisition identity.")


def split_run(identity, partitions, modality):
    subject, _, task = acquisition_identity(identity, modality)
    if modality == "eeg":
        if partitions[subject] == "test":
            return "assessment"
        if partitions[subject] == "development" or subject % 7 == 1:
            return "development"
        return "train"
    if task == 3:
        return "assessment"
    if task == 2:
        return "development"
    if task in (0, 1):
        return "train"
    raise ValueError(f"No MEG story partition for {identity}.")


def coverage(selection, seen, modality):
    planned = {
        (row["subject"], row["session"], row["task"]) for row in selection["runs"]
    }
    supplied = {acquisition_identity(identity, modality) for identity in seen}
    if not supplied <= planned:
        raise ValueError(
            f"Acquisitions outside the pool manifest: {sorted(supplied - planned)}."
        )
    return {
        "planned_acquisitions": len(planned),
        "supplied_acquisitions": len(supplied),
        "supplied_segments": len(seen),
        "missing_subject_session_task": sorted(planned - supplied),
    }


def pooled_calibration_scale(windows):
    # The segment intercepts remove between-window offsets. Pool within-window variance.
    samples = sum(count for count, _ in windows)
    return np.sqrt(sum(count * scale**2 for count, scale in windows) / samples)


def calibrate_acquisitions(
    runs: list[Run], acquisitions: dict[str, list[tuple[int, int]]]
) -> None:
    """Divide each MEG segment's response by the scale pooled over its acquisition.

    Parameters
    ----------
    runs : list[Run]
        The segments, each holding its uncalibrated response and the scale of
        its own calibration window; replaced in place.
    acquisitions : dict[str, list[tuple[int, int]]]
        For each acquisition, the calibration sample count and the index in
        ``runs`` of each of its segments.

    Raises
    ------
    ValueError
        If the pooled scale of an acquisition is not finite and positive in
        every channel.
    """
    for acquisition, rows in acquisitions.items():
        scale = pooled_calibration_scale(
            [(count, runs[index].scale) for count, index in rows]
        )
        if (scale <= 0.0).any() or not np.isfinite(scale).all():
            raise ValueError(
                f"MEG acquisition {acquisition} has an unusable calibration channel."
            )
        for _, index in rows:
            run = runs[index]
            runs[index] = run.with_(scale=scale, response=run.response / scale)


def point_design(anchors, amplitudes, times):
    design = np.empty((len(times), amplitudes.shape[1], len(PEAKS)))
    for first in range(0, len(times), 256):
        sample = times[first : first + 256]
        wanted = (anchors >= sample[0] - SUPPORT) & (anchors <= sample[-1])
        lags = sample[:, None] - anchors[None, wanted]
        for index, triangle in enumerate(TRIANGLES):
            kernel = np.interp(lags, GRID, triangle, left=0.0, right=0.0)
            design[first : first + len(sample), :, index] = kernel @ amplitudes[wanted]
    return design.reshape(len(times), -1)


def interval_design(starts, stops, amplitudes, times):
    design = np.empty((len(times), amplitudes.shape[1], len(PEAKS)))
    for first in range(0, len(times), 256):
        sample = times[first : first + 256]
        wanted = (stops >= sample[0] - SUPPORT) & (starts <= sample[-1])
        left = sample[:, None] - starts[None, wanted]
        right = sample[:, None] - stops[None, wanted]
        for index, primitive in enumerate(PRIMITIVES):
            kernel = np.interp(left, GRID, primitive, left=0.0) - np.interp(
                right, GRID, primitive, left=0.0
            )
            design[first : first + len(sample), :, index] = kernel @ amplitudes[wanted]
    return design.reshape(len(times), -1)


def prepare_design(recording, readouts, lexical, times, *, expectation_at_offset=False):
    words = recording.words
    onsets, offsets, starts, has_onset, has_offset, held = anchor_times(words)
    base_width = len(PARSER_CONTROLS) + len(MEASURES)
    rows = np.asarray([readouts[recording.run_id, word.word_id] for word in words])
    controls, counts, before, after = np.split(
        rows[:, :base_width],
        (
            len(PARSER_CONTROLS),
            len(PARSER_CONTROLS) + len(PARSER_MEASURES),
            len(PARSER_CONTROLS) + len(PARSER_MEASURES) + len(PRE_SCAN),
        ),
        axis=1,
    )
    words_and_status = np.column_stack(
        (np.log1p([len(word.word) for word in words]), offsets - onsets, controls)
    )
    baseline = np.column_stack(
        (
            point_design(onsets[has_onset], np.ones((has_onset.sum(), 1)), times),
            point_design(offsets[has_offset], words_and_status[has_offset], times),
        )
    )
    expectation = (
        point_design(offsets[has_offset], before[has_offset], times)
        if expectation_at_offset
        else interval_design(starts[held], offsets[held], before[held], times)
    )
    structural = np.column_stack(
        (
            point_design(offsets[has_offset], counts[has_offset], times),
            expectation,
            point_design(offsets[has_offset], after[has_offset], times),
        )
    )
    if lexical:
        scores = np.asarray([lexical[recording.run_id, word.word_id] for word in words])
        linguistic = point_design(offsets[has_offset], scores[has_offset], times)
    else:
        linguistic = np.empty((len(times), 0))
    return np.column_stack((baseline, structural, linguistic))


def read_runs(
    directories,
    selection,
    modality,
    *,
    source_grid,
    lead_field,
    require_full,
    extra=(),
    design_builder=None,
    expectation_at_offset=False,
    lexical_root=None,
):
    """Read the planned runs of one pool with their forward fields and designs.

    Parameters
    ----------
    directories : sequence of Path
        Imported recording directories, each with parser readouts.
    selection : dict
        The pool plan for this modality: its runs, partitions and ordered channels.
    modality : {"eeg", "meg"}
        The recording modality every run must have.
    source_grid : callable
        Returns the source space shared by every run; called once, after the
        inventory check.
    lead_field : callable
        Maps a signal, the source space, the modality and the sampling rate to
        the lead field whose rows follow the signal's channel order.
    require_full : bool
        Whether to refuse any pool short of the pinned release inventory.
    extra : tuple of str
        Further parser readouts to read beside the standard ones.
    design_builder : callable or None
        Builds a per-directory design extension from the directory and its
        recordings.
    expectation_at_offset : bool
        Whether expectations are timed at the word offset.
    lexical_root : Path or None
        A directory holding lexical scores per input directory name.

    Returns
    -------
    tuple
        The runs, the excluded segments with reasons, the parser and lexical
        provenance digests, and the inventory coverage.

    Raises
    ------
    ValueError
        If the pool is incomplete when ``require_full`` is set, a run repeats or
        disagrees with the plan, a calibration channel is unusable, lexical
        scores cover only some directories, or a planned partition is empty.
    """
    if require_full and len(selection["runs"]) != RELEASE_ACQUISITIONS[modality]:
        raise ValueError(
            f"The complete {modality.upper()} pool needs "
            f"{RELEASE_ACQUISITIONS[modality]} acquisitions in its manifest."
        )
    grid = source_grid()
    partitions = {row["subject"]: row["participant_split"] for row in selection["runs"]}
    channels = tuple(selection["channels"])
    reference = (
        average_reference_basis(len(channels))
        if modality == "eeg"
        else np.eye(len(channels))
    )
    fields = {}
    runs = []
    acquisition_calibration = defaultdict(list)
    seen = set()
    lexical_provenance = []
    parser_provenance = []
    excluded = []
    for directory in directories:
        recordings = read_layers(directory, materialize_samples=False)
        readouts, provenance = read_parser_features(
            directory, recordings, extra=(*PRE_SCAN, *POST_SCAN, *extra)
        )
        lexical_directory = (
            directory if lexical_root is None else lexical_root / directory.name
        )
        lexical, lex_meta = lexical_table(
            lexical_directory, provenance["events_sha256"]
        )
        if lexical and lexical.keys() != readouts.keys():
            raise ValueError(
                "The lexical scores and parser readouts must have the same word IDs."
            )
        extend = (
            None if design_builder is None else design_builder(directory, recordings)
        )
        parser_provenance.append(provenance["features_sha256"])
        lexical_provenance.append(
            None if lex_meta is None else lex_meta["features_sha256"]
        )
        for recording in recordings:
            identity = recording.run_id
            if require_full and modality == "meg" and "-story-" not in identity:
                raise ValueError(f"{identity} needs an MEG import made with --full.")
            if identity in seen:
                raise ValueError(f"The run {identity} was provided twice.")
            seen.add(identity)
            signal = recording.signal
            if (
                signal is None
                or signal.channels != channels
                or recording.modality != modality
            ):
                raise ValueError(
                    f"{identity} must have the modality and ordered channels in the pool plan."
                )
            end = signal.times_s[0] + min(
                5.0, 0.2 * (signal.times_s[-1] - signal.times_s[0])
            )
            cutoff = np.searchsorted(signal.times_s, end)
            if cutoff < 10 or len(signal.times_s) - cutoff < 30:
                excluded.append(
                    {"run": identity, "reason": "short calibration or response"}
                )
                continue
            measured = signal.values @ reference if modality == "eeg" else signal.values
            calibration = measured[:cutoff]
            scale = calibration.std(axis=0)
            if modality == "eeg" and (scale == 0.0).any():
                excluded.append(
                    {
                        "run": identity,
                        "reason": "constant retained calibration coordinate",
                    }
                )
                continue
            geometry_key = json.dumps(signal.geometry, sort_keys=True)
            if geometry_key not in fields:
                multiplier = 1e6 if modality == "eeg" else 1e15
                fields[geometry_key] = multiplier * lead_field(
                    signal, grid, modality, recording.sample_hz
                )
            field = fields[geometry_key]
            times = signal.times_s[cutoff:]
            x = prepare_design(
                recording,
                readouts,
                lexical,
                times,
                expectation_at_offset=expectation_at_offset,
            )
            if extend is not None:
                x = extend(recording, readouts, times, x)
            y = measured[cutoff:] - calibration.mean(axis=0)
            if modality == "meg":
                # An MEG segment is calibrated by the scale pooled over its
                # acquisition, so its response is divided once that is known.
                acquisition_calibration[
                    acquisition_identity(identity, modality)
                ].append((cutoff, len(runs)))
            else:
                y /= scale
            runs.append(
                Run(
                    identity=identity,
                    partition=split_run(identity, partitions, modality),
                    design=x,
                    response=y,
                    field=field,
                    reference=reference,
                    scale=scale,
                    word_count=len(recording.words),
                )
            )
    calibrate_acquisitions(runs, acquisition_calibration)
    if any(row is None for row in lexical_provenance) and any(
        row is not None for row in lexical_provenance
    ):
        raise ValueError(
            "Provide lexical scores for every input directory or omit them for all."
        )
    if set(GROUPS) != {run.partition for run in runs}:
        raise ValueError(
            "Supply enough complete runs to populate all three planned partitions."
        )
    inventory = coverage(selection, seen, modality)
    if require_full and inventory["missing_subject_session_task"]:
        raise ValueError(
            f"The input omits {len(inventory['missing_subject_session_task'])} acquisitions from the pool manifest."
        )
    if require_full and inventory["supplied_segments"] != RELEASE_SEGMENTS[modality]:
        raise ValueError(
            f"The complete {modality.upper()} pool needs "
            f"{RELEASE_SEGMENTS[modality]} segments."
        )
    return runs, excluded, parser_provenance, lexical_provenance, inventory


def source_basis(runs, rank):
    train_fields = [
        (row.reference.T @ row.field) / row.scale[:, None]
        for row in runs
        if row.partition == "train"
    ]
    covariance = sum(field.T @ field for field in train_fields) / len(train_fields)
    values, vectors = np.linalg.eigh(covariance)
    if rank > int(np.count_nonzero(values > values[-1] * 1e-10)):
        raise ValueError(
            "The forward fields do not distinguish the requested number of source modes."
        )
    return vectors[:, -rank:] / np.sqrt(values[-1])


def statistics(runs, basis, training):
    total = sum(len(run.design) for run in training)
    mean = sum(run.design.sum(axis=0) for run in training) / total
    second = sum((run.design**2).sum(axis=0) for run in training) / total
    scale = np.sqrt(np.maximum(second - mean**2, 0.0))
    scale[scale < 1e-10] = 1.0
    records = {}
    for run in runs:
        design = (run.design - mean) / scale
        projected = (run.reference.T @ run.field @ basis) / run.scale[:, None]
        records[run.identity] = Moments(
            run=run,
            gram=design.T @ design,
            cross=design.T @ run.response,
            squares=(run.response**2).sum(axis=0),
            calibrated_field=projected,
            size=len(design),
        )
    return records, mean, scale


def error(record, columns, weights):
    prediction = weights @ record.calibrated_field.T
    cross = record.cross[list(columns)]
    gram = record.gram[np.ix_(columns, columns)]
    return np.maximum(
        0.0,
        record.squares
        - 2 * (prediction * cross).sum(axis=0)
        + (prediction * (gram @ prediction)).sum(axis=0),
    )


def coefficients(rows, columns, penalty, control_width, structural_penalty):
    grams = [row.gram[np.ix_(columns, columns)] for row in rows]
    fields = [row.calibrated_field.T @ row.calibrated_field for row in rows]
    target = sum(row.cross[list(columns)] @ row.calibrated_field for row in rows)
    rows_count = sum(row.size for row in rows)
    prior = (
        rows_count
        * np.r_[
            np.full(control_width, penalty),
            np.full(len(columns) - control_width, structural_penalty),
        ]
    )
    weight_shape = target.shape
    n_variables = target.size

    def product(vector):
        coefficients = vector.reshape(weight_shape)
        result = prior[:, None] * coefficients
        for gram, field in zip(grams, fields, strict=True):
            result += gram @ coefficients @ field
        return result.ravel()

    diagonal = prior[:, None] + sum(
        np.outer(gram.diagonal(), field.diagonal())
        for gram, field in zip(grams, fields, strict=True)
    )
    operator = LinearOperator(
        (n_variables, n_variables), dtype=np.float64, matvec=product
    )
    preconditioner = LinearOperator(
        (n_variables, n_variables),
        dtype=np.float64,
        matvec=lambda v: v / diagonal.ravel(),
    )
    weights, result = cg(
        operator, target.ravel(), M=preconditioner, rtol=1e-7, maxiter=400
    )
    if result != 0:
        raise RuntimeError(
            f"The source ridge solve did not converge (status {result})."
        )
    weights = weights.reshape(weight_shape)
    sigma = np.sqrt(sum(error(row, columns, weights) for row in rows) / rows_count)
    return weights, np.maximum(sigma, 1e-8)


def scores(model, rows, columns):
    weights, sigma = model
    return {
        row.run.identity: float(
            (
                -0.5 * error(row, columns, weights) / (row.size * sigma**2)
                - np.log(sigma)
                - 0.5 * np.log(2 * np.pi)
            ).mean()
        )
        for row in rows
    }


def verify_projection(mode, run, basis, runs_center, runs_scale, columns, weights):
    model = QVR(Path(__file__).resolve().parents[2] / "src" / "recordings" / "neural" / "meeg_models.qvr.md")
    currents = ((run.design[:8] - runs_center) / runs_scale)[:, columns] @ weights
    field = (run.field @ basis).T
    expected = currents @ field @ run.reference
    params = {"currents": currents, "field": field}
    if mode == "eeg":
        params["reference"] = run.reference
    actual = np.asarray(model.evaluate(f"{mode}_prediction", **params).value)
    np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=1e-8)
