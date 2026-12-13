"""Compare parser readout panels and matched source observation models."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from examples.recordings.neural.fit_meeg_pool import (
    GROUPS,
    PEAKS,
    SUPPORT,
    acquisition_identity,
    interval_design,
    point_design,
    read_runs,
    source_basis,
)
from examples.recordings.neural.neural_predictors import (
    BASELINE,
    LEXICAL,
    MEASURES,
    POST_SCAN,
    PRE_SCAN,
    anchor_times,
)
from examples.recordings.neural.observation_fit import (
    Observation,
    SourceRegression,
    standardization,
)
from examples.recordings.shared.fit_recording import PARSER_MEASURES


PENALTIES = (0.0001, 0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0)


def continuous_design(samples, rate):
    lags = np.arange(round(SUPPORT * rate) + 1) / rate
    return np.column_stack(
        [
            np.convolve(channel, np.maximum(0.0, 1.0 - abs(lags - peak) / 0.1))[
                : len(channel)
            ]
            / rate
            for channel in samples.T
            for peak in PEAKS
        ]
    )


class Design:
    def __init__(self, panel, acoustic, lexical=True):
        self.panel = panel
        self.acoustic = acoustic
        self.lexical = lexical
        self.extra = ()
        self.audio_names = ()
        self.acoustic_feature_digests = []
        self.controls = list(BASELINE)
        self.bands = {
            "operations": PARSER_MEASURES,
            "expectation": PRE_SCAN,
            "update": POST_SCAN,
        }
        self.order = [*BASELINE, *MEASURES]
        if lexical:
            self.order += LEXICAL
        if panel in ("history", "both"):
            from examples.recordings.neural.state_readouts import (
                HISTORY_HELD,
                HISTORY_OFFSET,
            )

            self.bands["history"] = (*HISTORY_HELD, *HISTORY_OFFSET)
            self.order += self.bands["history"]
        if panel in ("native", "both"):
            from examples.recordings.neural.state_readouts import (
                NATIVE_CONTROLS,
                NATIVE_HELD,
                NATIVE_OFFSET,
            )

            self.extra = (*NATIVE_HELD, *NATIVE_OFFSET, *NATIVE_CONTROLS)
            self.bands["native"] = (*NATIVE_HELD, *NATIVE_OFFSET)
            self.order += self.extra
            self.controls += NATIVE_CONTROLS
        if acoustic:
            from examples.recordings.neural.acoustic_controls import ACOUSTIC_NAMES

            self.order += ACOUSTIC_NAMES
            self.audio_names = ACOUSTIC_NAMES

    def columns(self, names):
        width = len(PEAKS)
        indices = (self.order.index(name) for name in names)
        return tuple(i * width + lag for i in indices for lag in range(width))

    def __call__(self, directory, recordings):
        audio = None
        if self.acoustic:
            from examples.recordings.neural.acoustic_controls import (
                FILENAME,
                read_acoustic_controls,
            )

            audio = read_acoustic_controls(directory, recordings=recordings)
            with (directory / FILENAME).open("rb") as stream:
                self.acoustic_feature_digests.append(
                    file_digest(stream, "sha256").hexdigest()
                )

        def extend(recording, readouts, times, current):
            words = recording.words
            _, offsets, starts, _, has_offset, held = anchor_times(words)
            rows = np.asarray(
                [readouts[recording.run_id, word.word_id] for word in words]
            )
            pieces = [current]
            if self.panel in ("history", "both"):
                from examples.recordings.neural.state_readouts import history_readouts

                before, after = history_readouts(
                    words, rows, (*BASELINE[3:], *MEASURES, *self.extra)
                )
                pieces.extend(
                    (
                        interval_design(
                            starts[held], offsets[held], before[held], times
                        ),
                        point_design(offsets[has_offset], after[has_offset], times),
                    )
                )
            if self.extra:
                from examples.recordings.neural.state_readouts import NATIVE_HELD

                before, after = np.split(
                    rows[:, -len(self.extra) :], [len(NATIVE_HELD)], axis=1
                )
                pieces.extend(
                    (
                        interval_design(
                            starts[held], offsets[held], before[held], times
                        ),
                        point_design(offsets[has_offset], after[has_offset], times),
                    )
                )
            if audio is not None:
                features = continuous_design(
                    audio[recording.run_id], recording.sample_hz
                )
                pieces.append(features[-len(times) :])
            design = np.column_stack(pieces)
            if design.shape[1] != len(self.order) * len(PEAKS):
                raise ValueError(
                    f"The predictor layout disagrees with {recording.run_id}."
                )
            return design

        return extend


def select(regression, observation, validation, widths, start, grid, *, shared):
    """Compare priors on development responses, holding control shrinkage fixed."""
    positions = np.repeat(np.arange(len(widths)), widths)
    tried = {}
    initial = None

    def evaluate(values):
        nonlocal initial
        values = tuple(values)
        if values not in tried:
            model = regression.fit(np.asarray(values)[positions], initial=initial)
            initial = model[0]
            scores = observation.score(model, validation, regression.columns)
            tried[values] = float(np.mean(list(scores.values())))
        return tried[values], values

    free = len(widths) - len(start)
    best = max(evaluate(start + (penalty,) * free) for penalty in grid)[1]
    if not shared and free > 1:
        for index in range(len(start), len(widths)):
            best = max(
                evaluate(best[:index] + (penalty,) + best[index + 1 :])
                for penalty in grid
            )[1]
    return best, tried[best], len(tried)


def paired_interval(model, comparator, modality):
    groups = {}
    for run, value in model.items():
        listener, _, _ = acquisition_identity(run, modality)
        groups.setdefault(listener, []).append(value - comparator[run])
    counts = np.asarray([len(rows) for rows in groups.values()])
    changes = np.asarray([sum(rows) for rows in groups.values()])
    draws = np.random.default_rng(4129).integers(len(groups), size=(2000, len(groups)))
    return np.quantile(
        changes[draws].sum(axis=1) / counts[draws].sum(axis=1), [0.025, 0.975]
    ).tolist()


def compare(
    runs, design, kind, modality, rank, baselines, grid, frozen=None, smooth=False
):
    groups = {part: [run for run in runs if run.partition == part] for part in GROUPS}
    learning, validation = groups["train"], groups["development"]
    basis = source_basis(runs, rank)
    if frozen is None:
        fitting, evaluation = learning, validation
        before = Observation.estimate(learning, kind)
        final_scale = standardization(learning)
        final = before.moments(learning + validation, basis, *final_scale)
        development_learning = [final[run.identity] for run in learning]
        development_evaluation = [final[run.identity] for run in validation]
        after = before
        development_rho = before.rho
    else:
        fitting, evaluation = learning + validation, groups["assessment"]
        after = Observation.estimate(fitting, kind)
        final_scale = standardization(fitting)
        final = after.moments(fitting + evaluation, basis, *final_scale)
        development_rho = frozen["development_rho"]
    final_learning = [final[run.identity] for run in fitting]
    final_evaluation = [final[run.identity] for run in evaluation]
    results = {}
    lag_count = len(PEAKS) if smooth else None
    first_bands = tuple(design.bands)[:3]
    for baseline in baselines:
        control_bands = {"controls": tuple(design.controls)}
        if design.acoustic:
            control_bands["acoustic"] = design.audio_names
            if baseline == "lexical":
                control_bands["lexical"] = LEXICAL
        elif baseline == "lexical":
            control_bands["controls"] += LEXICAL
        control_groups = [design.columns(names) for names in control_bands.values()]
        base_names = [name for names in control_bands.values() for name in names]
        layouts = {
            "controls": ((), False),
            "shared": (first_bands, True),
            "banded": (first_bands, False),
        }
        if len(design.bands) > len(first_bands):
            layouts["rich_banded"] = (tuple(design.bands), False)
        methods = {}
        for label, (bands, shared) in layouts.items():
            grouped = control_groups + [
                design.columns(design.bands[key]) for key in bands
            ]
            columns = tuple(i for group in grouped for i in group)
            widths = [len(group) for group in grouped]
            penalty_names = (*control_bands, *bands)
            if frozen is None:
                selection = SourceRegression(
                    development_learning,
                    columns,
                    before.precision,
                    lag_count,
                    before.segment_precision,
                )
                fixed = ()
                if bands:
                    fixed = tuple(
                        methods["controls"]["penalties"][key] for key in control_bands
                    )
                penalties, best, trials = select(
                    selection,
                    before,
                    development_evaluation,
                    widths,
                    fixed,
                    grid,
                    shared=shared,
                )
            else:
                selection = frozen["baselines"][baseline][label]
                if set(selection["penalties"]) != set(penalty_names):
                    raise ValueError(
                        f"The development report uses a different layout for {label}."
                    )
                penalties = tuple(
                    selection["penalties"][name] for name in penalty_names
                )
                if not all(penalty in grid for penalty in penalties):
                    raise ValueError(
                        f"The development report uses an unknown penalty for {label}."
                    )
                best, trials = (
                    selection["development_mean_log_density"],
                    selection["development_trials"],
                )
            refit = SourceRegression(
                final_learning,
                columns,
                after.precision,
                lag_count,
                after.segment_precision,
            )
            model = refit.fit(np.repeat(penalties, widths))
            values = after.score(model, final_evaluation, columns)
            result = {
                "penalties": dict(zip(penalty_names, penalties, strict=True)),
                "development_mean_log_density": best,
                "development_trials": trials,
                "penalties_at_grid_edge": [
                    name
                    for name, penalty in zip(penalty_names, penalties, strict=True)
                    if penalty in (grid[0], grid[-1])
                ],
                "mean_log_density": float(np.mean(list(values.values()))),
                "scores_by_run": values,
                "coefficient_norms": {
                    name: float(np.linalg.norm(weight))
                    for name, weight in zip(
                        base_names
                        + [name for band in bands for name in design.bands[band]],
                        model[0].reshape(-1, len(PEAKS), rank),
                        strict=True,
                    )
                },
            }
            if label != "controls":
                base = methods["controls"]
                result["difference"] = (
                    result["mean_log_density"] - base["mean_log_density"]
                )
                result["paired_listener_interval"] = paired_interval(
                    values, base["scores_by_run"], modality
                )
            methods[label] = result
        results[baseline] = methods
    result = {
        "development_rho": development_rho,
        "fitted_rho": after.rho,
        "baselines": results,
    }
    if len(after.coefficients) > 1:
        result["fitted_ar_coefficients"] = after.coefficients
    return result


def save_report(report, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = NamedTemporaryFile(
        "w", encoding="utf-8", dir=output.parent, delete=False
    )
    staged = Path(temporary.name)
    try:
        with temporary:
            json.dump(report, temporary, indent=2, allow_nan=False)
            temporary.write("\n")
        staged.replace(output)
    finally:
        staged.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", type=Path, nargs="+")
    parser.add_argument("--modality", choices=("eeg", "meg"), required=True)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rank", type=int, default=12)
    parser.add_argument(
        "--panel", choices=("none", "history", "native", "both"), default="none"
    )
    parser.add_argument("--acoustic", action="store_true")
    parser.add_argument("--smooth-lags", action="store_true")
    parser.add_argument("--penalties", nargs="+", type=float, default=PENALTIES)
    parser.add_argument("--assessment", action="store_true")
    parser.add_argument("--development-report", type=Path)
    parser.add_argument(
        "--baseline",
        choices=("word", "lexical"),
        nargs="+",
        default=["word", "lexical"],
    )
    parser.add_argument(
        "--observation",
        choices=("independent", "ar1", "ar2", "ar2_spatial", "ar2_student"),
        nargs="+",
        default=["independent", "ar1"],
    )
    args = parser.parse_args()
    if args.assessment != (args.development_report is not None):
        parser.error("An assessment requires its saved --development-report.")
    if args.assessment and args.development_report.resolve() == args.output.resolve():
        parser.error("Use a separate output path to preserve the development report.")
    grid = tuple(sorted(set(args.penalties)))
    if not np.isfinite(grid).all() or any(penalty <= 0 for penalty in grid):
        parser.error("Penalty candidates must be positive and finite.")
    if args.rank <= 0:
        parser.error("--rank must be positive")
    lexical = all(
        (directory / "word_surprisal.tsv").exists() for directory in args.directories
    )
    if "lexical" in args.baseline and not lexical:
        parser.error("Lexical comparisons require GPT-2 scores for every acquisition.")
    design = Design(args.panel, args.acoustic, lexical)
    pool = json.loads(args.pool.read_text(encoding="utf-8"))[args.modality]
    runs, excluded, parser_hashes, lexical_hashes, coverage = read_runs(
        args.directories,
        pool,
        args.modality,
        require_full=True,
        extra=design.extra,
        design_builder=design,
        expectation_at_offset=True,
    )
    if excluded:
        raise ValueError(
            f"The complete comparison cannot omit {len(excluded)} segments."
        )
    print(f"Verified {coverage['supplied_segments']} segments.", flush=True)
    report = {
        "modality": args.modality,
        "coverage": coverage,
        "legacy_expectation_anchor": "word_offset",
        "samples_by_partition": {
            part: sum(len(run.response) for run in runs if run.partition == part)
            for part in GROUPS
        },
        "panel": args.panel,
        "acoustic": args.acoustic,
        "rank": args.rank,
        "penalty_grid": list(grid),
        "assessment": args.assessment,
        "parser_feature_digests": parser_hashes,
        "lexical_feature_digests": lexical_hashes,
    }
    if args.smooth_lags:
        report["smooth_lags"] = True
    if args.acoustic:
        report["acoustic_feature_digests"] = design.acoustic_feature_digests
    previous = None
    if args.assessment:
        previous = json.loads(args.development_report.read_text(encoding="utf-8"))
        matching = set(report) - {"assessment"}
        if (
            previous["assessment"]
            or previous.get("smooth_lags", False) != args.smooth_lags
            or any(previous.get(key) != report[key] for key in matching)
        ):
            raise ValueError(
                "The assessment inputs do not match the development report."
            )
        if not set(args.observation) <= previous["models"].keys():
            raise ValueError(
                "The assessment asks for an observation model absent from development."
            )
        for kind in args.observation:
            if not set(args.baseline) <= previous["models"][kind]["baselines"].keys():
                raise ValueError(
                    "The assessment asks for a comparator absent from development."
                )
    models = {}
    report["models"] = models
    for kind in args.observation:
        models[kind] = compare(
            runs,
            design,
            kind,
            args.modality,
            args.rank,
            args.baseline,
            grid,
            frozen=None if previous is None else previous["models"][kind],
            smooth=args.smooth_lags,
        )
        save_report(report, args.output)
        print(
            kind,
            {
                base: {
                    name: row.get("difference", row["mean_log_density"])
                    for name, row in methods.items()
                }
                for base, methods in models[kind]["baselines"].items()
            },
            flush=True,
        )


if __name__ == "__main__":
    main()
