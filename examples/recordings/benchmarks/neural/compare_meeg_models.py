"""Compare parser readout panels and matched source observation models."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from examples.recordings.benchmarks.neural.factorial_predictors import (
    expectation_table, measure_table, unavailable_column,
)
from examples.recordings.benchmarks.neural.fit_meeg_pool import (
    GROUPS,
    PEAKS,
    SUPPORT,
    acquisition_identity,
    interval_design,
    point_design,
    read_runs,
    source_basis,
)
from examples.recordings.benchmarks.neural.innovation_scale import InnovationScale, ScaleRegression
from examples.recordings.benchmarks.neural.neural_predictors import (
    BASELINE,
    LEXICAL,
    MEASURES,
    POST_SCAN,
    PRE_SCAN,
    anchor_times,
)
from examples.recordings.benchmarks.neural.observation_fit import (
    Observation,
    SourceRegression,
    standardization,
)
from examples.recordings.benchmarks.shared.decompose_expectations import COLUMNS as EXPECTATIONS
from examples.recordings.benchmarks.shared.factorial_state import MEASURE_CELLS
from examples.recordings.benchmarks.shared.fit_recording import PARSER_MEASURES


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
    def __init__(
        self, panel, acoustic, lexical=True, *,
        expectations_root=None, measures_root=None, lexical_root=None, measures=(),
    ):
        self.panel = panel
        self.acoustic = acoustic
        self.lexical = lexical
        self.extra = ()
        self.audio_names = ()
        self.acoustic_feature_digests = []
        self.expectations_root = expectations_root
        self.measures_root = measures_root
        self.lexical_root = lexical_root
        self.expectation_receipts = []
        self.measure_receipts = []
        self.raw_lm_receipts = []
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
            from examples.recordings.benchmarks.neural.state_readouts import (
                HISTORY_HELD,
                HISTORY_OFFSET,
            )

            self.bands["history"] = (*HISTORY_HELD, *HISTORY_OFFSET)
            self.order += self.bands["history"]
        if panel in ("native", "both"):
            from examples.recordings.benchmarks.neural.state_readouts import (
                NATIVE_CONTROLS,
                NATIVE_HELD,
                NATIVE_OFFSET,
            )

            self.extra = (*NATIVE_HELD, *NATIVE_OFFSET, *NATIVE_CONTROLS)
            self.bands["native"] = (*NATIVE_HELD, *NATIVE_OFFSET)
            self.order += self.extra
            self.controls += NATIVE_CONTROLS
        if self.expectations_root is not None:
            self.order.extend(EXPECTATIONS)
        self.measure_cells = tuple(name for name in measures if name not in self.order)
        reserved = {*self.controls, *LEXICAL, *EXPECTATIONS}
        if any(name in reserved for name in measures):
            raise ValueError("A baseline column cannot be requested as a parser measure.")
        if self.measure_cells:
            if self.measures_root is None:
                raise ValueError(f"Missing predictor data for {', '.join(self.measure_cells)}.")
            for name in self.measure_cells:
                unavailable = unavailable_column(name)
                if unavailable in self.order or unavailable in self.measure_cells:
                    raise ValueError(f"Conflicting measure column {name!r}.")
                self.order.extend((name, unavailable))
        self.measure_bands = {f"measure:{name}": (name,) for name in measures}
        self.bands.update(self.measure_bands)
        if acoustic:
            from examples.recordings.benchmarks.neural.acoustic_controls import ACOUSTIC_NAMES

            self.order += ACOUSTIC_NAMES
            self.audio_names = ACOUSTIC_NAMES
        if len(set(self.order)) != len(self.order):
            raise ValueError("Predictor names must be distinct.")

    def columns(self, names):
        width = len(PEAKS)
        indices = (self.order.index(name) for name in names)
        return tuple(i * width + lag for i in indices for lag in range(width))

    def __call__(self, directory, recordings):
        audio = None
        expectations, external = {}, {}
        if self.expectations_root is not None or self.measure_cells:
            with (directory / "events.tsv").open("rb") as stream:
                events_hash = file_digest(stream, "sha256").hexdigest()
            keys = {
                (recording.run_id, word.word_id)
                for recording in recordings for word in recording.words
            }
            if self.expectations_root is not None:
                expectations, receipt = expectation_table(
                    self.expectations_root / directory.name, events_hash
                )
                if expectations.keys() != keys:
                    raise ValueError(f"{directory}: expectation scores omit or add word events.")
                self.expectation_receipts.append(receipt)
            if self.measure_cells:
                external, receipt = measure_table(
                    self.measures_root / directory.name, self.measure_cells, events_hash
                )
                if external.keys() != keys:
                    raise ValueError(f"{directory}: factorial measures omit or add word events.")
                self.measure_receipts.append(receipt)
            if self.lexical:
                lexical_directory = (
                    directory if self.lexical_root is None else self.lexical_root / directory.name
                )
                raw = json.loads(
                    (lexical_directory / "word_surprisal_provenance.json").read_text(encoding="utf-8")
                )
                self.raw_lm_receipts.append({key: raw[key] for key in ("model", "revision")})
        if self.acoustic:
            from examples.recordings.benchmarks.neural.acoustic_controls import (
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
                from examples.recordings.benchmarks.neural.state_readouts import history_readouts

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
                from examples.recordings.benchmarks.neural.state_readouts import NATIVE_HELD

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
            for table in (expectations, external):
                if table:
                    scores = np.asarray(
                        [table[recording.run_id, word.word_id] for word in words]
                    )
                    pieces.append(point_design(offsets[has_offset], scores[has_offset], times))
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


def score_known_listeners(
    observer, training, evaluation, columns, model, lag_count, frozen=None
):
    """Adapt source coefficients with each listener's training stories."""
    fitted, scale = model
    train_by_listener = {}
    test_by_listener = {}
    for rows, groups in ((training, train_by_listener), (evaluation, test_by_listener)):
        for row in rows:
            listener, _, _ = acquisition_identity(row.run.identity, "meg")
            groups.setdefault(listener, []).append(row)
    regressions = {
        listener: SourceRegression(
            rows, columns, observer.precision, lag_count, observer.segment_precision
        )
        for listener, rows in train_by_listener.items()
        if listener in test_by_listener
    }

    def evaluate(listener_penalty):
        output = {}
        for listener, rows in test_by_listener.items():
            coefficients = fitted
            if listener in regressions and listener_penalty is not None:
                coefficients, _ = regressions[listener].fit(
                    np.full(len(fitted), listener_penalty),
                    initial=fitted,
                    center=fitted,
                )
            output.update(observer.score((coefficients, scale), rows, columns))
        return output

    if frozen is not None:
        multiplier = frozen["listener_penalty"]
        return evaluate(multiplier), multiplier
    values = [(None, observer.score(model, evaluation, columns))]
    values.extend(
        (multiplier, evaluate(multiplier)) for multiplier in (0.001, 0.1, 10.0, 1000.0)
    )
    multiplier, scores = max(values, key=lambda item: np.mean(list(item[1].values())))
    return scores, multiplier


def parser_gain_scores(observer, evaluation, columns, controls, augmented, frozen):
    """Shrink the parser-associated change in the mean toward the matched baseline."""
    base_weights, noise = controls
    added_weights, _ = augmented
    padded = np.zeros_like(added_weights)
    padded[: len(base_weights)] = base_weights
    change = added_weights - padded

    def evaluate(gain):
        return observer.score((padded + gain * change, noise), evaluation, columns)

    if frozen is None:
        candidates = (0.0, 0.0625, 0.125, 0.25, 0.5, 0.75, 1.0)
        scores = [(gain, evaluate(gain)) for gain in candidates]
        return max(scores, key=lambda item: np.mean(list(item[1].values())))
    gain = float(frozen["gain"])
    return gain, evaluate(gain)


def compare_innovation_scale(
    observer,
    learning,
    evaluation,
    fixed_mean,
    standardization,
    controls,
    layout,
    grid,
    frozen,
    modality,
):
    coefficients, sigma = fixed_mean
    scale = InnovationScale(observer, sigma)
    training = [
        scale.trace(row, standardization, controls, coefficients) for row in learning
    ]
    testing = [
        scale.trace(row, standardization, controls, coefficients) for row in evaluation
    ]
    results = {}
    for label, names in layout.items():
        flattened = [name for block in names.values() for name in block]
        columns = (0, *(1 + index for index in flattened))
        widths = [
            1 + len(block) if index == 0 else len(block)
            for index, block in enumerate(names.values())
        ]
        model = ScaleRegression(training, columns)
        if frozen is None:
            fixed = ()
            if label != "variance_controls":
                fixed = tuple(results["variance_controls"]["penalties"].values())
            penalties, _, _ = select(
                model, scale, testing, widths, fixed, grid, shared=False
            )
        else:
            penalties = tuple(frozen[label]["penalties"][name] for name in names)
        scores = scale.score(model.fit(np.repeat(penalties, widths)), testing, columns)
        result = {
            "penalties": dict(zip(names, penalties, strict=True)),
            "mean_log_density": float(np.mean(list(scores.values()))),
            "scores_by_run": scores,
        }
        if label != "variance_controls":
            reference = results["variance_controls"]
            result["difference"] = (
                result["mean_log_density"] - reference["mean_log_density"]
            )
            result["paired_listener_interval"] = paired_interval(
                scores, reference["scores_by_run"], modality
            )
        results[label] = result
    return results


def compare(
    runs,
    design,
    kind,
    modality,
    rank,
    baselines,
    grid,
    frozen=None,
    smooth=False,
    listener_effects=False,
    tune_parser_gain=False,
    variance_only=False,
    release_design=False,
):
    if release_design and variance_only:
        raise ValueError("Innovation-scale comparisons need the sampled design.")
    groups = {part: [run for run in runs if run.partition == part] for part in GROUPS}
    learning, validation = groups["train"], groups["development"]
    basis = source_basis(runs, rank)
    if frozen is None:
        if release_design:
            for run in groups["assessment"]:
                run.design = None
        fitting, evaluation = learning, validation
        before = Observation.estimate(learning, kind)
        final_scale = standardization(learning)
        final = before.moments(
            learning + validation, basis, *final_scale, release_design=release_design
        )
        development_learning = [final[run.identity] for run in learning]
        development_evaluation = [final[run.identity] for run in validation]
        after = before
        development_rho = before.rho
    else:
        fitting, evaluation = learning + validation, groups["assessment"]
        after = Observation.estimate(fitting, kind)
        final_scale = standardization(fitting)
        final = after.moments(
            fitting + evaluation, basis, *final_scale, release_design=release_design
        )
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
            if design.acoustic:
                control_bands["lexical"] = LEXICAL
            else:
                control_bands["controls"] += LEXICAL
        if baseline in ("matched-word", "conditioned"):
            names = EXPECTATIONS[:1] if baseline == "matched-word" else EXPECTATIONS[1:3]
            control_bands["expectations"] = (*names, EXPECTATIONS[3])
        layouts = {
            "controls": ((), False),
            "shared": (first_bands, True),
            "banded": (first_bands, False),
        }
        if design.measure_bands:
            layouts = {}
            for band, (name,) in design.measure_bands.items():
                label = f"controls:{name}" if name in design.measure_cells else "controls"
                layouts[label] = ((), False)
                layouts[band] = ((band,), True)
        elif len(design.bands) > len(first_bands):
            layouts["rich_banded"] = (tuple(design.bands), False)
        if variance_only:
            layouts = {"controls": ((), False)}
        methods = {}
        baseline_model = None
        last_label = next(reversed(layouts))
        for label, (bands, shared) in layouts.items():
            base_label = "controls"
            local_controls = control_bands
            _, _, name = label.partition(":")
            if name in design.measure_cells:
                base_label = f"controls:{name}"
                local_controls = {**control_bands, "availability": (unavailable_column(name),)}
            control_groups = [design.columns(names) for names in local_controls.values()]
            base_names = [name for names in local_controls.values() for name in names]
            grouped = control_groups + [
                design.columns(design.bands[key]) for key in bands
            ]
            columns = tuple(i for group in grouped for i in group)
            widths = [len(group) for group in grouped]
            penalty_names = (*local_controls, *bands)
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
                        methods[base_label]["penalties"][key] for key in local_controls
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
            predictor_penalties = np.repeat(penalties, widths)
            model = refit.fit(predictor_penalties)
            if label == "controls":
                baseline_model = model
            if listener_effects:
                values, listener_penalty = score_known_listeners(
                    after,
                    final_learning,
                    final_evaluation,
                    columns,
                    model,
                    lag_count,
                    frozen=None if frozen is None else selection,
                )
            else:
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
            if listener_effects:
                result["listener_penalty"] = listener_penalty
            if label != base_label:
                base = methods[base_label]
                result["difference"] = (
                    result["mean_log_density"] - base["mean_log_density"]
                )
                result["paired_listener_interval"] = paired_interval(
                    values, base["scores_by_run"], modality
                )
            methods[label] = result
            if tune_parser_gain and label == last_label:
                frozen_gain = (
                    None
                    if frozen is None
                    else frozen["baselines"][baseline]["gain_adjusted"]
                )
                gain, adjusted = parser_gain_scores(
                    after, final_evaluation, columns, baseline_model, model, frozen_gain
                )
                score = float(np.mean(list(adjusted.values())))
                base = methods["controls"]
                methods["gain_adjusted"] = {
                    "gain": gain,
                    "mean_log_density": score,
                    "scores_by_run": adjusted,
                    "difference": score - base["mean_log_density"],
                    "paired_listener_interval": paired_interval(
                        adjusted, base["scores_by_run"], modality
                    ),
                }
        if variance_only:
            blocks = {
                "variance_controls": control_bands,
                "variance_parser": {**control_bands, **design.bands},
            }
            layout = {
                label: {
                    group: [design.order.index(name) for name in variables]
                    for group, variables in bands.items()
                }
                for label, bands in blocks.items()
            }
            methods.update(
                compare_innovation_scale(
                    after,
                    final_learning,
                    final_evaluation,
                    baseline_model,
                    final_scale,
                    columns,
                    layout,
                    grid,
                    None if frozen is None else frozen["baselines"][baseline],
                    modality,
                )
            )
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
    parser.add_argument("--listener-effects", action="store_true")
    parser.add_argument("--tune-parser-gain", action="store_true")
    parser.add_argument("--variance-only", action="store_true")
    parser.add_argument(
        "--release-design", action="store_true",
        help="Discard sampled designs after their sufficient statistics are computed.",
    )
    parser.add_argument("--penalties", nargs="+", type=float, default=PENALTIES)
    parser.add_argument("--assessment", action="store_true")
    parser.add_argument("--development-report", type=Path)
    parser.add_argument("--expectations-root", type=Path)
    parser.add_argument("--measures-root", type=Path)
    parser.add_argument("--lexical-root", type=Path)
    parser.add_argument(
        "--measure", nargs="+", default=[],
        help="one or more predictor names, or 'all' for the factorial registry",
    )
    parser.add_argument(
        "--baseline",
        choices=("word", "lexical", "matched-word", "conditioned"),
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
    if sum((args.listener_effects, args.tune_parser_gain, args.variance_only)) > 1:
        parser.error(
            "Run listener effects, parser gain, and variance comparisons separately."
        )
    if args.listener_effects and args.modality != "meg":
        parser.error(
            "Listener effects require separate training and assessment stories."
        )
    if args.rank <= 0:
        parser.error("--rank must be positive")
    if args.release_design and (len(args.observation) != 1 or args.variance_only):
        parser.error("--release-design requires one mean-response observation model.")
    if args.measure == ["all"]:
        args.measure = [cell.id for cell in MEASURE_CELLS]
    if len(set(args.measure)) != len(args.measure):
        parser.error("Request each parser measure once.")
    if args.measure and (args.tune_parser_gain or args.variance_only):
        parser.error("Run gain and innovation variance comparisons with a parser panel.")
    if args.measures_root is not None and not args.measure:
        parser.error("--measures-root requires --measure.")
    if set(args.baseline) & {"matched-word", "conditioned"} and args.expectations_root is None:
        parser.error("Matched word and conditioned baselines require --expectations-root.")
    lexical_directories = (
        args.directories if args.lexical_root is None
        else [args.lexical_root / directory.name for directory in args.directories]
    )
    lexical = all(
        (directory / "word_surprisal.tsv").is_file() for directory in lexical_directories
    )
    if "lexical" in args.baseline and not lexical:
        parser.error("Lexical comparisons require language-model scores for every acquisition.")
    design = Design(
        args.panel, args.acoustic, lexical, expectations_root=args.expectations_root,
        measures_root=args.measures_root, lexical_root=args.lexical_root, measures=args.measure,
    )
    pool = json.loads(args.pool.read_text(encoding="utf-8"))[args.modality]
    runs, excluded, parser_hashes, lexical_hashes, coverage = read_runs(
        args.directories,
        pool,
        args.modality,
        require_full=True,
        extra=design.extra,
        design_builder=design,
        expectation_at_offset=True,
        lexical_root=args.lexical_root,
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
    if args.listener_effects:
        report["listener_effects"] = True
    if args.tune_parser_gain:
        report["tune_parser_gain"] = True
    if args.variance_only:
        report["variance_only"] = True
    if args.acoustic:
        report["acoustic_feature_digests"] = design.acoustic_feature_digests
    if args.measure or args.expectations_root is not None:
        with args.pool.open("rb") as stream:
            report["pool_sha256"] = file_digest(stream, "sha256").hexdigest()
        report["measure_cells"] = args.measure
        report["expectation_receipts"] = design.expectation_receipts
        report["measure_receipts"] = design.measure_receipts
        report["raw_lm_receipts"] = design.raw_lm_receipts
        if len({(item["model"], item["revision"]) for item in design.raw_lm_receipts}) > 1:
            raise ValueError("Raw surprisal scores disagree on their language model.")
        if "lexical" in args.baseline and design.expectation_receipts and any(
            (raw["model"], raw["revision"]) != (split["model"], split["revision"])
            for raw, split in zip(design.raw_lm_receipts, design.expectation_receipts, strict=True)
        ):
            raise ValueError("The raw and decomposed scores refer to different language models.")
        for field in ("model", "revision", "parser", "parser_revision", "projection", "support", "protocol"):
            if len({item[field] for item in design.expectation_receipts}) > 1:
                raise ValueError(f"Expectation scores disagree on {field!r} across acquisitions.")
    previous = None
    if args.assessment:
        previous = json.loads(args.development_report.read_text(encoding="utf-8"))
        matching = set(report) - {"assessment"}
        if (
            previous["assessment"]
            or previous.get("smooth_lags", False) != args.smooth_lags
            or previous.get("listener_effects", False) != args.listener_effects
            or previous.get("tune_parser_gain", False) != args.tune_parser_gain
            or previous.get("variance_only", False) != args.variance_only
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
        with args.development_report.open("rb") as stream:
            report["development_report_sha256"] = file_digest(
                stream, "sha256"
            ).hexdigest()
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
            listener_effects=args.listener_effects,
            tune_parser_gain=args.tune_parser_gain,
            variance_only=args.variance_only,
            release_design=args.release_design,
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
