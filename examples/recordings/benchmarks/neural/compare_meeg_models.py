"""Compare parser readout panels and matched source observation models."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np

from examples.recordings.benchmarks.neural.meeg_comparison import (
    PENALTIES,
    Design,
    compare,
    save_report,
)
from examples.recordings.benchmarks.neural.meeg_pool import GROUPS, read_runs
from examples.recordings.benchmarks.neural.sensor_geometry import lead_field, source_grid
from examples.recordings.benchmarks.shared.factorial_state import MEASURE_CELLS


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
        source_grid=source_grid,
        lead_field=lead_field,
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
