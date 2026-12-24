"""Prepare public recordings and replay the reported benchmark fits."""

import argparse
import csv
from errno import EXDEV
from hashlib import sha256
from io import BytesIO
import json
import math
from os import link
from pathlib import Path
from shutil import copy2, copytree
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from quivers.packages.workspace import Workspace

from examples.recordings.benchmarks.shared.public_recordings import fetch
from examples.recordings.benchmarks.shared.parser_events import file_hash

DATA_PACKAGE = Path(__file__).parents[2] / "recording_benchmark_data"
ANCHOR_PACKAGE = Path(__file__).parents[2] / "neural_anchor_data"
RELEASE = "https://github.com/aaronstevenwhite/parser-linking/releases/download/predictors-2026-12-16"
ARCHIVES = {
    "benchmark": (
        DATA_PACKAGE,
        "parser-linking-predictors.zip",
        "f0af3db380c332db40c36a2ad8f5dd7adfedf80724e8a9c387490295a65fcfd9",
    ),
    "anchor": (
        ANCHOR_PACKAGE,
        "parser-linking-anchor-predictors.zip",
        "0a3309cfb7c245475089186f2f0be31d58560cc8f0e7f13c84c2760f3053200b",
    ),
}
# Fields of a fit report that describe its inputs and design rather than scores.
# The comparison reports differences in them without treating them as failures,
# because a digest of a locally recomputed sidecar can change with its metadata
# while every array it holds is equal.
REPORT_CONFIGURATION = (
    "modality",
    "split",
    "rank",
    "calibration_scale",
    "legacy_expectation_anchor",
    "planned_channels",
    "coverage",
    "samples_by_partition",
    "training_runs",
    "training_samples",
    "evaluation_runs",
    "evaluation_samples",
    "excluded_runs",
    "panel",
    "acoustic",
    "assessment",
    "smooth_lags",
    "penalty_grid",
    "listener_effects",
    "tune_parser_gain",
    "variance_only",
    "parser_feature_digests",
    "lexical_feature_digests",
    "acoustic_feature_digests",
)
REPORT_SCORES = (
    "mean_log_density",
    "difference",
    "paired_listener_interval",
    "scores_by_run",
    "development_mean_log_density",
    "development_trials",
    "coefficient_norms",
    "development_rho",
    "fitted_rho",
    "fitted_ar_coefficients",
)
REPORT_SETTINGS = (
    "penalties",
    "baseline_penalty",
    "parser_penalty",
    "listener_penalty",
    "gain",
)
TOLERANCE = 1e-10
MEEG_REPORTS = {
    "eeg": (
        "history",
        "history-ar2",
        "history-spatial",
        "combined",
        "combined-alternative",
        "combined-scale",
    ),
    "meg": (
        "history",
        "history-ar2",
        "combined",
        "combined-alternative",
        "combined-scale",
    ),
}
# Reference reports for the EEG and MEG fits, named as `fit` writes them.
REFERENCE_REPORTS = frozenset(
    {f"{suite}-assessment.json" for suite in MEEG_REPORTS}
    | {
        f"{suite}-{label}-{stage}.json"
        for suite, labels in MEEG_REPORTS.items()
        for label in labels
        for stage in ("development", "assessment")
    }
)
SUITES = ("spr", "eye", "eeg", "meg", "fmri", "pilots")
PARSER_FILES = ("parser_features.tsv", "parser_provenance.json")
LEXICAL_FILES = ("word_surprisal.tsv", "word_surprisal_provenance.json")
STAGED_SEPARATELY = {*PARSER_FILES, *LEXICAL_FILES, "acoustic-controls.npz", "lairs"}
PILOTS = {
    "spr": (("duration", "reading_time"),),
    "eye": (("fixation", "fixated"), ("duration", "gaze_duration")),
    "eeg": (("amplitude", "27"),),
    "meg": (("amplitude", "MEG 001"),),
    "fmri": (("amplitude", "LATL"),),
}
MEEG_COUNTS = {"eeg": 39, "meg": 196}
HISTORY_GRID = ("--penalties", "0.01", "0.1", "1", "10", "100", "1000")
COMBINED = ("--acoustic", "--smooth-lags", "--observation", "ar2", "ar2_student")
SUBTLEX_URL = (
    "https://www.ugent.be/pp/experimentele-psychologie/en/research/documents/"
    "subtlexus/subtlexus2.zip"
)
SUBTLEX_SHA256 = "67e595da1b399d2a21e25a1466a8d9f242f21a219c6bbbd3e089c4779ad83856"


def run(module, *args):
    command = [sys.executable, "-m", "examples.recordings." + module, *map(str, args)]
    subprocess.run(command, check=True)


def acquisitions(root, modality):
    with (root / "inventory" / "runs.tsv").open(encoding="utf-8", newline="") as stream:
        rows = [
            row[:4] for row in csv.reader(stream, delimiter="\t") if row[0] == modality
        ]
    if len(rows) != MEEG_COUNTS[modality] or len({tuple(row) for row in rows}) != len(
        rows
    ):
        raise ValueError(
            f"Expected {MEEG_COUNTS[modality]} distinct {modality} acquisitions."
        )
    return rows


def prepare_recording(module, path, cache, *before_path, options=()):
    if not path.exists():
        run(module, *before_path, path, "--cache", cache, *options)


def prepare(root, cache, suites):
    if {"eeg", "meg"}.intersection(suites):
        prepare_recording("neural.prepare_neural_pool", root / "inventory", cache)
    for suite in suites:
        if suite in MEEG_COUNTS:
            for modality, subject, session, task in acquisitions(root, suite):
                path = root / "decoded" / "-".join((modality, subject, session, task))
                prepare_recording(
                    "shared.import_recordings",
                    path,
                    cache,
                    suite,
                    options=(
                        "--subject",
                        subject,
                        "--session",
                        session,
                        "--task",
                        task,
                        "--full",
                        "--channels",
                        root / "inventory" / f"{suite}-channels.txt",
                    ),
                )
        elif suite == "fmri":
            for radius in (10, 6):
                prepare_recording(
                    "shared.import_recordings",
                    root / f"fmri-{radius}mm",
                    cache,
                    suite,
                    options=("--subject", "all", "--all-rois", "--roi-radius", radius),
                )
        elif suite == "pilots":
            for modality in PILOTS:
                prepare_recording(
                    "shared.import_recordings",
                    root / f"pilot-{modality}",
                    cache,
                    modality,
                )
        else:
            prepare_recording(
                "behavioral.behavior_benchmark",
                root / f"behavior-{suite}",
                cache,
                "prepare",
                suite,
            )


def predictor_files(archive, key, source, *, lexical=True):
    events = file_hash(source / "events.tsv")
    files = {}
    for table, provenance in (
        (PARSER_FILES, LEXICAL_FILES) if lexical else (PARSER_FILES,)
    ):
        try:
            values = archive.read(f"{key}/{table}")
            meta = archive.read(f"{key}/{provenance}")
        except KeyError as error:
            raise ValueError(
                f"Missing required predictor pair for {key}: {table}."
            ) from error
        info = json.loads(meta)
        if (
            info["events_sha256"] != events
            or info["features_sha256"] != sha256(values).hexdigest()
        ):
            raise ValueError(
                f"{key}/{table} does not match the verified events and feature digests."
            )
        files.update({table: values, provenance: meta})
    return files


def link_or_copy(source, target):
    try:
        link(source, target)
    except OSError as error:
        if error.errno != EXDEV:
            raise
        copy2(source, target)


def stage(source, archive, destination, profile, *, lexical=True):
    files = predictor_files(
        archive, f"{profile}/{source.name}", source, lexical=lexical
    )
    copytree(
        source,
        destination,
        copy_function=link_or_copy,
        ignore=lambda directory, names: STAGED_SEPARATELY.intersection(names),
    )
    # The fit reads the immutable Lairs commit. Response arrays still live inside
    # the staged recording so the media resolver can verify their relative paths.
    (destination / "lairs").symlink_to(
        (source / "lairs").resolve(strict=True), target_is_directory=True
    )
    for name, data in files.items():
        (destination / name).write_bytes(data)
    return destination


def compare_meeg(paths, suite, pool, reports, label, panel, *options):
    dev = reports / f"{suite}-{label}-development.json"
    assessment = reports / f"{suite}-{label}-assessment.json"
    common = (*paths, "--modality", suite, "--pool", pool, "--panel", panel, *options)
    run("neural.compare_meeg_models", *common, "--output", dev)
    run(
        "neural.compare_meeg_models",
        *common,
        "--assessment",
        "--development-report",
        dev,
        "--output",
        assessment,
    )


def fit_meeg(root, cache, archive, staging, reports, suite):
    followup_baselines = ("--baseline", "lexical") if suite == "meg" else ()
    pool = root / "inventory" / "pool.json"
    inputs = [root / "decoded" / "-".join(row) for row in acquisitions(root, suite)]
    ordinary = [
        stage(path, archive, staging / "ordinary" / path.name, "ordinary")
        for path in inputs
    ]
    rich = [
        stage(path, archive, staging / "native" / path.name, "native")
        for path in inputs
    ]
    run(
        "neural.fit_meeg_pool",
        *ordinary,
        "--modality",
        suite,
        "--pool",
        pool,
        "--assessment",
        "--require-full",
        "--output",
        reports / f"{suite}-assessment.json",
    )
    compare_meeg(ordinary, suite, pool, reports, "history", "history", *HISTORY_GRID)
    compare_meeg(
        ordinary,
        suite,
        pool,
        reports,
        "history-ar2",
        "history",
        *HISTORY_GRID,
        "--smooth-lags",
        "--observation",
        "ar2",
        *followup_baselines,
    )
    if suite == "eeg":
        spatial_options = (
            *HISTORY_GRID,
            "--smooth-lags",
            "--observation",
            "ar2_spatial",
        )
        compare_meeg(
            ordinary,
            suite,
            pool,
            reports,
            "history-spatial",
            "history",
            *spatial_options,
        )
    run("neural.acoustic_controls", *rich, "--cache", cache)
    compare_meeg(
        rich,
        suite,
        pool,
        reports,
        "combined",
        "both",
        *COMBINED,
        *followup_baselines,
    )
    modifier = "--tune-parser-gain" if suite == "eeg" else "--listener-effects"
    compare_meeg(
        rich,
        suite,
        pool,
        reports,
        "combined-alternative",
        "both",
        *COMBINED,
        *followup_baselines,
        modifier,
    )
    compare_meeg(
        rich,
        suite,
        pool,
        reports,
        "combined-scale",
        "both",
        "--acoustic",
        "--smooth-lags",
        "--observation",
        "ar2_student",
        "--baseline",
        "lexical",
        "--variance-only",
    )


def fit(root, cache, archive, staging, reports, suites):
    for suite in suites:
        if suite in MEEG_COUNTS:
            fit_meeg(root, cache, archive, staging, reports, suite)
        elif suite == "fmri":
            for radius in (10, 6):
                name = f"fmri-{radius}mm"
                source = stage(
                    root / name, archive, staging / "ordinary" / name, "ordinary"
                )
                run(
                    "neural.fit_fmri_pool",
                    source,
                    "--all-regions",
                    "--roi-radius",
                    radius,
                    "--assessment",
                    "--require-full",
                    "--output",
                    reports / f"{name}-assessment.json",
                )
        elif suite == "pilots":
            for modality, outcomes in PILOTS.items():
                name = f"pilot-{modality}"
                source = stage(
                    root / name,
                    archive,
                    staging / "ordinary" / name,
                    "ordinary",
                    lexical=False,
                )
                for outcome, channel in outcomes:
                    run(
                        "shared.fit_recording",
                        source,
                        "--outcome",
                        outcome,
                        "--channel",
                        channel,
                        "--output",
                        reports / f"{name}-{channel.replace(' ', '-')}",
                    )
        else:
            frequency = fetch(cache, "subtlexus2.zip", SUBTLEX_URL, SUBTLEX_SHA256)
            name = f"behavior-{suite}"
            source = stage(
                root / name, archive, staging / "ordinary" / name, "ordinary"
            )
            reader = ("--reader-holdout",) if suite == "spr" else ()
            run(
                "behavioral.behavior_benchmark",
                "fit",
                source,
                *reader,
                "--output",
                reports / f"{name}-assessment.json",
            )
            run(
                "behavioral.behavior_benchmark",
                "fit",
                source,
                *reader,
                "--nested-lexical",
                "--frequency-archive",
                frequency,
                "--output",
                reports / f"{name}-lexical-assessment.json",
            )


def read_predictors(data_package):
    return Workspace(data_package).data("predictors")


def fetch_archives(names):
    """Download the derived predictor archives from the workspace release."""
    for name in names:
        package, filename, digest = ARCHIVES[name]
        path = fetch(package / "data", filename, f"{RELEASE}/{filename}", digest)
        print(f"{path} matches its SHA-256 digest.")


class ReportComparison:
    """Compare a replayed fit report with the reference report of the same fit."""

    def __init__(self):
        self.configuration = {}
        self.settings = {}
        self.outside_tolerance = {}
        self.largest_difference = {}
        self.missing = []
        self.values = 0

    def scores(self, key, original, replay):
        if isinstance(original, bool) or isinstance(replay, bool):
            if original != replay:
                self.outside_tolerance[key] = self.outside_tolerance.get(key, 0) + 1
        elif isinstance(original, (int, float)) and isinstance(replay, (int, float)):
            self.values += 1
            difference = abs(original - replay)
            if difference:
                self.largest_difference[key] = max(
                    self.largest_difference.get(key, 0.0), difference
                )
            if not math.isclose(original, replay, rel_tol=TOLERANCE, abs_tol=TOLERANCE):
                self.outside_tolerance[key] = self.outside_tolerance.get(key, 0) + 1
        elif (
            isinstance(original, dict)
            and isinstance(replay, dict)
            and original.keys() == replay.keys()
        ):
            for field in original:
                self.scores(key, original[field], replay[field])
        elif (
            isinstance(original, list)
            and isinstance(replay, list)
            and len(original) == len(replay)
        ):
            for value, other in zip(original, replay, strict=True):
                self.scores(key, value, other)
        elif original != replay:
            self.outside_tolerance[key] = self.outside_tolerance.get(key, 0) + 1

    def model(self, name, original, replay):
        for field in REPORT_SCORES:
            if field in original:
                self.scores(f"{name}.{field}", original[field], replay.get(field))
        for field in REPORT_SETTINGS:
            if field in original and original[field] != replay.get(field):
                self.settings[f"{name}.{field}"] = {
                    "original": original[field],
                    "replay": replay.get(field),
                }

    def report(self, original, replay):
        for field in REPORT_CONFIGURATION:
            if field in original and original[field] != replay.get(field):
                self.configuration[field] = {
                    "original": original[field],
                    "replay": replay.get(field),
                }
        for tag, fitted in original["models"].items():
            if tag not in replay["models"]:
                self.missing.append(tag)
                continue
            self.model(tag, fitted, replay["models"][tag])
            for control, branches in fitted.get("baselines", {}).items():
                replayed = replay["models"][tag].get("baselines", {}).get(control, {})
                for label, branch in branches.items():
                    if label not in replayed:
                        self.missing.append(f"{tag}.{control}.{label}")
                    else:
                        self.model(f"{tag}.{control}.{label}", branch, replayed[label])

    def summary(self):
        return {
            "scores_match": not self.outside_tolerance and not self.missing,
            "settings_match": not self.settings,
            "numeric_values_compared": self.values,
            "values_outside_tolerance": self.outside_tolerance,
            "largest_absolute_differences": self.largest_difference,
            "missing_models": self.missing,
            "setting_differences": self.settings,
            "configuration_differences": self.configuration,
        }


def compare(archive, reports):
    """Compare each replayed report with its reference in the archive."""
    originals = sorted(
        name
        for name in archive.namelist()
        if name.startswith("reference/") and name.endswith(".json")
    )
    if {name.removeprefix("reference/") for name in originals} != REFERENCE_REPORTS:
        raise ValueError(
            "The predictor archive does not hold the reference reports for the "
            "EEG and MEG benchmark fits."
        )
    results, unreplayed = {}, []
    for member in originals:
        name = member.removeprefix("reference/")
        replay = reports / name
        if not replay.is_file():
            unreplayed.append(name)
            continue
        comparison = ReportComparison()
        comparison.report(
            json.loads(archive.read(member)),
            json.loads(replay.read_text(encoding="utf-8")),
        )
        results[name] = comparison.summary()
    if not results:
        raise ValueError(f"{reports} holds none of the reports the archive records.")
    summary = {
        "tolerance": TOLERANCE,
        "reports_compared": len(results),
        "numeric_values_compared": sum(
            result["numeric_values_compared"] for result in results.values()
        ),
        "all_scores_match": all(
            result["scores_match"] and result["settings_match"]
            for result in results.values()
        ),
        "not_replayed": unreplayed,
        "reports": results,
    }
    (reports / "comparison.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return summary


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    stages = cli.add_subparsers(dest="stage", required=True)
    download = stages.add_parser(
        "fetch", help="download the derived predictor archives"
    )
    download.add_argument(
        "--only", choices=tuple(ARCHIVES), nargs="+", default=tuple(ARCHIVES)
    )
    for stage in ("prepare", "fit"):
        command = stages.add_parser(stage)
        command.add_argument(
            "--prepared", type=Path, required=True, help="root for the Layers imports"
        )
        command.add_argument(
            "--cache",
            type=Path,
            required=True,
            help="cache for public source downloads",
        )
        command.add_argument("--only", choices=SUITES, nargs="+", default=SUITES)
        if stage == "fit":
            command.add_argument(
                "--reports",
                type=Path,
                required=True,
                help="new directory for development and assessment results",
            )
    for command in (stages.choices["fit"], stages.add_parser("compare")):
        command.add_argument(
            "--data-package",
            type=Path,
            default=DATA_PACKAGE,
            help="Quivers package with the locked predictor archive",
        )
    stages.choices["compare"].add_argument(
        "--reports", type=Path, required=True, help="directory written by fit"
    )
    args = cli.parse_args()
    if args.stage == "fetch":
        fetch_archives(tuple(dict.fromkeys(args.only)))
        return
    if args.stage == "compare":
        with ZipFile(BytesIO(read_predictors(args.data_package))) as archive:
            summary = compare(archive, args.reports)
        print(
            f"{summary['reports_compared']} reports and "
            f"{summary['numeric_values_compared']} values compared; "
            f"scores {'match' if summary['all_scores_match'] else 'differ'}."
        )
        if not summary["all_scores_match"]:
            sys.exit(1)
        return
    suites = tuple(dict.fromkeys(args.only))
    if args.stage == "prepare":
        prepare(args.prepared, args.cache, suites)
        return
    with ZipFile(BytesIO(read_predictors(args.data_package))) as archive:
        args.reports.mkdir(parents=True)
        with TemporaryDirectory(dir=args.reports, prefix=".inputs-") as work:
            fit(args.prepared, args.cache, archive, Path(work), args.reports, suites)


if __name__ == "__main__":
    main()
