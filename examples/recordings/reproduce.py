"""Prepare public recordings and replay the reported benchmark fits."""

import argparse
import csv
from errno import EXDEV
from hashlib import sha256
from io import BytesIO
import json
from os import link
from pathlib import Path
from shutil import copy2, copytree
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from examples.recordings.shared.import_recordings import fetch
from examples.recordings.shared.parser_features import file_hash

DATA_PACKAGE = Path(__file__).with_name("benchmark_data")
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
    from quivers.packages.workspace import Workspace

    return Workspace(data_package).data("predictors")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("prepare", "fit"))
    cli.add_argument(
        "--prepared", type=Path, required=True, help="root for the Layers imports"
    )
    cli.add_argument(
        "--cache", type=Path, required=True, help="cache for public source downloads"
    )
    cli.add_argument(
        "--data-package",
        type=Path,
        default=DATA_PACKAGE,
        help="Quivers package with the locked predictor archive",
    )
    cli.add_argument(
        "--reports",
        type=Path,
        help="new directory for development and assessment results",
    )
    cli.add_argument("--only", choices=SUITES, nargs="+", default=SUITES)
    args = cli.parse_args()
    suites = tuple(dict.fromkeys(args.only))
    if args.stage == "prepare":
        prepare(args.prepared, args.cache, suites)
        return
    if args.reports is None:
        cli.error("fit requires --reports.")
    with ZipFile(BytesIO(read_predictors(args.data_package))) as archive:
        args.reports.mkdir(parents=True)
        with TemporaryDirectory(dir=args.reports, prefix=".inputs-") as work:
            fit(args.prepared, args.cache, archive, Path(work), args.reports, suites)


if __name__ == "__main__":
    main()
