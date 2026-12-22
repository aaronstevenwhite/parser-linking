"""Replay the archived GPT-2 and OLMo 2 comparisons on the public EEG and MEG pools."""

import argparse
from hashlib import sha256
from io import BytesIO
from itertools import product
import json
import math
from os import link
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from quivers.packages.workspace import Workspace

from examples.recordings.benchmarks.neural.acoustic_controls import FILENAME as ACOUSTICS
from examples.recordings.benchmarks.neural.compare_meeg_models import PENALTIES, save_report
from examples.recordings.benchmarks.neural.crossed_checkpoint import (
    ESTIMATION,
    MODALITIES,
    OBSERVATION,
    PROJECTIONS,
    SAMPLE,
    summarize,
)
from examples.recordings.benchmarks.reproduce import (
    LEXICAL_FILES,
    PARSER_FILES,
    acquisitions,
    link_or_copy,
    run,
    stage,
)
from examples.recordings.benchmarks.shared.factorial_state import MEASURE_CELLS
from examples.recordings.benchmarks.shared.parser_features import file_hash
from examples.recordings.benchmarks.shared.word_surprisal import MODELS

DATA_PACKAGE = Path(__file__).parents[3] / "neural_anchor_data"
ANCHORS = ("gpt2", "olmo2-1b")
# The largest absolute difference in a gain or an interval endpoint that compare accepts.
TOLERANCE = 1e-10
CELLS = tuple(cell.id for cell in MEASURE_CELLS)
RANK = 12
MEASURE_FILES = ("factorial_measures.tsv", "factorial_measures.json")
EXPECTATION_FILES = ("expectation_scores.tsv", "expectation_scores.json")


def json_file(path):
    return json.loads(path.read_text(encoding="utf-8"))


def baselines(projection):
    matched = ("matched-word", "conditioned")
    return (*matched, "lexical") if projection == "category" else matched


def pinned_model(name):
    model = MODELS[name]
    return {"model": model.repository, "revision": model.revision}


def prepared_pool(prepared, manifest, modalities=MODALITIES):
    inventory = prepared / "inventory"
    pool = inventory / "pool.json"
    if (
        file_hash(pool) != manifest["pool_sha256"]
        or file_hash(inventory / "runs.tsv") != manifest["inventory_sha256"]
    ):
        raise ValueError("The prepared pool differs from the archived EEG and MEG pool.")
    groups = {
        mode: tuple("-".join(row) for row in acquisitions(prepared, mode))
        for mode in modalities
    }
    events = {
        name: file_hash(prepared / "decoded" / name / "events.tsv")
        for names in groups.values()
        for name in names
    }
    archived = {
        name: digest
        for name, digest in manifest["acquisitions"].items()
        if name.split("-", 1)[0] in modalities
    }
    if events != archived:
        raise ValueError("The prepared acquisitions differ from the archived event tables.")
    return pool, groups


def read_pair(archive, root, pair, manifest, name, **identity):
    members = {filename: f"{root}/{name}/{filename}" for filename in pair}
    try:
        files = {filename: archive.read(member) for filename, member in members.items()}
        digests = {
            filename: sha256(content).hexdigest() for filename, content in files.items()
        }
        for filename, member in members.items():
            if manifest["files"][member] != digests[filename]:
                raise ValueError(f"{member} differs from the archived file digest.")
    except KeyError as error:
        raise ValueError(f"The archive lacks {root}/{name}/{error.args[0]}.") from error
    table, receipt = pair
    metadata = json.loads(files[receipt])
    expected = {
        "events_sha256": manifest["acquisitions"][name],
        "features_sha256": digests[table],
        **identity,
    }
    if any(metadata.get(key) != value for key, value in expected.items()):
        raise ValueError(f"{root}/{name}/{receipt} has inconsistent predictor provenance.")
    return files


def read_archive(prepared, archive, manifest, destination=None, *, modalities=MODALITIES):
    actual = archive.namelist()
    if (
        len(actual) != len(set(actual))
        or set(actual) != {"manifest.json", *manifest["files"]}
        or manifest["schema_version"] != 1
    ):
        raise ValueError("The archive manifest does not identify exactly its members.")
    _, groups = prepared_pool(prepared, manifest, modalities)
    for names in groups.values():
        for name in names:
            read_pair(archive, "native", PARSER_FILES, manifest, name)
            if destination is not None:
                source = prepared / "decoded" / name
                target = destination / "decoded" / name
                stage(source, archive, target, "native", lexical=False)
                if (source / ACOUSTICS).is_file():
                    link_or_copy(source / ACOUSTICS, target / ACOUSTICS)
            pairs = [("measures", MEASURE_FILES, {"cells": list(CELLS)})]
            for model in ANCHORS:
                pin = pinned_model(model)
                pairs.append((f"lexical/{model}", LEXICAL_FILES, pin))
                pairs.extend(
                    (
                        f"expectations/{model}/{projection}",
                        EXPECTATION_FILES,
                        {**pin, "projection": projection},
                    )
                    for projection in PROJECTIONS
                )
            for root, pair, identity in pairs:
                files = read_pair(archive, root, pair, manifest, name, **identity)
                if destination is not None:
                    folder = destination / root / name
                    folder.mkdir(parents=True)
                    for filename, content in files.items():
                        (folder / filename).write_bytes(content)
    for member, expected in manifest["files"].items():
        relative = Path(member)
        if relative.parent != Path("reference") or relative.suffix != ".json":
            continue
        contents = archive.read(member)
        if sha256(contents).hexdigest() != expected:
            raise ValueError(f"{member} differs from the archived file digest.")
        if destination is not None:
            target = destination / relative
            target.parent.mkdir(exist_ok=True)
            target.write_bytes(contents)
    return groups


def prepare(prepared, cache, workspace, data_package, *, validate_only=False, modalities=MODALITIES):
    with ZipFile(BytesIO(Workspace(data_package).data("anchor_predictors"))) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        if validate_only:
            return read_archive(prepared, archive, manifest, modalities=modalities)
        inputs = workspace / "inputs"
        if inputs.is_dir():
            if json_file(inputs / "manifest.json") != manifest:
                raise ValueError("Use a new workspace for a different predictor archive.")
            _, groups = prepared_pool(prepared, manifest, modalities)
            if any(
                not (inputs / "decoded" / name).is_dir()
                for names in groups.values() for name in names
            ):
                raise ValueError("Use a separate workspace for a different set of acquisitions.")
        else:
            workspace.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(prefix=".inputs-", dir=workspace) as folder:
                destination = Path(folder) / "inputs"
                groups = read_archive(prepared, archive, manifest, destination, modalities=modalities)
                (destination / "manifest.json").write_bytes(archive.read("manifest.json"))
                destination.rename(inputs)
    run(
        "neural.acoustic_controls",
        *(inputs / "decoded" / name for names in groups.values() for name in names),
        "--cache",
        cache,
    )
    return groups


def check_report(path, manifest, names, mode, model, projection, *, development=None):
    report = json_file(path)
    pin = pinned_model(model)
    expected_receipts = [manifest["acquisitions"][name] for name in names]
    files = manifest["files"]
    coverage = report["coverage"]
    if (
        report["modality"] != mode
        or report["assessment"] != (development is not None)
        or report.get("development_report_sha256") != development
        or report["pool_sha256"] != manifest["pool_sha256"]
        or report["panel"] != "both"
        or report["rank"] != RANK
        or report["penalty_grid"] != list(PENALTIES)
        or not report["acoustic"]
        or not report["smooth_lags"]
        or report["measure_cells"] != list(CELLS)
        or coverage["supplied_acquisitions"] != len(names)
        or coverage["missing_subject_session_task"]
        or set(report["models"][OBSERVATION]["baselines"]) != set(baselines(projection))
        or report["parser_feature_digests"]
        != [files[f"native/{name}/{PARSER_FILES[0]}"] for name in names]
        or report["lexical_feature_digests"]
        != [files[f"lexical/{model}/{name}/{LEXICAL_FILES[0]}"] for name in names]
        or report["raw_lm_receipts"] != [pin] * len(names)
    ):
        raise ValueError(f"{path} does not match the archived fit specification.")
    for field, root, pair in (
        ("measure_receipts", "measures", MEASURE_FILES),
        ("expectation_receipts", f"expectations/{model}/{projection}", EXPECTATION_FILES),
    ):
        expected = [
            (events, files[f"{root}/{name}/{pair[0]}"])
            for name, events in zip(names, expected_receipts, strict=True)
        ]
        actual = [
            (receipt["events_sha256"], receipt["features_sha256"])
            for receipt in report[field]
        ]
        if actual != expected:
            raise ValueError(f"{path} fits a different predictor or event table.")
    if any(
        (receipt["model"], receipt["revision"], receipt["projection"])
        != (pin["model"], pin["revision"], projection)
        for receipt in report["expectation_receipts"]
    ):
        raise ValueError(f"{path} used a different checkpoint or projection.")


def report_name(phase, mode, model, projection):
    return Path(phase) / mode / model / f"{projection}.json"


def checked_reports(workspace, manifest, groups, phase, frozen=None):
    reports = {}
    for mode, model, projection in product(groups, ANCHORS, PROJECTIONS):
        relative = report_name(phase, mode, model, projection)
        development = report_name("development", mode, model, projection)
        path = workspace / relative
        if not path.is_file():
            raise FileNotFoundError(f"Run the missing {phase} fit at {path}.")
        check_report(
            path, manifest, groups[mode], mode, model, projection,
            development=None if frozen is None else frozen[str(development)],
        )
        reports[str(relative)] = file_hash(path)
    return reports


def freeze(workspace, manifest, groups):
    reports = checked_reports(workspace, manifest, groups, "development")
    stage = workspace / "frozen-development.json"
    if stage.exists() and json_file(stage) != reports:
        raise ValueError("The freeze file already binds different development reports.")
    summarize(
        [workspace / path for path in reports], SAMPLE, workspace / "development-summary.json",
        requirement="anchors", assessment=False, modalities=tuple(groups),
    )
    if any(file_hash(workspace / path) != digest for path, digest in reports.items()):
        raise ValueError("Development reports changed while their summary was generated.")
    save_report(reports, stage)


def verify_freeze(workspace, manifest, groups):
    phase = workspace / "frozen-development.json"
    if not phase.is_file():
        count = len(groups or MODALITIES) * len(ANCHORS) * len(PROJECTIONS)
        raise FileNotFoundError(f"Freeze all {count} development fits before assessment.")
    frozen = json_file(phase)
    if frozen != checked_reports(workspace, manifest, groups, "development"):
        raise ValueError("Development reports changed after the freeze.")
    return frozen


def fit(workspace, pool, names, phase, mode, model, projection, manifest, frozen=None):
    inputs = workspace / "inputs"
    relative = report_name(phase, mode, model, projection)
    output = workspace / relative
    previous = report_name("development", mode, model, projection)
    expected = None if frozen is None else frozen[str(previous)]
    phase_flags = (
        () if expected is None
        else ("--assessment", "--development-report", workspace / previous)
    )

    def check(path):
        check_report(path, manifest, names, mode, model, projection, development=expected)

    if output.is_file():
        check(output)
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".fit-", dir=output.parent) as folder:
        report = Path(folder) / "report.json"
        run(
            "neural.compare_meeg_models", *(inputs / "decoded" / name for name in names),
            "--modality", mode, "--pool", pool, "--output", report, *ESTIMATION,
            "--rank", RANK, "--penalties", *PENALTIES,
            "--baseline", *baselines(projection), "--measure", "all",
            "--measures-root", inputs / "measures", "--lexical-root", inputs / "lexical" / model,
            "--expectations-root", inputs / "expectations" / model / projection, *phase_flags,
        )
        check(report)
        try:
            link(report, output)
        except FileExistsError:
            check(output)


def raw_development(workspace, pool, names, mode, model):
    inputs = workspace / "inputs"
    options = tuple(value for value in ESTIMATION if value != "--release-design")
    for label, design in (
        ("rich-combined", options),
        (
            "intact-all44",
            (*ESTIMATION, "--measure", "all", "--measures-root", inputs / "measures"),
        ),
    ):
        output = workspace / "raw-development" / mode / model / f"{label}.json"
        run(
            "neural.compare_meeg_models", *(inputs / "decoded" / name for name in names),
            "--modality", mode, "--pool", pool, "--output", output, *design,
            "--rank", RANK, "--penalties", *PENALTIES,
            "--baseline", "lexical", "--lexical-root", inputs / "lexical" / model,
        )


def comparison_rows(summary, modalities):
    identity = (
        "model", "revision", "modality", "observation", "parser", "parser_revision",
        "protocol",
    )
    score_fields = {"nats_per_sensor_sample", "paired_listener_interval"}
    rows = {}
    for result in summary["results"]:
        if result["modality"] not in modalities:
            continue
        group = tuple(result[field] for field in identity)
        coverage = (result["coverage"], result["runs"], result["listeners"])
        context = json.dumps(coverage, sort_keys=True)
        for row in result["comparisons"]:
            comparison = json.dumps(
                {field: value for field, value in row.items() if field not in score_fields},
                sort_keys=True,
            )
            key = group, context, comparison
            estimate = row["nats_per_sensor_sample"]
            lower, upper = row["paired_listener_interval"]
            if key in rows or not all(map(math.isfinite, (estimate, lower, upper))):
                raise ValueError(f"Duplicate or invalid comparison for {group} and {comparison}.")
            rows[key] = (estimate, lower, upper)
    return rows


def compare_summaries(workspace, modalities=MODALITIES):
    reference = workspace / "inputs" / "reference"
    differences = {}
    for phase in ("development", "assessment"):
        filename = f"{phase}-summary.json"
        original = json_file(reference / filename)
        rebuilt = json_file(workspace / filename)
        expected = comparison_rows(original, modalities)
        observed = comparison_rows(rebuilt, modalities)
        if (
            not expected
            or expected.keys() != observed.keys()
            or any(original[key] != rebuilt[key] for key in ("evaluation", "required"))
        ):
            raise ValueError(f"The rebuilt {phase} summary has a different comparison inventory.")
        gain = interval = 0.0
        for key, (gain_before, lower_before, upper_before) in expected.items():
            gain_after, lower_after, upper_after = observed[key]
            gain = max(gain, abs(gain_before - gain_after))
            interval = max(interval, abs(lower_before - lower_after), abs(upper_before - upper_after))
        differences[phase] = {
            "rows": len(expected),
            "max_absolute_gain_difference": gain,
            "max_absolute_interval_endpoint_difference": interval,
        }
    differences["tolerance"] = TOLERANCE
    differences["all_match"] = all(
        differences[phase][field] <= TOLERANCE
        for phase in ("development", "assessment")
        for field in (
            "max_absolute_gain_difference",
            "max_absolute_interval_endpoint_difference",
        )
    )
    save_report(differences, workspace / "reference-comparison.json")
    return differences


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "stage",
        choices=(
            "validate", "prepare", "development", "freeze", "assessment", "summarize",
            "compare", "raw-development",
        ),
    )
    cli.add_argument("--prepared", type=Path)
    cli.add_argument("--workspace", type=Path)
    cli.add_argument("--cache", type=Path)
    cli.add_argument("--data-package", type=Path, default=DATA_PACKAGE)
    cli.add_argument("--modality", choices=MODALITIES, help="Select which fits to run.")
    cli.add_argument("--only-modality", choices=MODALITIES, help="Run the entire replay for one modality.")
    cli.add_argument("--model", choices=ANCHORS)
    cli.add_argument("--projection", choices=PROJECTIONS)
    args = cli.parse_args()
    workspace = args.workspace
    modalities = (args.only_modality,) if args.only_modality else MODALITIES
    if args.modality and args.modality not in modalities:
        cli.error("--modality must agree with --only-modality.")
    if args.stage != "validate" and workspace is None:
        cli.error(f"{args.stage} requires --workspace.")
    if args.stage == "compare":
        differences = compare_summaries(workspace, modalities)
        print(json.dumps(differences, indent=2))
        if not differences["all_match"]:
            sys.exit(1)
        return
    if args.prepared is None:
        cli.error(f"{args.stage} requires --prepared.")
    if args.stage in ("validate", "prepare"):
        if args.stage == "prepare" and args.cache is None:
            cli.error("prepare requires --cache for the public audio files.")
        groups = prepare(
            args.prepared, args.cache, workspace, args.data_package,
            validate_only=args.stage == "validate", modalities=modalities,
        )
        for mode, names in groups.items():
            print(f"Verified {len(names)} {mode.upper()} acquisitions.")
        return

    manifest = json_file(workspace / "inputs" / "manifest.json")
    pool, groups = prepared_pool(args.prepared, manifest, modalities)
    if args.stage == "freeze":
        freeze(workspace, manifest, groups)
        return
    frozen = (
        verify_freeze(workspace, manifest, groups)
        if args.stage in ("assessment", "summarize") else None
    )
    if args.stage == "summarize":
        reports = checked_reports(workspace, manifest, groups, "assessment", frozen)
        summarize(
            [workspace / path for path in reports], SAMPLE, workspace / "assessment-summary.json",
            requirement="anchors", assessment=True, modalities=modalities,
        )
        return
    modes = (args.modality,) if args.modality else modalities
    models = (args.model,) if args.model else ANCHORS
    if args.stage == "raw-development":
        for mode, model in product(modes, models):
            raw_development(workspace, pool, groups[mode], mode, model)
        return
    projections = (args.projection,) if args.projection else PROJECTIONS
    for mode, model, projection in product(modes, models, projections):
        fit(workspace, pool, groups[mode], args.stage, mode, model, projection, manifest, frozen)


if __name__ == "__main__":
    main()
