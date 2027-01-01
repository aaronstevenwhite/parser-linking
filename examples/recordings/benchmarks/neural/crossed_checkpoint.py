"""Run the post-anchor EEG/MEG checkpoint crossing in separate, restartable stages.

Lock the completed anchor assessments and their shared inputs with anchor-gate.
Then run weights, scores, and development for a selected set of checkpoint IDs.
Freeze that set before assessment. Report requires both phases of the full panel.
No stage starts a scheduler or changes the acquisition directories.
"""

from __future__ import annotations

import argparse
from collections import Counter
from errno import EEXIST, ENOTEMPTY
from hashlib import file_digest, sha256
from itertools import product
import json
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory


REPOSITORY = Path(__file__).resolve().parents[4]
SAMPLE = Path(__file__).resolve().parents[2] / "data" / "model-sample.json"
SHARED = "examples.recordings.benchmarks.shared."
NEURAL = "examples.recordings.benchmarks.neural."
MODALITIES = ("eeg", "meg")
PROJECTIONS = ("category", "features", "operations")
OBSERVATION = "ar2_student"
ESTIMATION = (
    "--acoustic",
    "--panel",
    "both",
    "--smooth-lags",
    "--release-design",
    "--observation",
    OBSERVATION,
)
STAGE_FILE = "completed.json"


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def command(module, *arguments):
    subprocess.run(
        [sys.executable, "-m", module, *map(str, arguments)],
        check=True,
        cwd=REPOSITORY,
    )


def artifact_paths(root):
    return sorted(
        path for path in root.rglob("*") if path.is_file() and path.name != STAGE_FILE
    )


def completed(directory, inputs=None):
    manifest = read_json(directory / STAGE_FILE)
    if inputs is not None:
        _require(manifest["inputs"] == inputs, f"Inputs changed for {directory}.")
    actual = {
        str(path.relative_to(directory)): digest(path)
        for path in artifact_paths(directory)
    }
    _require(manifest["files"] == actual, f"Artifacts changed in {directory}.")
    return manifest


def run_stage(directory, inputs, build):
    if directory.exists():
        return completed(directory, inputs)
    directory.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{directory.name}-", dir=directory.parent) as name:
        temporary = Path(name)
        build(temporary)
        paths = artifact_paths(temporary)
        _require(paths, f"{directory.name} produced no artifacts.")
        write_json(
            temporary / STAGE_FILE,
            {
                "inputs": inputs,
                "files": {
                    str(path.relative_to(temporary)): digest(path) for path in paths
                },
            },
        )
        try:
            temporary.rename(directory)
        except OSError as error:
            if error.errno not in (EEXIST, ENOTEMPTY):
                raise
    return completed(directory, inputs)


def resolve_files(paths, count=None):
    paths = tuple(path.resolve(strict=True) for path in paths)
    _require(
        len(set(paths)) == len(paths)
        and all(path.is_file() for path in paths)
        and (count is None or len(paths) == count),
        f"Expected {count or 'distinct'} report files.",
    )
    return paths


def summarize(reports, sample, output, *, requirement, assessment, modalities=MODALITIES):
    command(
        NEURAL + "factorial_results",
        *reports,
        "--sample",
        sample,
        "--require",
        requirement,
        "--output",
        output,
        *(flag for mode in modalities for flag in ("--modality", mode)),
        *(("--assessment",) if assessment else ()),
    )
    value = read_json(output)
    expected_phase = "fixed_exploratory_assessment" if assessment else "development"
    _require(
        (value["required"], value["evaluation"], value["sample_sha256"])
        == (requirement, expected_phase, digest(sample)),
        f"Report summary {output} does not identify the submitted phase and model sample.",
    )
    return value


def input_files(args):
    groups = {
        mode: [str(path.resolve(strict=True)) for path in getattr(args, mode)]
        for mode in MODALITIES
    }
    directories = tuple(Path(path) for group in groups.values() for path in group)
    _require(
        all(path.is_dir() for path in directories)
        and len({path.name for path in directories}) == len(directories),
        "EEG and MEG acquisitions must have distinct directory names.",
    )
    files = [args.pool, args.candidates, args.parser_probabilities]
    pool, support, forecasts = [
        {"path": str(path.resolve(strict=True)), "sha256": digest(path)}
        for path in files
    ]
    pooled = read_json(Path(pool["path"]))
    _require(
        all(pooled.get(mode) for mode in MODALITIES),
        "The pool manifest must include EEG and MEG.",
    )
    native_root = args.measures_root.resolve(strict=True)
    events, measures = {}, {}
    for directory in directories:
        name = directory.name
        events[name] = digest(directory / "events.tsv")
        source = native_root / name
        receipt = read_json(source / "factorial_measures.json")
        current = digest(source / "factorial_measures.tsv")
        _require(
            (receipt["events_sha256"], receipt["features_sha256"])
            == (events[name], current),
            f"The native measure table does not match {name}.",
        )
        measures[name] = current
    return dict(
        datasets=groups,
        pool=pool,
        candidates=support,
        parser_probabilities=forecasts,
        measures_root=str(native_root),
        events=events,
        measures=measures,
        dtype=args.dtype,
        split_aliases=not args.strict_token_paths,
        reuse_prefix_cache=args.reuse_prefix_cache,
    )


def validate_receipts(report, shared, path):
    mode = report["modality"]
    names = [Path(directory).name for directory in shared["datasets"][mode]]
    observed = Counter(item["events_sha256"] for item in report["expectation_receipts"])
    measured = Counter(
        (item["events_sha256"], item["features_sha256"])
        for item in report["measure_receipts"]
    )
    _require(
        observed == Counter(shared["events"][name] for name in names)
        and measured
        == Counter(
            (shared["events"][name], shared["measures"][name]) for name in names
        ),
        f"{path} covers a different acquisition or native-measure set.",
    )
    for receipt in report["expectation_receipts"]:
        _require(
            (receipt["support_sha256"], receipt["parser_probabilities_sha256"])
            == (
                shared["candidates"]["sha256"],
                shared["parser_probabilities"]["sha256"],
            ),
            f"{path} uses a different candidate support or parser forecast.",
        )


def anchor_receipts(reports, shared, *, assessment):
    parser = set()
    identities = set()
    for path in reports:
        report = read_json(path)
        mode = report["modality"]
        projection = report["expectation_receipts"][0]["projection"]
        key = (mode, projection, report["expectation_receipts"][0]["model"])
        _require(
            key not in identities
            and report["assessment"] is assessment
            and set(report["models"]) == {OBSERVATION}
            and report["panel"] == "both"
            and report["acoustic"]
            and report["smooth_lags"]
            and report["pool_sha256"] == shared["pool"]["sha256"],
            f"{path} does not use the declared anchor fit design and pool.",
        )
        identities.add(key)
        validate_receipts(report, shared, path)
        for receipt in report["expectation_receipts"]:
            parser.add(
                (
                    receipt["parser"],
                    receipt["parser_revision"],
                    receipt["lexicon_sha256"],
                    receipt["candidate_parser_policy"],
                    receipt["support"],
                )
            )
    _require(
        len(parser) == 1, "Anchor reports disagree on the parser or candidate support."
    )
    return dict(
        zip(
            (
                "parser",
                "parser_revision",
                "lexicon_sha256",
                "candidate_parser_policy",
                "support",
            ),
            parser.pop(),
            strict=True,
        )
    )


def report_digests(paths):
    return {str(path): digest(path) for path in paths}


def _unchanged(path, sha):
    _require(digest(path) == sha, f"{path} changed after its input was locked.")


class Crossing:
    def __init__(self, workspace, sample):
        self.workspace = workspace.resolve()
        self.sample = sample.resolve(strict=True)
        self.sample_sha = digest(self.sample)
        self.panel = read_json(self.sample)
        rows = self.panel["models"]
        self.models = {row["id"]: row for row in rows}
        self.anchors = tuple(self.panel["anchors"])
        _require(
            len(rows) == len(self.models) == 100
            and len(set(self.anchors)) == 2
            and set(self.anchors) <= self.models.keys()
            and len({(row["repository"], row["revision"]) for row in rows}) == len(rows)
            and all(
                row["objective"] in {"causal", "masked"}
                and re.fullmatch(r"[0-9a-f]{40}", row["revision"])
                for row in rows
            ),
            "The pinned sample must contain 100 distinct checkpoint pins and two anchors.",
        )
        self.indices = {name: index for index, name in enumerate(self.models, start=1)}
        self.nonanchors = tuple(
            name for name in self.models if name not in self.anchors
        )
        self.anchor = self.workspace / "anchor"

    def gate(self, args):
        reports = resolve_files(args.anchor_reports, 12)
        shared = input_files(args)
        incoming = report_digests(reports)

        def build(staged):
            summary = summarize(
                reports,
                self.sample,
                staged / "assessment.json",
                requirement="anchors",
                assessment=True,
            )
            _require(
                len(summary["results"]) == 4,
                "The anchor gate requires two modalities for both anchors.",
            )
            parser = anchor_receipts(reports, shared, assessment=True)
            write_json(
                staged / "inputs.json",
                {
                    "sample_sha256": self.sample_sha,
                    "reports": incoming,
                    "parser": parser,
                    **shared,
                },
            )
            _require(
                report_digests(reports) == incoming,
                "Anchor reports changed during validation.",
            )

        run_stage(
            self.anchor,
            {"sample": self.sample_sha, "reports": incoming, **shared},
            build,
        )

    def load_gate(self):
        _require(
            self.anchor.is_dir(),
            "Complete anchor-gate with both anchor assessments before running this stage.",
        )
        manifest = completed(self.anchor)
        self.gate_sha = manifest["files"]["inputs.json"]
        self.inputs = read_json(self.anchor / "inputs.json")
        _require(
            self.inputs["sample_sha256"] == self.sample_sha,
            "The anchor gate used a different pinned sample.",
        )
        summary = read_json(self.anchor / "assessment.json")
        _require(
            (summary["required"], summary["evaluation"], summary["sample_sha256"])
            == ("anchors", "fixed_exploratory_assessment", self.sample_sha)
            and len(summary["results"]) == 4,
            "The completed anchor assessment summary is required.",
        )
        _unchanged(self.sample, self.sample_sha)
        for path, recorded in self.inputs["reports"].items():
            _unchanged(Path(path), recorded)
        self.directories = [
            path for mode in MODALITIES for path in self.inputs["datasets"][mode]
        ]
        self.candidates = self.inputs["candidates"]["path"]

    def selection(self, names):
        selected = set(names or self.nonanchors)
        _require(
            selected <= set(self.nonanchors)
            and (not names or len(selected) == len(names)),
            "Select distinct non-anchor IDs from the pinned model sample.",
        )
        return tuple(name for name in self.nonanchors if name in selected)

    def model_root(self, name):
        slug = re.sub(r"[^A-Za-z0-9_-]+", "-", name)
        return self.workspace / "checkpoints" / f"{self.indices[name]:03d}-{slug}"

    def model_pin(self, name):
        row = self.models[name]
        return ("--repository", row["repository"], "--revision", row["revision"])

    def options(self, args):
        return (
            "--device",
            args.device,
            "--dtype",
            self.inputs["dtype"],
            *(("--cache", args.cache.resolve()) if args.cache is not None else ()),
        )

    def weights(self, name, args):
        row = self.models[name]
        root = self.model_root(name)
        options = [*self.options(args), "--batch-size", args.batch_size]
        if self.inputs["reuse_prefix_cache"] and row["objective"] == "causal":
            options.append("--reuse-prefix-cache")
        if self.inputs["split_aliases"]:
            options.append("--split-token-aliases")
        label = f"{args.shards:04d}-{args.shard_index:04d}"
        destination = root / (
            "weights" if args.shards == 1 else f"weight-shards/{label}"
        )
        settings = dict(
            gate=self.gate_sha,
            model=name,
            options=list(map(str, options)),
            shards=args.shards,
            shard_index=args.shard_index,
        )

        def build(staged):
            output, receipt = staged / "weights.jsonl", staged / "weights.json"
            command(
                SHARED + "candidate_words",
                "weights",
                *self.directories,
                "--candidates",
                self.candidates,
                *self.model_pin(name),
                "--objective",
                row["objective"],
                "--output",
                output,
                "--receipt",
                receipt,
                "--shards",
                args.shards,
                "--shard-index",
                args.shard_index,
                *options,
            )
            actual = read_json(receipt)
            _require(
                (
                    actual["model"],
                    actual["revision"],
                    actual["objective"],
                    actual["support_sha256"],
                    actual["weight_sha256"],
                    actual["shards"],
                    actual["shard_index"],
                )
                == (
                    row["repository"],
                    row["revision"],
                    row["objective"],
                    self.inputs["candidates"]["sha256"],
                    digest(output),
                    args.shards,
                    args.shard_index,
                ),
                f"Scoring output does not identify the pinned checkpoint and shard for {name}.",
            )

        run_stage(destination, settings, build)

    def merge(self, name, args):
        _require(
            args.shards > 1, "Merging requires at least two candidate-weight shards."
        )
        root = self.model_root(name)
        shards = [
            root / "weight-shards" / f"{args.shards:04d}-{i:04d}"
            for i in range(args.shards)
        ]
        manifests = [completed(directory) for directory in shards]
        receipts = [read_json(directory / "weights.json") for directory in shards]
        variable = {
            "weight_sha256",
            "shard_index",
            "prefixes",
            "maximum_context_words",
            "maximum_context_tokens",
            "input_device",
        }
        shared = [
            {key: value for key, value in receipt.items() if key not in variable}
            for receipt in receipts
        ]
        _require(
            all(
                item["inputs"]["gate"] == self.gate_sha
                and item["inputs"]["model"] == name
                and item["inputs"]["options"] == manifests[0]["inputs"]["options"]
                and (receipt["shard_index"], receipt["shards"]) == (index, args.shards)
                and provenance == shared[0]
                for index, (item, receipt, provenance) in enumerate(
                    zip(manifests, receipts, shared, strict=True)
                )
            ),
            f"The candidate-weight shards for {name} do not share a scoring protocol.",
        )

        def build(staged):
            output = staged / "weights.jsonl"
            command(
                SHARED + "merge_candidates",
                *self.directories,
                "--candidates",
                self.candidates,
                "--shards",
                *(shard / "weights.jsonl" for shard in shards),
                "--output",
                output,
            )
            write_json(
                staged / "weights.json",
                {
                    **shared[0],
                    "weight_sha256": digest(output),
                    "prefixes": sum(receipt["prefixes"] for receipt in receipts),
                    "maximum_context_words": max(
                        receipt["maximum_context_words"] for receipt in receipts
                    ),
                    "maximum_context_tokens": max(
                        receipt["maximum_context_tokens"] for receipt in receipts
                    ),
                    "shard_sha256": [receipt["weight_sha256"] for receipt in receipts],
                },
            )

        run_stage(
            root / "weights",
            {
                "gate": self.gate_sha,
                "model": name,
                "shards": [item["files"] for item in manifests],
            },
            build,
        )

    def scores(self, name, args):
        row, root = self.models[name], self.model_root(name)
        weights = completed(root / "weights")
        _require(
            (weights["inputs"]["gate"], weights["inputs"]["model"])
            == (self.gate_sha, name),
            f"{name} candidate scores were computed from different locked inputs.",
        )
        scoring = read_json(root / "weights" / "weights.json")
        raw_args = self.options(args) if row["objective"] == "causal" else ()
        protocol = (
            f"finite observed-vocabulary {row['objective']} score with prefix-conditioned "
            "category forecast and post-failure reset"
        )

        def build(staged):
            provenance = staged / "provenance.json"
            write_json(
                provenance,
                {
                    **self.inputs["parser"],
                    "model": row["repository"],
                    "revision": row["revision"],
                    "support_sha256": self.inputs["candidates"]["sha256"],
                    "protocol": protocol,
                    "weight_receipt_sha256": weights["files"]["weights.json"],
                    "objective": row["objective"],
                    "tokenizer_vocab_sha256": scoring["tokenizer_vocab_sha256"],
                },
            )
            expectations = staged / "expectations"
            for projection in PROJECTIONS:
                command(
                    SHARED + "decompose_expectations",
                    *self.directories,
                    "--grouped-parser",
                    "--word-weights",
                    root / "weights" / "weights.jsonl",
                    "--parser-probabilities",
                    self.inputs["parser_probabilities"]["path"],
                    "--projection",
                    projection,
                    "--provenance",
                    provenance,
                    "--output-root",
                    expectations / projection,
                )
                for directory in self.directories:
                    source = Path(directory).name
                    receipt = read_json(
                        expectations / projection / source / "expectation_scores.json"
                    )
                    _require(
                        (
                            receipt["events_sha256"],
                            receipt["word_weights_sha256"],
                            receipt["parser_probabilities_sha256"],
                        )
                        == (
                            self.inputs["events"][source],
                            weights["files"]["weights.jsonl"],
                            self.inputs["parser_probabilities"]["sha256"],
                        ),
                        f"Decomposition received changed inputs for {source}.",
                    )
            command(
                NEURAL + "factorial_predictors",
                *self.directories,
                "--expectations-root",
                expectations,
            )
            (staged / "lexical").mkdir()
            if row["objective"] == "causal":
                command(
                    SHARED + "word_surprisal",
                    *self.directories,
                    *self.model_pin(name),
                    "--output-root",
                    staged / "lexical",
                    "--batch-size",
                    args.raw_batch_size,
                    "--threads",
                    args.threads,
                    *raw_args,
                )
                for directory in self.directories:
                    source = Path(directory).name
                    receipt = read_json(
                        staged / "lexical" / source / "word_surprisal_provenance.json"
                    )
                    _require(
                        (
                            receipt["model"],
                            receipt["revision"],
                            receipt["events_sha256"],
                        )
                        == (
                            row["repository"],
                            row["revision"],
                            self.inputs["events"][source],
                        ),
                        f"Raw surprisal used a different checkpoint or event table for {source}.",
                    )

        run_stage(
            root / "scores",
            {
                "gate": self.gate_sha,
                "model": name,
                "weights": weights["files"],
                "raw_options": list(map(str, raw_args)),
                "raw_batch_size": args.raw_batch_size,
                "raw_threads": args.threads,
            },
            build,
        )

    @staticmethod
    def fit_names():
        return tuple(
            f"{mode}-{projection}.json"
            for mode, projection in product(MODALITIES, PROJECTIONS)
        )

    def fit(self, name, stage, frozen=None):
        row, root = self.models[name], self.model_root(name)
        scored = completed(root / "scores")
        _require(
            (scored["inputs"]["gate"], scored["inputs"]["model"])
            == (self.gate_sha, name),
            f"{name} predictors were made from different locked inputs.",
        )
        assessment = stage == "assessment"
        _require(
            assessment == (frozen is not None),
            "Assessment requires frozen development fits.",
        )
        _unchanged(Path(self.inputs["pool"]["path"]), self.inputs["pool"]["sha256"])
        if assessment:
            active = completed(root / "development")
            _require(
                active["files"] == frozen,
                f"Development fits changed after freezing {name}.",
            )

        def build(staged):
            for mode, projection in product(MODALITIES, PROJECTIONS):
                filename = f"{mode}-{projection}.json"
                baselines = ["matched-word", "conditioned"]
                if projection == "category" and row["objective"] == "causal":
                    baselines.append("lexical")
                phase = (
                    (
                        "--assessment",
                        "--development-report",
                        root / "development" / filename,
                    )
                    if assessment
                    else ()
                )
                command(
                    NEURAL + "compare_meeg_models",
                    *self.inputs["datasets"][mode],
                    "--modality",
                    mode,
                    "--pool",
                    self.inputs["pool"]["path"],
                    "--output",
                    staged / filename,
                    *ESTIMATION,
                    "--baseline",
                    *baselines,
                    "--expectations-root",
                    root / "scores" / "expectations" / projection,
                    "--lexical-root",
                    root / "scores" / "lexical",
                    "--measures-root",
                    self.inputs["measures_root"],
                    "--measure",
                    "all",
                    *phase,
                )
                report = read_json(staged / filename)
                validate_receipts(report, self.inputs, staged / filename)
                _require(
                    all(
                        (receipt["model"], receipt["revision"], receipt["projection"])
                        == (row["repository"], row["revision"], projection)
                        for receipt in report["expectation_receipts"]
                    )
                    and all(
                        (receipt["model"], receipt["revision"])
                        == (row["repository"], row["revision"])
                        for receipt in report["raw_lm_receipts"]
                    )
                    and len(report["raw_lm_receipts"])
                    == (
                        len(self.inputs["datasets"][mode])
                        if row["objective"] == "causal"
                        else 0
                    ),
                    f"{name} produced expectation or raw-surprisal receipts for different predictors.",
                )
                _require(
                    report["assessment"] is assessment
                    and report["modality"] == mode
                    and report["pool_sha256"] == self.inputs["pool"]["sha256"]
                    and set(report["models"][OBSERVATION]["baselines"])
                    == set(baselines)
                    and report["coverage"]["supplied_acquisitions"]
                    == len(self.inputs["datasets"][mode])
                    and (
                        not assessment
                        or report["development_report_sha256"] == frozen[filename]
                    ),
                    f"{name} produced an incomplete or differently specified {mode} {projection} fit.",
                )

        run_stage(
            root / stage,
            {
                "gate": self.gate_sha,
                "model": name,
                "scores": scored["files"],
                "development": frozen,
            },
            build,
        )

    def freeze_root(self, names):
        key = sha256(json.dumps(names).encode()).hexdigest()
        return self.workspace / "frozen-development" / key

    def reports(self, names, phase):
        files = []
        seals = {}
        for name in names:
            root = self.model_root(name) / phase
            stage = completed(root)
            _require(
                stage["inputs"]["gate"] == self.gate_sha
                and stage["inputs"]["model"] == name
                and set(stage["files"]) == set(self.fit_names()),
                f"Missing or changed {phase} fits for {name}.",
            )
            seals[name] = stage["files"]
            if phase == "assessment":
                _require(
                    completed(root.parent / "development")["files"]
                    == stage["inputs"]["development"],
                    f"{name} assessment used different development fits.",
                )
            files.extend(root / file for file in self.fit_names())
        return files, seals

    def freeze_development(self, names):
        reports, seals = self.reports(names, "development")

        def build(staged):
            subset = staged / "selected-models.json"
            write_json(
                subset, {**self.panel, "models": [self.models[name] for name in names]}
            )
            summary = summarize(
                reports,
                subset,
                staged / "development.json",
                requirement="panel",
                assessment=False,
            )
            _require(
                len(summary["results"]) == 2 * len(names),
                "The batch development fits are incomplete.",
            )
            _, after = self.reports(names, "development")
            _require(
                after == seals, "Development fits changed while freezing the selection."
            )

        run_stage(
            self.freeze_root(names),
            {
                "gate": self.gate_sha,
                "models": list(names),
                "reports": seals,
            },
            build,
        )

    def frozen(self, names):
        directory = self.freeze_root(names)
        _require(
            directory.is_dir(),
            "Freeze this exact development selection before assessment.",
        )
        inputs = completed(directory)["inputs"]
        _require(
            (inputs["gate"], inputs["models"]) == (self.gate_sha, list(names)),
            "Assessment requires the exact frozen selection from this anchor gate.",
        )
        return inputs["reports"]

    def report(self, args):
        anchors_dev = resolve_files(args.anchor_development_reports, 12)
        anchors_assessment = tuple(Path(path) for path in self.inputs["reports"])
        learned, learning_seal = self.reports(self.nonanchors, "development")
        assessed, assessment_seal = self.reports(self.nonanchors, "assessment")
        _require(
            anchor_receipts(anchors_dev, self.inputs, assessment=False)
            == self.inputs["parser"],
            "Anchor development uses a different parser or candidate support.",
        )
        _require(
            Counter(digest(path) for path in anchors_dev)
            == Counter(
                read_json(path)["development_report_sha256"]
                for path in anchors_assessment
            ),
            "Anchor assessment must use the exact supplied development fits.",
        )

        def build(staged):
            for assessment, reports in (
                (False, [*anchors_dev, *learned]),
                (True, [*anchors_assessment, *assessed]),
            ):
                phase = "assessment" if assessment else "development"
                summary = summarize(
                    reports,
                    self.sample,
                    staged / f"{phase}.json",
                    requirement="panel",
                    assessment=assessment,
                )
                expected = {
                    (
                        model["repository"],
                        model["revision"],
                        mode,
                        model["objective"] == "causal",
                    )
                    for model, mode in product(self.models.values(), MODALITIES)
                }
                actual = {
                    (row["model"], row["revision"], row["modality"], row["raw_lexical"])
                    for row in summary["results"]
                }
                _require(
                    len(summary["results"]) == len(expected) and actual == expected,
                    "The panel summary has missing or wrongly specified fits.",
                )

        run_stage(
            self.workspace / "report",
            {
                "gate": self.gate_sha,
                "anchor_development": report_digests(anchors_dev),
                "development": learning_seal,
                "assessment": assessment_seal,
            },
            build,
        )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    phases = cli.add_subparsers(dest="stage", required=True)
    for stage in (
        "anchor-gate",
        "weights",
        "merge-weights",
        "scores",
        "development",
        "freeze-development",
        "assessment",
        "report",
    ):
        parser = phases.add_parser(stage)
        parser.add_argument("--workspace", type=Path, required=True)
        parser.add_argument("--sample", type=Path, default=SAMPLE)
        if stage not in {"anchor-gate", "report"}:
            parser.add_argument(
                "--model",
                nargs="+",
                help="Pinned non-anchor IDs; default is all non-anchors.",
            )
        if stage in {"weights", "merge-weights"}:
            parser.add_argument("--shards", type=int, default=1)
        if stage == "weights":
            parser.add_argument("--shard-index", type=int, default=0)
            parser.add_argument("--batch-size", type=int, default=32)
        if stage in {"weights", "scores"}:
            parser.add_argument(
                "--device", choices=("cpu", "cuda", "mps", "auto"), default="cpu"
            )
            parser.add_argument("--cache", type=Path)
        if stage == "scores":
            parser.add_argument("--raw-batch-size", type=int, default=8)
            parser.add_argument("--threads", type=int, default=2)
        if stage == "anchor-gate":
            parser.add_argument("--anchor-reports", type=Path, nargs="+", required=True)
            for mode in MODALITIES:
                parser.add_argument(f"--{mode}", type=Path, nargs="+", required=True)
            for option in (
                "pool",
                "candidates",
                "parser-probabilities",
                "measures-root",
            ):
                parser.add_argument(f"--{option}", type=Path, required=True)
            parser.add_argument(
                "--dtype",
                choices=("float32", "float16", "bfloat16", "auto"),
                default="auto",
            )
            parser.add_argument("--strict-token-paths", action="store_true")
            parser.add_argument("--reuse-prefix-cache", action="store_true")
        if stage == "report":
            parser.add_argument(
                "--anchor-development-reports", type=Path, nargs="+", required=True
            )
    args = cli.parse_args()
    try:
        study = Crossing(args.workspace, args.sample)
        if args.stage == "anchor-gate":
            study.gate(args)
            return
        study.load_gate()
        if args.stage == "report":
            study.report(args)
            return
        names = study.selection(args.model)
        if args.stage == "freeze-development":
            study.freeze_development(names)
            return
        if args.stage == "weights":
            _require(
                args.batch_size > 0 and 0 <= args.shard_index < args.shards,
                "Use a positive batch size and an in-range zero-based shard index.",
            )
        if args.stage == "scores":
            _require(
                args.raw_batch_size > 0 and args.threads > 0,
                "Raw-score batch size and threads must be positive.",
            )
        frozen = study.frozen(names) if args.stage == "assessment" else None
        for name in names:
            if args.stage == "weights":
                study.weights(name, args)
            elif args.stage == "merge-weights":
                study.merge(name, args)
            elif args.stage == "scores":
                study.scores(name, args)
            else:
                study.fit(name, args.stage, None if frozen is None else frozen[name])
    except (ValueError, OSError, KeyError, subprocess.CalledProcessError) as error:
        cli.exit(1, f"{cli.prog}: {error}\n")


if __name__ == "__main__":
    main()
