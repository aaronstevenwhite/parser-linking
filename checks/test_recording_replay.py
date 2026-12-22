"""Check both package data pins and the join to the imported word table."""

from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from shutil import copyfile, copytree
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from quivers.packages.workspace import PackageError, Workspace

from examples.recordings.benchmarks.reproduce import (
    ARCHIVES,
    DATA_PACKAGE,
    REFERENCE_REPORTS,
    compare,
    fetch_archives,
    fit_meeg,
    predictor_files,
    read_predictors,
)


class RecordingReplayTest(unittest.TestCase):
    def test_archive_and_event_table_are_verified_separately(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            package = root / "benchmark_data"
            data = package / "data"
            data.mkdir(parents=True)
            copyfile(DATA_PACKAGE / "qvr.toml", package / "qvr.toml")
            copytree(DATA_PACKAGE / "src", package / "src")
            events = root / "events.tsv"
            events.write_bytes(b"stimulus")
            table = b"run_id\tword_id\tparser_merge_count\nrun\t1\t2\n"
            provenance = json.dumps(
                {
                    "events_sha256": sha256(events.read_bytes()).hexdigest(),
                    "features_sha256": sha256(table).hexdigest(),
                }
            )
            bundle = data / "parser-linking-predictors.zip"
            with ZipFile(bundle, "w") as archive:
                archive.writestr("ordinary/pilot-spr/parser_features.tsv", table)
                archive.writestr(
                    "ordinary/pilot-spr/parser_provenance.json", provenance
                )
            Workspace(package).lock()

            with ZipFile(BytesIO(read_predictors(package))) as archive:
                readout = predictor_files(
                    archive, "ordinary/pilot-spr", root, lexical=False
                )
                self.assertEqual(readout["parser_features.tsv"], table)
                events.write_bytes(b"other stimulus")
                with self.assertRaisesRegex(ValueError, "verified events"):
                    predictor_files(archive, "ordinary/pilot-spr", root, lexical=False)

            bundle.write_bytes(b"another archive")
            with self.assertRaises(PackageError) as error:
                read_predictors(package)
            self.assertEqual(error.exception.code, "package-data-mismatch")


def fit_report(difference, digest="sidecar"):
    return {
        "modality": "eeg",
        "acoustic_feature_digests": [digest],
        "models": {
            "amplitude": {
                "difference": difference,
                "scores_by_run": {"run": [difference, 1.0]},
                "penalties": [1.0],
                "baselines": {"lexical": {"parser": {"difference": difference}}},
            }
        },
    }


class ReportComparisonTest(unittest.TestCase):
    def compare(self, original, replay):
        with TemporaryDirectory() as directory:
            reports = Path(directory)
            (reports / "eeg-history-assessment.json").write_text(json.dumps(replay))
            bundle = BytesIO()
            with ZipFile(bundle, "w") as archive:
                archive.writestr(
                    "reference/eeg-history-assessment.json", json.dumps(original)
                )
                archive.writestr("reference/meg-assessment.json", json.dumps(original))
            expected = {"eeg-history-assessment.json", "meg-assessment.json"}
            with (
                ZipFile(bundle) as archive,
                patch("examples.recordings.benchmarks.reproduce.REFERENCE_REPORTS", expected),
            ):
                summary = compare(archive, reports)
            self.assertEqual(
                json.loads((reports / "comparison.json").read_text()), summary
            )
            return summary

    def test_equal_scores_match_and_unreplayed_reports_are_listed(self):
        summary = self.compare(fit_report(0.25), fit_report(0.25, digest="local"))
        self.assertTrue(summary["all_scores_match"])
        self.assertEqual(summary["numeric_values_compared"], 4)
        self.assertEqual(summary["not_replayed"], ["meg-assessment.json"])
        report = summary["reports"]["eeg-history-assessment.json"]
        self.assertEqual(
            set(report["configuration_differences"]), {"acoustic_feature_digests"}
        )

    def test_a_score_outside_the_tolerance_fails(self):
        summary = self.compare(fit_report(0.25), fit_report(0.25 + 1e-6))
        self.assertFalse(summary["all_scores_match"])
        report = summary["reports"]["eeg-history-assessment.json"]
        self.assertEqual(
            report["values_outside_tolerance"],
            {
                "amplitude.difference": 1,
                "amplitude.scores_by_run": 1,
                "amplitude.lexical.parser.difference": 1,
            },
        )

    def test_a_missing_model_or_changed_setting_fails(self):
        replay = fit_report(0.25)
        del replay["models"]["amplitude"]["baselines"]["lexical"]["parser"]
        self.assertFalse(self.compare(fit_report(0.25), replay)["all_scores_match"])
        replay = fit_report(0.25)
        replay["models"]["amplitude"]["penalties"] = [10.0]
        self.assertFalse(self.compare(fit_report(0.25), replay)["all_scores_match"])

    def test_a_directory_without_any_recorded_report_is_refused(self):
        with TemporaryDirectory() as directory:
            bundle = BytesIO()
            with ZipFile(bundle, "w") as archive:
                archive.writestr("reference/eeg-assessment.json", "{}")
            with (
                ZipFile(bundle) as archive,
                patch(
                    "examples.recordings.benchmarks.reproduce.REFERENCE_REPORTS",
                    {"eeg-assessment.json"},
                ),
            ):
                with self.assertRaisesRegex(ValueError, "none of the reports"):
                    compare(archive, Path(directory))

    def test_the_recorded_originals_are_the_reports_that_fit_writes(self):
        written = set()

        def record(module, *args):
            if "--output" in args:
                written.add(Path(args[args.index("--output") + 1]).name)

        reports = Path("reports")
        with (
            patch("examples.recordings.benchmarks.reproduce.run", record),
            patch(
                "examples.recordings.benchmarks.reproduce.acquisitions",
                lambda root, suite: [[suite, "1", "0", "0"]],
            ),
            patch(
                "examples.recordings.benchmarks.reproduce.stage",
                lambda source, archive, destination, profile: destination,
            ),
        ):
            for suite in ("eeg", "meg"):
                fit_meeg(
                    Path("prepared"), Path("cache"), None, Path("stage"), reports, suite
                )
        self.assertEqual(written, REFERENCE_REPORTS)
        self.assertEqual(len(REFERENCE_REPORTS), 24)

    def test_an_archive_with_other_originals_is_refused(self):
        with TemporaryDirectory() as directory:
            bundle = BytesIO()
            with ZipFile(bundle, "w") as archive:
                for name in sorted(REFERENCE_REPORTS)[1:]:
                    archive.writestr(f"reference/{name}", "{}")
            with ZipFile(bundle) as archive:
                with self.assertRaisesRegex(ValueError, "reference reports"):
                    compare(archive, Path(directory))


class FetchTest(unittest.TestCase):
    def test_fetch_refuses_a_download_with_another_digest(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            served = root / "served"
            served.mkdir()
            (served / "parser-linking-predictors.zip").write_bytes(b"other bytes")
            package = root / "benchmark_data"
            archives = {
                "benchmark": (
                    package,
                    "parser-linking-predictors.zip",
                    ARCHIVES["benchmark"][2],
                )
            }
            with (
                patch("examples.recordings.benchmarks.reproduce.RELEASE", served.as_uri()),
                patch("examples.recordings.benchmarks.reproduce.ARCHIVES", archives),
            ):
                with self.assertRaisesRegex(ValueError, "integrity check"):
                    fetch_archives(("benchmark",))
            self.assertFalse(
                (package / "data" / "parser-linking-predictors.zip").exists()
            )
