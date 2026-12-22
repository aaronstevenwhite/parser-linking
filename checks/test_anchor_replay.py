"""Check the locked archive join and the anchor development freeze."""

from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from quivers.packages.workspace import Workspace

from examples.recordings.benchmarks.neural import replay_anchors as replay


def digest(content):
    return sha256(content).hexdigest()


class AnchorReplayTest(unittest.TestCase):
    def prepare_inputs(self, root):
        prepared = root / "prepared"
        inventory = prepared / "inventory"
        inventory.mkdir(parents=True)
        pool = inventory / "pool.json"
        pool.write_text("{}", encoding="utf-8")
        runs = inventory / "runs.tsv"
        runs.write_text("modality\n", encoding="utf-8")
        manifest = {
            "schema_version": 1,
            "pool_sha256": replay.file_hash(pool),
            "inventory_sha256": replay.file_hash(runs),
            "acquisitions": {},
            "files": {},
        }
        bundle = {}
        for mode in replay.MODALITIES:
            name = f"{mode}-1-0-0"
            path = prepared / "decoded" / name
            path.mkdir(parents=True)
            (path / "lairs").mkdir()
            events = f"run_id\tword_id\tword\n{name}\t1\tword\n".encode()
            (path / "events.tsv").write_bytes(events)
            manifest["acquisitions"][name] = digest(events)
            pairs = [
                ("native", replay.PARSER_FILES, {}),
                ("measures", replay.MEASURE_FILES, {"cells": list(replay.CELLS)}),
            ]
            for model in replay.ANCHORS:
                pin = replay.pinned_model(model)
                pairs.append((f"lexical/{model}", replay.LEXICAL_FILES, pin))
                pairs.extend(
                    (
                        f"expectations/{model}/{projection}",
                        replay.EXPECTATION_FILES,
                        {**pin, "projection": projection},
                    )
                    for projection in replay.PROJECTIONS
                )
            for current, (table, receipt), fields in pairs:
                content = f"run_id\tword_id\tvalue\n{name}\t1\t0\n".encode()
                bundle[f"{current}/{name}/{table}"] = content
                bundle[f"{current}/{name}/{receipt}"] = json.dumps(
                    {
                        "events_sha256": digest(events),
                        "features_sha256": digest(content),
                        **fields,
                    }
                ).encode()
        manifest["files"] = {name: digest(content) for name, content in bundle.items()}
        package = root / "data-package"
        package.mkdir()
        (package / "qvr.toml").write_text(
            '[package]\nname = "anchor_test"\nversion = "0.1.0"\nmodules = []\n'
            '[data]\nanchor_predictors = { path = "predictors.zip" }\n',
            encoding="utf-8",
        )
        with ZipFile(package / "predictors.zip", "w") as archive:
            archive.writestr("manifest.json", json.dumps(manifest))
            for name, content in bundle.items():
                archive.writestr(name, content)
        Workspace(package).lock()
        return prepared, package

    def test_validate_and_stage_lock_the_events(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            prepared, package = self.prepare_inputs(root)
            workspace = root / "replay"
            with (
                patch.object(replay, "acquisitions", side_effect=lambda _, mode: [(mode, "1", "0", "0")]),
                patch.object(replay, "run") as run,
            ):
                replay.prepare(prepared, None, None, package, validate_only=True)
                self.assertFalse(run.called)
                replay.prepare(prepared, root / "cache", workspace, package)
                run.assert_called_once()
                self.assertTrue((workspace / "inputs" / "decoded" / "eeg-1-0-0" / "lairs").is_symlink())
                self.assertTrue((workspace / "inputs" / "measures" / "meg-1-0-0" / "factorial_measures.tsv").is_file())
                events = prepared / "decoded" / "eeg-1-0-0" / "events.tsv"
                events.write_bytes(b"modified event table")
                with self.assertRaisesRegex(ValueError, "archived event tables"):
                    replay.prepare(prepared, None, None, package, validate_only=True)

    def test_prepare_one_modality_without_other_recordings(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            prepared, package = self.prepare_inputs(root)
            (prepared / "decoded" / "meg-1-0-0" / "events.tsv").unlink()
            workspace = root / "replay"
            with (
                patch.object(replay, "acquisitions", side_effect=lambda _, mode: [(mode, "1", "0", "0")]),
                patch.object(replay, "run") as run,
            ):
                groups = replay.prepare(prepared, root / "cache", workspace, package, modalities=("eeg",))
                self.assertEqual(groups, {"eeg": ("eeg-1-0-0",)})
                run.assert_called_once()
                staged = workspace / "inputs" / "decoded"
                self.assertEqual(tuple(path.name for path in staged.iterdir()), ("eeg-1-0-0",))

    def test_locked_pair_rejects_wrong_checkpoint(self):
        with TemporaryDirectory() as temp:
            _, package = self.prepare_inputs(Path(temp))
            with ZipFile(package / "predictors.zip") as archive:
                manifest = json.loads(archive.read("manifest.json"))
                with self.assertRaisesRegex(ValueError, "inconsistent predictor provenance"):
                    replay.read_pair(
                        archive, "lexical/gpt2", replay.LEXICAL_FILES, manifest,
                        "meg-1-0-0", revision="another checkpoint",
                    )

    def test_compare_matches_by_fit_and_contrast_identity(self):
        with TemporaryDirectory() as temp:
            workspace = Path(temp)
            reference = workspace / "inputs" / "reference"
            reference.mkdir(parents=True)
            for phase in ("development", "assessment"):
                filename = f"{phase}-summary.json"
                first = {
                    "projection": "category", "comparison": "matched-word", "cell": "one",
                    "nats_per_sensor_sample": 0.2, "paired_listener_interval": [0.1, 0.3],
                }
                second = {**first, "cell": "two"}
                run = {
                    **replay.pinned_model("gpt2"), "modality": "eeg", "observation": "ar2_student",
                    "parser": "FeatureMG", "parser_revision": "pin", "protocol": "finite support",
                    "coverage": {}, "runs": 1, "listeners": 1,
                    "comparisons": [first, second], "support": "prose label",
                }
                summary = {"evaluation": phase, "required": "anchors", "results": [run]}
                (reference / filename).write_text(json.dumps(summary), encoding="utf-8")
                run["support"] = "hash"
                run["comparisons"].reverse()
                (workspace / filename).write_text(json.dumps(summary), encoding="utf-8")
            result = replay.compare_summaries(workspace)
            for phase in ("development", "assessment"):
                self.assertEqual(result[phase], {
                    "rows": 2,
                    "max_absolute_gain_difference": 0.0,
                    "max_absolute_interval_endpoint_difference": 0.0,
                })
            self.assertEqual(result["tolerance"], replay.TOLERANCE)
            self.assertTrue(result["all_match"])
            second["nats_per_sensor_sample"] = 0.2 + 10 * replay.TOLERANCE
            (workspace / filename).write_text(json.dumps(summary), encoding="utf-8")
            result = replay.compare_summaries(workspace)
            self.assertFalse(result["all_match"])
            self.assertGreater(
                result["assessment"]["max_absolute_gain_difference"], replay.TOLERANCE
            )
            second["nats_per_sensor_sample"] = 0.2
            first["cell"] = "another cell"
            (workspace / filename).write_text(json.dumps(summary), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "different comparison inventory"):
                replay.compare_summaries(workspace)

    def test_assessment_requires_unchanged_complete_development(self):
        with TemporaryDirectory() as temp:
            workspace = Path(temp)
            with self.assertRaisesRegex(FileNotFoundError, "Freeze all 12"):
                replay.verify_freeze(workspace, {}, {})
            (workspace / "frozen-development.json").write_text(
                json.dumps({"development/eeg/gpt2/category.json": "before"}), encoding="utf-8"
            )
            with patch.object(
                replay, "checked_reports", return_value={"development/eeg/gpt2/category.json": "after"}
            ):
                with self.assertRaisesRegex(ValueError, "changed after the freeze"):
                    replay.verify_freeze(workspace, {}, {})


if __name__ == "__main__":
    unittest.main()
