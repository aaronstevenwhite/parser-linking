"""Check both package data pins and the join to the imported word table."""

from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

from quivers.packages.workspace import PackageError, Workspace

from examples.recordings.reproduce import DATA_PACKAGE, predictor_files, read_predictors


class RecordingReplayTest(unittest.TestCase):
    def test_archive_and_event_table_are_verified_separately(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            package = root / "benchmark_data"
            data = package / "data"
            data.mkdir(parents=True)
            copyfile(DATA_PACKAGE / "qvr.toml", package / "qvr.toml")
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
