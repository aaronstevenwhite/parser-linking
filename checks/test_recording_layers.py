"""Check recording coordinates across the local Layers write and read paths."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from examples.recordings.benchmarks.shared.layers_recordings import (
    Observation,
    Recording,
    SignalArray,
    Word,
    read_layers,
    read_signal,
    write_layers,
)


class RecordingLayersTest(unittest.TestCase):
    def test_snapshot_keeps_utf8_spans_sample_clock_and_untimed_skips(self):
        source = "https://example.org/published"
        words = [Word(str(i), "café", i / 10, 0.05, "1", i) for i in range(1, 259)]
        observations = [
            Observation("skipped", None, 0.0, "257", "fixated"),
            Observation("first-run", 25.75, 0.175, "257", "gaze_duration"),
        ]
        recording = Recording(
            "reader-1",
            "eye",
            "passage reveal",
            source,
            source,
            "CC-BY-4.0",
            words,
            observations,
            "channel-specific",
        )
        with TemporaryDirectory() as tmp:
            from lairs.store import Repository

            output = Path(tmp) / "eye"
            commit = write_layers(output, [recording])
            index = json.loads((output / "recording.json").read_text(encoding="utf-8"))
            self.assertEqual(commit, index["lairs_commit"])
            (output / "events.tsv").unlink()
            (output / "observations.tsv").unlink()
            self.assertEqual(read_layers(output), [recording])
            (run,) = index["runs"]
            content = Repository.open(output / "lairs").content_at(commit)
            self.assertEqual(len(run["segmentations"]), 2)
            segment = content[run["segmentations"][1]]
            token = segment["tokenizations"][0]["tokens"][0]
            encoded = content[segment["expression"]]["text"].encode("utf-8")
            span = token["textSpan"]
            self.assertEqual(
                encoded[span["byteStart"] : span["byteEnd"]].decode(), "café"
            )
            skip, first = content[run["observation_layers"][0]]["annotations"]
            self.assertEqual(
                skip["anchor"]["tokenRef"]["tokenizationId"]["value"], "words-1"
            )
            self.assertEqual(
                first["anchor"]["temporalSpan"]["startNanos"], 25_750_000_000
            )
            self.assertEqual(content[run["source_response"]]["externalUri"], source)
            self.assertEqual(
                content[run["response"]]["parentMediaRef"], run["source_response"]
            )

    def test_sampled_derivative_retains_session_offset(self):
        from lairs.store import Repository

        src = "https://example.org/fmri"
        run = Recording(
            "listener",
            "fmri",
            "scanner first volume",
            src,
            src,
            "CC0-1.0",
            [Word("1", "word", 20.1, 0.2, "1", 1)],
            [Observation("volume-10", 20.0, 31.0, None, "LATL")],
            "arbitrary",
            0.5,
        )
        with TemporaryDirectory() as tmp:
            output = Path(tmp) / "fmri"
            commit = write_layers(output, [run])
            index = json.loads((output / "recording.json").read_text())
            repo = Repository.open(output / "lairs")
            session = repo.content_at(commit)[index["runs"][0]["session"]]
            self.assertEqual(session["clock"], "session-start")
            self.assertEqual(session["streams"][1]["offsetNanos"], 20_000_000_000)
            self.assertEqual(read_layers(output), [run])

    def test_dense_signal_preserves_channels_units_and_verifies_committed_bytes(self):
        from numpy import array
        from numpy.testing import assert_array_equal

        source = "https://example.org/eeg"
        signal = SignalArray(
            array([2.0, 2.05]),
            array([[1.25, 4.0], [2.5, 8.0]]),
            ("27", "30"),
            {"eeg_reference": "average (offline)", "coordinate_units": "m"},
        )
        recording = Recording(
            "listener",
            "eeg",
            "first sample",
            source,
            source,
            "CC-BY-4.0",
            [Word("1", "word", 2.0, 0.05, "1", 1)],
            [],
            "microvolt",
            20,
            signal=signal,
        )
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "recording"
            write_layers(out, [recording])
            loaded = read_signal(out, "listener")
            assert_array_equal(loaded.times_s, signal.times_s)
            assert_array_equal(loaded.values, signal.values)
            self.assertEqual(loaded.channels, signal.channels)
            self.assertEqual(loaded.geometry, signal.geometry)
            self.assertEqual(
                len((out / "observations.tsv").read_text().splitlines()), 1
            )
            self.assertFalse(
                read_layers(out, materialize_samples=False)[0].observations
            )
            observations = read_layers(out, sample_channels={"30"})[0].observations
            self.assertEqual(
                [(row.channel, row.value) for row in observations],
                [("30", 4.0), ("30", 8.0)],
            )
            with (out / "signals" / "listener.npz").open("ab") as artifact:
                artifact.write(b"changed")
            with self.assertRaisesRegex(ValueError, "committed SHA-256"):
                read_signal(out, "listener")

    def test_unknown_behavioral_word_is_rejected_before_output(self):
        source = "https://example.org/reading"
        run = Recording(
            "reader-1",
            "spr",
            "first reveal",
            source,
            source,
            "CC0-1.0",
            [Word("1", "word", 0.0, 0.25, "1", 1)],
            [Observation("response", 0.25, 0.25, "2", "reading_time")],
            "second",
        )
        with TemporaryDirectory() as tmp:
            output = Path(tmp) / "invalid"
            with self.assertRaisesRegex(ValueError, "invalid response row"):
                write_layers(output, [run])
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
