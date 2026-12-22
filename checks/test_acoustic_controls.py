"""Check acoustic evidence and identity on the acquisition clock."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from examples.recordings.benchmarks.neural import acoustic_controls as acoustics


class AcousticControlsTest(unittest.TestCase):
    def test_envelope_and_onset_only_use_audio_before_the_sample(self):
        times = np.arange(5) / 10
        original = np.array([2, 2, 1, 1, 5, 5, 4, 4])
        clock = acoustics.Clock("run", times, 10)
        controls = acoustics._features([acoustics._clip(0, 20, original)], clock)
        np.testing.assert_allclose(controls, [[0, 0], [2, 2], [1, 0], [5, 4], [4, 0]])

        future = original.copy()
        future[4:] *= 100
        shifted = acoustics._features([acoustics._clip(0, 20, future)], clock)
        np.testing.assert_array_equal(shifted[:3], controls[:3])

    def test_meg_sound_alias_preserves_one_canonical_manifest_key(self):
        key = "stimuli/audio/the_black_willow_0.wav"
        alias = "stimuli/audio/The_Black_Willow_0.0.wav"
        self.assertEqual(acoustics._canonical_wav(alias, {key: {}}), key)
        with self.assertRaisesRegex(ValueError, "no unique waveform"):
            acoustics._canonical_wav(alias, {key: {}, key.upper(): {}})

    def test_alice_release_waveforms_require_consistent_matched_word_clocks(self):
        original = np.random.default_rng(4).normal(size=500 * 12)
        clip = acoustics._clip(0, 500, original)
        captured = acoustics._clip(0, 500, np.r_[np.zeros(1500), 2 * original])
        alignment = acoustics._align_alice_waveform(captured, clip, 4)
        self.assertAlmostEqual(alignment["reference_onset_s"], 3)
        self.assertAlmostEqual(alignment["reference_gain"], 2)
        self.assertGreater(alignment["reference_envelope_correlation"], 0.99)

        name = "stimuli/segment.wav"
        reference = {(str(i), "word"): 4 + i / 10 for i in range(30)}
        events = [
            {
                "stim_file": "segment.wav",
                "word_index": i,
                "word": word,
                "onset": str(t + 0.7),
            }
            for (i, word), t in reference.items()
        ]
        with patch.object(
            acoustics,
            "_alice_waveform_reference",
            return_value=(
                {name: (clip, alignment)},
                {name: reference},
                [],
            ),
        ):
            shifted, details, _ = acoustics._alice_release_wavs(
                Path("."), events, 500, "silent"
            )
            self.assertAlmostEqual(shifted[0].start_s, 3.7)
            self.assertEqual(details["clips"][0]["matched_words"], 30)
            events[-1]["onset"] = str(float(events[-1]["onset"]) + 0.020)
            with self.assertRaisesRegex(ValueError, "recording-clock offset"):
                acoustics._alice_release_wavs(Path("."), events, 500, "silent")

    def test_sidecar_rejects_changed_clock_or_control_bytes(self):
        run_id = "alice-eeg-sub001"
        times = np.array([0.0, 0.05, 0.10])
        values = np.array([[0.0, 0.0], [1.0, 1.0], [0.5, 0.0]])
        clock = acoustics.Clock(run_id, times, 20)
        provenance = {
            "schema": acoustics.SCHEMA,
            "modality": "eeg",
            "acquisition": [1, 0, 0],
            "lairs_commit": "test-commit",
            "manifest_sha256": acoustics._NEMAR["eeg"][2],
            "columns": list(acoustics.ACOUSTIC_NAMES),
            "clock": acoustics._clock_pins([clock]),
            "control_sha256": acoustics._digest(values),
        }
        recorded = SimpleNamespace(
            run_id=run_id,
            modality="eeg",
            sample_hz=20,
            signal=SimpleNamespace(times_s=times),
        )
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            (directory / "recording.json").write_text(
                json.dumps(
                    {
                        "schema": 1,
                        "lairs_commit": "test-commit",
                        "runs": [{"run_id": run_id, "modality": "eeg"}],
                    }
                ),
                encoding="utf-8",
            )
            np.savez_compressed(
                directory / acoustics.FILENAME,
                controls=values,
                metadata=json.dumps(provenance),
            )
            loaded = acoustics.read_acoustic_controls(directory, recordings=[recorded])
            np.testing.assert_array_equal(loaded[run_id], values)
            recorded.signal.times_s = times + 0.05
            with self.assertRaisesRegex(ValueError, "committed acoustic inputs"):
                acoustics.read_acoustic_controls(directory, recordings=[recorded])

            recorded.signal.times_s = times
            np.savez_compressed(
                directory / acoustics.FILENAME,
                controls=values + 0.125,
                metadata=json.dumps(provenance),
            )
            with self.assertRaisesRegex(ValueError, "committed acoustic inputs"):
                acoustics.read_acoustic_controls(directory, recordings=[recorded])


if __name__ == "__main__":
    unittest.main()
