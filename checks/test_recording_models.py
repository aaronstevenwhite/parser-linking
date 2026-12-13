"""Check the QVR scoring programs and the acquisition clock used by the examples."""

from pathlib import Path
import sys
import unittest

import numpy as np

EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "recordings"


class RecordingModelsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(EXAMPLES))
        try:
            import fit_recording
        finally:
            sys.path.pop(0)
        cls.fit_recording = fit_recording
        cls.qvr = fit_recording.QVR()

    def test_scores_and_predictions_use_the_same_model(self):
        x = np.linspace(-1, 1, 48).reshape(24, 2)
        shaped = np.sin(np.arange(24))
        for family, values in (
            ("duration", np.exp(0.4 + 0.2 * shaped)),
            ("fixation", np.arange(24) % 3 == 0),
            ("amplitude", 1e-12 * (0.2 + shaped)),
        ):
            with self.subTest(family=family):
                expected, report = self.fit_recording.fit(
                    self.qvr, family, x, values, ["x0", "x1"], 18, 2.0
                )
                self.assertEqual(expected.shape, values.shape)
                self.assertTrue(np.isfinite(report["heldout_mean_log_density"]))

    def test_parser_counts_start_at_the_word_offset(self):
        design, names = self.fit_recording.neural_design(
            np.asarray([0.0]),
            np.asarray([0.3]),
            np.asarray([0.1, 0.4]),
            np.ones((1, len(self.fit_recording.PREDICTORS))),
            self.qvr,
            fmri=False,
        )
        onset = names.index("word_onset@0.1s")
        parser = names.index("parser_merge_count@0.1s")
        np.testing.assert_allclose(design[:, onset], [1.0, 0.0])
        np.testing.assert_allclose(design[:, parser], [0.0, 1.0])


if __name__ == "__main__":
    unittest.main()
