"""Check the pairing and factorial contrasts used to summarize neural fits."""

import numpy as np
import unittest

from examples.recordings.benchmarks.neural.factorial_results import CELLS, summarize, within_block


class FactorialResultsTest(unittest.TestCase):
    def test_interaction_uses_four_matched_cells(self):
        gains = {}
        for clock in ("word", "step"):
            for aggregate in ("sum", "max"):
                for status in ("open", "resolved"):
                    gain = 6 * (status == "resolved") + 3 * (aggregate == "max")
                    gain += 2 * (aggregate == "max") * (clock == "step")
                    gains[f"persistence.{status}.{aggregate}.{clock}"] = np.array(
                        [gain]
                    )
        contrasts = {
            tuple(tuple(factor) for factor in factors): (count, value)
            for block, factors, count, value in within_block(gains)
            if block == "persistence"
        }
        count, effect = contrasts[
            (
                ("aggregate", "sum", "max"),
                ("clock", "word", "step"),
            )
        ]
        self.assertEqual(count, 2)
        np.testing.assert_array_equal(effect, [2])

    def test_split_change_is_paired_with_the_same_word_fit(self):
        def baseline(level, gain):
            return {
                f"{label}:{cell}": {
                    "scores_by_run": {
                        "alice-eeg-sub10": value,
                        "alice-eeg-sub11": value,
                    }
                }
                for cell in CELLS
                for label, value in (("controls", level), ("measure", level + gain))
            }

        report = {
            "coverage": {"supplied_segments": 2},
            "measure_receipts": [{"available_words": dict.fromkeys(CELLS, 10)}],
        }
        fits = {
            "matched-word": baseline(-2, 0.25),
            "conditioned": baseline(-1.5, 0.125),
        }
        projections = {
            name: (report, fits, name)
            for name in ("category", "features", "operations")
        }
        key = (
            "model",
            "rev",
            "protocol",
            "support",
            "parser",
            "rev",
            "eeg",
            "ar2_student",
        )
        result = summarize(key, projections)
        effects = {
            (row["projection"], row["comparison"]): row["nats_per_sensor_sample"]
            for row in result["comparisons"]
            if row.get("cell") == CELLS[0]
        }
        self.assertEqual(effects["category", "matched-word"], 0.25)
        self.assertEqual(effects["category", "split_minus_word_baseline"], 0.5)
        self.assertEqual(effects["operations", "change_in_gain_after_split"], -0.125)
        self.assertNotIn(("features", "matched-word"), effects)

        projections["operations"] = (
            report,
            {**fits, "matched-word": baseline(-2, 0.125)},
            "operations",
        )
        with self.assertRaisesRegex(ValueError, "word-only fits changed"):
            summarize(key, projections)


if __name__ == "__main__":
    unittest.main()
