"""Check the estimability statements about the checkpoint panel."""

import json
from pathlib import Path
import unittest

import numpy as np

MANIFEST = (
    Path(__file__).resolve().parents[1]
    / "examples"
    / "recordings"
    / "data"
    / "model-sample.json"
)
CAUSAL_FACTORS = ("architecture", "post_training", "positions", "attention", "openness")
MASKED_FACTORS = ("positions", "attention", "openness")


def between_checkpoint_design(models, factors):
    """Build the design of a between-checkpoint regression over a panel.

    The columns are an intercept, the log total parameter count, one indicator
    for each level of each factor after its first, and the product of each of
    those indicators with the log parameter count. Any full coding of a factor
    spans the same columns together with the intercept, so the rank does not
    depend on the choice of reference level.

    Parameters
    ----------
    models : list[dict]
        Panel entries with ``total_parameters_m`` and each factor.
    factors : tuple[str, ...]
        The categorical properties that enter as main effects and as size
        interactions.

    Returns
    -------
    numpy.ndarray
        The design, one row per checkpoint.
    """
    size = np.log(np.asarray([model["total_parameters_m"] for model in models], float))
    columns = [np.ones(len(models)), size]
    for factor in factors:
        levels = sorted({model[factor] for model in models})[1:]
        indicators = [
            np.asarray([model[factor] == level for model in models], float)
            for level in levels
        ]
        columns.extend(indicators)
        columns.extend(indicator * size for indicator in indicators)
    return np.column_stack(columns)


class ModelSampleTest(unittest.TestCase):
    def test_panel_designs_have_the_stated_ranks(self):
        models = json.loads(MANIFEST.read_text(encoding="utf-8"))["models"]
        for objective, factors, rank, columns in (
            ("causal", CAUSAL_FACTORS, 22, 26),
            ("masked", MASKED_FACTORS, 9, 12),
        ):
            with self.subTest(objective=objective):
                panel = [model for model in models if model["objective"] == objective]
                design = between_checkpoint_design(panel, factors)
                self.assertEqual(design.shape[1], columns)
                self.assertEqual(np.linalg.matrix_rank(design), rank)


if __name__ == "__main__":
    unittest.main()
