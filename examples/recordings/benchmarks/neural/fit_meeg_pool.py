"""Fit source-constrained models to the full Alice EEG or MEG-MASC story pool."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from examples.recordings.benchmarks.neural.neural_predictors import BASELINE, LEXICAL, MEASURES
from examples.recordings.benchmarks.neural.meeg_pool import (
    GROUPS,
    PEAKS,
    REGULARIZATION,
    coefficients,
    read_runs,
    scores,
    source_basis,
    statistics,
    verify_projection,
)
from examples.recordings.benchmarks.neural.sensor_geometry import lead_field, source_grid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", type=Path, nargs="+")
    parser.add_argument("--modality", choices=("eeg", "meg"), required=True)
    parser.add_argument(
        "--pool", type=Path, required=True, help="The outcome-independent pool.json."
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rank", type=int, default=12)
    parser.add_argument("--assessment", action="store_true")
    parser.add_argument(
        "--require-full",
        action="store_true",
        help="Require the complete acquisition inventory for the pinned source release.",
    )
    args = parser.parse_args()
    if args.rank <= 0:
        parser.error("--rank must be positive.")
    pool = json.loads(args.pool.read_text(encoding="utf-8"))
    runs, excluded, parser_hashes, lexical_hashes, inventory = read_runs(
        args.directories,
        pool[args.modality],
        args.modality,
        source_grid=source_grid,
        lead_field=lead_field,
        require_full=args.require_full,
    )
    groups = {
        split: [run for run in runs if run.partition == split] for split in GROUPS
    }
    modes = source_basis(runs, args.rank)
    stats, _, _ = statistics(runs, modes, groups["train"])
    learning = [stats[run.identity] for run in groups["train"]]
    validation = [stats[run.identity] for run in groups["development"]]
    base = tuple(range(len(BASELINE) * len(PEAKS)))
    grammar = tuple(range(len(base), (len(BASELINE) + len(MEASURES)) * len(PEAKS)))
    lexical = tuple(
        range(len(base) + len(grammar), len(BASELINE + MEASURES + LEXICAL) * len(PEAKS))
    )
    families = {"baseline": base}
    if all(value is not None for value in lexical_hashes):
        families["lexical_baseline"] = base + lexical
    if args.assessment:
        final_training = groups["train"] + groups["development"]
        final_statistics, center, scale = statistics(runs, modes, final_training)
    else:
        final_training = groups["train"]
        final_statistics, center, scale = statistics(runs, modes, final_training)
    evaluation = groups["assessment"] if args.assessment else groups["development"]
    final_learn = [final_statistics[run.identity] for run in final_training]
    final_evaluate = [final_statistics[run.identity] for run in evaluation]
    comparisons = {}
    for name, control in families.items():
        width = len(control)
        p_base = max(
            REGULARIZATION,
            key=lambda p: np.mean(
                list(
                    scores(
                        coefficients(learning, control, p, width, p),
                        validation,
                        control,
                    ).values()
                )
            ),
        )
        extended = control + grammar
        p_grammar = max(
            REGULARIZATION,
            key=lambda p: np.mean(
                list(
                    scores(
                        coefficients(learning, extended, p_base, width, p),
                        validation,
                        extended,
                    ).values()
                )
            ),
        )
        for model_name, columns, penalty in (
            (name, control, p_base),
            (
                "state_measures" if name == "baseline" else "lexical_state_measures",
                extended,
                p_grammar,
            ),
        ):
            model = coefficients(final_learn, columns, p_base, width, penalty)
            by_run = scores(model, final_evaluate, columns)
            comparisons[model_name] = {
                "mean_log_density": float(np.mean(list(by_run.values()))),
                "scores_by_run": by_run,
                "baseline_penalty": p_base,
                "parser_penalty": penalty,
            }
        if name == "baseline":
            verify_projection(
                args.modality, evaluation[0], modes, center, scale, extended, model[0]
            )
    report = {
        "modality": args.modality,
        "split": "assessment" if args.assessment else "development",
        "planned_channels": pool[args.modality]["channels"],
        "coverage": inventory,
        "calibration_scale": "acquisition" if args.modality == "meg" else "recording",
        "rank": args.rank,
        "training_runs": [run.identity for run in final_training],
        "training_samples": sum(len(run.design) for run in final_training),
        "evaluation_runs": [run.identity for run in evaluation],
        "evaluation_samples": sum(len(run.design) for run in evaluation),
        "excluded_runs": excluded,
        "parser_feature_digests": parser_hashes,
        "lexical_feature_digests": lexical_hashes,
        "models": comparisons,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {name: value["mean_log_density"] for name, value in comparisons.items()},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
