"""Check complete neural reports and evaluate paired factorial contrasts."""

import argparse
from collections import defaultdict
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path

import numpy as np

from examples.recordings.benchmarks.neural.compare_meeg_models import save_report
from examples.recordings.benchmarks.neural.fit_meeg_pool import acquisition_identity
from examples.recordings.benchmarks.shared.candidate_projections import PROJECTIONS
from examples.recordings.benchmarks.shared.factorial_state import MEASURE_CELLS


CELLS = tuple(cell.id for cell in MEASURE_CELLS)
MODALITIES = ("eeg", "meg")


def within_block(gains):
    """Average matched simple differences and four-cell interactions."""
    blocks = defaultdict(dict)
    for cell in MEASURE_CELLS:
        blocks[cell.block][tuple(value for _, value in cell.factors)] = cell
    for block, cell_grid in blocks.items():
        levels = tuple(
            tuple(dict.fromkeys(axis)) for axis in zip(*cell_grid, strict=True)
        )
        factors = tuple(name for name, _ in next(iter(cell_grid.values())).factors)
        for order in (1, 2):
            for axes in combinations(range(len(levels)), order):
                pairs = [tuple(combinations(levels[axis], 2)) for axis in axes]
                fixed_axes = [axis for axis in range(len(levels)) if axis not in axes]
                for settings in product(*pairs):
                    matched = []
                    for fixed in product(*(levels[axis] for axis in fixed_axes)):
                        cell_values = [None] * len(levels)
                        for axis, value in zip(fixed_axes, fixed, strict=True):
                            cell_values[axis] = value
                        signed = []
                        for sides in product((0, 1), repeat=order):
                            for axis, pair, side in zip(
                                axes, settings, sides, strict=True
                            ):
                                cell_values[axis] = pair[side]
                            cell = cell_grid[tuple(cell_values)].id
                            if cell not in gains:
                                break
                            signed.append((-1) ** (order - sum(sides)) * gains[cell])
                        if len(signed) == 2**order:
                            matched.append(sum(signed))
                    yield (
                        block,
                        [
                            [factors[axis], *pair]
                            for axis, pair in zip(axes, settings, strict=True)
                        ],
                        len(matched),
                        np.mean(matched, axis=0) if matched else None,
                    )


def scores(table, label, runs):
    try:
        values = table[label]["scores_by_run"]
    except KeyError as error:
        raise ValueError(f"Missing fit {label!r}.") from error
    if values.keys() != set(runs):
        raise ValueError(f"The observations differ in fit {label!r}.")
    result = np.asarray([values[run] for run in runs], dtype=float)
    if not np.isfinite(result).all():
        raise ValueError(f"Nonfinite score in fit {label!r}.")
    return result


def available_cells(report):
    receipts = report["measure_receipts"]
    if not receipts or any(
        set(item["available_words"]) != set(CELLS) for item in receipts
    ):
        raise ValueError(
            "Every acquisition must report availability for each registered cell."
        )
    return {
        cell: sum(item["available_words"][cell] for item in receipts) for cell in CELLS
    }


def paired_groups(modality, runs):
    grouped = defaultdict(list)
    for index, identity in enumerate(runs):
        listener, _, _ = acquisition_identity(identity, modality)
        grouped[listener].append(index)
    return tuple(grouped.values())


def paired_summary(values, groups, *, draws=2000):
    """Resample listeners and preserve each sampled listener's run count."""
    values = np.asarray(values, dtype=float)
    draw = np.random.default_rng(4129).integers(len(groups), size=(draws, len(groups)))
    counts = np.asarray([len(group) for group in groups])
    changes = np.asarray([values[:, group].sum(axis=1) for group in groups]).T
    weights = np.stack([np.bincount(row, minlength=len(groups)) for row in draw])
    samples = (changes @ weights.T) / (weights @ counts)
    return values.mean(axis=1), np.quantile(samples, (0.025, 0.975), axis=1).T


def exact_receipt(report):
    receipts = report["expectation_receipts"]
    fields = (
        "model",
        "revision",
        "protocol",
        "support",
        "projection",
        "parser",
        "parser_revision",
    )
    unique = {
        tuple(
            item.get("support_sha256", item[field])
            if field == "support"
            else item[field]
            for field in fields
        )
        for item in receipts
    }
    if len(unique) != 1:
        raise ValueError("The expectation report has ambiguous input provenance.")
    if set(report["measure_cells"]) != set(CELLS):
        raise ValueError("The source fit did not request the full factorial.")
    return unique.pop()


def read_reports(paths, assessment):
    result = defaultdict(dict)
    for path in paths:
        content = path.read_bytes()
        report = json.loads(content)
        if report["assessment"] is not assessment:
            raise ValueError(f"{path}: incorrect evaluation phase.")
        model, revision, protocol, support, projection, parser, parser_revision = (
            exact_receipt(report)
        )
        if projection not in PROJECTIONS or report["modality"] not in MODALITIES:
            raise ValueError(f"{path}: unknown projection or modality.")
        for observation, data in report["models"].items():
            key = (
                model,
                revision,
                protocol,
                support,
                parser,
                parser_revision,
                report["modality"],
                observation,
            )
            if projection in result[key]:
                raise ValueError(f"{path}: duplicate projection {projection}.")
            result[key][projection] = (
                report,
                data["baselines"],
                sha256(content).hexdigest(),
            )
    return result


def summarize(key, projections):
    (
        model,
        revision,
        protocol,
        support,
        parser,
        parser_revision,
        modality,
        observation,
    ) = key
    if projections.keys() != set(PROJECTIONS):
        raise ValueError(f"{model} {modality}: need all three nested projections.")
    first, first_baselines, _ = projections["category"]
    cells_available = available_cells(first)
    active = {cell for cell, count in cells_available.items() if count}
    omitted = [cell for cell in CELLS if cell not in active]
    runs = sorted(
        first_baselines["matched-word"][f"controls:{CELLS[0]}"]["scores_by_run"]
    )
    if not runs:
        raise ValueError("There are no scored observations.")
    checked_fields = (
        "pool_sha256",
        "coverage",
        "samples_by_partition",
        "measure_receipts",
        "parser_feature_digests",
        "acoustic_feature_digests",
        "rank",
        "penalty_grid",
        "panel",
        "acoustic",
        "smooth_lags",
        "legacy_expectation_anchor",
        "listener_effects",
        "tune_parser_gain",
        "variance_only",
    )
    rows = []
    values = []
    common = {}
    for projection in PROJECTIONS:
        report, baselines, _ = projections[projection]
        if any(first.get(field) != report.get(field) for field in checked_fields):
            raise ValueError(
                f"{model} {modality}: comparison inputs change with projection."
            )
        if not {"matched-word", "conditioned"} <= baselines.keys():
            raise ValueError("Both matched finite-support baselines are required.")
        if "lexical" in baselines and projection != "category":
            raise ValueError(
                "Report the archived raw-surprisal fits once, under category."
            )
        gains_by_baseline = {}
        for baseline, fits in baselines.items():
            gain = {}
            base_values = {}
            for cell in CELLS:
                baseline_scores = scores(fits, f"controls:{cell}", runs)
                augmented_scores = scores(fits, f"measure:{cell}", runs)
                if cell in active:
                    base_values[cell] = baseline_scores
                    gain[cell] = augmented_scores - baseline_scores
                if baseline == "matched-word":
                    if projection == "category":
                        common[cell] = (baseline_scores, augmented_scores)
                    elif not all(
                        np.allclose(before, after, atol=1e-10, rtol=0)
                        for before, after in zip(
                            common[cell],
                            (baseline_scores, augmented_scores),
                            strict=True,
                        )
                    ):
                        raise ValueError(
                            "The matched word-only fits changed with projection."
                        )
            gains_by_baseline[baseline] = (base_values, gain)
        matched, matched_gains = gains_by_baseline["matched-word"]
        conditioned, conditioned_gains = gains_by_baseline["conditioned"]
        comparisons = {
            "conditioned": conditioned_gains,
            "change_in_gain_after_split": {},
        }
        if projection == "category":
            comparisons["matched-word"] = matched_gains
            if "lexical" in gains_by_baseline:
                comparisons["raw-lexical"] = gains_by_baseline["lexical"][1]
        for cell in CELLS:
            if cell in active:
                comparisons["change_in_gain_after_split"][cell] = (
                    conditioned_gains[cell] - matched_gains[cell]
                )
                values.append(conditioned[cell] - matched[cell])
                rows.append(
                    dict(
                        projection=projection,
                        comparison="split_minus_word_baseline",
                        cell=cell,
                    )
                )
        for comparison, gains in comparisons.items():
            for cell, gain in gains.items():
                values.append(gain)
                rows.append(
                    dict(projection=projection, comparison=comparison, cell=cell)
                )
            for block, factors, matched_count, value in within_block(gains):
                if value is not None:
                    values.append(value)
                    rows.append(
                        dict(
                            projection=projection,
                            comparison=comparison,
                            block=block,
                            factors=factors,
                            matched_settings=matched_count,
                        )
                    )
    if values:
        estimate, interval = paired_summary(values, paired_groups(modality, runs))
        for row, mean, limits in zip(rows, estimate, interval, strict=True):
            row.update(
                nats_per_sensor_sample=float(mean),
                paired_listener_interval=limits.tolist(),
            )
    return dict(
        model=model,
        revision=revision,
        protocol=protocol,
        support=support,
        parser=parser,
        parser_revision=parser_revision,
        modality=modality,
        observation=observation,
        coverage=first["coverage"],
        pool_sha256=first.get("pool_sha256"),
        runs=len(runs),
        listeners=len(paired_groups(modality, runs)),
        raw_lexical="lexical" in first_baselines,
        available_words=cells_available,
        unscored_cells=omitted,
        input_reports={name: projections[name][2] for name in PROJECTIONS},
        comparisons=rows,
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("reports", type=Path, nargs="+")
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--assessment", action="store_true")
    cli.add_argument("--modality", choices=MODALITIES, action="append")
    cli.add_argument("--sample", type=Path, required=True)
    cli.add_argument("--require", choices=("anchors", "panel"), required=True)
    args = cli.parse_args()
    if args.output.resolve() in {path.resolve() for path in args.reports}:
        cli.error("Use a separate path for the summary.")
    panel_bytes = args.sample.read_bytes()
    panel = json.loads(panel_bytes)
    models = {model["id"]: model for model in panel["models"]}
    modalities = tuple(dict.fromkeys(args.modality or MODALITIES))
    expected = {
        (models[name]["repository"], models[name]["revision"], mode)
        for name in (panel["anchors"] if args.require == "anchors" else models)
        for mode in modalities
    }
    reports = read_reports(args.reports, args.assessment)
    actual = {
        (model, revision, modality)
        for model, revision, _, _, _, _, modality, _ in reports
    }
    if actual != expected:
        raise ValueError(
            f"Missing model and modality pairs {expected - actual!r}; extra {actual - expected!r}."
        )
    results = [
        summarize(key, projections) for key, projections in sorted(reports.items())
    ]
    joint_sources = {
        (row["support"], row["parser"], row["parser_revision"]) for row in results
    }
    if len(joint_sources) != 1:
        raise ValueError(
            "The compared checkpoints must use one candidate support and parser."
        )
    for modality in modalities:
        acquisition_pools = {
            row["pool_sha256"] for row in results if row["modality"] == modality
        }
        if len(acquisition_pools) != 1:
            raise ValueError(f"The checkpoint reports used different {modality} pools.")
    if args.require == "anchors" and any(
        not result["raw_lexical"] for result in results
    ):
        raise ValueError("Both anchors require their archived raw-surprisal arms.")
    save_report(
        dict(
            evaluation="fixed_exploratory_assessment"
            if args.assessment
            else "development",
            sample_sha256=sha256(panel_bytes).hexdigest(),
            required=args.require,
            results=results,
        ),
        args.output,
    )


if __name__ == "__main__":
    main()
