"""Compare word-level response models across readers and texts."""

from __future__ import annotations

import argparse
import csv
from hashlib import file_digest
from io import TextIOWrapper
import json
from pathlib import Path
from zipfile import ZipFile

import didactic.api as dx
import numpy as np
from scipy.linalg import solve
from scipy.optimize import minimize
from scipy.special import expit
import torch

from quivers.continuous.tensor_backend import TensorBackend
from quivers.qiec.evaluator import RuntimeConstructor
from quivers.qiec.program_runtime import run_program

from examples.examples.benchmarks.qvr_modules import load_example
from examples.recordings.benchmarks.behavioral.behavior_data import StimulusWord, prepare_benchmark, read_benchmark

COUNT_FEATURES = ("parser_merge_count", "parser_move_count")
SEARCH_FEATURES = (
    "parser_update_nll",
    "parser_prefix_entropy",
    "parser_tag_entropy",
    "parser_pending_predictions",
    "parser_parse_depth",
)
CONTROL_FEATURES = ("parser_failed", "parser_search_truncated")
LEXICAL_FEATURES = ("lexical_surprisal", "lexical_unavailable")
PENALTIES = (10.0, 100.0, 1000.0)


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _feature_table(path, provenance_path, stimuli_path, words, fields):
    metadata = json.loads(provenance_path.read_text(encoding="utf-8"))
    if metadata["events_sha256"] != _digest(stimuli_path) or metadata[
        "features_sha256"
    ] != _digest(path):
        raise ValueError(
            f"{path.name} and its committed stimulus differ from the fitted feature provenance."
        )
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    keys = [(row["run_id"], int(row["word_id"])) for row in rows]
    if keys != [(word.run, word.ordinal) for word in words]:
        raise ValueError(
            f"{path.name} does not preserve the packed stimulus coordinates."
        )
    available = set(rows[0])
    selected = [field for field in fields if field in available]
    columns = {
        field: np.asarray([float(row[field]) for row in rows]) for field in selected
    }
    if any(not np.isfinite(column).all() for column in columns.values()):
        raise ValueError(f"{path.name} contains nonfinite feature values.")
    return columns, metadata


def _frequency(archive: Path, words: list[StimulusWord]) -> np.ndarray:
    with ZipFile(archive) as zip_file:
        with TextIOWrapper(
            zip_file.open("SUBTLEXus74286wordstextversion.txt"), encoding="latin-1"
        ) as stream:
            entries = {
                row["Word"].casefold(): float(row["Lg10WF"])
                for row in csv.DictReader(stream, delimiter="\t")
                if row["Lg10WF"]
            }
    punctuation = ' []{}()!?.,:;«»“”"'
    return np.asarray(
        [entries.get(word.form.casefold().strip(punctuation), 0.0) for word in words]
    )


def _design(words, features, scores, lexical=None, frequency_archive=None):
    segments: dict[tuple[str, str], int] = {}
    segment = np.asarray(
        [segments.setdefault((word.run, word.sentence), len(segments)) for word in words],
        dtype=np.int64,
    )
    length = np.log1p([len(word.form) for word in words])
    baseline = [length, *(features[name] for name in CONTROL_FEATURES)]
    if lexical is not None:
        position = np.asarray([word.within for word in words])
        baseline.extend(
            (length**2, np.log1p(position), position == 1, *scores.lags(segment, length)[1:])
        )
        baseline.extend(
            (
                *scores.lags(segment, lexical["lexical_surprisal"]),
                lexical["lexical_unavailable"],
            )
        )
        if frequency_archive is not None:
            frequency = _frequency(frequency_archive, words)
            baseline.extend((*scores.lags(segment, frequency), frequency == 0))
    families = {
        "counts": [features[name] for name in COUNT_FEATURES],
        "search": [features[name] for name in SEARCH_FEATURES if name in features],
    }
    if families["search"]:
        families["combined"] = families["counts"] + families["search"]
    result = {"baseline": np.column_stack(baseline)}
    for name, columns in families.items():
        if columns:
            result[name] = np.column_stack(baseline + columns)
            result[f"{name}_lag"] = np.column_stack(
                baseline
                + [lag for predictor in columns for lag in scores.lags(segment, predictor)]
            )
    return result


def _reader_intercepts(x, y, reader, alpha):
    count = np.bincount(reader)
    denominator = count + 20.0
    reader_responses = np.bincount(reader, y)
    contrasts = np.column_stack([np.bincount(reader, column) for column in x.T])
    penalty = alpha * np.eye(x.shape[1])
    penalty[0, 0] = 0
    beta = solve(
        x.T @ x - contrasts.T @ (contrasts / denominator[:, None]) + penalty,
        x.T @ y - contrasts.T @ (reader_responses / denominator),
        assume_a="pos",
    )
    offsets = (reader_responses - contrasts @ beta) / denominator
    residuals = y - x @ beta - offsets[reader]
    return beta, np.mean(residuals**2) + np.mean(offsets[count > 0] ** 2)


def _reader_logits(x, y, reader, alpha):
    n = x.shape[1]
    count = np.bincount(reader)
    penalty = np.r_[0.0, np.full(n - 1, alpha), np.full(len(count), 8.0)]

    def objective(beta):
        logits = x @ beta[:n] + beta[n:][reader]
        error = expit(logits) - y
        gradient = np.r_[x.T @ error, np.bincount(reader, error, minlength=len(count))]
        return (
            (np.logaddexp(0, logits) - y * logits).sum()
            + 0.5 * np.dot(penalty, beta**2),
            gradient + penalty * beta,
        )

    start = np.zeros(len(penalty))
    start[0] = np.log(y.mean() / (1 - y.mean()))
    result = minimize(
        objective, start, jac=True, method="L-BFGS-B", options={"maxiter": 200}
    )
    if not result.success:
        raise RuntimeError(f"Reader fixation model failed: {result.message}")
    return result.x[:n], np.mean(result.x[n:][count > 0] ** 2)


class Prediction(dx.Model):
    """Held-out responses with the model's centers for them.

    Parameters
    ----------
    target : np.ndarray
        The held-out responses.
    center : np.ndarray
        The predicted log odds of a binary response or the predicted mean log
        duration.
    variance : float | None
        The reader variance of a continuous response; ``None`` for a binary one.
    """

    target: np.ndarray = dx.field(opaque=True)
    center: np.ndarray = dx.field(opaque=True)
    variance: float | None


class BehaviorScores:
    def __init__(self):
        torch.set_num_threads(1)
        source = Path(__file__).resolve().parents[2] / "src" / "recordings" / "behavioral" / "behavior_scores.qvr.md"
        self.module = load_example(source)
        self.backend = TensorBackend()

    def evaluate(self, program: str, data: dict) -> np.ndarray:
        result = run_program(
            self.module, program, data=data, sites={}, distributions=self.backend
        )
        if isinstance(result.value, RuntimeConstructor):
            return self.unwrap(program, result.value)
        return np.asarray(result.value)

    def unwrap(self, program: str, value: RuntimeConstructor) -> np.ndarray:
        """Return the scores in an ``Ok`` result and refuse an ``Err`` result.

        Parameters
        ----------
        program : str
            The scoring program that returned the result.
        value : RuntimeConstructor
            The program's ``std.data.Result`` value.

        Returns
        -------
        np.ndarray
            The scores carried by ``Ok``.

        Raises
        ------
        ValueError
            If the program returned ``Err``, naming the problem it reported.
        """
        names = {constructor.id: constructor.name for constructor in self.module.constructors}
        if names[value.constructor] == "std.data:Ok":
            return np.asarray(value.fields[0])
        problem = value.fields[0]
        raise ValueError(
            f"The {program} score refused its input: {names[problem.constructor]}."
        )

    def lags(self, segment: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, ...]:
        return tuple(self.evaluate(
            "spillover",
            {
                "segment": torch.as_tensor(segment, dtype=torch.int64),
                "values": torch.as_tensor(values, dtype=torch.float64),
            },
        ).T)

    def reader_probability(self, means: np.ndarray, deviation: float) -> np.ndarray:
        return self.evaluate(
            "new_reader",
            {"means": torch.as_tensor(means, dtype=torch.float64), "deviation": deviation},
        )

    def contributions(self, prediction: Prediction) -> np.ndarray:
        data = {"center": torch.as_tensor(prediction.center, dtype=torch.float64)}
        if prediction.variance is None:
            score = "fixation"
            data["y"] = torch.as_tensor(prediction.target, dtype=torch.bool)
        else:
            score = "duration"
            data["y"] = torch.as_tensor(prediction.target, dtype=torch.float64)
            data["scale"] = np.sqrt(prediction.variance)
        return self.evaluate(score, data)


def _predict(design, data, y, train, test, alpha, binary, scores):
    stimuli, readers = data["stimuli"], data["participants"]
    training = design[stimuli[train]]
    scale = training.std(axis=0)
    x = (design - training.mean(axis=0)) / np.where(scale > 1e-12, scale, 1.0)
    x = np.column_stack((np.ones(len(x)), x))
    if binary:
        beta, variance = _reader_logits(
            x[stimuli[train]], y[train], readers[train], alpha
        )
        p = scores.reader_probability(x @ beta, np.sqrt(variance))
        p = p[stimuli[test]].clip(1e-10, 1 - 1e-10)
        return Prediction(target=y[test], center=np.log(p) - np.log1p(-p), variance=None)
    beta, variance = _reader_intercepts(
        x[stimuli[train]], np.log(y[train]), readers[train], alpha
    )
    return Prediction(target=y[test], center=(x @ beta)[stimuli[test]], variance=variance)


def _splits(words, data, protocol, response):
    items = np.asarray([word.item for word in words])[data["stimuli"]]
    readers = data["groups"][data["participants"]]
    valid = np.isfinite(response)
    validation = np.isin(items, protocol["items"]["validation"])
    assessment = np.isin(items, protocol["items"]["assessment"])
    groups = {
        k: np.isin(readers, protocol["reader_buckets"][k])
        for k in ("train", "validation", "assessment")
    }
    return {
        "train": valid & ~validation & ~assessment & groups["train"],
        "validation": valid & validation & groups["validation"],
        "refit": valid & ~assessment & ~groups["assessment"],
        "assessment": valid & assessment & groups["assessment"],
        "reader_holdout": valid & ~assessment & groups["assessment"],
    }


def _select(designs, data, response, split, binary, scores):
    development = []
    for name, design in designs.items():
        for alpha in PENALTIES:
            predicted = _predict(
                design,
                data,
                response,
                split["train"],
                split["validation"],
                alpha,
                binary,
                scores,
            )
            development.append(
                (float(scores.contributions(predicted).mean()), name, alpha)
            )
    baseline = max(row for row in development if row[1] == "baseline")
    parser = max(row for row in development if row[1] != "baseline")
    return baseline, parser, sorted(development, reverse=True)


def run_benchmark(
    directory,
    *,
    nested_lexical,
    frequency_archive,
    development_only,
    reader_holdout=False,
):
    corpus, words, data, protocol, events, snapshot = read_benchmark(directory)
    features, parser_metadata = _feature_table(
        directory / "parser_features.tsv",
        directory / "parser_provenance.json",
        events,
        words,
        (*COUNT_FEATURES, *SEARCH_FEATURES, *CONTROL_FEATURES),
    )
    lexical, lexical_metadata = None, None
    if nested_lexical:
        lexical, lexical_metadata = _feature_table(
            directory / "word_surprisal.tsv",
            directory / "word_surprisal_provenance.json",
            events,
            words,
            LEXICAL_FEATURES,
        )
    scores = BehaviorScores()
    designs = _design(words, features, scores, lexical, frequency_archive)
    programs = (
        (("reading_time", data["y_a"]),)
        if corpus == "spr"
        else (("fixated", data["y_a"]), ("gaze_duration", data["y_b"]))
    )
    outcomes = {}
    items = np.asarray([word.item for word in words])[data["stimuli"]]
    for name, values in programs:
        binary = name == "fixated"
        split = _splits(words, data, protocol, values)
        assessment_folds = (
            ("assessment", "reader_holdout") if reader_holdout else ("assessment",)
        )
        required_folds = ("train", "validation")
        if not development_only:
            required_folds = (*required_folds, "refit", *assessment_folds)
        if any(not split[fold].any() for fold in required_folds):
            raise ValueError(f"Benchmark outcome {name} has an empty fold.")
        baseline, parser, development = _select(
            designs, data, values, split, binary, scores
        )
        result = {
            "split_counts": {fold: int(mask.sum()) for fold, mask in split.items()},
            "development_candidates": development,
            "selected_baseline": baseline,
            "selected_parser_model": parser,
        }
        if not development_only:
            for fold in assessment_folds:
                mask = split[fold]
                base, full = [
                    _predict(
                        designs[choice[1]],
                        data,
                        values,
                        split["refit"],
                        mask,
                        choice[2],
                        binary,
                        scores,
                    )
                    for choice in (baseline, parser)
                ]
                base_scores = scores.contributions(base)
                full_scores = scores.contributions(full)
                base_mean, full_mean = (
                    float(base_scores.mean()),
                    float(full_scores.mean()),
                )
                difference = full_scores - base_scores
                result[fold] = {
                    "baseline_mean_log_density": base_mean,
                    "parser_mean_log_density": full_mean,
                    "difference": full_mean - base_mean,
                    "readers": int(np.unique(data["participants"][mask]).size),
                    "difference_by_item": {
                        int(item): float(difference[items[mask] == item].mean())
                        for item in np.unique(items[mask])
                    },
                }
        outcomes[name] = result
    return {
        "schema": 1,
        "corpus": corpus,
        "lairs_commit": snapshot,
        "lexical_comparator": nested_lexical,
        "frequency_sha256": None
        if frequency_archive is None
        else _digest(frequency_archive),
        "protocol": protocol,
        "parser": parser_metadata,
        "lexical": lexical_metadata,
        "outcomes": outcomes,
    }


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="operation", required=True)
    prepare = commands.add_parser(
        "prepare", help="Pack source observations into Layers."
    )
    prepare.add_argument("corpus", choices=("spr", "eye"))
    prepare.add_argument("directory", type=Path)
    prepare.add_argument("--cache", type=Path, required=True)
    evaluate = commands.add_parser("fit", help="Score a fixed reader and text split.")
    evaluate.add_argument("directory", type=Path)
    evaluate.add_argument("--output", type=Path, required=True)
    evaluate.add_argument("--nested-lexical", action="store_true")
    evaluate.add_argument("--frequency-archive", type=Path)
    evaluate.add_argument("--development-only", action="store_true")
    evaluate.add_argument("--reader-holdout", action="store_true")
    args = cli.parse_args()
    if args.operation == "prepare":
        print(prepare_benchmark(args.corpus, args.directory, args.cache))
        return
    if args.frequency_archive is not None and not args.nested_lexical:
        cli.error("--frequency-archive is a control in the nested lexical comparison")
    result = run_benchmark(
        args.directory,
        nested_lexical=args.nested_lexical,
        frequency_archive=args.frequency_archive,
        development_only=args.development_only,
        reader_holdout=args.reader_holdout,
    )
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
