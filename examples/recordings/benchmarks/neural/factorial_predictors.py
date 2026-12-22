"""Read audited event-level predictors for the crossed neural comparisons."""

import csv
import json
import math
from examples.recordings.benchmarks.shared.candidate_projections import PROJECTIONS
from examples.recordings.benchmarks.shared.decompose_expectations import COLUMNS
from examples.recordings.benchmarks.shared.parser_features import file_hash


def read_predictors(path, stem, fields, events_hash, *, availability):
    table = path / f"{stem}.tsv"
    metadata = json.loads((path / f"{stem}.json").read_text(encoding="utf-8"))
    digest = file_hash(table)
    if (metadata["events_sha256"], metadata["features_sha256"]) != (
        events_hash,
        digest,
    ):
        raise ValueError(
            f"{table}: predictor digests disagree with the recording events."
        )
    values = {}
    with table.open(newline="", encoding="utf-8") as stream:
        rows = csv.DictReader(stream, delimiter="\t")
        required = {"run_id", "word_id", *fields}
        if not required <= set(rows.fieldnames or ()):
            raise ValueError(f"{table}: missing predictor columns.")
        for row in rows:
            key = row["run_id"], row["word_id"]
            measures = tuple(float(row[column]) for column in fields)
            if key in values or not all(map(math.isfinite, measures)):
                raise ValueError(f"{table}: invalid predictor row {key!r}.")
            for index in availability:
                if measures[index] not in (0, 1):
                    raise ValueError(f"{table}: invalid availability flag for {key!r}.")
            values[key] = measures
    return values, metadata


def expectation_table(path, events_hash):
    scores, metadata = read_predictors(
        path, "expectation_scores", COLUMNS, events_hash, availability=(3,)
    )
    for key, (word, formal, lexical, unavailable) in scores.items():
        if (
            min(word, formal, lexical) < 0
            or not math.isclose(word, formal + lexical, rel_tol=0.0, abs_tol=1e-8)
            or unavailable
            and word
        ):
            raise ValueError(f"{path}: invalid decomposition for {key!r}.")
    return scores, metadata


def measure_table(path, cells, events_hash):
    fields = tuple(
        field for cell in cells for field in (cell, unavailable_column(cell))
    )
    values, metadata = read_predictors(
        path,
        "factorial_measures",
        fields,
        events_hash,
        availability=range(1, len(fields), 2),
    )
    for key, measures in values.items():
        if any(
            value and unavailable
            for value, unavailable in zip(measures[::2], measures[1::2], strict=True)
        ):
            raise ValueError(f"{path}: unavailable measure has a value for {key!r}.")
    return values, metadata


def unavailable_column(cell):
    return f"{cell}.unavailable"


def verify_projections(dataset, roots):
    """Check that forgetting formal distinctions preserves the event word law."""
    events_hash = file_hash(dataset / "events.tsv")
    tables, receipts = zip(
        *(
            expectation_table(roots / projection / dataset.name, events_hash)
            for projection in PROJECTIONS
        ),
        strict=True,
    )
    fields = (
        "model",
        "revision",
        "parser",
        "parser_revision",
        "support",
        "protocol",
        "word_weights_sha256",
        "parser_probabilities_sha256",
    )
    if len({tuple(receipt[key] for key in fields) for receipt in receipts}) != 1:
        raise ValueError(
            f"{dataset}: the projections use different joint distributions."
        )
    if tuple(receipt["projection"] for receipt in receipts) != PROJECTIONS:
        raise ValueError(f"{dataset}: incorrect projection identities.")
    for coarse, fine in zip(tables[:-1], tables[1:], strict=True):
        if coarse.keys() != fine.keys():
            raise ValueError(f"{dataset}: projection coverage differs.")
        for key, (word, formal, lexical, flag) in coarse.items():
            new_word, new_formal, new_lexical, new_flag = fine[key]
            if (
                flag != new_flag
                or not math.isclose(word, new_word, rel_tol=0.0, abs_tol=1e-8)
                or formal > new_formal + 1e-8
                or new_lexical > lexical + 1e-8
            ):
                raise ValueError(f"{dataset}: invalid coarsening for {key!r}.")
    return len(tables[0])


def main():
    import argparse
    from pathlib import Path

    cli = argparse.ArgumentParser(description=verify_projections.__doc__)
    cli.add_argument("datasets", type=Path, nargs="+")
    cli.add_argument("--expectations-root", type=Path, required=True)
    args = cli.parse_args()
    unique = {dataset.name for dataset in args.datasets}
    if len(unique) != len(args.datasets):
        cli.error("Use one directory per acquisition.")
    words = sum(
        verify_projections(dataset, args.expectations_root) for dataset in args.datasets
    )
    print(f"Verified all three projections at {words} word events.")


if __name__ == "__main__":
    main()
