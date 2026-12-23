"""Read out observed-prefix predictions from two trained MG parsers."""

from __future__ import annotations

from collections import Counter
from hashlib import file_digest
from pathlib import Path
import re

import didactic.api as dx


TRF_MEASURES = {
    "parser_update_nll": ("update_nll", "current_word"),
    "parser_prefix_entropy": ("prefix_entropy", "previous_word"),
    "parser_tag_entropy": ("tag_entropy", "current_word"),
    "parser_pending_predictions": ("queue", "previous_word"),
    "parser_parse_depth": ("parse_depth", "current_word"),
}


class Readout(dx.Model):
    merge: float
    move: float
    failed: bool = False
    truncated: bool = False
    measures: dict[str, float] = dx.field(default_factory=dict)

    @classmethod
    def unavailable(cls, *, truncated: bool = False, measures: tuple[str, ...] = ()) -> Readout:
        """Return the readout of a word that the parser gave no reading.

        An unavailable readout is marked failed and holds zero for its counts
        and for each named measure, so that a table row for it has every
        declared column and its failure flag set.

        Parameters
        ----------
        truncated : bool
            Whether the search was cut short.
        measures : tuple of str
            The additional measures that the readout must hold.

        Returns
        -------
        Readout
            The failed readout.
        """
        return cls(
            merge=0.0,
            move=0.0,
            failed=True,
            truncated=truncated,
            measures={name: 0.0 for name in measures},
        )


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def parser_word(word: str) -> str:
    word = re.sub(r"^[^\w']+|[^\w']+$", "", word.casefold().replace("’", "'"))
    return word if any(character.isalnum() for character in word) else ""


def trf_readout(row, *, extra=None) -> Readout:
    truncated = bool(row["search_truncated"])
    failed = bool(row["parse_failure"])
    # The pre-scan beam can still be observed if the current scan fails.
    measures = {
        name: float(row[source]) if row[source] is not None else 0.0
        for name, (source, _) in TRF_MEASURES.items()
    }
    return Readout(
        merge=0.0 if failed else float(row["merge_count"]),
        move=0.0 if failed else float(row["move_count"]),
        failed=failed,
        truncated=truncated,
        measures=measures if extra is None else {**measures, **extra},
    )


_PARTS = re.compile(r"\(|\)|[^()\s]+")
_LEXICAL = re.compile(r"[^\W_]+")
_SILENT = re.compile(r"\[[^\[\]]+\]")
_ARITY = {"merge1": 2, "merge2": 2, "move1": 1, "move2": 1}


def parseport_tree(text: str, words: tuple[str, ...]) -> Readout:
    """Count operations when a generated term is balanced and covers the input words."""
    stack = []
    leaves = Counter()
    merge, move, roots = 0, 0, 0
    for token in _PARTS.findall(text):
        if token == "(":
            if stack:
                stack[-1][1] += 1
            else:
                roots += 1
            stack.append([[], 0])
        elif not stack:
            return Readout.unavailable()
        elif token == ")":
            labels, children = stack.pop()
            if not labels:
                return Readout.unavailable()
            if children:
                operation, *modifiers = labels[0].split("+")
                if (
                    len(labels) != 1
                    or not modifiers
                    or _ARITY.get(operation) != children
                ):
                    return Readout.unavailable()
                merge += operation.startswith("merge")
                move += operation.startswith("move")
            else:
                for label in labels:
                    if not _SILENT.fullmatch(label):
                        leaves.update(_LEXICAL.findall(label.casefold()))
        else:
            if stack[-1][1]:
                return Readout.unavailable()
            stack[-1][0].append(token)
    expected = Counter(part for word in words for part in _LEXICAL.findall(word))
    if stack or roots != 1 or leaves != expected:
        return Readout.unavailable()
    return Readout(merge=float(merge), move=float(move))
