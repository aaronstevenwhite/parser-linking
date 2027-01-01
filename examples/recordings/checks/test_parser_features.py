"""Check the parser readout adapters without loading model weights."""

import ast
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from benchmarks.neural.state_readouts import (
    HISTORY_INPUTS,
    NATIVE_CONTROLS,
    NATIVE_HELD,
    NATIVE_MEASURES,
    NATIVE_OFFSET,
    history_readouts,
    native_readouts,
)
from benchmarks.shared.mg_backends import Readout, parseport_tree, trf_readout
from benchmarks.shared.parser_events import (
    Event,
    group_sentences,
    read_events,
    write_dataset,
)
from benchmarks.shared.word_scores import score_batch


ROOT = Path(__file__).resolve().parents[1]
SHARED = "benchmarks.shared"


def imported_closure(module: str) -> set[str]:
    """Return every module that a benchmark module imports, transitively.

    The walk reads the source of each benchmark module (a name under
    ``benchmarks``) and follows its imports, which are relative within the
    benchmarks; any other module is recorded and not followed.

    Parameters
    ----------
    module : str
        The dotted name of a benchmark module.

    Returns
    -------
    set of str
        The dotted names of the imported modules.
    """
    seen: set[str] = set()
    pending = [module]
    while pending:
        name = pending.pop()
        tree = ast.parse((ROOT / (name.replace(".", "/") + ".py")).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                found = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level:
                package = name.split(".")[: -node.level]
                if node.module is None:
                    found = [".".join((*package, alias.name)) for alias in node.names]
                else:
                    found = [".".join((*package, node.module))]
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                found = [node.module]
            else:
                found = []
            for target in found:
                if target not in seen:
                    seen.add(target)
                    if target.split(".")[0] == "benchmarks":
                        pending.append(target)
    return seen


class ParserFeaturesTest(unittest.TestCase):
    def test_parseport_counts_operations_and_checks_overt_words(self):
        term = (
            "( move1+A+concat_left ( merge2+A+concat_right+simple ( the ) ( cat ) ) )"
        )
        self.assertEqual(parseport_tree(term, ("the", "cat")), Readout(merge=1.0, move=1.0))
        self.assertTrue(parseport_tree(term, ("the", "dog")).failed)
        self.assertTrue(parseport_tree(term[:-2], ("the", "cat")).failed)
        self.assertTrue(
            parseport_tree("( merge1+concat_right+simple ( the ) )", ("the",)).failed
        )
        self.assertEqual(
            parseport_tree("( merge1+concat_right+simple ( [decl] ) ( jump ) )", ("jump",)),
            Readout(merge=1.0, move=0.0),
        )

    def test_readouts_follow_word_ids_and_preserve_unavailable_rows(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            events = root / "events.tsv"
            events.write_text(
                "run_id\tword_id\tword\tsentence_id\tposition_in_sentence\tonset_s\tduration_s\n"
                "run\tsecond\tHi!\ts\t2\t0.5\t0.3\n"
                "run\tfirst\t...\ts\t1\t0.0\t0.1\n"
                "repeat\tsecond\tHi\ts\t2\t0.4\t0.2\n"
                "repeat\tfirst\t...\ts\t1\t0.0\t0.1\n",
                encoding="utf-8",
            )
            parsed, digest = read_events(events)
            write_dataset(
                root,
                parsed,
                group_sentences(parsed),
                {("hi",): [Readout(merge=1.25, move=0.0)]},
                {},
                events_sha256=digest,
            )
            self.assertEqual(
                (root / "parser_features.tsv")
                .read_text(encoding="utf-8")
                .splitlines()[1:],
                [
                    "run\tsecond\t1.25\t0.0\t0\t0",
                    "run\tfirst\t0.0\t0.0\t1\t0",
                    "repeat\tsecond\t1.25\t0.0\t0\t0",
                    "repeat\tfirst\t0.0\t0.0\t1\t0",
                ],
            )

    def test_every_readout_holds_the_declared_measures(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            events = root / "events.tsv"
            events.write_text(
                "run_id\tword_id\tword\tsentence_id\tposition_in_sentence\tonset_s\tduration_s\n"
                "run\tfirst\t...\ts\t1\t0.0\t0.1\n"
                "run\tsecond\tHi\ts\t2\t0.5\t0.3\n",
                encoding="utf-8",
            )
            parsed, digest = read_events(events)
            metadata = {"additional_measures": {"beam_mass": {"unit": "probability"}}}
            write_dataset(
                root,
                parsed,
                group_sentences(parsed),
                {("hi",): [Readout(merge=1.0, move=0.0, measures={"beam_mass": 0.5})]},
                metadata,
                events_sha256=digest,
            )
            self.assertEqual(
                (root / "parser_features.tsv").read_text(encoding="utf-8").splitlines(),
                [
                    "run_id\tword_id\tparser_merge_count\tparser_move_count\t"
                    "parser_failed\tparser_search_truncated\tbeam_mass",
                    "run\tfirst\t0.0\t0.0\t1\t0\t0.0",
                    "run\tsecond\t1.0\t0.0\t0\t0\t0.5",
                ],
            )
            with self.assertRaisesRegex(ValueError, "lacks the declared measures beam_mass"):
                write_dataset(
                    root,
                    parsed,
                    group_sentences(parsed),
                    {("hi",): [Readout(merge=1.0, move=0.0)]},
                    metadata,
                    events_sha256=digest,
                )

    def test_trf_keeps_the_previous_beam_on_a_failed_scan(self):
        row = {
            "parse_failure": 1,
            "search_truncated": 1,
            "merge_count": None,
            "move_count": None,
            "update_nll": None,
            "prefix_entropy": 0.75,
            "tag_entropy": 1.1,
            "queue": 2.5,
            "parse_depth": None,
        }
        actual = trf_readout(row)
        self.assertTrue(actual.failed and actual.truncated)
        self.assertEqual(actual.move, 0.0)
        self.assertEqual(actual.measures["parser_prefix_entropy"], 0.75)
        self.assertEqual(actual.measures["parser_pending_predictions"], 2.5)
        self.assertEqual(actual.measures["parser_update_nll"], 0.0)

    def test_the_parseport_entry_imports_nothing_of_featuremg(self):
        parseport = imported_closure(f"{SHARED}.parseport_features")
        featuremg = imported_closure(f"{SHARED}.trf_features")
        self.assertIn("trf_tenure.feature_mg", featuremg)
        self.assertIn(f"{SHARED}.trf_backend", featuremg)
        self.assertIn(f"{SHARED}.parseport_backend", parseport)
        self.assertNotIn(f"{SHARED}.trf_backend", parseport)
        self.assertFalse({name for name in parseport if name.split(".")[0] == "trf_tenure"})


    def test_trf_refuses_a_missing_measure_after_a_successful_scan(self):
        row = {
            "parse_failure": 0,
            "search_truncated": 0,
            "merge_count": 1.5,
            "move_count": 0.25,
            "update_nll": None,
            "prefix_entropy": 0.75,
            "tag_entropy": 1.1,
            "queue": 2.5,
            "parse_depth": 5.5,
        }
        with self.assertRaisesRegex(
            ValueError, r"no parser_update_nll \(update_nll\) after a successful scan"
        ):
            trf_readout(row)

    def test_trf_refuses_a_missing_previous_beam_on_a_failed_scan(self):
        row = {
            "parse_failure": 1,
            "search_truncated": 0,
            "merge_count": None,
            "move_count": None,
            "update_nll": None,
            "prefix_entropy": 0.75,
            "tag_entropy": 1.1,
            "queue": None,
            "parse_depth": None,
        }
        with self.assertRaisesRegex(
            ValueError,
            r"no parser_pending_predictions \(queue\) although the beam before the failed scan",
        ):
            trf_readout(row)

    def test_trf_refuses_a_missing_count_after_a_successful_scan(self):
        row = {
            "parse_failure": 0,
            "search_truncated": 0,
            "merge_count": 1.5,
            "move_count": None,
            "update_nll": -0.5,
            "prefix_entropy": 0.75,
            "tag_entropy": 1.1,
            "queue": 2.5,
            "parse_depth": 5.5,
        }
        with self.assertRaisesRegex(ValueError, "no move_count after a successful scan"):
            trf_readout(row)

    def test_trf_keeps_signed_changes_in_beam_mass(self):
        row = {
            "parse_failure": 0,
            "search_truncated": 0,
            "merge_count": 1.5,
            "move_count": 0.25,
            "update_nll": -0.5,
            "prefix_entropy": 0.75,
            "tag_entropy": 1.1,
            "queue": 2.5,
            "parse_depth": 5.5,
        }
        actual = trf_readout(row)
        self.assertEqual(actual.measures["parser_update_nll"], -0.5)
        self.assertEqual(actual.measures["parser_parse_depth"], 5.5)

    def test_native_frontier_age_precedes_current_word_reanalysis(self):
        def observed(pending, mover, revision, *, restart=0, failed=0):
            return {
                "parse_failure": failed, "parser_restart": restart,
                "post_queue_word_age": pending, "post_mover_word_age": mover,
                "previous_scan_attachment_jsd": revision,
                "entropy_reduction": None if failed else -0.5,
                "overt_head_retrieval_age_seconds": None if failed else 1.5,
                "overt_argument_retrieval_age_seconds": None if failed else 0,
            }

        rows = [observed(7, 3, None), observed(2, 0, None, restart=1),
                observed(4, 1, 0.25), observed(None, None, None, failed=1),
                observed(1, 0, None, restart=1)]
        panel = list(native_readouts(rows))
        self.assertEqual([row[NATIVE_HELD[0]] for row in panel], [0, 7, 2, 4, 0])
        self.assertEqual([row[NATIVE_HELD[1]] for row in panel], [0, 3, 0, 1, 0])
        self.assertEqual([row[NATIVE_CONTROLS[1]] for row in panel], [0, 0, 1, 0, 0])
        self.assertEqual([panel[2][name] for name in NATIVE_OFFSET], [-0.5, 0.25, 1.5, 0])
        self.assertEqual([panel[3][name] for name in NATIVE_OFFSET], [0.0] * 4)
        # The same previous frontier supplies the held terms if the current scan fails.
        revised = list(native_readouts([rows[0], rows[3]]))
        self.assertEqual([revised[1][k] for k in NATIVE_HELD], [panel[1][k] for k in NATIVE_HELD])
        self.assertEqual(panel[:3], list(native_readouts(rows[:3])))
        self.assertEqual(tuple(NATIVE_MEASURES), (*NATIVE_HELD, *NATIVE_OFFSET, *NATIVE_CONTROLS))
        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            list(native_readouts([observed(float("nan"), 0, None)]))

    def test_history_depends_only_on_the_observed_prefix(self):
        words = [SimpleNamespace(sentence_id=s, position_in_sentence=p)
                 for s, p in [("a", 1), ("a", 2), ("a", 3), ("a", 4), ("b", 1), ("b", 3)]]
        rows = np.array([
            [0, 1, 1, 4, 1.5], [0, 2, 0, 1, 3], [1, 0, 0, 0, 0],
            [0, 3, 0, 1, 1], [0, 2, 0, 5, 2], [0, 0, 1, 0, 7],
        ])
        held, after = history_readouts(words, rows, HISTORY_INPUTS)
        np.testing.assert_allclose(held[:, 0], [0, 2, 2 + 2**0.5, 0, 0, 0])
        np.testing.assert_allclose(after, [[0, 0], [3, 1.5], [0, 0], [0, 0], [0, 0], [0, 0]])
        for stop in range(1, len(words) + 1):
            before_prefix, after_prefix = history_readouts(words[:stop], rows[:stop], HISTORY_INPUTS)
            np.testing.assert_array_equal(before_prefix, held[:stop])
            np.testing.assert_array_equal(after_prefix, after[:stop])
        changed = rows.copy()
        changed[1] = [1, 0, 0, 0, 0]
        before_change, _ = history_readouts(words, changed, HISTORY_INPUTS)
        self.assertEqual(before_change[1, 0], held[1, 0])
        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            history_readouts(words, rows * np.nan, HISTORY_INPUTS)

    def test_lexical_surprisal_scores_the_first_subtoken_from_bos(self):
        class Model:
            config = SimpleNamespace(max_position_embeddings=8)

            def __call__(self, *, input_ids, attention_mask, use_cache):
                self.context = input_ids.tolist()
                self.mask = attention_mask.tolist()
                return SimpleNamespace(logits=torch.zeros((*input_ids.shape, 4)))

        model = Model()
        result = score_batch(model, [[[1], [2, 3]], [[2]]], bos=0, device="cpu")
        self.assertEqual(model.context, [[0, 1, 2], [0, 0, 0]])
        self.assertEqual(model.mask, [[1, 1, 1], [1, 0, 0]])
        self.assertAlmostEqual(result[0][0], math.log(4))
        self.assertAlmostEqual(result[0][1], 2 * math.log(4))
        self.assertAlmostEqual(result[1][0], math.log(4))

    def test_missing_prefix_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "consecutive"):
            group_sentences(
                [Event(run_id="run", word_id="w", sentence_id="s", position=2, word="left")]
            )


if __name__ == "__main__":
    unittest.main()
