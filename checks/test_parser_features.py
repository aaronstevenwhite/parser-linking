"""Check the parser readout adapters without loading model weights."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "recordings"
with patch.object(sys, "path", [str(EXAMPLES), *sys.path]):
    from mg_backends import Readout, parseport_tree, trf_readout
    from parser_features import Event, group_sentences, read_events, write_dataset
    from word_surprisal import score_batch


class ParserFeaturesTest(unittest.TestCase):
    def test_parseport_counts_operations_and_checks_overt_words(self):
        term = (
            "( move1+A+concat_left ( merge2+A+concat_right+simple ( the ) ( cat ) ) )"
        )
        self.assertEqual(parseport_tree(term, ("the", "cat")), Readout(1.0, 1.0))
        self.assertTrue(parseport_tree(term, ("the", "dog")).failed)
        self.assertTrue(parseport_tree(term[:-2], ("the", "cat")).failed)
        self.assertTrue(
            parseport_tree("( merge1+concat_right+simple ( the ) )", ("the",)).failed
        )
        self.assertEqual(
            parseport_tree(
                "( merge1+concat_right+simple ( [decl] ) ( jump ) )", ("jump",)
            ),
            Readout(1.0, 0.0),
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
                {("hi",): [Readout(1.25, 0.0)]},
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

    def test_lexical_surprisal_scores_the_first_subtoken_from_bos(self):
        import math
        import torch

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
            group_sentences([Event("run", "w", "s", 2, "left")])


if __name__ == "__main__":
    unittest.main()
