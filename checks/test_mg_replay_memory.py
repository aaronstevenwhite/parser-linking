"""Compare completed FeatureMG proof tenure with literate MG replay.

The fixtures record the overt leaf ages in two completed proofs of *sees Jo*.
Prefix persistence requires a separate trace of pending parser states.
"""

from dataclasses import dataclass
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest


ROOT = Path(__file__).resolve().parents[1]
ROOTS_ENV = "PARSER_LINKING_MG_REPLAY_ROOTS"
CI_PACKAGES_ENV = "QVR_CI_PACKAGES"
MODULE = ROOT / "examples/proof_ports/src/proof_ports/mg_memory_fixture.qvr.md"
WORDS = ("sees", "Jo")


@dataclass(frozen=True)
class Proof:
    nested: bool
    lexicon: tuple[tuple[str | None, tuple[str, ...]], ...]
    visits: tuple[tuple[tuple[int, ...], str, int, str | None], ...]
    overt_tenure: tuple[int, int]


ORDINARY = Proof(
    nested=False,
    lexicon=(("sees", ("=D", "ROOT")), ("Jo", ("D",))),
    visits=(
        ((), "merge_new", 1, None),
        ((0,), "scan", 2, "sees"),
        ((1,), "scan", 3, "Jo"),
    ),
    overt_tenure=(1, 2),
)
ALTERED = Proof(
    nested=True,
    lexicon=((None, ("=V", "=D", "ROOT")), ("sees", ("V",)), ("Jo", ("D",))),
    visits=(
        ((), "merge_new", 1, None),
        ((0,), "merge_new", 2, None),
        ((0, 0), "epsilon", 3, None),
        ((0, 1), "scan", 4, "sees"),
        ((1,), "scan", 5, "Jo"),
    ),
    overt_tenure=(2, 4),
)


class MGReplayMemoryTest(unittest.TestCase):
    def test_fixtures_retain_overt_yield_but_change_parent_to_leaf_visit_ages(self):
        for proof in (ORDINARY, ALTERED):
            with self.subTest(nested=proof.nested):
                visits = {
                    path: (operation, step) for path, operation, step, _ in proof.visits
                }
                self.assertEqual(len(visits), len(proof.visits))
                self.assertEqual(visits[()], ("merge_new", 1))
                ages = []
                overt = []
                for ordinal, (path, operation, step, word) in enumerate(
                    proof.visits, start=1
                ):
                    self.assertEqual(step, ordinal)
                    if path:
                        parent_operation, parent_step = visits[path[:-1]]
                        self.assertEqual(parent_operation, "merge_new")
                        self.assertLess(parent_step, step)
                    children = ((path + (0,)) in visits, (path + (1,)) in visits)
                    self.assertEqual(children, (operation == "merge_new",) * 2)
                    if operation == "scan":
                        overt.append(word)
                        ages.append(step - parent_step)
                    else:
                        self.assertIsNone(word)
                self.assertEqual(tuple(overt), WORDS)
                self.assertEqual(tuple(ages), proof.overt_tenure)
        self.assertNotEqual(ORDINARY.overt_tenure, ALTERED.overt_tenure)

    @unittest.skipUnless(
        os.environ.get("PARSER_LINKING_VERIFY_NATIVE_MG") == "1",
        "Set PARSER_LINKING_VERIFY_NATIVE_MG=1 in the TRF environment to replay native fixtures.",
    )
    def test_featuremg_reproduces_the_captured_proofs(self):
        from trf_tenure.feature_mg import FeatureMG

        for proof in (ORDINARY, ALTERED):
            with self.subTest(nested=proof.nested):
                lexicon = [
                    {"word": word, "features": features}
                    for word, features in proof.lexicon
                ]
                _, outcome = FeatureMG(lexicon, search="astar").parse(list(WORDS))
                self.assertTrue(outcome["complete"])
                visits = tuple(
                    (
                        event["path"],
                        event["operation"],
                        event["step"],
                        event.get("word"),
                    )
                    for event in outcome["proof"]
                )
                self.assertEqual(visits, proof.visits)
                self.assertEqual(
                    tuple(outcome["derivation_tenure"]), proof.overt_tenure
                )

    @unittest.skipUnless(
        os.environ.get(CI_PACKAGES_ENV) or os.environ.get(ROOTS_ENV),
        "Requires the staged QVR source roots.",
    )
    def test_literate_agreement_uses_the_current_proof_ages(self):
        if CI_PACKAGES_ENV in os.environ:
            roots = list(json.loads(os.environ[CI_PACKAGES_ENV]).values())
        else:
            roots = json.loads(os.environ[ROOTS_ENV])
        root_args = [arg for root in roots for arg in ("--root", root)]
        for proof, expected_tenure, agrees in (
            (ORDINARY, ORDINARY.overt_tenure, True),
            (ALTERED, ORDINARY.overt_tenure, False),
            (ALTERED, ALTERED.overt_tenure, True),
        ):
            with self.subTest(nested=proof.nested, expected_tenure=expected_tenure):
                result = subprocess.run(
                    [
                        sys.executable,
                        "-c",
                        "from quivers.cli import main; raise SystemExit(main())",
                        "run",
                        "--json",
                        *root_args,
                        str(MODULE),
                        "replay_agrees",
                        json.dumps(proof.nested),
                        *map(str, expected_tenure),
                    ],
                    cwd=ROOT,
                    text=True,
                    capture_output=True,
                    check=False,
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                response = json.loads(result.stdout)
                self.assertIs(response["ok"], True)
                self.assertEqual(response["result_type"], "Bool")
                self.assertIs(response["value"], agrees)
