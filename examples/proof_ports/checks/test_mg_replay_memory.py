"""Compare completed FeatureMG proof tenure with literate MG replay.

The fixtures record the overt leaf ages in two completed proofs of *sees Jo*.
Prefix persistence requires a separate trace of pending parser states.
"""

import json
import os
from pathlib import Path
import subprocess
import sys
import tomllib
import unittest

import didactic.api as dx


ROOT = Path(__file__).resolve().parents[3]
CI_PACKAGES_ENV = "QVR_CI_PACKAGES"
MODULE = ROOT / "examples/proof_ports/src/proof_ports/mg_memory_fixture.qvr.md"
WORDS = ("sees", "Jo")


def module_root(package: Path) -> Path:
    """Locate the directory that ``--root`` searches for a package's modules.

    Parameters
    ----------
    package : Path
        The package directory, which holds a ``qvr.toml``.

    Returns
    -------
    Path
        The ``source`` directory that the manifest names, or the package
        directory itself when it names none.
    """
    manifest = tomllib.loads((package / "qvr.toml").read_text(encoding="utf-8"))
    return package / manifest["package"].get("source", ".")


class LexicalItem(dx.Model):
    """A lexical item of a captured proof.

    Parameters
    ----------
    word : str | None
        The item's word, or ``None`` for an empty head.
    features : tuple[str, ...]
        The item's features in order.
    """

    word: str | None
    features: tuple[str, ...]


class Visit(dx.Model):
    """A node visit of a captured proof.

    Parameters
    ----------
    address : tuple[int, ...]
        The node's address from the root.
    operation : str
        The operation that built the node.
    step : int
        The step at which the node is visited.
    word : str | None
        The scanned word, or ``None`` for a node that scans none.
    """

    address: tuple[int, ...]
    operation: str
    step: int
    word: str | None


class Proof(dx.Model):
    """A captured FeatureMG proof of *sees Jo*.

    Parameters
    ----------
    nested : bool
        Whether the proof selects the verb through an empty head.
    lexicon : tuple[LexicalItem, ...]
        The lexical items the proof uses.
    visits : tuple[Visit, ...]
        The node visits in the order of their steps.
    overt_tenure : tuple[int, ...]
        The ages of the two overt leaves when they are visited.
    """

    nested: bool
    lexicon: tuple[LexicalItem, ...]
    visits: tuple[Visit, ...]
    overt_tenure: tuple[int, ...]

    def visit_rows(self) -> tuple[tuple[tuple[int, ...], str, int, str | None], ...]:
        """Return the visits as rows in the order FeatureMG reports them.

        Returns
        -------
        tuple[tuple[tuple[int, ...], str, int, str | None], ...]
            Each visit's address, operation, step and word.
        """
        return tuple(
            (visit.address, visit.operation, visit.step, visit.word)
            for visit in self.visits
        )


ORDINARY = Proof(
    nested=False,
    lexicon=(
        LexicalItem(word="sees", features=("=D", "ROOT")),
        LexicalItem(word="Jo", features=("D",)),
    ),
    visits=(
        Visit(address=(), operation="merge_new", step=1, word=None),
        Visit(address=(0,), operation="scan", step=2, word="sees"),
        Visit(address=(1,), operation="scan", step=3, word="Jo"),
    ),
    overt_tenure=(1, 2),
)
ALTERED = Proof(
    nested=True,
    lexicon=(
        LexicalItem(word=None, features=("=V", "=D", "ROOT")),
        LexicalItem(word="sees", features=("V",)),
        LexicalItem(word="Jo", features=("D",)),
    ),
    visits=(
        Visit(address=(), operation="merge_new", step=1, word=None),
        Visit(address=(0,), operation="merge_new", step=2, word=None),
        Visit(address=(0, 0), operation="epsilon", step=3, word=None),
        Visit(address=(0, 1), operation="scan", step=4, word="sees"),
        Visit(address=(1,), operation="scan", step=5, word="Jo"),
    ),
    overt_tenure=(2, 4),
)


class MGReplayMemoryTest(unittest.TestCase):
    def test_fixtures_retain_overt_yield_but_change_parent_to_leaf_visit_ages(self):
        for proof in (ORDINARY, ALTERED):
            with self.subTest(nested=proof.nested):
                visits = {
                    path: (operation, step)
                    for path, operation, step, _ in proof.visit_rows()
                }
                self.assertEqual(len(visits), len(proof.visits))
                self.assertEqual(visits[()], ("merge_new", 1))
                ages = []
                overt = []
                for ordinal, (path, operation, step, word) in enumerate(
                    proof.visit_rows(), start=1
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
                    {"word": item.word, "features": item.features}
                    for item in proof.lexicon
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
                self.assertEqual(visits, proof.visit_rows())
                self.assertEqual(
                    tuple(outcome["derivation_tenure"]), proof.overt_tenure
                )

    @unittest.skipUnless(
        os.environ.get(CI_PACKAGES_ENV),
        "Requires the staged QVR packages.",
    )
    def test_literate_agreement_uses_the_current_proof_ages(self):
        packages = json.loads(os.environ[CI_PACKAGES_ENV]).values()
        roots = [str(module_root(Path(package))) for package in packages]
        root_args = [arg for root in roots for arg in ("--root", root)]
        # `replay_verdicts` takes the direct proof's tenures first and the
        # nested proof's second.
        self.assertFalse(ORDINARY.nested)
        self.assertTrue(ALTERED.nested)
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                "from quivers.cli import main; raise SystemExit(main())",
                "run",
                "--json",
                *root_args,
                str(MODULE),
                "replay_verdicts",
                *map(str, ORDINARY.overt_tenure),
                *map(str, ALTERED.overt_tenure),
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
        self.assertIs(response["value"], True)
