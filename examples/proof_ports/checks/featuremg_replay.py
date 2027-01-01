"""Replay the captured MG proofs of *sees Jo* through FeatureMG.

Run it from the repository root in an environment with ``trf_tenure``
installed:

    python examples/proof_ports/checks/featuremg_replay.py

The script exits with status 1 when FeatureMG's proof of either fixture
differs from the captured one.
"""

import sys

from trf_tenure.feature_mg import FeatureMG

from test_mg_replay_memory import ALTERED, ORDINARY, WORDS, Proof


def replay(proof: Proof) -> list[str]:
    """Parse *sees Jo* with a fixture's lexicon and compare the proof.

    Parameters
    ----------
    proof : Proof
        A captured FeatureMG proof.

    Returns
    -------
    list[str]
        One message per disagreement with the captured proof; empty when
        FeatureMG reproduces it.
    """
    lexicon = [
        {"word": item.word, "features": item.features} for item in proof.lexicon
    ]
    _, outcome = FeatureMG(lexicon, search="astar").parse(list(WORDS))
    name = "nested" if proof.nested else "direct"
    if not outcome["complete"]:
        return [f"{name}: FeatureMG found no complete proof"]
    failures = []
    visits = tuple(
        (event["path"], event["operation"], event["step"], event.get("word"))
        for event in outcome["proof"]
    )
    if visits != proof.visit_rows():
        failures.append(f"{name}: visits {visits} != {proof.visit_rows()}")
    tenure = tuple(outcome["derivation_tenure"])
    if tenure != proof.overt_tenure:
        failures.append(f"{name}: overt tenure {tenure} != {proof.overt_tenure}")
    return failures


def main() -> int:
    """Replay both fixtures and report every disagreement.

    Returns
    -------
    int
        The exit status: 0 when FeatureMG reproduces both proofs, 1 otherwise.
    """
    failures = [message for proof in (ORDINARY, ALTERED) for message in replay(proof)]
    for message in failures:
        print(message, file=sys.stderr)
    if failures:
        return 1
    print("FeatureMG reproduces both captured proofs.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
