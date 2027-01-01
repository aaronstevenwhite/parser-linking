"""Reference values for the Rényi divergence tests of ``state_measures.belief``.

Each expected value in the QVR tests is written as a closed form. This check
computes the same divergences directly from van Erven and Harremoës (2014),
Definition 2, on the probabilities that the tests' log weights encode, and
requires agreement with the closed forms. It also requires the QVR tests to
call ``renyi`` on exactly these inputs, so that the two cannot drift apart.
"""

import math
import re
from pathlib import Path

BELIEF = Path(__file__).resolve().parents[1] / "src" / "state_measures" / "belief.qvr.md"


def normalize(weights: list[float]) -> list[float]:
    """Normalize nonnegative weights to probabilities.

    Parameters
    ----------
    weights
        Nonnegative weights with a positive sum.

    Returns
    -------
    list[float]
        The weights divided by their sum.
    """
    total = sum(weights)
    return [w / total for w in weights]


def renyi(order: float, prior: list[float], posterior: list[float]) -> float:
    """Compute the Rényi divergence of the posterior from the prior.

    The sum runs over the analyses of positive posterior probability, with
    ``0 ** (1 - order)`` read as zero below order one and as infinity above
    it, as in Definition 2.

    Parameters
    ----------
    order
        A positive order other than one.
    prior
        Unnormalized prior weights.
    posterior
        Unnormalized posterior weights.

    Returns
    -------
    float
        The divergence in nats, which is ``math.inf`` when it is infinite.
    """
    p = normalize(prior)
    q = normalize(posterior)
    total = 0.0
    for p_i, q_i in zip(p, q, strict=True):
        if q_i == 0.0:
            continue
        if p_i == 0.0:
            if order > 1.0:
                return math.inf
            continue
        total += q_i**order * p_i ** (1.0 - order)
    if total == 0.0:
        return math.inf
    return math.log(total) / (order - 1.0)


def kullback_leibler(prior: list[float], posterior: list[float]) -> float:
    """Compute the Kullback-Leibler divergence of the posterior from the prior.

    Parameters
    ----------
    prior
        Unnormalized prior weights.
    posterior
        Unnormalized posterior weights whose support lies in the prior's.

    Returns
    -------
    float
        The divergence in nats.
    """
    p = normalize(prior)
    q = normalize(posterior)
    return sum(q_i * math.log(q_i / p_i) for p_i, q_i in zip(p, q, strict=True) if q_i > 0.0)


def test_half_order_with_partial_support_is_log_two() -> None:
    assert math.isclose(renyi(0.5, [1.0, 0.0], [0.5, 0.5]), math.log(2.0), rel_tol=0.0, abs_tol=1e-15)


def test_quarter_order_matches_closed_form() -> None:
    a = math.exp(-1.25 * math.log(2.0))
    b = math.exp(-1.75 * math.log(2.0))
    closed = math.log(a + b) / (0.25 - 1.0)
    value = renyi(0.25, [2.0, 1.0, 0.0, 1.0], [1.0, 0.0, 1.0, 2.0])
    assert math.isclose(value, closed, rel_tol=0.0, abs_tol=1e-15)


def test_disjoint_supports_below_order_one_are_infinite() -> None:
    assert renyi(0.5, [1.0, 0.0], [0.0, 1.0]) == math.inf


def test_unsupported_posterior_above_order_one_is_infinite() -> None:
    assert renyi(2.0, [1.0, 0.0], [0.5, 0.5]) == math.inf


def test_order_three_matches_closed_form() -> None:
    value = renyi(3.0, [2.0, 1.0, 1.0], [1.0, 2.0, 0.0])
    assert math.isclose(value, 0.5 * math.log(44.0 / 9.0), rel_tol=0.0, abs_tol=1e-15)


def test_order_two_matches_closed_form() -> None:
    value = renyi(2.0, [0.25, 0.75], [0.5, 0.5])
    assert math.isclose(value, math.log(4.0 / 3.0), rel_tol=0.0, abs_tol=1e-15)


def test_orders_near_one_approach_kullback_leibler() -> None:
    prior = [2.0, 1.0, 1.0]
    posterior = [1.0, 2.0, 0.0]
    limit = kullback_leibler(prior, posterior)
    closed = (1.0 / 3.0) * math.log((1.0 / 3.0) / 0.5) + (2.0 / 3.0) * math.log((2.0 / 3.0) / 0.25)
    assert math.isclose(limit, closed, rel_tol=0.0, abs_tol=1e-15)
    for gap in (1e-4, -1e-4):
        assert math.isclose(renyi(1.0 + gap, prior, posterior), limit, rel_tol=0.0, abs_tol=1e-3)


def test_qvr_tests_use_these_inputs() -> None:
    source = BELIEF.read_text(encoding="utf-8")
    calls = [
        r"renyi\[2\]\(0\.5, \[0\.0, -inf\], log\(\[0\.5, 0\.5\]\)\)",
        r"renyi\[4\]\(0\.25, \[log\(2\.0\), 0\.0, -inf, 0\.0\], \[0\.0, -inf, 0\.0, log\(2\.0\)\]\)",
        r"renyi\[2\]\(0\.5, \[0\.0, -inf\], \[-inf, 0\.0\]\)",
        r"renyi\[2\]\(2\.0, \[0\.0, -inf\], log\(\[0\.5, 0\.5\]\)\)",
        r"renyi\[3\]\(3\.0, \[log\(2\.0\), 0\.0, 0\.0\], \[0\.0, log\(2\.0\), -inf\]\)",
        r"renyi\[3\]\(1\.0, \[log\(2\.0\), 0\.0, 0\.0\], \[0\.0, log\(2\.0\), -inf\]\)",
        r"renyi\[2\]\(2\.0, log\(\[0\.25, 0\.75\]\), log\(\[0\.5, 0\.5\]\)\)",
    ]
    for call in calls:
        assert re.search(call, source), call
