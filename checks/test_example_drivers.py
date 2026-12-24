"""Run the simulation drivers with the packages staged by the source check."""

import pytest
import torch
from quivers.dsl import loads
from quivers.dsl.semirings import Generator, free_chart

from examples.examples.benchmarks import fit_parse_timecourse, semiring_example
from examples.examples.benchmarks.fit_parse_timecourse import simplex_preference
from examples.examples.benchmarks.semiring_example import GRAMMAR, StructuralMoments


def test_fit_parse_timecourse() -> None:
    fit_parse_timecourse.main()


def test_semiring_example() -> None:
    semiring_example.main()


@pytest.mark.parametrize("vertex", [[1.0, 0.0], [0.0, 1.0]])
def test_simplex_preference_accepts_a_vertex(vertex: list[float]) -> None:
    """A preference on the boundary of the simplex is passed on unchanged."""
    preference = torch.tensor(vertex, dtype=torch.float64)
    assert simplex_preference(preference) is preference


def test_simplex_preference_refuses_a_preference_that_does_not_sum_to_one() -> None:
    """Two probabilities that sum to 1.1 are refused."""
    with pytest.raises(ValueError, match="sum to one"):
        simplex_preference(torch.tensor([0.5, 0.6], dtype=torch.float64))


@pytest.mark.parametrize(
    "entries",
    [[1.5, -0.5], [float("nan"), 1.0], [float("inf"), 0.0]],
)
def test_simplex_preference_refuses_an_entry_off_the_simplex(entries: list[float]) -> None:
    """A negative or nonfinite probability is refused before the sum is read."""
    with pytest.raises(ValueError, match="finite, nonnegative probability"):
        simplex_preference(torch.tensor(entries, dtype=torch.float64))


def test_an_unlisted_rule_is_refused() -> None:
    """A rule that the feature and base tables do not list has no image."""
    deduction = loads(GRAMMAR).deductions["Toy"]
    chart = free_chart(deduction, ["idle", "end"])
    moments = StructuralMoments(torch.zeros(2, dtype=torch.float64))
    generator = Generator(kind="rule", index=0, rule="no_such_rule")
    with pytest.raises(ValueError, match="no features or base weight"):
        moments.image(generator, chart)
