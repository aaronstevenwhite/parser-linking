"""Run the simulation drivers with the packages staged by the source check."""

import os

import pytest

from examples.examples.benchmarks import fit_parse_timecourse, semiring_example

pytestmark = pytest.mark.skipif(
    "QVR_CI_PACKAGES" not in os.environ,
    reason="The shared source check stages and builds the example's dependencies.",
)


def test_fit_parse_timecourse() -> None:
    fit_parse_timecourse.main()


def test_semiring_example() -> None:
    semiring_example.main()
