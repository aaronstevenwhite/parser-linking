"""Fit a response from expected rule counts, then reweight the same chart."""

import math

import torch
from quivers.core.algebras import REAL, FreeSemimodule
from quivers.core.carriers import ExpectationSemiring
from quivers.dsl import loads
from quivers.dsl.semirings import (
    FreeChart,
    Generator,
    Homomorphism,
    free_chart,
    goal_value,
)


GRAMMAR = """
import std.semiring as SR

object Position : FinSet 2

deduction Toy[S : SR.Semiring] : Position -> Position [start=S, depth=5]
    atoms S, A, Ready, B, Idle, End, span, both, only_a, only_b, idle, end
    rule prepare_a : span(I, J, A) |- span(I, J, Ready)
    rule finish_a : span(I, K, Ready), span(K, J, End) |- span(I, J, S)
    rule finish_b : span(I, K, B), span(K, J, End) |- span(I, J, S)
    rule finish_idle : span(I, K, Idle), span(K, J, End) |- span(I, J, S)
    lexicon
        "both"   : {A, B} = both
        "only_a" : A = only_a
        "only_b" : B = only_b
        "idle"   : Idle = idle
        "end"    : End = end
"""

# Each rule's feature counts and base weight; an input occurrence (an axiom)
# counts no feature and has base weight one.
RULE_FEATURES = {
    "prepare_a": (1.0, 0.0),
    "finish_a": (1.0, 0.0),
    "finish_b": (0.0, 1.0),
    "finish_idle": (0.0, 0.0),
}
RULE_BASES = {
    "prepare_a": 1.0,
    "finish_a": 3.0,
    "finish_b": 1.0,
    "finish_idle": 1.0,
}
AXIOM_FEATURES = (0.0, 0.0)
AXIOM_BASE = 1.0


class StructuralMoments(Homomorphism[torch.Tensor]):
    """Evaluate each free-chart generator as mass and weighted features."""

    def __init__(self, tilt: torch.Tensor) -> None:
        self.tilt = tilt
        self.carrier = ExpectationSemiring(FreeSemimodule(REAL, 2))

    def zero(self) -> torch.Tensor:
        return self.carrier.zero_like((), self.tilt)

    def plus(self, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        return self.carrier.join_pair(left, right)

    def times(self, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        return self.carrier.tensor_op(left, right)

    def image(self, generator: Generator, chart: FreeChart) -> torch.Tensor:
        """Return a generator's mass and weighted features.

        Parameters
        ----------
        generator : Generator
            An input occurrence or a rule instance of the chart.
        chart : FreeChart
            The chart the generator belongs to.

        Returns
        -------
        torch.Tensor
            The packed pair of the mass and the mass times the features.

        Raises
        ------
        ValueError
            If the generator is a rule that the two tables do not list.
        """
        if generator.kind == "axiom":
            counts, base = AXIOM_FEATURES, AXIOM_BASE
        elif generator.rule in RULE_FEATURES and generator.rule in RULE_BASES:
            counts, base = RULE_FEATURES[generator.rule], RULE_BASES[generator.rule]
        else:
            raise ValueError(f"The rule {generator.rule!r} has no features or base weight.")
        features = self.tilt.new_tensor(counts)
        mass = base * torch.exp(self.tilt @ features)
        return self.carrier.pack(mass, mass * features)

    def same(self, left: torch.Tensor, right: torch.Tensor) -> bool:
        return torch.equal(left, right)

    def moments(self, chart: FreeChart) -> tuple[torch.Tensor, torch.Tensor]:
        mass, weighted_features = self.carrier.parts(goal_value(chart, self))
        if mass.item() <= 0.0:
            raise ValueError("The chart has no positive-mass goal.")
        return mass, weighted_features / mass


def main() -> None:
    deduction = loads(GRAMMAR).deductions["Toy"]
    charts = {
        word: free_chart(deduction, [word, "end"])
        for word in ("idle", "only_a", "only_b", "both")
    }
    fixed = StructuralMoments(torch.zeros(2, dtype=torch.float64))
    mass, held_out = fixed.moments(charts["both"])
    torch.testing.assert_close(mass, mass.new_tensor(4.0))
    torch.testing.assert_close(held_out, mass.new_tensor([1.5, 0.25]))

    # Keep the structural marginals fixed and fit the readout on three controls.
    controls = torch.stack(
        [fixed.moments(charts[word])[1] for word in ("idle", "only_a", "only_b")]
    )
    design = torch.cat((torch.ones_like(controls[:, :1]), controls), dim=1)
    coefficients = torch.linalg.lstsq(design, mass.new_tensor([1.0, 7.0, 1.5])).solution
    torch.testing.assert_close(coefficients, mass.new_tensor([1.0, 3.0, 0.5]))
    fitted_cost = coefficients[0] + held_out @ coefficients[1:]
    torch.testing.assert_close(fitted_cost, mass.new_tensor(5.625))

    # Reuse the chart and instead change the distribution over analyses.
    tilt = torch.tensor(
        [-math.log(3.0) / 2.0, 0.0], dtype=torch.float64, requires_grad=True
    )
    tilted_mass, tilted_mean = StructuralMoments(tilt).moments(charts["both"])
    torch.testing.assert_close(tilted_mean, mass.new_tensor([1.0, 0.5]))
    (gradient,) = torch.autograd.grad(tilted_mass.log(), tilt)
    torch.testing.assert_close(gradient, tilted_mean)

    print(f"Feature means under fixed parse weights: {held_out.tolist()}")
    print(f"Fitted structural weights: {coefficients[1:].tolist()}")
    print(f"Held-out predicted response: {fitted_cost.item():.3f}")
    print(f"Feature means after reweighting the same chart: {tilted_mean.tolist()}")


if __name__ == "__main__":
    main()
