"""Estimate parse probabilities and response weights from three synthetic trials."""

from pathlib import Path

import torch
from quivers.continuous.tensor_backend import TensorBackend
from quivers.dsl import load
from quivers.qiec.program_runtime import ProgramRun, run_program, sample_program


def main() -> None:
    torch.set_num_threads(1)
    examples = Path(__file__).resolve().parent
    root = examples.parent
    program = load(
        examples / "parse_timecourse.qvr.md",
        roots=(
            examples,
            root / "packages" / "timecourse",
            root / "packages" / "response_models",
        ),
    )
    module = program.qiec
    distributions = TensorBackend()
    anchors = torch.tensor([0.2, 0.9], dtype=torch.float64)
    times = torch.tensor([0.2, 0.55, 1.05, 1.45], dtype=anchors.dtype)
    lag = times[None, :] - anchors[:, None]
    basis = torch.minimum(4 * lag, 2 - 2 * lag).clamp_min(0)
    planted = anchors.new_tensor([1.2, 0.7])

    def means(weights: torch.Tensor) -> torch.Tensor:
        attachment, completion = weights.unbind()
        early = attachment * basis[0] + completion * basis[1]
        late = (attachment + completion) * basis[1]
        return torch.stack((early, late))

    recording = means(planted)[[0, 0, 1]]
    noise_scale = 0.08
    covariates = {
        "sentence": ("we", "saw", "them"),
        "anchors": anchors,
        "times": times,
        "noise": noise_scale * torch.eye(times.numel(), dtype=times.dtype),
    }
    data = {
        **covariates,
        "recording": recording,
        "trial_index": torch.arange(len(recording)),
    }

    def probabilities(log_odds: torch.Tensor) -> torch.Tensor:
        return torch.stack((log_odds.sigmoid(), (-log_odds).sigmoid()))

    def score(log_odds: torch.Tensor, weights: torch.Tensor) -> ProgramRun:
        return run_program(
            module,
            "parse_response",
            data=data,
            sites={"preference": probabilities(log_odds), "weights": weights},
            distributions=distributions,
        )

    def reference(log_odds: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        noise = torch.distributions.Normal(means(weights), noise_scale)
        component_log_likelihood = noise.log_prob(recording[:, None, :]).sum(dim=-1)
        mixture = torch.logsumexp(
            probabilities(log_odds).log() + component_log_likelihood, dim=-1
        )
        log_prior = torch.distributions.Normal(0.0, 2.0).log_prob(weights).sum()
        return mixture.sum() + log_prior

    log_odds = torch.nn.Parameter(anchors.new_tensor(-0.3))
    weights = torch.nn.Parameter(anchors.new_tensor([0.55, 0.45]))
    parameters = (log_odds, weights)
    observed = score(*parameters).log_joint
    expected = reference(*parameters)
    torch.testing.assert_close(observed, expected)
    observed_grad = torch.autograd.grad(observed, parameters)
    expected_grad = torch.autograd.grad(expected, parameters)
    torch.testing.assert_close(observed_grad, expected_grad)
    assert all(torch.count_nonzero(gradient).item() for gradient in observed_grad)

    optimizer = torch.optim.LBFGS(
        parameters, max_iter=35, line_search_fn="strong_wolfe"
    )

    def objective() -> torch.Tensor:
        optimizer.zero_grad()
        loss = -score(*parameters).log_joint
        loss.backward()
        return loss

    optimizer.step(objective)
    torch.testing.assert_close(weights, planted, atol=0.005, rtol=0)
    torch.testing.assert_close(
        probabilities(log_odds),
        anchors.new_tensor([2.0 / 3.0, 1.0 / 3.0]),
        atol=0.005,
        rtol=0,
    )
    with torch.no_grad(), torch.random.fork_rng(devices=[]):
        torch.manual_seed(12)
        estimate = probabilities(log_odds)
        torch.testing.assert_close(score(*parameters).value, estimate @ means(weights))
        simulated = sample_program(
            module,
            "simulate_response",
            data={**covariates, "preference": estimate, "weights": weights},
            distributions=distributions,
        )
        assert simulated.value.shape == recording.shape
        assert torch.isfinite(simulated.value).all()

    print(f"Fitted attachment and completion weights: {weights.detach().tolist()}")
    print(
        f"Fitted early and late parse probabilities: {probabilities(log_odds).detach().tolist()}"
    )
    print(f"Predicted recording shape: {tuple(simulated.value.shape)}")


if __name__ == "__main__":
    main()
