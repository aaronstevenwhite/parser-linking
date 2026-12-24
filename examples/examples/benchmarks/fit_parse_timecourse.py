"""Estimate parse probabilities and response weights from three synthetic trials."""

from pathlib import Path

import torch
from quivers.continuous.tensor_backend import TensorBackend
from quivers.qiec.evaluator import EvaluationError
from quivers.qiec.program_runtime import ProgramRun, run_program, sample_program

from examples.examples.benchmarks.qvr_modules import load_example


def simplex_preference(preference: torch.Tensor) -> torch.Tensor:
    """Refuse a preference that does not lie on the closed simplex.

    The programs bind the preference to the productions of ``S``, and the
    parser normalizes each bound group by its total, so a preference whose
    entries do not sum to one would be scored as a different preference. Every
    call from this driver passes its preference through this check. A
    preference on the boundary of the simplex is accepted: there the parser
    lists only the proof of positive weight, and the programs read the events
    of the other bracketing from the proofs at the uniform preference.

    Parameters
    ----------
    preference : torch.Tensor
        The probabilities of the early and late bracketings.

    Returns
    -------
    torch.Tensor
        The same preference.

    Raises
    ------
    ValueError
        If an entry is not finite or is negative, or the entries do not sum to
        one.
    """
    if not (torch.isfinite(preference).all() and (preference >= 0).all()):
        raise ValueError("Each bracketing needs a finite, nonnegative probability.")
    if not torch.isclose(preference.sum(), preference.new_tensor(1.0)):
        raise ValueError("The bracketing probabilities must sum to one.")
    return preference


def drawn_recording(run: ProgramRun) -> torch.Tensor:
    """Return the recording that a run of ``simulate_response`` drew.

    Parameters
    ----------
    run : ProgramRun
        A run of ``simulate_response``.

    Returns
    -------
    torch.Tensor
        The drawn recording, one row per trial.

    Raises
    ------
    TypeError
        If the run's value is not a tensor.
    """
    if not isinstance(run.value, torch.Tensor):
        raise TypeError(f"simulate_response returned {type(run.value).__name__}, not a tensor.")
    return run.value


def main() -> None:
    torch.set_num_threads(1)
    client = Path(__file__).resolve().parents[1]
    module = load_example(client / "src" / "examples" / "parse_timecourse.qvr.md")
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
            sites={"preference": simplex_preference(probabilities(log_odds)), "weights": weights},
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
        simulated = drawn_recording(sample_program(
            module,
            "simulate_response",
            data={**covariates, "preference": simplex_preference(estimate), "weights": weights},
            distributions=distributions,
        ))
        assert simulated.shape == recording.shape
        assert torch.isfinite(simulated).all()

    reversed_sentence = ("them", "saw", "we")
    refusals = (
        lambda: run_program(
            module,
            "parse_response",
            data={**data, "sentence": reversed_sentence},
            sites={"preference": probabilities(log_odds), "weights": weights},
            distributions=distributions,
        ),
        lambda: sample_program(
            module,
            "simulate_response",
            data={**covariates, "sentence": reversed_sentence, "preference": estimate, "weights": weights},
            distributions=distributions,
        ),
    )
    for attempt in refusals:
        try:
            attempt()
        except EvaluationError as error:
            if "without positive goal mass" not in str(error):
                raise
            continue
        raise AssertionError("A sentence with no proof of the goal must be refused.")

    # A log odds of 800 or -800 puts the float64 logistic preference on a vertex
    # of the simplex, where the law is that of one bracketing.
    for vertex_odds, vertex in ((800.0, [1.0, 0.0]), (-800.0, [0.0, 1.0])):
        at_vertex = anchors.new_tensor(vertex_odds)
        preference = probabilities(at_vertex)
        assert torch.equal(preference, anchors.new_tensor(vertex))
        with torch.no_grad():
            torch.testing.assert_close(
                score(at_vertex, weights).log_joint, reference(at_vertex, weights)
            )
            drawn = drawn_recording(sample_program(
                module,
                "simulate_response",
                data={**covariates, "preference": simplex_preference(preference), "weights": weights},
                distributions=distributions,
            ))
        assert drawn.shape == recording.shape
        assert torch.isfinite(drawn).all()

    print(f"Fitted attachment and completion weights: {weights.detach().tolist()}")
    print(
        f"Fitted early and late parse probabilities: {probabilities(log_odds).detach().tolist()}"
    )
    print(f"Predicted recording shape: {tuple(simulated.shape)}")


if __name__ == "__main__":
    main()
