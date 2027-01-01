---
title: "Fitting three synthetic trials"
description: "Check the density of the timecourse model at a starting point and at both vertices of the simplex, and recover planted coefficients from three trials built by hand."
---

The density that a program computes is not established by the type checker, so the [timecourse model](parse_timecourse.qvr.md) needs a check against its stated form and a fit whose answer is known in advance. A data set built by hand and a Python driver provide both. Equation numbers up to (10) refer to the timecourse module.

## The data and the checks

The [Python driver](../../benchmarks/fit_parse_timecourse.py) loads the timecourse module, builds a small data set by hand, and fits (10). The onsets are $s = (0.2, 0.9)$ and the acquisition times are $t = (0.2, 0.55, 1.05, 1.45)$, so that by (6)

$$
B = \begin{pmatrix} 0 & 1.3 & 0.3 & 0 \\ 0 & 0 & 0.6 & 0.9 \end{pmatrix}. \tag{11}
$$

The planted coefficients are $\beta^\ast = (1.2, 0.7)$, for which (7) gives $\mu_E(\beta^\ast) = (0, 1.56, 0.78, 0.63)$ and $\mu_L(\beta^\ast) = (0, 0, 1.14, 1.71)$. The recording has $R = 3$ trials: the first two are $\mu_E(\beta^\ast)$ and the third is $\mu_L(\beta^\ast)$. No noise is added to them. The noise factor $\Lambda = 0.08 I_4$ enters only the likelihood, and no value of $\theta$ is planted, since the driver fixes which bracketing produced each trial.

The driver passes every preference that it gives to a program through `simplex_preference`, which raises an error for an entry that is negative or not finite and for entries that do not sum to one, and which accepts a vertex of the simplex. It uses the trials in five steps.

1. At the starting point, the driver computes (10) through the program and again directly in PyTorch from (7), (9), and the prior on $\beta$, and it requires the two values and their gradients to agree and neither gradient of the program's density to vanish. The direct calculation omits $\log p(\theta)$, which is zero under the uniform prior.

2. The driver fits the parameters. It writes $\theta = (\sigma(\ell), \sigma(-\ell))$ for an unconstrained log odds $\ell$, with $\sigma$ the [logistic function](https://en.wikipedia.org/wiki/Logistic_function), starts from $\ell = -0.3$ and $\beta = (0.55, 0.45)$, and maximizes (10) with [L-BFGS](https://en.wikipedia.org/wiki/Limited-memory_BFGS) ([Liu & Nocedal, 1989](https://doi.org/10.1007/BF01589116)) for at most 35 iterations under a strong [Wolfe](https://en.wikipedia.org/wiki/Wolfe_conditions) line search.

   The result is a [posterior mode](https://en.wikipedia.org/wiki/Maximum_a_posteriori_estimation) in $(\theta, \beta)$: the density (10) is evaluated at $\theta(\ell)$ with no Jacobian term, so maximizing over $\ell$ maximizes it over the interior of the simplex. In 64-bit arithmetic the pair $(\sigma(\ell), \sigma(-\ell))$ can nevertheless reach a vertex, since the smaller entry underflows to 0 once $|\ell|$ exceeds about 745, and the larger entry is exactly 1 from about 37.

   The driver requires the fitted coefficients to lie within 0.005 of $\beta^\ast$ and the fitted probabilities to lie within 0.005 of $(2/3, 1/3)$. The second target follows from the data: the two component means differ by much more than the noise scale, each trial is thus attributed almost entirely to one bracketing, and the mode of $\theta$ under a uniform prior is then close to the proportion of trials of each kind.

3. The driver checks that the forecast returned by `parse_response` equals $\hat{y}$ computed from the fitted parameters. It then sets the random seed to 12, draws one recording from `simulate_response` at those parameters, and requires the draw to have the shape of the data (three trials by four acquisitions) and finite entries.

4. For the reversed sentence *them saw we*, which has no proof of the goal, the driver requires both `parse_response` and `simulate_response` to raise the evaluation error by which the deduction reports that the goal has no positive mass.

5. At $\ell = 800$ and $\ell = -800$, the driver requires the logistic preference to equal $(1, 0)$ and $(0, 1)$ exactly, the log joint density of `parse_response` there to agree with the direct calculation, and a draw from `simulate_response` at that preference to have the shape of the data and finite entries.

The noiseless trials check that the density QVR computes agrees with (10) at the starting point and at the two vertices, and that its mode lies where (7) and (9) place it. The fitted values are output of this constructed example and describe no recorded response. They do not assess the estimator under noise comparable to the separation of the two bracketings, which requires a separate experiment. The `simulate_response` program draws recordings for such an experiment.

The examples project locks the packages used to evaluate the programs. The check [`test_example_drivers.py`](../../checks/test_example_drivers.py), in the `checks/` directory of this client, runs the same driver, and it tests `simplex_preference` separately on both vertices, on entries that sum to 1.1, and on negative, infinite, and NaN entries.

With Quivers and its `layers` extra installed at the version that the [workspace README](../../../../README.md#getting-started) gives, run the driver from the repository root with the following commands.

```sh
qvr lock --package examples/examples
python -m examples.examples.benchmarks.fit_parse_timecourse
```

## References

- Liu, D. C., & Nocedal, J. (1989). On the limited memory BFGS method for large scale optimization. *Mathematical Programming*, 45(1–3), 503–528. [doi:10.1007/BF01589116](https://doi.org/10.1007/BF01589116)
