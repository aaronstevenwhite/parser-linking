---
title: "The fMRI pool"
description: "Fits of parser measures to regional BOLD series, in which the response to a word extends over many seconds."
---

## fMRI pool

In a regional BOLD series, the response to a word extends over many seconds. The comparisons of the [neural guide](../neural.qvr.md) are repeated here for such a series, at two sphere radii. The partitions are those of [Held-out units](../neural.qvr.md#held-out-units), and the response is calibrated as in (1) of [Calibration and score](../neural.qvr.md#calibration-and-score).

The regional archive contains 362 retained BOLD frames for each of six regions at each of two sphere radii, 6 mm and 10 mm. The primary analysis uses the 10 mm left anterior temporal lobe (LATL) series, and the comparison across regions and radii uses the same listener assignments for every fit.

The same chapter serves to estimate the group effects and to predict new listeners' recordings. Subject 33 has constant series at both radii, leaving 27 listeners in each comparison. The first 20 retained volumes in each series calibrate the remaining 342. The loop below imports, scores, and fits the pool at each radius.

```sh
for radius in 10 6; do
  pool="work/recordings/fmri-${radius}mm"
  python -m examples.recordings.benchmarks.shared.import_recordings fmri "$pool" \
    --cache work/recordings/cache --subject all --all-rois --roi-radius "$radius" || exit
  python -m examples.recordings.benchmarks.shared.trf_features "$pool" \
    --checkpoint "$CHECKPOINT" --lexicon "$LEXICON" || exit
  python -m examples.recordings.benchmarks.shared.word_surprisal "$pool" || exit
  python -m examples.recordings.benchmarks.neural.fit_fmri_pool "$pool" \
    --all-regions --roi-radius "$radius" --assessment --require-full \
    --output "work/recordings/fmri-${radius}mm-assessment.json" || exit
done
```

The [fMRI fitter](../../../benchmarks/neural/fit_fmri_pool.py) builds one design column per predictor with the [fitted kernel](neural_models.qvr.md#the-vascular-model-for-fmri) $h$ and its running integral $H$. The kernel is the first-order response of the hemodynamic model of [Friston et al. (2000)](https://doi.org/10.1006/nimg.2000.0630), which couples a flow-inducing signal to the balloon model of [Buxton et al. (1998)](https://doi.org/10.1002/mrm.1910390602). The fitter stops with an error if the vascular model refuses the kernel.

Let word $w$ have amplitude $a_w$ on a predictor and offset $\tau^{\mathrm{off}}_w$, and let a held predictor span the interval from $\tau^{\mathrm s}_w$ to $\tau^{\mathrm e}_w$. For a volume at time $t$, an offset-anchored predictor contributes $\sum_w a_w\,h(t-\tau^{\mathrm{off}}_w)$, and a held predictor contributes $\sum_w a_w\,[H(t-\tau^{\mathrm s}_w)-H(t-\tau^{\mathrm e}_w)]$. The columns are standardized over the $n$ training volumes.

The fitter first fits the ridge mean and estimates one lag-one coefficient $\phi$ from consecutive training residuals within listeners. It then applies the stationary whitening transform $W_\phi$ to the response and design and refits the ridge mean, leaving the intercept unpenalized. Writing $\check X=W_\phi X$ and $\check y=W_\phi\tilde y$, the refit solves

$$
\hat\beta=\big(\check X^\top\check X+n\,\operatorname{diag}(\lambda_j)\big)^{-1}\check X^\top\check y. \tag{9}
$$

The first residual for each listener is multiplied by $\sqrt{1-\phi^2}$, and subsequent innovations subtract $\phi$ times the preceding residual. The Gaussian score uses the training root-mean-square innovation and adds the stationary Jacobian $\tfrac12\log(1-\phi^2)$ once per listener. Development selects the penalties from six powers of ten between 0.0001 and 10. The score averages over volumes within each held-out listener and then across listeners.

The primary 10 mm LATL fit uses 7,524 observations across 22 listeners, and the assessment contains 1,710 volumes across five other listeners. The table below gives the held-out mean log density per standardized volume for five models, which share the first-order balloon response.

| Model | Held-out mean log density |
| --- | ---: |
| Word covariates and parser search controls | −1.41465 |
| Baseline plus Merge and Move | −1.41468 |
| Baseline plus the full parser-state panel | −1.41467 |
| Lexical baseline with GPT-2 surprisal | −1.41457 |
| Lexical baseline plus the full parser-state panel | −1.41464 |

The scores are for five new listeners to the chapter on which the models were fitted, and they do not bear on other texts.

The same model is evaluated at both radii for every region in the release. The table below gives the change in held-out log density after adding the full parser-state panel, in nats per standardized volume. For each radius, the lexical comparator adds GPT-2 surprisal to the word covariates and search controls.

| Region | 10 mm, word controls | 10 mm, lexical controls | 6 mm, word controls | 6 mm, lexical controls |
| --- | ---: | ---: | ---: | ---: |
| LATL | −0.000020 | −0.000077 | +0.000153 | −0.000016 |
| RATL | −0.000426 | −0.000661 | −0.000044 | −0.000269 |
| LPTL | +0.000110 | +0.000009 | −0.000250 | −0.000343 |
| LIPL | +0.000003 | +0.000003 | +0.000003 | +0.000010 |
| LPreM | −0.000433 | −0.000675 | −0.001976 | −0.003077 |
| LIFG | −0.000100 | −0.000101 | −0.000236 | −0.000236 |

In LATL and the left posterior temporal lobe (LPTL), the sign of the change in this output depends on the radius, which a report of one radius alone would omit. With 24 comparisons and five listeners, the sign in any one cell is not interpretable.

## References

- Buxton, R. B., Wong, E. C., & Frank, L. R. (1998). Dynamics of blood flow and oxygenation changes during brain activation: The balloon model. *Magnetic Resonance in Medicine*, 39(6), 855–864. [doi:10.1002/mrm.1910390602](https://doi.org/10.1002/mrm.1910390602)
- Friston, K. J., Mechelli, A., Turner, R., & Price, C. J. (2000). Nonlinear responses in fMRI: The balloon model, Volterra kernels, and other hemodynamics. *NeuroImage*, 12(4), 466–477. [doi:10.1006/nimg.2000.0630](https://doi.org/10.1006/nimg.2000.0630)
