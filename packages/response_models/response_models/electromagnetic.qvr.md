# Currents and electromagnetic measurements

[Electroencephalography](https://en.wikipedia.org/wiki/Electroencephalography) (EEG) and [magnetoencephalography](https://en.wikipedia.org/wiki/Magnetoencephalography) (MEG) record, outside the head, the fields produced by currents inside it. A linking hypothesis that assigns a parser measure to a cortical source must thus say what each sensor would record if that source were active. This is the *forward problem*, and at the frequencies of neural activity its solution is linear in the currents ([Hämäläinen et al., 1993](https://doi.org/10.1103/RevModPhys.65.413); [Baillet et al., 2001](https://doi.org/10.1109/79.962275)): every sensor records a weighted sum of the source currents, with weights fixed by the geometry and conductivity of the head and the position of the sensor.

This module provides the forward model for both modalities. We define (i) the *forward operator*, a lead field together with, for EEG, a reference; (ii) the prediction of a channel series from a current series; and (iii) a *recovery* operation, which attenuates a source's response to an event as a function of the drive it received from earlier events. The first two are standard, while the third is one linking hypothesis among many, which we flag as such below.

## The forward operator

Let $j_t \in \mathbb{R}^{S}$ be the currents at $S$ sources at time $t$ and $y_t \in \mathbb{R}^{C}$ the values at $C$ channels. The *lead field* is the matrix $L \in \mathbb{R}^{C \times S}$ whose entry $L_{cs}$ is the value at channel $c$ produced by a unit current at source $s$, and the forward model is

$$y_t = L \, j_t + \varepsilon_t, \tag{1}$$

with $\varepsilon_t$ the measurement noise. The module computes the noiseless part of (1), and the noise enters through the [likelihood](likelihood.qvr.md#gaussian-series) that scores a recording against the prediction.

The two modalities differ in what a channel is. A magnetic channel records the flux through a coil or the difference in flux between the coils of a [gradiometer](https://en.wikipedia.org/wiki/Gradiometer), and a MEG lead field already contains that coil response. An electric potential, in contrast, is defined only up to an additive constant, and so an EEG channel records a difference between electrodes, and which difference depends on the *reference* chosen for the recording. We represent the reference as a matrix $R \in \mathbb{R}^{C \times C}$ applied after the lead field. For instance, the common average reference subtracts the mean over electrodes from each electrode and corresponds to the [centering matrix](https://en.wikipedia.org/wiki/Centering_matrix)

$$R = I - \frac{1}{C} \mathbf{1} \mathbf{1}^{\top}. \tag{2}$$

The code stores a whole series with one row per time point, as $J \in \mathbb{R}^{T \times S}$, and stores the field with one row per source, as $F = L^{\top} \in \mathbb{R}^{S \times C}$. `predict` then computes

$$\hat{Y} = J F R \quad \text{(EEG)}, \qquad \hat{Y} = J F \quad \text{(MEG)}, \tag{3}$$

whose row $t$ is $R^{\top} L \, j_t$ or $L \, j_t$. The reference in (3) multiplies on the right, and so column $c$ of $R$ holds the weights with which the raw electrode values enter channel $c$. For a symmetric reference such as (2) the distinction between $R$ and $R^{\top}$ disappears, and under (2) each row of $\hat{Y}$ sums to zero.

The type of an operator records its modality. `Forward[Source, Channel](EEG)` has the single constructor `Electrode`, which requires a reference, and `Forward[Source, Channel](MEG)` has the single constructor `Magnetic`, which takes none. A model thus cannot apply an EEG lead field without stating its reference, and the dimensions of the field, the reference, and the currents are checked when the model is built.

```qvr
export index Modality = EEG | MEG

export family Forward[Source : Nat, Channel : Nat](modality : Modality) : Type
    constructor Electrode : Real[Fin Source, Fin Channel] * Real[Fin Channel, Fin Channel] -> Forward[Source, Channel](EEG)
    constructor Magnetic : Real[Fin Source, Fin Channel] -> Forward[Source, Channel](MEG)

export define predict[Time : Nat, Source : Nat, Channel : Nat, modality : Modality](
    currents : Real[Fin Time, Fin Source], operator : Forward[Source, Channel](modality),
) : Real[Fin Time, Fin Channel] !{} =
    case operator
        Electrode(field, reference) =>
            return matmul(matmul(currents, field), reference)
        Magnetic(field) =>
            return matmul(currents, field)
```

## History-dependent amplitude

The forward model says where a response is observed but is silent about how large the response at the source is, and a linking hypothesis may make that size depend on what the source has done recently. A source that responded strongly to the preceding words might, for instance, respond less to the next one, as in [neural adaptation](https://en.wikipedia.org/wiki/Neural_adaptation).

`recovery` implements one such hypothesis. Let $a_{is}$ be the amplitude of the response of source $s$ to event $i$ in the absence of any history, $d_{js}$ the drive that source $s$ received from event $j$, and $H \in \mathbb{R}^{E \times E}$ a *history matrix* whose entry $H_{ij}$ weights the influence of event $j$ on event $i$. For a gain $g$, the attenuated amplitude is

$$a'_{is} = \frac{a_{is}}{1 + g \sum_{j} H_{ij} \, \lvert d_{js} \rvert}. \tag{4}$$

The weighted past in the denominator is computed separately for each source, and it uses the magnitude of each drive, and so positive and negative drives attenuate alike. When $g = 0$ or row $i$ of $H$ is zero, the amplitude is unchanged.

Three properties of (4) are the caller's responsibility. First, the code does not restrict $H$ to earlier events: the caller sets $H_{ij} = 0$ whenever event $j$ is concurrent with or later than event $i$, and a matrix that violates this lets the future attenuate the present. Second, the decay of influence with elapsed time is whatever the caller encodes in the nonzero entries of $H$. Third, the denominator is at least one only when $g \ge 0$ and $H$ has nonnegative entries; the code does not check either condition. Whether amplitudes in fact recover in this way is an empirical question that (4) allows a model to pose, by comparing a fit with $g$ free against a fit with $g = 0$.

```qvr
export define recovery[Event : Nat, Source : Nat](
    amplitude : Real[Fin Event, Fin Source], drive : Real[Fin Event, Fin Source],
    history : Real[Fin Event, Fin Event], gain : Real,
) : Real[Fin Event, Fin Source] !{} =
    let past = matmul(history, abs(drive))
    return amplitude / (1.0 + gain * past)
```

## Tests

In the first test, two sources carry currents 3 and 5 and the field is the identity, so the raw sensor values are 3 and 5. The reference is (2) with $C = 2$, which replaces each electrode with its difference from the mean of 4 and gives $-1$ and $1$. The same field as a magnetic operator gives 3 and 5. The second test applies (4) to two events at one source with $g = 0.5$. The first event has no history and keeps its amplitude of 1. The second has amplitude 3 and one earlier drive of $-2$ weighted by 0.5, so its weighted past is $0.5 \cdot 2 = 1$ and its amplitude becomes $3 / (1 + 0.5 \cdot 1) = 2$.

```qvr
define reference_example() : Bool !{} =
    let currents = [[3.0, 5.0]]
    let field = [[1.0, 0.0], [0.0, 1.0]]
    let reference = [[0.5, -0.5], [-0.5, 0.5]]
    let eeg <- predict[1, 2, 2, EEG](currents, Electrode(field, reference))
    let meg <- predict[1, 2, 2, MEG](currents, Magnetic(field))
    return eeg[0, 0] == -1.0 && eeg[0, 1] == 1.0 && meg[0, 0] == 3.0 && meg[0, 1] == 5.0

define recovery_example() : Bool !{} =
    let scaled <- recovery[2, 1]([[1.0], [3.0]], [[-2.0], [3.0]], [[0.0, 0.0], [0.5, 0.0]], 0.5)
    return scaled[0, 0] == 1.0 && scaled[1, 0] == 2.0

test "the EEG reference changes the electrode predictions" [numbers=float64] =
    expect reference_example()

test "attenuation is computed separately from the current drive" [numbers=float64] =
    expect recovery_example()
```

The remaining test checks (2) and (3) on three electrodes. Currents of 1 and 2 at two sources, with field rows $(1, 0, 2)$ and $(0, 1, 1)$, give raw electrode values $(1, 2, 4)$ with mean $7/3$. Under the average reference the prediction is $(-4/3, -1/3, 5/3)$, which sums to zero.

```qvr
define average_reference_example() : Bool !{} =
    let third = 1.0 / 3.0
    let reference = [[1.0 - third, 0.0 - third, 0.0 - third], [0.0 - third, 1.0 - third, 0.0 - third], [0.0 - third, 0.0 - third, 1.0 - third]]
    let eeg <- predict[1, 2, 3, EEG]([[1.0, 2.0]], Electrode([[1.0, 0.0, 2.0], [0.0, 1.0, 1.0]], reference))
    let values_ok = abs(eeg[0, 0] + 4.0 * third) < 1e-12 && abs(eeg[0, 1] + third) < 1e-12 && abs(eeg[0, 2] - 5.0 * third) < 1e-12
    return values_ok && abs(eeg[0, 0] + eeg[0, 1] + eeg[0, 2]) < 1e-12

test "average-referenced predictions sum to zero across electrodes" [numbers=float64] =
    expect average_reference_example()
```

The currents that `predict` consumes are typically the output of a [point or interval encoding](encoding.qvr.md) at each source, and [`project`](encoding.qvr.md#projection-to-channels) applies a mixing matrix to a single time point when no reference is involved. The [neural recording models](https://github.com/aaronstevenwhite/parser-linking/blob/main/examples/recordings/neural/neural_models.qvr.md) of this workspace build EEG and MEG predictions from these operators.

## References

- Baillet, S., Mosher, J. C., & Leahy, R. M. (2001). Electromagnetic brain mapping. *IEEE Signal Processing Magazine*, 18(6), 14–30. [doi:10.1109/79.962275](https://doi.org/10.1109/79.962275)
- Hämäläinen, M., Hari, R., Ilmoniemi, R. J., Knuutila, J., & Lounasmaa, O. V. (1993). Magnetoencephalography: Theory, instrumentation, and applications to noninvasive studies of the working human brain. *Reviews of Modern Physics*, 65(2), 413–497. [doi:10.1103/RevModPhys.65.413](https://doi.org/10.1103/RevModPhys.65.413)
