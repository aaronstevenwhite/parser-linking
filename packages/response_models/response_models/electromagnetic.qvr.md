# Currents and electromagnetic measurements

A current assigned to a source contributes to every channel that is sensitive to that source. The lead field gives the signed contribution to each channel from one unit of current at each source. An EEG reference then forms differences among electrode potentials. A MEG lead field already specifies the coil response, including any differences between coils in a gradiometer.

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

A linking hypothesis can make a source less responsive after recent activity. In this version, each row of `history` weights the absolute drives from earlier events. The caller sets entries for concurrent and future events to zero. The gain parameter determines how much the weighted past attenuates the current response, independently for each source.

```qvr
export define recovery[Event : Nat, Source : Nat](
    amplitude : Real[Fin Event, Fin Source], drive : Real[Fin Event, Fin Source],
    history : Real[Fin Event, Fin Event], gain : Real,
) : Real[Fin Event, Fin Source] !{} =
    let past = matmul(history, abs(drive))
    return amplitude / (1.0 + gain * past)
```

## Tests

Two currents give the raw sensor values three and five. With the specified EEG reference, both electrodes measure a difference from the across-electrode mean, giving −1 and 1. The same field without that reference gives three and five. A separate fixture checks the response to a second event with one earlier drive of magnitude two.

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
