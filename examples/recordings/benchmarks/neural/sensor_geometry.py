"""Construct the spherical forward operators used in the neural example."""

import numpy as np
from scipy.linalg import helmert


def average_reference(channels: int) -> np.ndarray:
    return np.eye(channels) - np.full((channels, channels), 1.0 / channels)


def average_reference_basis(channels: int) -> np.ndarray:
    """Return orthonormal columns spanning the average-reference range."""
    if channels < 2:
        raise ValueError("The average-reference range needs at least two electrodes.")
    return helmert(channels, full=False).T


def source_grid():
    import mne

    return mne.setup_volume_source_space(
        subject=None,
        pos=30.0,
        sphere=(0.0, 0.0, 0.04, 0.075),
        sphere_units="m",
        exclude=15.0,
        verbose="ERROR",
    )


def eeg_info(signal, rate):
    import mne
    from mne.channels import transform_to_head

    geometry = signal.geometry
    fiducials = geometry["head_fiducials_m"]
    montage = mne.channels.make_dig_montage(
        ch_pos={
            name: geometry["electrode_positions_m"][name] for name in signal.channels
        },
        nasion=fiducials["NAS"],
        lpa=fiducials["LPA"],
        rpa=fiducials["RPA"],
        coord_frame="unknown",
    )
    info = mne.create_info(list(signal.channels), rate, "eeg")
    info.set_montage(transform_to_head(montage), on_missing="raise", verbose="ERROR")
    return info


def meg_info(signal, rate):
    import mne
    from mne._fiff.constants import FIFF
    from mne.transforms import Transform

    geometry = signal.geometry
    if geometry["device_to_head"] is None:
        raise ValueError(
            "The MEG forward model needs the verified device-to-head transform."
        )
    info = mne.create_info(list(signal.channels), rate, "mag")
    with info._unlock():
        info["dev_head_t"] = Transform("meg", "head", geometry["device_to_head"])
        for channel in info["chs"]:
            name = channel["ch_name"]
            channel["coord_frame"] = FIFF.FIFFV_COORD_DEVICE
            channel["loc"] = np.asarray(geometry["coil_loc"][name], dtype=float)
            channel["coil_type"] = geometry["coil_type_fiff"][name]
    return info


def lead_field(signal, grid, modality, rate):
    import mne

    eeg = modality == "eeg"
    info = eeg_info(signal, rate) if eeg else meg_info(signal, rate)
    sphere = mne.make_sphere_model(
        r0=(0.0, 0.0, 0.04), head_radius=0.09 if eeg else None, verbose="ERROR"
    )
    model = mne.make_forward_solution(
        info,
        trans=None,
        src=grid,
        bem=sphere,
        eeg=eeg,
        meg=not eeg,
        n_jobs=1,
        verbose="ERROR",
    )
    if model["sol"]["row_names"] != list(signal.channels):
        raise ValueError(
            "The lead field rows must be in the recording's channel order."
        )
    return model["sol"]["data"]
