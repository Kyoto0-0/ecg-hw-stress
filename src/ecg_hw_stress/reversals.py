"""Physically exact 12-lead ECG electrode-reversal transforms.

All functions operate on standard ``(12, T)`` NumPy arrays in PTB-XL lead order:
    ``[I, II, III, aVR, aVL, aVF, V1, V2, V3, V4, V5, V6]``

Derivation from limb potentials
-------------------------------
Let ``phi_RA``, ``phi_LA``, and ``phi_LL`` denote the instantaneous electric
potentials measured at the right arm (RA), left arm (LA), and left leg (LL)
electrodes, respectively, and let ``phi_Vk`` denote the potential at each
precordial chest electrode (``k = 1..6``).

The three bipolar Einthoven limb leads are::

    I   = phi_LA - phi_RA
    II  = phi_LL - phi_RA
    III = phi_LL - phi_LA

satisfying Einthoven's law: ``II = I + III``.

The three augmented unipolar Goldberger limb leads are::

    aVR = phi_RA - (phi_LA + phi_LL) / 2
    aVL = phi_LA - (phi_RA + phi_LL) / 2
    aVF = phi_LL - (phi_RA + phi_LA) / 2

satisfying Goldberger's law: ``aVR + aVL + aVF = 0``.

Wilson's Central Terminal (WCT) is the symmetric average of the three limb
potentials::

    WCT = (phi_RA + phi_LA + phi_LL) / 3

and each precordial lead is referenced to WCT::

    V_k = phi_Vk - WCT   (k = 1..6)

Because ``WCT`` is invariant under every permutation of ``(phi_RA, phi_LA, phi_LL)``,
all six precordial leads ``V1..V6`` remain unchanged under any limb-electrode swap.

1. LA-RA swap (``phi_LA' = phi_RA``, ``phi_RA' = phi_LA``, ``phi_LL' = phi_LL``)::

       I'   = phi_LA' - phi_RA' = phi_RA - phi_LA = -I
       II'  = phi_LL' - phi_RA' = phi_LL - phi_LA =  III
       III' = phi_LL' - phi_LA' = phi_LL - phi_RA =  II
       aVR' = phi_RA' - (phi_LA' + phi_LL') / 2 = phi_LA - (phi_RA + phi_LL) / 2 = aVL
       aVL' = phi_LA' - (phi_RA' + phi_LL') / 2 = phi_RA - (phi_LA + phi_LL) / 2 = aVR
       aVF' = phi_LL' - (phi_RA' + phi_LA') / 2 = phi_LL - (phi_LA + phi_RA) / 2 = aVF
       V_k' = phi_Vk  - WCT' = V_k

2. LA-LL swap (``phi_LA' = phi_LL``, ``phi_LL' = phi_LA``, ``phi_RA' = phi_RA``)::

       I'   = phi_LA' - phi_RA' = phi_LL - phi_RA =  II
       II'  = phi_LL' - phi_RA' = phi_LA - phi_RA =  I
       III' = phi_LL' - phi_LA' = phi_LA - phi_LL = -III
       aVR' = phi_RA' - (phi_LA' + phi_LL') / 2 = phi_RA - (phi_LL + phi_LA) / 2 = aVR
       aVL' = phi_LA' - (phi_RA' + phi_LL') / 2 = phi_LL - (phi_RA + phi_LA) / 2 = aVF
       aVF' = phi_LL' - (phi_RA' + phi_LA') / 2 = phi_LA - (phi_RA + phi_LL) / 2 = aVL
       V_k' = phi_Vk  - WCT' = V_k

3. RA-LL swap (``phi_RA' = phi_LL``, ``phi_LL' = phi_RA``, ``phi_LA' = phi_LA``)::

       I'   = phi_LA' - phi_RA' = phi_LA - phi_LL = -III
       II'  = phi_LL' - phi_RA' = phi_RA - phi_LL = -II
       III' = phi_LL' - phi_LA' = phi_RA - phi_LA = -I
       aVR' = phi_RA' - (phi_LA' + phi_LL') / 2 = phi_LL - (phi_LA + phi_RA) / 2 = aVF
       aVL' = phi_LA' - (phi_RA' + phi_LL') / 2 = phi_LA - (phi_LL + phi_RA) / 2 = aVL
       aVF' = phi_LL' - (phi_RA' + phi_LA') / 2 = phi_RA - (phi_LL + phi_LA) / 2 = aVR
       V_k' = phi_Vk  - WCT' = V_k

Every pairwise limb swap is an involution: applying it twice yields the exact
original 12-lead ECG.
"""

from __future__ import annotations

import numpy as np

LEAD_NAMES: tuple[str, ...] = (
    "I",
    "II",
    "III",
    "aVR",
    "aVL",
    "aVF",
    "V1",
    "V2",
    "V3",
    "V4",
    "V5",
    "V6",
)
PRECORDIAL_LEADS: tuple[str, ...] = ("V1", "V2", "V3", "V4", "V5", "V6")
_PRECORDIAL_INDEX: dict[str, int] = {
    "V1": 6,
    "V2": 7,
    "V3": 8,
    "V4": 9,
    "V5": 10,
    "V6": 11,
}


def _validate_ecg(x: np.ndarray) -> np.ndarray:
    """Validate that ``x`` is a non-empty 2D ``(12, T)`` array."""
    arr = np.asarray(x)
    if arr.ndim != 2 or arr.shape[0] != 12 or arr.shape[1] == 0:
        raise ValueError(
            f"Expected ECG array of shape (12, T) with T > 0, got shape {arr.shape}."
        )
    return arr


def swap_la_ra(x: np.ndarray) -> np.ndarray:
    """Simulate a left-arm / right-arm (LA-RA) electrode reversal.

    Exact Einthoven transform:
        I -> -I, II <-> III, aVR <-> aVL, aVF unchanged, V1..V6 unchanged.
    """
    arr = _validate_ecg(x)
    out = arr.copy()
    out[0] = -arr[0]  # I'   = -I
    out[1] = arr[2]   # II'  = III
    out[2] = arr[1]   # III' = II
    out[3] = arr[4]   # aVR' = aVL
    out[4] = arr[3]   # aVL' = aVR
    # out[5] (aVF) and out[6:] (V1..V6) unchanged
    return out


def swap_la_ll(x: np.ndarray) -> np.ndarray:
    """Simulate a left-arm / left-leg (LA-LL) electrode reversal.

    Exact Einthoven transform:
        I <-> II, III -> -III, aVL <-> aVF, aVR unchanged, V1..V6 unchanged.
    """
    arr = _validate_ecg(x)
    out = arr.copy()
    out[0] = arr[1]   # I'   = II
    out[1] = arr[0]   # II'  = I
    out[2] = -arr[2]  # III' = -III
    # out[3] (aVR) unchanged
    out[4] = arr[5]   # aVL' = aVF
    out[5] = arr[4]   # aVF' = aVL
    # out[6:] (V1..V6) unchanged
    return out


def swap_ra_ll(x: np.ndarray) -> np.ndarray:
    """Simulate a right-arm / left-leg (RA-LL) electrode reversal.

    Exact Einthoven transform:
        I -> -III, II -> -II, III -> -I, aVR <-> aVF, aVL unchanged, V1..V6 unchanged.
    """
    arr = _validate_ecg(x)
    out = arr.copy()
    out[0] = -arr[2]  # I'   = -III
    out[1] = -arr[1]  # II'  = -II
    out[2] = -arr[0]  # III' = -I
    out[3] = arr[5]   # aVR' = aVF
    # out[4] (aVL) unchanged
    out[5] = arr[3]   # aVF' = aVR
    # out[6:] (V1..V6) unchanged
    return out


def swap_precordial(
    x: np.ndarray, lead_a: str = "V1", lead_b: str = "V2"
) -> np.ndarray:
    """Swap any two precordial chest leads (``V1``..``V6``)."""
    arr = _validate_ecg(x)
    if lead_a not in _PRECORDIAL_INDEX:
        raise ValueError(
            f"Invalid precordial lead {lead_a!r}; expected one of {PRECORDIAL_LEADS}."
        )
    if lead_b not in _PRECORDIAL_INDEX:
        raise ValueError(
            f"Invalid precordial lead {lead_b!r}; expected one of {PRECORDIAL_LEADS}."
        )
    idx_a = _PRECORDIAL_INDEX[lead_a]
    idx_b = _PRECORDIAL_INDEX[lead_b]
    out = arr.copy()
    out[idx_a] = arr[idx_b]
    out[idx_b] = arr[idx_a]
    return out


__all__ = [
    "LEAD_NAMES",
    "PRECORDIAL_LEADS",
    "swap_la_ra",
    "swap_la_ll",
    "swap_ra_ll",
    "swap_precordial",
]
