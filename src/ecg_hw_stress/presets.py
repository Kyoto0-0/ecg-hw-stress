"""Named benchmark suite and dispatch helper for ``ecg-hw-stress``."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from .hardware import (
    adc_quantize,
    baseline_wander,
    bedside_monitor_filter,
    downsample_reconstruct,
    edge_ai_filter,
    mains_hum,
)
from .reversals import (
    _validate_ecg,
    swap_la_ll,
    swap_la_ra,
    swap_precordial,
    swap_ra_ll,
)

FaultCallable = Callable[..., np.ndarray]


def _clean(x: np.ndarray, seed: int = 0) -> np.ndarray:
    del seed
    return _validate_ecg(x).copy()


BENCHMARK_SUITE: dict[str, FaultCallable] = {
    "clean": _clean,
    "swap_la_ra": lambda x, seed=0: swap_la_ra(x),
    "swap_la_ll": lambda x, seed=0: swap_la_ll(x),
    "swap_ra_ll": lambda x, seed=0: swap_ra_ll(x),
    "swap_v1_v2": lambda x, seed=0: swap_precordial(x, "V1", "V2"),
    "filter_monitor_causal_0p5_40": lambda x, seed=0: bedside_monitor_filter(
        x, fs=500, zero_phase=False
    ),
    "filter_monitor_zerophase_0p5_40": lambda x, seed=0: bedside_monitor_filter(
        x, fs=500, zero_phase=True
    ),
    "filter_edge_causal_0p5_50": lambda x, seed=0: edge_ai_filter(
        x, fs=500, zero_phase=False
    ),
    "filter_edge_zerophase_0p5_50": lambda x, seed=0: edge_ai_filter(
        x, fs=500, zero_phase=True
    ),
    "downsample_100hz": lambda x, seed=0: downsample_reconstruct(
        x, orig_fs=500, target_fs=100
    ),
    "downsample_50hz": lambda x, seed=0: downsample_reconstruct(
        x, orig_fs=500, target_fs=50
    ),
    "adc_8bit": lambda x, seed=0: adc_quantize(x, bits=8, clip_mv=5.0),
    "adc_6bit": lambda x, seed=0: adc_quantize(x, bits=6, clip_mv=5.0),
    "mains_50hz_10db": lambda x, seed=0: mains_hum(
        x, fs=500, freq=50.0, snr_db=10.0, seed=seed
    ),
    "mains_50hz_0db": lambda x, seed=0: mains_hum(
        x, fs=500, freq=50.0, snr_db=0.0, seed=seed
    ),
    "mains_50hz_neg5db": lambda x, seed=0: mains_hum(
        x, fs=500, freq=50.0, snr_db=-5.0, seed=seed
    ),
    "baseline_wander_5db": lambda x, seed=0: baseline_wander(
        x, fs=500, snr_db=5.0, seed=seed
    ),
    "baseline_wander_0db": lambda x, seed=0: baseline_wander(
        x, fs=500, snr_db=0.0, seed=seed
    ),
    "baseline_wander_neg5db": lambda x, seed=0: baseline_wander(
        x, fs=500, snr_db=-5.0, seed=seed
    ),
}


def apply_fault(x: np.ndarray, fault_name: str, seed: int = 0) -> np.ndarray:
    """Apply a named benchmark fault from :data:`BENCHMARK_SUITE`.

    Raises
    ------
    KeyError
        If ``fault_name`` is not present in :data:`BENCHMARK_SUITE`.
    """
    if fault_name not in BENCHMARK_SUITE:
        available = ", ".join(BENCHMARK_SUITE.keys())
        raise KeyError(
            f"Unknown fault {fault_name!r}. Available faults: {available}."
        )
    return BENCHMARK_SUITE[fault_name](x, seed=seed)


__all__ = ["BENCHMARK_SUITE", "apply_fault"]
