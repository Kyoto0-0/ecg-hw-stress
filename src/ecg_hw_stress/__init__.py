"""ecg-hw-stress: physically accurate 12-lead ECG hardware faults and reversals."""

from .hardware import (
    adc_quantize,
    aha_diagnostic_filter,
    bandpass_filter,
    baseline_wander,
    bedside_monitor_filter,
    downsample_reconstruct,
    edge_ai_filter,
    mains_hum,
)
from .presets import BENCHMARK_SUITE, apply_fault
from .reversals import (
    LEAD_NAMES,
    PRECORDIAL_LEADS,
    swap_la_ll,
    swap_la_ra,
    swap_precordial,
    swap_ra_ll,
)

__version__ = "0.1.1"

__all__ = [
    "__version__",
    "LEAD_NAMES",
    "PRECORDIAL_LEADS",
    "swap_la_ra",
    "swap_la_ll",
    "swap_ra_ll",
    "swap_precordial",
    "bandpass_filter",
    "aha_diagnostic_filter",
    "bedside_monitor_filter",
    "edge_ai_filter",
    "downsample_reconstruct",
    "adc_quantize",
    "mains_hum",
    "baseline_wander",
    "BENCHMARK_SUITE",
    "apply_fault",
]
