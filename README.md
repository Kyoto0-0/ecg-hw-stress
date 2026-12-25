# ecg-hw-stress

A lightweight, pure NumPy/SciPy Python package for simulating physically accurate
12-lead clinic ECG hardware faults and Einthoven electrode reversals on standard
`(12, T)` arrays in PTB-XL lead order:

`[I, II, III, aVR, aVL, aVF, V1, V2, V3, V4, V5, V6]` at `fs=500 Hz` (millivolts).

## Installation

```bash
pip install -e .
```

To include test dependencies:

```bash
pip install -e ".[dev]"
pytest -v
```

## Quickstart (5 lines)

```python
import numpy as np
from ecg_hw_stress import BENCHMARK_SUITE, apply_fault

ecg = np.random.default_rng(0).standard_normal((12, 5000), dtype=np.float32) * 0.2
faulted = apply_fault(ecg, "swap_la_ra", seed=0)
results = {name: apply_fault(ecg, name, seed=0) for name in BENCHMARK_SUITE}
```

## Modules

### `reversals.py` — Exact Einthoven linear-algebra transforms

Derived directly from limb electrode potentials `(\phi_RA, \phi_LA, \phi_LL)` and
Wilson's Central Terminal `WCT = (\phi_RA + \phi_LA + \phi_LL) / 3` (which is
symmetric under all limb permutations, leaving `V1..V6` unchanged):

| Function | Transform |
| --- | --- |
| `swap_la_ra(x)` | `I -> -I`, `II <-> III`, `aVR <-> aVL`, `aVF` & `V1..V6` unchanged |
| `swap_la_ll(x)` | `I <-> II`, `III -> -III`, `aVL <-> aVF`, `aVR` & `V1..V6` unchanged |
| `swap_ra_ll(x)` | `I -> -III`, `II -> -II`, `III -> -I`, `aVR <-> aVF`, `aVL` & `V1..V6` unchanged |
| `swap_precordial(x, lead_a="V1", lead_b="V2")` | Swaps any two precordial leads (`V1..V6`) |

### `hardware.py` — Clinic hardware, filter, and noise faults

- `bandpass_filter(x, fs=500, lowcut=0.5, highcut=40.0, order=2, zero_phase=False)` — Butterworth SOS filter supporting causal (`sosfilt`) and zero-phase (`sosfiltfilt`) modes
- Named filter helpers: `aha_diagnostic_filter` (0.05–150 Hz), `bedside_monitor_filter` (0.5–40 Hz), `edge_ai_filter` (0.5–50 Hz)
- `downsample_reconstruct(x, orig_fs=500, target_fs=100)` — anti-aliased polyphase resampling down and back, preserving exact length `T`
- `adc_quantize(x, bits=8, clip_mv=5.0)` — symmetric rail clipping at `±clip_mv` with uniform `2**bits` quantization
- `mains_hum(x, fs=500, freq=50.0, snr_db=10.0, seed=0)` — 50 Hz / 60 Hz powerline hum calibrated to exact per-lead SNR (dB)
- `baseline_wander(x, fs=500, snr_db=5.0, seed=0)` — multi-sinusoid respiratory drift (0.15–0.35 Hz) calibrated to exact per-lead SNR (dB)

### `presets.py` — `BENCHMARK_SUITE` (19 entries)

Covers `clean`, `swap_la_ra`, `swap_la_ll`, `swap_ra_ll`, `swap_v1_v2`,
causal & zero-phase `0.5–40 Hz` monitor and `0.5–50 Hz` edge-AI filters,
`100 Hz` & `50 Hz` downsampling, `8-bit` & `6-bit` ADC quantization,
`50 Hz` mains hum (`10 / 0 / -5 dB`), and baseline wander (`5 / 0 / -5 dB`).
