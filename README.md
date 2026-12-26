# ecg-hw-stress

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25637028.svg)](https://doi.org/10.5281/zenodo.25637028)

`ecg-hw-stress` benchmarks 12-lead ECG models across 19 physically grounded acquisition/hardware faults and exact Einthoven electrode reversals on `(12, T)` millivolt arrays in PTB-XL lead order (`[I, II, III, aVR, aVL, aVF, V1, V2, V3, V4, V5, V6]`, `fs=500 Hz`).

## Installation

```bash
pip install git+https://github.com/Kyoto0-0/ecg-hw-stress.git
```

For local development and running the physics verification suite:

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

## Benchmark Suite (19 Faults)

| Regime | Fault Name | Description |
| --- | --- | --- |
| Reference | `clean` | Unmodified validated `(12, T)` copy |
| Regime 1: Acquisition & Filter Faults | `filter_monitor_causal_0p5_40` | Causal Butterworth SOS bandpass, `0.5–40 Hz` (bedside monitor) |
| Regime 1: Acquisition & Filter Faults | `filter_monitor_zerophase_0p5_40` | Zero-phase Butterworth SOS bandpass, `0.5–40 Hz` |
| Regime 1: Acquisition & Filter Faults | `filter_edge_causal_0p5_50` | Causal Butterworth SOS bandpass, `0.5–50 Hz` (edge AI) |
| Regime 1: Acquisition & Filter Faults | `filter_edge_zerophase_0p5_50` | Zero-phase Butterworth SOS bandpass, `0.5–50 Hz` |
| Regime 1: Acquisition & Filter Faults | `downsample_100hz` | Polyphase downsample to `100 Hz` and reconstruct to `500 Hz` |
| Regime 1: Acquisition & Filter Faults | `downsample_50hz` | Polyphase downsample to `50 Hz` and reconstruct to `500 Hz` |
| Regime 1: Acquisition & Filter Faults | `adc_8bit` | Symmetric `±5.0 mV` clipping + uniform 8-bit ADC quantization |
| Regime 1: Acquisition & Filter Faults | `adc_6bit` | Symmetric `±5.0 mV` clipping + uniform 6-bit ADC quantization |
| Regime 1: Acquisition & Filter Faults | `mains_50hz_10db` | 50 Hz powerline hum calibrated to `10 dB` per-lead SNR |
| Regime 1: Acquisition & Filter Faults | `mains_50hz_0db` | 50 Hz powerline hum calibrated to `0 dB` per-lead SNR |
| Regime 1: Acquisition & Filter Faults | `mains_50hz_neg5db` | 50 Hz powerline hum calibrated to `-5 dB` per-lead SNR |
| Regime 1: Acquisition & Filter Faults | `baseline_wander_5db` | Multi-sinusoid respiratory drift (`0.15–0.35 Hz`) at `5 dB` SNR |
| Regime 1: Acquisition & Filter Faults | `baseline_wander_0db` | Multi-sinusoid respiratory drift (`0.15–0.35 Hz`) at `0 dB` SNR |
| Regime 1: Acquisition & Filter Faults | `baseline_wander_neg5db` | Multi-sinusoid respiratory drift (`0.15–0.35 Hz`) at `-5 dB` SNR |
| Regime 2: Electrode Reversals | `swap_la_ra` | `I -> -I`, `II <-> III`, `aVR <-> aVL`, `aVF` & `V1..V6` unchanged |
| Regime 2: Electrode Reversals | `swap_la_ll` | `I <-> II`, `III -> -III`, `aVL <-> aVF`, `aVR` & `V1..V6` unchanged |
| Regime 2: Electrode Reversals | `swap_ra_ll` | `I -> -III`, `II -> -II`, `III -> -I`, `aVR <-> aVF`, `aVL` & `V1..V6` unchanged |
| Regime 2: Electrode Reversals | `swap_v1_v2` | Precordial chest-lead swap (`V1 <-> V2`) |

## API Overview

- **`reversals.py`**: Exact Einthoven linear-algebra limb reversals (`swap_la_ra`, `swap_la_ll`, `swap_ra_ll`) derived from limb potentials and symmetric Wilson's Central Terminal (`WCT`), plus `swap_precordial(x, lead_a="V1", lead_b="V2")`.
- **`hardware.py`**: Pure NumPy/SciPy fault transforms (`bandpass_filter`, `aha_diagnostic_filter`, `bedside_monitor_filter`, `edge_ai_filter`, `downsample_reconstruct`, `adc_quantize`, `mains_hum`, `baseline_wander`). Deterministic via `seed` and preserves `(12, T)` shape and floating-point dtype (`float32`/`float64`).
- **`presets.py`**: `BENCHMARK_SUITE` (19 entries) and `apply_fault(x, fault_name, seed=0)`.

## Reproducibility

- Full training, evaluation, statistical analysis, and figure-generation notebook: [notebooks/benchmark_training_and_eval.ipynb](notebooks/benchmark_training_and_eval.ipynb).
- Aggregated benchmark CSVs, bootstrap CIs, demographic tables, and per-model summary JSONs: [results/](results/) (`results/analysis/` and `results/models/<model>/summary_preview.json`).

## Citation

If you use `ecg-hw-stress` in your research, please cite it using [CITATION.cff](CITATION.cff) or the BibTeX entry below:

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25637028.svg)](https://doi.org/10.5281/zenodo.25637028)

```bibtex
@software{basha2026ecghwstress,
  author  = {Basha, Shaik Amanath},
  title   = {ecg-hw-stress},
  version = {0.1.1},
  year    = {2026},
  url     = {https://github.com/Kyoto0-0/ecg-hw-stress},
  doi     = {10.5281/zenodo.25637028}
}
```

## License

Released under the [MIT License](LICENSE).
