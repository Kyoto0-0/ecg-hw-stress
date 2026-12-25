"""Clinic ECG hardware, filter, resampling, ADC, and additive-noise faults.

All transforms are implemented in pure NumPy/SciPy, accept ``(12, T)`` arrays in
millivolts, never mutate their inputs, compute internally in ``float64`` for
numerical stability, and preserve the input shape and floating-point dtype
(``float32`` or ``float64``; non-floating inputs return ``float64``).
"""

from __future__ import annotations

from fractions import Fraction

import numpy as np
from scipy.signal import butter, resample_poly, sosfilt, sosfiltfilt

from .reversals import _validate_ecg


def _prepare_io(x: np.ndarray) -> tuple[np.ndarray, np.dtype]:
    """Validate shape and return ``(float64_copy_or_view, output_dtype)``."""
    arr = _validate_ecg(x)
    out_dtype = (
        arr.dtype if np.issubdtype(arr.dtype, np.floating) else np.dtype(np.float64)
    )
    x64 = np.asarray(arr, dtype=np.float64)
    return x64, out_dtype


def _add_scaled_noise(
    x64: np.ndarray, unit_noise: np.ndarray, snr_db: float
) -> np.ndarray:
    """Scale ``unit_noise`` per lead to match ``snr_db`` on finite-sample power."""
    p_sig = np.mean(x64**2, axis=-1, keepdims=True)
    p_unit = np.mean(unit_noise**2, axis=-1, keepdims=True)
    target_p_noise = p_sig / (10.0 ** (snr_db / 10.0))
    safe_p_unit = np.where(p_unit > 0.0, p_unit, 1.0)
    scale = np.where(
        (p_sig > 0.0) & (p_unit > 0.0),
        np.sqrt(target_p_noise / safe_p_unit),
        0.0,
    )
    return x64 + scale * unit_noise


def bandpass_filter(
    x: np.ndarray,
    fs: float = 500,
    lowcut: float = 0.5,
    highcut: float = 40.0,
    order: int = 2,
    zero_phase: bool = False,
) -> np.ndarray:
    """Apply a Butterworth bandpass filter using second-order sections (SOS).

    Parameters
    ----------
    x:
        ECG array of shape ``(12, T)`` in millivolts.
    fs:
        Sampling rate in Hz.
    lowcut, highcut:
        Lower and upper -3 dB cutoff frequencies in Hz.
    order:
        Butterworth filter order passed to ``scipy.signal.butter``.
    zero_phase:
        If ``False``, apply causal IIR filtering (``sosfilt``) reproducing real
        bedside-monitor phase distortion and ST-segment sag. If ``True``, apply
        forward-backward zero-phase filtering (``sosfiltfilt``).
    """
    x64, out_dtype = _prepare_io(x)
    if fs <= 0:
        raise ValueError(f"fs must be positive, got {fs}.")
    if isinstance(order, bool) or not isinstance(order, int) or order < 1:
        raise ValueError(f"order must be an integer >= 1, got {order!r}.")
    nyquist = fs / 2.0
    if not (0.0 < lowcut < highcut < nyquist):
        raise ValueError(
            f"Require 0 < lowcut < highcut < fs/2 ({nyquist}), "
            f"got lowcut={lowcut}, highcut={highcut}."
        )
    sos = butter(order, [lowcut, highcut], btype="bandpass", fs=fs, output="sos")
    filtered = (
        sosfiltfilt(sos, x64, axis=-1) if zero_phase else sosfilt(sos, x64, axis=-1)
    )
    return filtered.astype(out_dtype, copy=False)


def aha_diagnostic_filter(
    x: np.ndarray, fs: float = 500, order: int = 2, zero_phase: bool = False
) -> np.ndarray:
    """AHA diagnostic bandwidth Butterworth bandpass filter (0.05-150 Hz)."""
    return bandpass_filter(
        x, fs=fs, lowcut=0.05, highcut=150.0, order=order, zero_phase=zero_phase
    )


def bedside_monitor_filter(
    x: np.ndarray, fs: float = 500, order: int = 2, zero_phase: bool = False
) -> np.ndarray:
    """Bedside monitor bandwidth Butterworth bandpass filter (0.5-40 Hz)."""
    return bandpass_filter(
        x, fs=fs, lowcut=0.5, highcut=40.0, order=order, zero_phase=zero_phase
    )


def edge_ai_filter(
    x: np.ndarray, fs: float = 500, order: int = 2, zero_phase: bool = False
) -> np.ndarray:
    """Edge-AI preprocessing Butterworth bandpass filter (0.5-50 Hz)."""
    return bandpass_filter(
        x, fs=fs, lowcut=0.5, highcut=50.0, order=order, zero_phase=zero_phase
    )


def downsample_reconstruct(
    x: np.ndarray, orig_fs: float = 500, target_fs: float = 100
) -> np.ndarray:
    """Anti-aliased polyphase downsample to ``target_fs`` and reconstruct to ``orig_fs``.

    Always preserves the exact input length ``T``.
    """
    x64, out_dtype = _prepare_io(x)
    if orig_fs <= 0 or target_fs <= 0:
        raise ValueError(
            f"orig_fs and target_fs must be positive, got orig_fs={orig_fs}, target_fs={target_fs}."
        )
    if target_fs > orig_fs:
        raise ValueError(
            f"target_fs ({target_fs}) must be <= orig_fs ({orig_fs})."
        )
    if target_fs == orig_fs:
        return x64.astype(out_dtype, copy=True)

    ratio = Fraction(target_fs).limit_denominator(1000) / Fraction(
        orig_fs
    ).limit_denominator(1000)
    up, down = ratio.numerator, ratio.denominator
    n_samples = x64.shape[-1]

    x_down = resample_poly(x64, up=up, down=down, axis=-1, padtype="line")
    x_rec = resample_poly(x_down, up=down, down=up, axis=-1, padtype="line")

    if x_rec.shape[-1] > n_samples:
        x_rec = x_rec[:, :n_samples]
    elif x_rec.shape[-1] < n_samples:
        pad_width = n_samples - x_rec.shape[-1]
        x_rec = np.pad(x_rec, ((0, 0), (0, pad_width)), mode="edge")

    return x_rec.astype(out_dtype, copy=False)


def adc_quantize(
    x: np.ndarray, bits: int = 8, clip_mv: float = 5.0
) -> np.ndarray:
    """Simulate symmetric rail clipping and uniform finite-bit ADC quantization.

    Quantizes onto ``2**bits`` uniformly spaced levels spanning ``[-clip_mv, +clip_mv]``.
    """
    x64, out_dtype = _prepare_io(x)
    if isinstance(bits, bool) or not isinstance(bits, int) or bits < 1:
        raise ValueError(f"bits must be an integer >= 1, got {bits!r}.")
    if clip_mv <= 0:
        raise ValueError(f"clip_mv must be positive, got {clip_mv}.")

    n_levels = 1 << bits
    clipped = np.clip(x64, -clip_mv, clip_mv)
    step = (2.0 * clip_mv) / (n_levels - 1)
    quantized = np.round((clipped + clip_mv) / step) * step - clip_mv
    quantized = np.clip(quantized, -clip_mv, clip_mv)
    return quantized.astype(out_dtype, copy=False)


def mains_hum(
    x: np.ndarray,
    fs: float = 500,
    freq: float = 50.0,
    snr_db: float = 10.0,
    seed: int = 0,
) -> np.ndarray:
    """Add 50 Hz / 60 Hz powerline hum calibrated to exact per-lead SNR (dB).

    Each lead receives an independent uniform random phase generated by
    ``np.random.default_rng(seed)``.
    """
    x64, out_dtype = _prepare_io(x)
    if fs <= 0:
        raise ValueError(f"fs must be positive, got {fs}.")
    if freq <= 0:
        raise ValueError(f"freq must be positive, got {freq}.")

    rng = np.random.default_rng(seed)
    n_samples = x64.shape[-1]
    t = np.arange(n_samples, dtype=np.float64) / fs
    phases = rng.uniform(0.0, 2.0 * np.pi, size=(12, 1))
    unit_noise = np.sin(2.0 * np.pi * freq * t[None, :] + phases)

    y = _add_scaled_noise(x64, unit_noise, snr_db)
    return y.astype(out_dtype, copy=False)


def baseline_wander(
    x: np.ndarray,
    fs: float = 500,
    snr_db: float = 5.0,
    seed: int = 0,
    n_components: int = 3,
) -> np.ndarray:
    """Add multi-sinusoid respiratory drift (0.15-0.35 Hz) at exact per-lead SNR (dB)."""
    x64, out_dtype = _prepare_io(x)
    if fs <= 0:
        raise ValueError(f"fs must be positive, got {fs}.")
    if (
        isinstance(n_components, bool)
        or not isinstance(n_components, int)
        or n_components < 1
    ):
        raise ValueError(
            f"n_components must be an integer >= 1, got {n_components!r}."
        )

    rng = np.random.default_rng(seed)
    n_samples = x64.shape[-1]
    t = np.arange(n_samples, dtype=np.float64) / fs
    freqs = rng.uniform(0.15, 0.35, size=(12, n_components, 1))
    phases = rng.uniform(0.0, 2.0 * np.pi, size=(12, n_components, 1))
    amps = rng.uniform(0.5, 1.0, size=(12, n_components, 1))
    unit_noise = np.sum(
        amps * np.sin(2.0 * np.pi * freqs * t[None, None, :] + phases),
        axis=1,
    )

    y = _add_scaled_noise(x64, unit_noise, snr_db)
    return y.astype(out_dtype, copy=False)


__all__ = [
    "bandpass_filter",
    "aha_diagnostic_filter",
    "bedside_monitor_filter",
    "edge_ai_filter",
    "downsample_reconstruct",
    "adc_quantize",
    "mains_hum",
    "baseline_wander",
]
