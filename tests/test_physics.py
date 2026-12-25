"""Physics and invariant verification tests for ``ecg-hw-stress``."""

from __future__ import annotations

import numpy as np
import pytest

from ecg_hw_stress import (
    BENCHMARK_SUITE,
    adc_quantize,
    aha_diagnostic_filter,
    apply_fault,
    baseline_wander,
    bedside_monitor_filter,
    downsample_reconstruct,
    edge_ai_filter,
    mains_hum,
    swap_la_ll,
    swap_la_ra,
    swap_precordial,
    swap_ra_ll,
)


def _leads_from_potentials(
    phi_ra: np.ndarray,
    phi_la: np.ndarray,
    phi_ll: np.ndarray,
    phi_v: np.ndarray,
    dtype: np.dtype | type = np.float64,
) -> np.ndarray:
    """Build PTB-XL ordered ``(12, T)`` ECG strictly from electrode potentials."""
    lead_i = phi_la - phi_ra
    lead_ii = phi_ll - phi_ra
    lead_iii = phi_ll - phi_la
    avr = phi_ra - 0.5 * (phi_la + phi_ll)
    avl = phi_la - 0.5 * (phi_ra + phi_ll)
    avf = phi_ll - 0.5 * (phi_ra + phi_la)
    wct = (phi_ra + phi_la + phi_ll) / 3.0
    precordial = phi_v - wct[None, :]
    return np.vstack([lead_i, lead_ii, lead_iii, avr, avl, avf, precordial]).astype(
        dtype
    )


def _make_synthetic_potentials(
    fs: int = 500, duration_s: float = 10.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate smooth, realistic synthetic limb and precordial potentials (mV)."""
    n_samples = int(fs * duration_s)
    t = np.arange(n_samples, dtype=np.float64) / fs
    phase = t % 0.85  # ~70.6 bpm

    # Gaussian P-QRS-T morphology template
    def beat_wave(center: float, width: float, amp: float) -> np.ndarray:
        return amp * np.exp(-0.5 * ((phase - center) / width) ** 2)

    qrs = beat_wave(0.25, 0.014, 1.0) - beat_wave(0.225, 0.008, 0.15) - beat_wave(0.275, 0.010, 0.22)
    p_wave = beat_wave(0.14, 0.025, 0.15)
    t_wave = beat_wave(0.47, 0.055, 0.30)

    phi_ra = -0.35 * qrs - 0.08 * p_wave - 0.10 * t_wave + 0.05 * np.sin(2.0 * np.pi * 1.1 * t)
    phi_la = 0.45 * qrs + 0.05 * p_wave + 0.12 * t_wave - 0.03 * np.sin(2.0 * np.pi * 0.7 * t)
    phi_ll = 0.80 * qrs + 0.12 * p_wave + 0.26 * t_wave + 0.04 * np.cos(2.0 * np.pi * 0.9 * t)

    phi_v = np.stack(
        [
            (-0.6 + 0.3 * k) * qrs + 0.08 * (k - 1) * p_wave + (0.05 + 0.09 * k) * t_wave
            for k in range(6)
        ],
        axis=0,
    )
    return phi_ra, phi_la, phi_ll, phi_v


def _make_synthetic_ecg(
    fs: int = 500, duration_s: float = 10.0, dtype: np.dtype | type = np.float64
) -> np.ndarray:
    phi_ra, phi_la, phi_ll, phi_v = _make_synthetic_potentials(fs=fs, duration_s=duration_s)
    return _leads_from_potentials(phi_ra, phi_la, phi_ll, phi_v, dtype=dtype)


def _measure_snr_db(clean: np.ndarray, noisy: np.ndarray, axis: int | None = -1) -> np.ndarray:
    clean64 = np.asarray(clean, dtype=np.float64)
    noise64 = np.asarray(noisy, dtype=np.float64) - clean64
    p_sig = np.mean(clean64**2, axis=axis)
    p_noise = np.mean(noise64**2, axis=axis)
    return 10.0 * np.log10(p_sig / p_noise)


@pytest.mark.parametrize(
    ("swap_fn", "perm"),
    [
        (swap_la_ra, ("la", "ra", "ll")),
        (swap_la_ll, ("ra", "ll", "la")),
        (swap_ra_ll, ("ll", "la", "ra")),
    ],
)
def test_einthoven_and_goldberger_laws_and_physical_equivalence(swap_fn, perm):
    phi_ra, phi_la, phi_ll, phi_v = _make_synthetic_potentials()
    pots = {"ra": phi_ra, "la": phi_la, "ll": phi_ll}

    x = _leads_from_potentials(phi_ra, phi_la, phi_ll, phi_v)
    # Before reversal
    np.testing.assert_allclose(x[1], x[0] + x[2], atol=1e-6)
    np.testing.assert_allclose(x[3] + x[4] + x[5], 0.0, atol=1e-6)

    x_orig = x.copy()
    y = swap_fn(x)

    # Non-mutation, shape, dtype
    np.testing.assert_array_equal(x, x_orig)
    assert y.shape == x.shape
    assert y.dtype == x.dtype

    # Einthoven and Goldberger laws after reversal
    np.testing.assert_allclose(y[1], y[0] + y[2], atol=1e-6)
    np.testing.assert_allclose(y[3] + y[4] + y[5], 0.0, atol=1e-6)

    # Exact equivalence with physically swapping electrode wires before lead derivation
    y_phys = _leads_from_potentials(pots[perm[0]], pots[perm[1]], pots[perm[2]], phi_v)
    np.testing.assert_allclose(y, y_phys, atol=1e-6)

    # Precordial leads unchanged because WCT is symmetric
    np.testing.assert_allclose(y[6:], x[6:], atol=1e-6)


@pytest.mark.parametrize(
    "fn",
    [
        swap_la_ra,
        swap_la_ll,
        swap_ra_ll,
        lambda x: swap_precordial(x, "V1", "V2"),
        lambda x: swap_precordial(x, "V3", "V6"),
    ],
)
def test_reversals_are_involutions(fn):
    x = _make_synthetic_ecg()
    x_orig = x.copy()
    y = fn(fn(x))
    np.testing.assert_allclose(y, x_orig, atol=1e-6)
    np.testing.assert_array_equal(x, x_orig)


def test_swap_precordial_validation():
    x = _make_synthetic_ecg()
    with pytest.raises(ValueError):
        swap_precordial(x, "I", "V2")
    with pytest.raises(ValueError):
        swap_precordial(x, "V1", "V7")


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("freq", [50.0, 60.0])
@pytest.mark.parametrize("snr_db", [10.0, 0.0, -5.0])
def test_mains_hum_exact_snr(dtype, freq, snr_db):
    x = _make_synthetic_ecg(dtype=dtype)
    y = mains_hum(x, fs=500, freq=freq, snr_db=snr_db, seed=42)
    assert y.shape == x.shape
    assert y.dtype == dtype

    per_lead_snr = _measure_snr_db(x, y, axis=-1)
    global_snr = _measure_snr_db(x, y, axis=None)
    np.testing.assert_allclose(per_lead_snr, snr_db, atol=0.1)
    np.testing.assert_allclose(global_snr, snr_db, atol=0.1)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("snr_db", [5.0, 0.0, -5.0])
def test_baseline_wander_exact_snr(dtype, snr_db):
    x = _make_synthetic_ecg(dtype=dtype)
    y = baseline_wander(x, fs=500, snr_db=snr_db, seed=7)
    assert y.shape == x.shape
    assert y.dtype == dtype

    per_lead_snr = _measure_snr_db(x, y, axis=-1)
    global_snr = _measure_snr_db(x, y, axis=None)
    np.testing.assert_allclose(per_lead_snr, snr_db, atol=0.1)
    np.testing.assert_allclose(global_snr, snr_db, atol=0.1)


def test_noise_determinism_and_seed_variation():
    x = _make_synthetic_ecg()

    h1 = mains_hum(x, fs=500, freq=50.0, snr_db=5.0, seed=123)
    h2 = mains_hum(x, fs=500, freq=50.0, snr_db=5.0, seed=123)
    h3 = mains_hum(x, fs=500, freq=50.0, snr_db=5.0, seed=124)
    assert np.array_equal(h1, h2)
    assert not np.array_equal(h1, h3)

    b1 = baseline_wander(x, fs=500, snr_db=5.0, seed=123)
    b2 = baseline_wander(x, fs=500, snr_db=5.0, seed=123)
    b3 = baseline_wander(x, fs=500, snr_db=5.0, seed=124)
    assert np.array_equal(b1, b2)
    assert not np.array_equal(b1, b3)


def test_st_segment_distortion_monitor_vs_aha():
    fs = 500
    n_samples = fs * 10
    pulse_start = fs * 4
    pulse_end = pulse_start + int(0.200 * fs)  # 200 ms flat +0.3 mV ST-elevation plateau

    x = np.zeros((12, n_samples), dtype=np.float64)
    x[:, pulse_start:pulse_end] = 0.3

    y_aha = aha_diagnostic_filter(x, fs=fs, order=2, zero_phase=False)
    y_mon = bedside_monitor_filter(x, fs=fs, order=2, zero_phase=False)

    # Interior plateau slice (exclude first/last 20 ms edge transitions)
    sl = slice(pulse_start + int(0.020 * fs), pulse_end - int(0.020 * fs))
    ref = x[0, sl]
    aha_seg = y_aha[0, sl]
    mon_seg = y_mon[0, sl]

    aha_sag = abs(float(aha_seg[0] - aha_seg[-1]))
    mon_sag = abs(float(mon_seg[0] - mon_seg[-1]))
    aha_rmse = float(np.sqrt(np.mean((aha_seg - ref) ** 2)))
    mon_rmse = float(np.sqrt(np.mean((mon_seg - ref) ** 2)))

    assert mon_sag > aha_sag * 3.0
    assert mon_rmse > aha_rmse * 3.0


@pytest.mark.parametrize("n_samples", [5000, 503])
def test_downsample_reconstruct_exact_length_and_bandlimiting(n_samples):
    fs = 500
    t = np.arange(n_samples, dtype=np.float64) / fs
    high_freq_tone = np.broadcast_to(np.sin(2.0 * np.pi * 120.0 * t), (12, n_samples)).copy()

    y = downsample_reconstruct(high_freq_tone, orig_fs=fs, target_fs=100)
    assert y.shape == (12, n_samples)
    assert np.all(np.isfinite(y))
    # 120 Hz lies well above the 50 Hz Nyquist of 100 Hz sampling and should be strongly attenuated
    assert np.sqrt(np.mean(y**2)) < 0.05 * np.sqrt(np.mean(high_freq_tone**2))


def test_adc_quantize_rails_levels_and_error_monotonicity():
    x = np.broadcast_to(np.linspace(-8.0, 8.0, 4096), (12, 4096)).copy()
    clip_mv = 5.0
    clipped_ref = np.clip(x, -clip_mv, clip_mv)

    rmses = []
    for bits in (6, 8, 12):
        y = adc_quantize(x, bits=bits, clip_mv=clip_mv)
        assert y.shape == x.shape
        assert float(np.min(y)) >= -clip_mv
        assert float(np.max(y)) <= clip_mv
        assert np.unique(y[0]).size <= (1 << bits)
        rmses.append(float(np.sqrt(np.mean((y - clipped_ref) ** 2))))

    assert rmses[0] > rmses[1] > rmses[2]


def test_edge_ai_filter_shape_and_dtype():
    x = _make_synthetic_ecg(dtype=np.float32)
    y_causal = edge_ai_filter(x, fs=500, zero_phase=False)
    y_zp = edge_ai_filter(x, fs=500, zero_phase=True)
    assert y_causal.shape == x.shape and y_causal.dtype == np.float32
    assert y_zp.shape == x.shape and y_zp.dtype == np.float32
    assert np.all(np.isfinite(y_causal)) and np.all(np.isfinite(y_zp))


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_benchmark_suite_smoke(dtype):
    x = _make_synthetic_ecg(dtype=dtype)
    assert len(BENCHMARK_SUITE) >= 18

    for name, fn in BENCHMARK_SUITE.items():
        y_direct = fn(x, seed=0)
        y_dispatch = apply_fault(x, name, seed=0)
        assert y_direct.shape == x.shape, f"{name} changed shape"
        assert y_direct.dtype == dtype, f"{name} changed dtype"
        assert np.all(np.isfinite(y_direct)), f"{name} produced NaN/Inf"
        assert np.array_equal(y_direct, y_dispatch), f"{name} dispatch mismatch"


def test_apply_fault_unknown_raises():
    x = _make_synthetic_ecg()
    with pytest.raises(KeyError):
        apply_fault(x, "nonexistent_fault")
