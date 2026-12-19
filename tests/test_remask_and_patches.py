"""Unit tests for STFT Wiener re-masking sum conservation, De-Bleed Gate, and phase-accurate RegionPatches."""
from __future__ import annotations

import numpy as np

from decompost.config import SR
from decompost.engine.patches import apply_region_patches
from decompost.engine.remask import wiener_remask
from decompost.models.project import RegionPatch, WienerParams


def _synth_test_signals(duration_sec: float = 2.0) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    t = np.arange(int(duration_sec * SR), dtype=np.float32) / float(SR)
    g = np.stack([0.35 * np.sin(2 * np.pi * 220 * t), 0.30 * np.sin(2 * np.pi * 220 * t)])
    p = np.stack([0.25 * np.sin(2 * np.pi * 523.25 * t), 0.28 * np.sin(2 * np.pi * 523.25 * t)])
    o = np.stack([0.20 * np.sin(2 * np.pi * 1100 * t), 0.18 * np.sin(2 * np.pi * 1100 * t)])
    parent = (g + p + o).astype(np.float32)
    return parent, {"guitar": g.astype(np.float32), "piano": p.astype(np.float32), "other": o.astype(np.float32)}


def test_wiener_remask_conserves_mix_sum():
    parent, raw = _synth_test_signals(2.0)
    params = WienerParams(
        sharpness=2.2,
        stem_bias={"guitar": 1.7, "piano": 0.65, "other": 1.1},
        debleed_gate=0.65,
        conserve_mix=True,
    )
    out = wiener_remask(parent, raw, params, sink_stem="other")
    reconstructed = out["guitar"] + out["piano"] + out["other"]
    max_err = float(np.max(np.abs(reconstructed - parent)))
    assert max_err < 1e-4, f"Expected lossless sum conservation, got max_err={max_err}"


def test_wiener_bias_shifts_contested_energy():
    t = np.arange(int(1.5 * SR), dtype=np.float32) / float(SR)
    tone = np.stack([0.4 * np.sin(2 * np.pi * 440 * t)] * 2).astype(np.float32)
    # Contested 440 Hz present in both guitar and other raw estimates
    raw = {"guitar": 0.5 * tone, "piano": np.zeros_like(tone), "other": 0.5 * tone}

    boost_g = wiener_remask(tone, raw, WienerParams(sharpness=1.8, stem_bias={"guitar": 2.0, "other": 0.5}))
    boost_o = wiener_remask(tone, raw, WienerParams(sharpness=1.8, stem_bias={"guitar": 0.5, "other": 2.0}))

    rms_g_hi = float(np.sqrt(np.mean(boost_g["guitar"] ** 2)))
    rms_g_lo = float(np.sqrt(np.mean(boost_o["guitar"] ** 2)))
    assert rms_g_hi > rms_g_lo * 2.5


def test_region_patch_full_and_band_sum_invariance_and_smooth_edges():
    _, stems = _synth_test_signals(2.5)
    orig_sum = stems["guitar"] + stems["piano"] + stems["other"]

    patches = [
        RegionPatch(
            id="p1",
            start_sec=0.5,
            end_sec=1.3,
            from_stem="guitar",
            to_stem="other",
            band="full",
            crossfade_ms=15.0,
        ),
        RegionPatch(
            id="p2",
            start_sec=1.4,
            end_sec=2.1,
            from_stem="other",
            to_stem="piano",
            band="highs",
            crossfade_ms=15.0,
        ),
    ]
    patched = apply_region_patches(stems, patches)
    new_sum = patched["guitar"] + patched["piano"] + patched["other"]

    # 1. Exact sum conservation across all region transfers
    assert float(np.max(np.abs(new_sum - orig_sum))) < 1e-6

    # 2. Guitar inside [0.65s .. 1.15s] (middle of full transfer) should be completely silent
    s_mid0, s_mid1 = int(0.65 * SR), int(1.15 * SR)
    assert float(np.max(np.abs(patched["guitar"][:, s_mid0:s_mid1]))) < 1e-6

    # 3. No boundary click discontinuity at 0.5s or 1.3s
    diffs = np.abs(np.diff(patched["guitar"][0]))
    orig_max_diff = float(np.max(np.abs(np.diff(stems["guitar"][0]))))
    assert float(np.max(diffs)) <= orig_max_diff * 1.15
