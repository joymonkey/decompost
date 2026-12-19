"""Declarative, phase-accurate Region Reassignment patches between stems."""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfiltfilt

from ..config import SR
from ..models.project import RegionPatch


def _raised_cosine_envelope(length: int, fade_samples: int) -> np.ndarray:
    """Smooth [0 -> 1 -> 0] envelope with zero derivative at both endpoints."""
    if length <= 0:
        return np.zeros(0, dtype=np.float32)
    env = np.ones(length, dtype=np.float64)
    fade = min(max(0, fade_samples), length // 2)
    if fade > 1:
        ramp = 0.5 * (1.0 - np.cos(np.pi * np.arange(fade, dtype=np.float64) / float(fade)))
        env[:fade] = ramp
        env[length - fade:] = ramp[::-1]
    return env.astype(np.float32)


def _filter_band(seg: np.ndarray, band: str) -> np.ndarray:
    """Zero-phase Butterworth filter for frequency-selective region transfer."""
    if band == "full" or seg.shape[1] < 32:
        return seg
    nyq = 0.5 * SR
    if band == "lows":
        sos = butter(4, 250.0 / nyq, btype="lowpass", output="sos")
    elif band == "mids":
        sos = butter(3, [250.0 / nyq, 4000.0 / nyq], btype="bandpass", output="sos")
    elif band == "highs":
        sos = butter(4, 4000.0 / nyq, btype="highpass", output="sos")
    else:
        return seg
    padlen = min(seg.shape[1] - 1, 1024)
    return sosfiltfilt(sos, seg, axis=1, padlen=padlen).astype(np.float32)


def apply_region_patches(
    stems: dict[str, np.ndarray],
    patches: list[RegionPatch],
) -> dict[str, np.ndarray]:
    """Apply an ordered list of RegionPatch transfers in-place on cloned stem arrays.

    Guarantees `from_stem + to_stem` sum invariance at every sample and smooth raised-cosine
    transitions with zero boundary clicks.
    """
    out = {k: v.copy() for k, v in stems.items()}
    if not patches or not out:
        return out

    n_samples = next(iter(out.values())).shape[1]

    for p in patches:
        if p.from_stem not in out or p.to_stem not in out or p.from_stem == p.to_stem:
            continue
        s0 = max(0, min(n_samples, int(round(p.start_sec * SR))))
        s1 = max(s0, min(n_samples, int(round(p.end_sec * SR))))
        if s1 - s0 < 8:
            continue

        # Pad slightly before filtering so zero-phase filter edges settle outside the cosine fade-in
        pad = min(2048, s0, n_samples - s1) if p.band != "full" else 0
        raw_slice = out[p.from_stem][:, s0 - pad:s1 + pad]
        filtered = _filter_band(raw_slice, p.band)
        core = filtered[:, pad:pad + (s1 - s0)]

        fade_n = int(round(max(1.0, p.crossfade_ms) * 0.001 * SR))
        env = _raised_cosine_envelope(s1 - s0, fade_n)
        transfer = (core * env[None, :]).astype(np.float32)

        out[p.from_stem][:, s0:s1] -= transfer
        out[p.to_stem][:, s0:s1] += transfer

    return out
