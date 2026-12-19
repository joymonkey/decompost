"""Instant STFT Wiener re-masking (Sharpness alpha, Stem Bias, and De-Bleed Gate) without GPU re-inference."""
from __future__ import annotations

import librosa
import numpy as np

from ..models.project import WienerParams


def wiener_remask(
    parent_audio: np.ndarray,
    raw_estimates: dict[str, np.ndarray],
    params: WienerParams,
    sink_stem: str | None = None,
    n_fft: int = 2048,
    hop_length: int = 512,
) -> dict[str, np.ndarray]:
    """Project `raw_estimates` onto `parent_audio` using tunable generalized Wiener masks.

    Guarantees exact phase preservation and, when `params.conserve_mix` is True, exact sum
    conservation: `sum(outputs.values()) == parent_audio` to floating-point precision.
    """
    stem_ids = list(raw_estimates.keys())
    if not stem_ids:
        return {}

    n_channels, n_samples = parent_audio.shape
    alpha = float(np.clip(params.sharpness, 0.5, 4.0))
    gate_amt = float(np.clip(params.debleed_gate, 0.0, 1.0))
    tau = 0.48 * gate_amt  # mask confidence threshold

    if sink_stem not in stem_ids:
        sink_stem = stem_ids[-1]
    sink_idx = stem_ids.index(sink_stem)

    weights = np.array(
        [float(np.clip(params.stem_bias.get(sid, 1.0), 0.1, 4.0)) for sid in stem_ids],
        dtype=np.float32,
    )

    outputs = {sid: np.zeros((n_channels, n_samples), dtype=np.float32) for sid in stem_ids}

    for ch in range(n_channels):
        S_parent = librosa.stft(parent_audio[ch], n_fft=n_fft, hop_length=hop_length)
        mags = []
        for idx, sid in enumerate(stem_ids):
            est_ch = raw_estimates[sid][ch, :n_samples]
            if len(est_ch) < n_samples:
                est_ch = np.pad(est_ch, (0, n_samples - len(est_ch)))
            S_est = librosa.stft(est_ch, n_fft=n_fft, hop_length=hop_length)
            mags.append((weights[idx] * np.abs(S_est)) ** alpha)

        stack = np.stack(mags, axis=0)  # (K, F, T)
        denom = np.sum(stack, axis=0, keepdims=True)
        zero_mask = denom <= 1e-12
        safe_denom = np.where(zero_mask, 1.0, denom)
        masks = stack / safe_denom

        # Put silent-bin unity weight on sink_idx so sum(masks) == 1.0 everywhere
        if np.any(zero_mask):
            zm = zero_mask[0]
            for k in range(len(stem_ids)):
                masks[k, zm] = 1.0 if k == sink_idx else 0.0

        # Apply soft-knee De-Bleed Gate on low-confidence bins
        if tau > 1e-4:
            if params.conserve_mix:
                # Gate all non-sink stems and route removed bleed into sink_idx to preserve exact mix sum
                removed = np.zeros_like(masks[0])
                for k in range(len(stem_ids)):
                    if k == sink_idx:
                        continue
                    g = np.clip((masks[k] - 0.35 * tau) / (0.65 * tau + 1e-8), 0.0, 1.0)
                    new_m = masks[k] * g
                    removed += masks[k] - new_m
                    masks[k] = new_m
                masks[sink_idx] += removed
            else:
                # Solo isolation mode: gate every stem independently (removed bleed goes to Residual monitor)
                for k in range(len(stem_ids)):
                    g = np.clip((masks[k] - 0.35 * tau) / (0.65 * tau + 1e-8), 0.0, 1.0)
                    masks[k] = masks[k] * g

        for k, sid in enumerate(stem_ids):
            rec = librosa.istft(masks[k] * S_parent, hop_length=hop_length, length=n_samples)
            outputs[sid][ch] = rec.astype(np.float32)

    return outputs
