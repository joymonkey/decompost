"""Guided Stem Rescue ("Recover Missing Parts"): self-supervised register & harmonic extraction
from one or more donor stems into a target stem with 100% lossless mix conservation.
"""
from __future__ import annotations

import librosa
import numpy as np
from scipy.ndimage import uniform_filter1d

from ..config import SR, STEM_META
from ..models.project import RescuePatch

N_FFT = 4096
HOP = 1024

# Default fallback frequency bounds (min_hz, max_hz) per stem ID when target has few active frames
_ROLE_FREQ_PRIORS: dict[str, tuple[float, float]] = {
    "bass": (25.0, 235.0),
    "drums": (30.0, 8000.0),
    "vocals": (130.0, 3600.0),
    "lead_vocals": (130.0, 3600.0),
    "backing_vocals": (140.0, 3800.0),
    "guitar": (95.0, 2600.0),
    "piano": (85.0, 2800.0),
    "other": (90.0, 3500.0),
    "other_synths": (140.0, 4500.0),
    "other_pads": (85.0, 3000.0),
    "accompaniment": (80.0, 4000.0),
}


def learn_target_profile(target_audio: np.ndarray, stem_id: str = "bass") -> tuple[float, float]:
    """Learn (min_freq_hz, max_freq_hz) from the active sections of `target_audio`."""
    prior_lo, prior_hi = _ROLE_FREQ_PRIORS.get(stem_id, (80.0, 2400.0))
    mono = target_audio.mean(axis=0) if target_audio.ndim > 1 else target_audio
    if len(mono) < N_FFT:
        return prior_lo, prior_hi

    S = np.abs(librosa.stft(mono, n_fft=N_FFT, hop_length=HOP))
    frame_rms = np.sqrt(np.mean(S ** 2, axis=0))
    peak_rms = float(np.max(frame_rms))
    if peak_rms < 1e-5:
        return prior_lo, prior_hi

    active_cols = frame_rms >= max(1e-5, float(np.percentile(frame_rms[frame_rms > peak_rms * 0.05], 60)))
    if int(np.sum(active_cols)) < 4:
        return prior_lo, prior_hi

    power_spec = np.mean(S[:, active_cols] ** 2, axis=1)
    freqs = librosa.fft_frequencies(sr=SR, n_fft=N_FFT)
    # Ignore sub-25 Hz DC rumble
    valid = freqs >= 25.0
    v_freqs = freqs[valid]
    v_pow = power_spec[valid]
    total_pow = float(np.sum(v_pow))
    if total_pow <= 1e-12:
        return prior_lo, prior_hi

    cdf = np.cumsum(v_pow) / total_pow

    if stem_id == "bass":
        # Bass always anchors down to 25 Hz; place roll-off cleanly above its 97.5% body (~205-340 Hz)
        idx_hi = int(np.searchsorted(cdf, 0.975))
        f_hi = float(v_freqs[min(len(v_freqs) - 1, idx_hi)]) * 1.15
        return 25.0, round(float(np.clip(f_hi, 205.0, 340.0)), 1)

    idx_lo = int(np.searchsorted(cdf, 0.08))
    idx_hi = int(np.searchsorted(cdf, 0.92))
    f_lo = float(v_freqs[min(len(v_freqs) - 1, idx_lo)])
    f_hi = float(v_freqs[min(len(v_freqs) - 1, idx_hi)])
    f_lo = float(np.clip(f_lo, 40.0, 1200.0))
    f_hi = float(np.clip(f_hi, f_lo + 120.0, 8000.0))
    return round(f_lo, 1), round(f_hi, 1)


def _band_envelope(mono: np.ndarray, min_hz: float, max_hz: float) -> tuple[np.ndarray, np.ndarray]:
    """Return (band_rms_per_frame, stft_complex) at N_FFT=4096, HOP=1024."""
    S = librosa.stft(mono, n_fft=N_FFT, hop_length=HOP)
    freqs = librosa.fft_frequencies(sr=SR, n_fft=N_FFT)
    mask = (freqs >= min_hz) & (freqs <= max_hz)
    if not np.any(mask):
        mask = slice(None)
    band_mag = np.sqrt(np.mean(np.abs(S[mask]) ** 2, axis=0))
    return band_mag, S


def scan_rescue_candidates(
    stems_audio: dict[str, np.ndarray],
    target_id: str,
) -> dict:
    """Scan where `target_id` drops out and rank which donor stems contain missing target-band energy."""
    if target_id not in stems_audio:
        raise ValueError(f"Target stem '{target_id}' not found")

    target_arr = stems_audio[target_id]
    duration_sec = target_arr.shape[1] / float(SR)
    min_hz, max_hz = learn_target_profile(target_arr, target_id)

    # For Bass, detect dropouts & rank donors using true sub-bass fundamentals (28-120 Hz)
    # so male vocal chest fundamentals (125-230 Hz) aren't mistaken for basslines,
    # while still extracting up to `max_hz` (+ 2f0/3f0 harmonics) from chosen donors.
    detect_lo = 28.0 if target_id == "bass" else min_hz
    detect_hi = min(125.0, max_hz) if target_id == "bass" else max_hz

    t_mono = target_arr.mean(axis=0)
    t_env, _ = _band_envelope(t_mono, detect_lo, detect_hi)
    n_frames = len(t_env)
    dt = HOP / float(SR)
    smooth_win = max(3, int(round(0.32 / dt)))
    t_smooth = uniform_filter1d(t_env.astype(np.float64), size=smooth_win, mode="nearest")

    nonzero_t = t_smooth[t_smooth > np.max(t_smooth) * 0.04]
    active_ref = float(np.percentile(nonzero_t, 78)) if len(nonzero_t) >= 4 else float(np.max(t_smooth) + 1e-6)

    donor_envs: dict[str, np.ndarray] = {}
    for sid, arr in stems_audio.items():
        if sid == target_id:
            continue
        env, _ = _band_envelope(arr.mean(axis=0), detect_lo, detect_hi)
        m = min(n_frames, len(env))
        padded = np.zeros(n_frames, dtype=np.float64)
        padded[:m] = uniform_filter1d(env[:m].astype(np.float64), size=smooth_win, mode="nearest")
        donor_envs[sid] = padded

    def _excluded_auto_donor(sid: str) -> bool:
        if target_id != "drums" and sid == "drums":
            return True
        if target_id == "bass" and sid in ("vocals", "lead_vocals", "backing_vocals"):
            return True
        return False

    # Non-excluded melodic/harmonic donors drive dropout detection
    pitched_donors = [env for sid, env in donor_envs.items() if not _excluded_auto_donor(sid)]
    max_pitched_donor = np.max(np.stack(pitched_donors, axis=0), axis=0) if pitched_donors else np.zeros(n_frames)

    noise_floor = max(1e-5, active_ref * 0.03)
    is_dropout = (t_smooth < active_ref * 0.26) & (max_pitched_donor > np.maximum(noise_floor, t_smooth * 1.45))

    # Extract contiguous dropout windows >= 0.45s, bridging tiny < 0.45s blips
    bridge_frames = max(1, int(round(0.45 / dt)))
    min_seg_frames = max(2, int(round(0.45 / dt)))

    bridged = is_dropout.copy()
    i = 0
    while i < n_frames:
        if bridged[i]:
            j = i + 1
            while j < n_frames and bridged[j]:
                j += 1
            k = j
            while k < min(n_frames, j + bridge_frames) and not bridged[k]:
                k += 1
            if k < min(n_frames, j + bridge_frames) and k < n_frames and bridged[k]:
                bridged[j:k] = True
            i = j
        else:
            i += 1

    dropout_ranges: list[dict] = []
    dropout_mask = np.zeros(n_frames, dtype=bool)
    i = 0
    while i < n_frames:
        if bridged[i]:
            j = i + 1
            while j < n_frames and bridged[j]:
                j += 1
            if (j - i) >= min_seg_frames:
                dropout_mask[i:j] = True
                t0 = round(i * dt, 2)
                t1 = round(min(duration_sec, j * dt), 2)
                if t1 > t0 + 0.3:
                    dropout_ranges.append({"start_sec": t0, "end_sec": t1})
            i = j
        else:
            i += 1

    eval_mask = dropout_mask if np.any(dropout_mask) else np.ones(n_frames, dtype=bool)
    raw_scores: dict[str, float] = {}
    bleed_dbs: dict[str, float] = {}
    for sid, env in donor_envs.items():
        excess = np.maximum(0.0, env[eval_mask] - 0.8 * t_smooth[eval_mask])
        rms_val = float(np.sqrt(np.mean(excess ** 2)))
        raw_scores[sid] = rms_val
        bleed_dbs[sid] = round(20.0 * float(np.log10(rms_val + 1e-12)), 1)

    # Normalize match scores against best eligible instrumental donor
    eligible_max = max(
        (v for sid, v in raw_scores.items() if not _excluded_auto_donor(sid)),
        default=0.0,
    ) or max(raw_scores.values(), default=1e-9) or 1e-9

    donors_list = []
    for sid in sorted(donor_envs.keys(), key=lambda s: (0 if _excluded_auto_donor(s) else 1, raw_scores[s]), reverse=True):
        is_excluded = _excluded_auto_donor(sid)
        score = min(1.0, raw_scores[sid] / (eligible_max + 1e-9))
        if is_excluded:
            score = min(0.28, score * 0.25)
        meta = STEM_META.get(sid, {"label": sid.title(), "color": "#38bdf8"})
        recommended = bool(not is_excluded and score >= 0.40 and raw_scores[sid] > noise_floor)
        donors_list.append(
            {
                "stem_id": sid,
                "label": meta["label"],
                "color": meta["color"],
                "match_score": round(float(score), 2),
                "bleed_db": bleed_dbs[sid],
                "recommended": recommended,
            }
        )

    return {
        "target_stem": target_id,
        "suggested_min_freq_hz": min_hz,
        "suggested_max_freq_hz": max_hz,
        "dropout_ranges": dropout_ranges,
        "donors": donors_list,
    }


def _compute_temporal_gate(
    target_env: np.ndarray,
    donors_env: np.ndarray,
    patch: RescuePatch,
    n_frames: int,
) -> np.ndarray:
    """Compute smooth temporal activation gate A(t) in [0, 1] across STFT frames."""
    dt = HOP / float(SR)
    if patch.scope == "whole_song":
        return np.ones(n_frames, dtype=np.float32)

    if patch.scope == "range" and patch.start_sec is not None and patch.end_sec is not None:
        times = np.arange(n_frames, dtype=np.float64) * dt
        gate = ((times >= patch.start_sec) & (times <= patch.end_sec)).astype(np.float64)
        smooth_n = max(3, int(round(0.08 / dt)))
        return np.clip(uniform_filter1d(gate, size=smooth_n, mode="nearest"), 0.0, 1.0).astype(np.float32)

    # Default "dropouts" scope: activate smoothly wherever target is weak relative to donor register energy
    smooth_n = max(3, int(round(0.18 / dt)))
    t_sm = uniform_filter1d(target_env.astype(np.float64), size=smooth_n, mode="nearest")
    d_sm = uniform_filter1d(donors_env.astype(np.float64), size=smooth_n, mode="nearest")

    nonzero = t_sm[t_sm > np.max(t_sm) * 0.04]
    active_ref = float(np.percentile(nonzero, 78)) if len(nonzero) >= 4 else float(np.max(t_sm) + 1e-6)

    # High when donor >> target AND target is below its normal active level
    deficit = np.clip(1.0 - (t_sm / (0.48 * active_ref + 1e-8)), 0.0, 1.0)
    dominance = np.clip((d_sm - 1.05 * t_sm) / (d_sm + 0.15 * active_ref + 1e-8), 0.0, 1.0)
    raw_gate = np.sqrt(deficit * dominance)
    # Boost strong dropouts cleanly to 1.0
    boosted = np.clip(raw_gate * 1.45, 0.0, 1.0)
    gate_smooth = uniform_filter1d(boosted, size=max(3, int(round(0.14 / dt))), mode="nearest")
    return np.clip(gate_smooth, 0.0, 1.0).astype(np.float32)


def _compute_harmonic_mask(
    S_donor_mono: np.ndarray,
    freqs: np.ndarray,
    min_hz: float,
    max_hz: float,
    temporal_gate: np.ndarray,
    include_harmonics: bool,
) -> np.ndarray:
    """Build 2D spectral+harmonic extraction mask M(f, t) in [0, 1] (unscaled by strength/gate)."""
    n_bins, n_frames = S_donor_mono.shape
    f_safe = np.maximum(1.0, freqs)

    # Smooth 4th-order Butterworth-like magnitude response (8th power in denominator -> -48 dB/octave)
    w_hi = 1.0 / (1.0 + (freqs / max(40.0, max_hz)) ** 8)
    if min_hz > 32.0:
        w_lo = 1.0 / (1.0 + (min_hz / f_safe) ** 8)
    else:
        w_lo = np.ones_like(freqs)
    w_reg = (w_lo * w_hi).astype(np.float32)  # (F,)

    mask_2d = np.broadcast_to(w_reg[:, None], (n_bins, n_frames)).copy()

    if not include_harmonics:
        return mask_2d

    # Track predominant fundamental f0(t) in [max(32, min_hz) .. max_hz] and add narrow 2*f0 & 3*f0 lobes
    f0_lo = max(32.0, min_hz)
    cand_bins = np.where((freqs >= f0_lo) & (freqs <= max_hz))[0]
    if len(cand_bins) < 3:
        return mask_2d

    mag = np.abs(S_donor_mono)
    df = float(freqs[1] - freqs[0])
    sigma2 = 20.0
    sigma3 = 25.0
    upper_harm_limit = min(4500.0, max_hz * 2.6)

    for t_idx in range(n_frames):
        if temporal_gate[t_idx] < 0.05:
            continue
        col = mag[:, t_idx]
        # Harmonic sum score H(b) = mag[b] + 0.5*mag[2b] + 0.25*mag[3b]
        b2 = np.minimum(n_bins - 1, cand_bins * 2)
        b3 = np.minimum(n_bins - 1, cand_bins * 3)
        h_score = col[cand_bins] + 0.5 * col[b2] + 0.25 * col[b3]
        best_local = int(np.argmax(h_score))
        best_val = float(h_score[best_local])
        med_val = float(np.median(h_score)) + 1e-9
        if best_val < med_val * 1.8:
            continue  # No salient pitched fundamental in this frame

        f0 = float(freqs[cand_bins[best_local]])
        for mult, weight, sig in ((2.0, 0.72, sigma2), (3.0, 0.42, sigma3)):
            fh = f0 * mult
            if fh > upper_harm_limit:
                continue
            center_bin = int(round(fh / df))
            half_w = int(round(2.5 * sig / df)) + 1
            b_lo = max(0, center_bin - half_w)
            b_hi = min(n_bins, center_bin + half_w + 1)
            lobe = weight * np.exp(-0.5 * ((freqs[b_lo:b_hi] - fh) / sig) ** 2).astype(np.float32)
            mask_2d[b_lo:b_hi, t_idx] = np.maximum(mask_2d[b_lo:b_hi, t_idx], lobe)

    return mask_2d


def apply_rescue_patches(
    stems: dict[str, np.ndarray],
    rescues: list[RescuePatch],
) -> dict[str, np.ndarray]:
    """Execute all declarative RescuePatch transfers with 100% lossless phase-exact sum conservation."""
    out = {k: v.copy() for k, v in stems.items()}
    if not rescues or not out:
        return out

    freqs = librosa.fft_frequencies(sr=SR, n_fft=N_FFT)

    for r in rescues:
        if r.target_stem not in out:
            continue
        valid_donors = [d for d in r.donor_stems if d in out and d != r.target_stem]
        if not valid_donors:
            continue

        target_arr = out[r.target_stem]
        n_ch, n_samples = target_arr.shape
        strength = float(np.clip(r.strength, 0.05, 1.0))

        t_env, _ = _band_envelope(target_arr.mean(axis=0), r.min_freq_hz, r.max_freq_hz)
        n_frames = len(t_env)

        donor_mono_stfts: dict[str, np.ndarray] = {}
        sum_donor_env = np.zeros(n_frames, dtype=np.float64)
        for d_id in valid_donors:
            d_env, d_stft_mono = _band_envelope(out[d_id].mean(axis=0), r.min_freq_hz, r.max_freq_hz)
            m = min(n_frames, len(d_env))
            sum_donor_env[:m] += d_env[:m]
            donor_mono_stfts[d_id] = d_stft_mono

        temporal_gate = _compute_temporal_gate(t_env, sum_donor_env, r, n_frames)
        if float(np.max(temporal_gate)) < 1e-3:
            continue

        for d_id in valid_donors:
            S_mono = donor_mono_stfts[d_id]
            df_frames = S_mono.shape[1]
            gate_aligned = np.zeros(df_frames, dtype=np.float32)
            m = min(df_frames, len(temporal_gate))
            gate_aligned[:m] = temporal_gate[:m]

            spec_mask = _compute_harmonic_mask(
                S_mono, freqs, r.min_freq_hz, r.max_freq_hz, gate_aligned, r.include_harmonics
            )
            total_mask = np.clip(strength * gate_aligned[None, :] * spec_mask, 0.0, 1.0)

            for ch in range(n_ch):
                S_ch = librosa.stft(out[d_id][ch], n_fft=N_FFT, hop_length=HOP)
                delta = librosa.istft(total_mask * S_ch, hop_length=HOP, length=n_samples).astype(np.float32)
                out[d_id][ch] -= delta
                out[r.target_stem][ch] += delta

    return out
