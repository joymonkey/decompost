"""Pure-PyTorch Banquet (Query-based Bandit) inference runner and checkpoint manager."""
from __future__ import annotations

import logging
import urllib.request
from pathlib import Path
from typing import Callable

import librosa
import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d, uniform_filter1d

from .bandit import PasstFiLMConditionedBandit

log = logging.getLogger("decompost")

BANQUET_MODEL_ID = "banquet_ev-pre-aug.ckpt"
BANQUET_CKPT_URLS = (
    "https://zenodo.org/api/records/13694558/files/ev-pre-aug.ckpt/content",
    "https://zenodo.org/records/13694558/files/ev-pre-aug.ckpt?download=1",
)
QUERY_TARGET_SAMPLES = 44100 * 10  # 10 seconds at 44.1 kHz

ProgressFn = Callable[[int, str, str], None]


def ensure_banquet_checkpoint(
    models_dir: Path,
    progress_cb: Callable[[int, str], None] | None = None,
) -> Path:
    """Download the recommended Banquet checkpoint (ev-pre-aug.ckpt) atomically if missing."""
    models_dir.mkdir(parents=True, exist_ok=True)
    dest = models_dir / BANQUET_MODEL_ID
    if dest.exists() and dest.stat().st_size > 100:
        return dest

    tmp = models_dir / f"{BANQUET_MODEL_ID}.tmp"
    last_err: Exception | None = None
    for url in BANQUET_CKPT_URLS:
        log.info("Downloading Banquet checkpoint from %s ...", url)
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "decompost"})
            with urllib.request.urlopen(req, timeout=300) as resp, open(tmp, "wb") as out:
                total = int(resp.headers.get("Content-Length") or 0)
                downloaded = 0
                last_pct = -1
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
                    downloaded += len(chunk)
                    if progress_cb and total > 0:
                        pct = int(min(100, downloaded * 100 // total))
                        if pct >= last_pct + 2 or pct == 100:
                            last_pct = pct
                            mb_done = downloaded / (1024 * 1024)
                            mb_total = total / (1024 * 1024)
                            progress_cb(
                                pct,
                                f"Downloading Banquet weights ({mb_done:.0f} / {mb_total:.0f} MB)...",
                            )
            if tmp.stat().st_size <= 100:
                raise RuntimeError("Downloaded checkpoint file is unexpectedly empty.")
            tmp.replace(dest)
            return dest
        except Exception as exc:
            last_err = exc
            log.warning("Banquet download failed from %s: %s", url, exc)
            tmp.unlink(missing_ok=True)

    raise RuntimeError(f"Failed to download Banquet checkpoint: {last_err}")


def prepare_query_audio(query_audio: np.ndarray, target_samples: int = QUERY_TARGET_SAMPLES) -> np.ndarray:
    """Normalize a stereo `(2, Q)` query clip to exact 10 s length via tiling or truncation."""
    if query_audio.ndim == 1:
        q = np.stack([query_audio, query_audio], axis=0)
    else:
        q = query_audio[:2]
        if q.shape[0] == 1:
            q = np.vstack([q, q])

    q_len = q.shape[1]
    if q_len == 0:
        return np.zeros((2, target_samples), dtype=np.float32)
    if q_len > target_samples:
        return q[:, :target_samples].astype(np.float32)
    if q_len < target_samples:
        reps = target_samples // q_len + 1
        return np.tile(q, (1, reps))[:, :target_samples].astype(np.float32)
    return q.astype(np.float32)


def build_banquet_model() -> PasstFiLMConditionedBandit:
    """Instantiate PasstFiLMConditionedBandit with the exact `bandit-query-pre.yml` hyperparameters."""
    return PasstFiLMConditionedBandit(
        in_channel=2,
        band_type="musical",
        n_bands=64,
        additive_film=True,
        multiplicative_film=True,
        film_depth=2,
        n_sqm_modules=8,
        emb_dim=128,
        rnn_dim=256,
        bidirectional=True,
        rnn_type="GRU",
        mlp_dim=512,
        hidden_activation="Tanh",
        hidden_activation_kwargs=None,
        complex_mask=True,
        use_freq_weights=True,
        n_fft=2048,
        win_length=2048,
        hop_length=512,
        window_fn="hann_window",
        wkwargs=None,
        power=None,
        center=True,
        normalized=True,
        pad_mode="reflect",
        onesided=True,
        fs=44100,
        pretrain_encoder=None,
        freeze_encoder=False,
    )


def infer_banquet_chunked(
    model,
    mixture: np.ndarray,
    query_audio: np.ndarray,
    chunk_size: int = 264600,
    hop_size: int = 132300,
    device: str = "cpu",
    chunk_progress_cb: Callable[[int, int], None] | None = None,
) -> np.ndarray:
    """Run overlap-add chunked Banquet query separation reusing a single PaSST query embedding.

    Runs in full float32 to avoid ComplexHalf STFT/iSTFT issues on CUDA.

    Inputs:
      - `mixture`: (2, N) float32 stereo audio at 44.1 kHz
      - `query_audio`: (2, Q) float32 audio example clip at 44.1 kHz
    Returns `(2, N)` float32 extracted stem estimate.
    """
    n_channels, n_samples = mixture.shape
    if n_samples == 0:
        return np.zeros((n_channels, 0), dtype=np.float32)

    chunk_size = max(512, int(chunk_size))
    hop_size = max(512, min(chunk_size, int(hop_size)))

    win = np.ones(chunk_size, dtype=np.float32)
    fade = max(1, chunk_size // 10)
    ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
    win[:fade] = ramp
    win[-fade:] = ramp[::-1]
    win = np.maximum(win, 1e-4)

    if n_samples <= chunk_size:
        starts = [0]
    else:
        starts = list(range(0, n_samples - chunk_size + 1, hop_size))
        if starts[-1] + chunk_size < n_samples:
            starts.append(n_samples - chunk_size)

    query_10s = prepare_query_audio(query_audio, QUERY_TARGET_SAMPLES)
    out_acc = np.zeros((n_channels, n_samples), dtype=np.float32)
    weight_acc = np.zeros(n_samples, dtype=np.float32)

    model.eval()
    with torch.no_grad():
        q_tensor = torch.from_numpy(query_10s[None]).to(device)
        w = model.query_encoder(q_tensor)

        total_chunks = len(starts)
        for idx, start in enumerate(starts, start=1):
            end = min(n_samples, start + chunk_size)
            valid = end - start
            chunk = mixture[:, start:end]
            if valid < chunk_size:
                chunk = np.pad(chunk, ((0, 0), (0, chunk_size - valid)))
            x = torch.from_numpy(chunk[None]).to(device)
            est = model.separate_with_embedding(x, w)
            est_np = est[0].float().cpu().numpy()
            if est_np.ndim == 1:
                est_np = np.stack([est_np, est_np], axis=0)
            copy_len = min(valid, est_np.shape[-1])
            wv = win[:copy_len]
            out_acc[:, start:start + copy_len] += est_np[:, :copy_len] * wv[None, :]
            weight_acc[start:start + copy_len] += wv
            if chunk_progress_cb:
                chunk_progress_cb(idx, total_chunks)

    out_acc /= np.maximum(weight_acc[None, :], 1e-8)
    return out_acc.astype(np.float32)


def normalize_query_loudness(
    query_audio: np.ndarray,
    target_rms: float = 0.02,
    max_gain: float = 10.0,
) -> np.ndarray:
    """Boost quiet query clips toward `target_rms` (without clipping) so PaSST sees clean levels."""
    q = np.asarray(query_audio, dtype=np.float32)
    if q.size == 0:
        return q
    rms = float(np.sqrt(np.mean(np.square(q), dtype=np.float64)))
    peak = float(np.max(np.abs(q)))
    if 1e-6 < rms < target_rms:
        gain = min(max_gain, target_rms / rms)
        if peak * gain > 0.95:
            gain = max(1.0, 0.95 / max(peak, 1e-6))
        return (q * gain).astype(np.float32)
    return q


def compute_spectral_prototype_mask(
    mixture: np.ndarray,
    query_audio: np.ndarray,
    sr: int = 44100,
    n_fft: int = 2048,
    hop_length: int = 512,
) -> np.ndarray:
    """Compute a `(F, T_mix)` time-frequency soft mask matching the query's spectral timbre."""
    n_freqs = n_fft // 2 + 1
    if mixture.size == 0 or query_audio.size == 0 or mixture.shape[1] == 0 or query_audio.shape[1] == 0:
        return np.zeros((n_freqs, 1), dtype=np.float32)

    mix_pad = "constant" if mixture.shape[1] <= n_fft else "reflect"
    q_pad = "constant" if query_audio.shape[1] <= n_fft else "reflect"

    mix_L = mixture[0]
    mix_R = mixture[1] if mixture.shape[0] > 1 else mixture[0]
    q_L = query_audio[0]
    q_R = query_audio[1] if query_audio.shape[0] > 1 else query_audio[0]

    S_L = librosa.stft(mix_L, n_fft=n_fft, hop_length=hop_length, pad_mode=mix_pad)
    S_R = librosa.stft(mix_R, n_fft=n_fft, hop_length=hop_length, pad_mode=mix_pad)
    Q_L = librosa.stft(q_L, n_fft=n_fft, hop_length=hop_length, pad_mode=q_pad)
    Q_R = librosa.stft(q_R, n_fft=n_fft, hop_length=hop_length, pad_mode=q_pad)

    mag_mix = np.sqrt(0.5 * (np.abs(S_L) ** 2 + np.abs(S_R) ** 2)).astype(np.float32)
    mag_q = np.sqrt(0.5 * (np.abs(Q_L) ** 2 + np.abs(Q_R) ** 2)).astype(np.float32)
    t_mix = mag_mix.shape[1]

    mel_fb = librosa.filters.mel(
        sr=sr, n_fft=n_fft, n_mels=64, fmin=40.0, fmax=min(16000.0, sr * 0.48)
    ).astype(np.float32)
    M_mix = mel_fb @ (mag_mix ** 2)
    M_q = mel_fb @ (mag_q ** 2)

    q_energy = np.sum(M_q, axis=0)
    q_max_e = float(np.max(q_energy)) if q_energy.size > 0 else 0.0
    if q_max_e <= 1e-12:
        return np.zeros((n_freqs, t_mix), dtype=np.float32)

    thresh = max(1e-12, float(np.percentile(q_energy, 35)) * 0.5)
    active_idx = np.flatnonzero(q_energy >= thresh)
    if active_idx.size == 0:
        active_idx = np.array([int(np.argmax(q_energy))], dtype=np.int64)

    M_q_act = M_q[:, active_idx]

    # 4-band octave tonality/spectral-crest features distinguish broadband wind/FX noise from tonal harmonics
    def _tonality_feats(mag: np.ndarray) -> np.ndarray:
        n_bins = mag.shape[0]
        bands = [(4, 16), (16, 60), (60, 240), (240, min(750, n_bins))]
        feats: list[np.ndarray] = []
        for b0, b1 in bands:
            if b1 <= b0:
                feats.append(np.zeros(mag.shape[1], dtype=np.float32))
                continue
            sub = mag[b0:b1] + 1e-10
            log_gm = np.mean(np.log(sub), axis=0)
            log_am = np.log(np.mean(sub, axis=0))
            feats.append(np.clip((log_am - log_gm) * 3.5, 0.0, 12.0).astype(np.float32))
        return np.stack(feats, axis=0)

    T_q = _tonality_feats(mag_q[:, active_idx])
    T_m = _tonality_feats(mag_mix)

    V_q = gaussian_filter1d(
        np.log1p((M_q_act / (np.mean(M_q_act, axis=0, keepdims=True) + 1e-10)) * 10.0),
        sigma=0.65,
        axis=0,
    )
    V_m = gaussian_filter1d(
        np.log1p((M_mix / (np.mean(M_mix, axis=0, keepdims=True) + 1e-10)) * 10.0),
        sigma=0.65,
        axis=0,
    )
    F_q = np.vstack([V_q, T_q * 2.2])
    F_m = np.vstack([V_m, T_m * 2.2])

    Q_norm = F_q / (np.linalg.norm(F_q, axis=0, keepdims=True) + 1e-8)
    if Q_norm.shape[1] > 256:
        cols = np.linspace(0, Q_norm.shape[1] - 1, 256, dtype=np.int64)
        Q_norm = Q_norm[:, cols]
    M_norm = F_m / (np.linalg.norm(F_m, axis=0, keepdims=True) + 1e-8)

    sim_mat = Q_norm.T @ M_norm  # (K_q, T_mix)
    k = max(1, min(5, Q_norm.shape[1] // 4))
    frame_sim = np.partition(sim_mat, -k, axis=0)[-k:].mean(axis=0)
    self_mat = Q_norm.T @ Q_norm
    q_self = float(np.median(np.partition(self_mat, -k, axis=0)[-k:].mean(axis=0)))

    smooth_sim = uniform_filter1d(frame_sim.astype(np.float32), size=9, mode="nearest")
    hi = float(np.clip(q_self * 0.94, 0.74, 0.87))
    lo = float(max(0.60, hi - 0.13))
    time_gate = (np.clip((smooth_sim - lo) / max(hi - lo, 1e-4), 0.0, 1.0) ** 2.0).astype(np.float32)

    mix_energy = np.sum(M_mix, axis=0)
    mix_max_e = float(np.max(mix_energy)) if mix_energy.size > 0 else 0.0
    time_gate *= (mix_energy > mix_max_e * 1e-6).astype(np.float32)

    q_mel_norm = M_q_act / (np.max(M_q_act, axis=0, keepdims=True) + 1e-10)
    mel_env = gaussian_filter1d(np.percentile(q_mel_norm, 85, axis=1).astype(np.float32), sigma=0.9)
    mel_env /= max(float(np.max(mel_env)), 1e-6)
    mel_w = np.clip((mel_env - 0.05) * 1.25, 0.0, 1.0)
    freq_weight = np.clip((mel_fb.T @ mel_w) / (np.sum(mel_fb, axis=0) + 1e-8), 0.0, 1.0).astype(np.float32)

    return (freq_weight[:, None] * time_gate[None, :]).astype(np.float32)


def spectral_prototype_extract(
    mixture: np.ndarray,
    query_audio: np.ndarray,
    sr: int = 44100,
    n_fft: int = 2048,
    hop_length: int = 512,
) -> np.ndarray:
    """Extract passages matching `query_audio`'s spectral timbre from stereo `(2, N)` `mixture`."""
    n_channels, n_samples = mixture.shape
    if n_samples == 0 or query_audio.size == 0 or query_audio.shape[1] == 0:
        return np.zeros((n_channels, n_samples), dtype=np.float32)

    mask_ft = compute_spectral_prototype_mask(mixture, query_audio, sr=sr, n_fft=n_fft, hop_length=hop_length)
    pad_mode = "constant" if n_samples <= n_fft else "reflect"
    out = np.zeros((n_channels, n_samples), dtype=np.float32)
    for ch in range(n_channels):
        S_ch = librosa.stft(mixture[ch], n_fft=n_fft, hop_length=hop_length, pad_mode=pad_mode)
        rec = librosa.istft(mask_ft * S_ch, hop_length=hop_length, win_length=n_fft, length=n_samples)
        out[ch] = rec.astype(np.float32)
    return out


def anchor_reference_slice(
    extracted: np.ndarray,
    source_audio: np.ndarray,
    s0: int,
    s1: int,
    crossfade_ms: float = 15.0,
    sr: int = 44100,
) -> np.ndarray:
    """Blend `[s0:s1]` cleanly to 100% of `source_audio` using raised-cosine crossfade edges."""
    n_samples = source_audio.shape[1]
    s0 = max(0, min(n_samples, int(s0)))
    s1 = max(s0, min(n_samples, int(s1)))
    if s1 <= s0:
        return extracted.astype(np.float32, copy=True)

    seg_len = s1 - s0
    w = np.ones(seg_len, dtype=np.float32)
    fade = min(int(round(crossfade_ms * 0.001 * sr)), seg_len // 3)
    if fade > 1:
        ramp = (0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, fade, dtype=np.float32))).astype(np.float32)
        if s0 > 0:
            w[:fade] = ramp
        if s1 < n_samples:
            w[-fade:] = ramp[::-1]

    out = extracted.astype(np.float32, copy=True)
    out[:, s0:s1] = w[None, :] * source_audio[:, s0:s1] + (1.0 - w[None, :]) * out[:, s0:s1]
    return out


def run_banquet_query_separation(
    mixture: np.ndarray,
    query_audio: np.ndarray,
    models_dir: Path,
    progress: ProgressFn | None = None,
    anchor_range: tuple[int, int] | None = None,
) -> dict[str, np.ndarray]:
    """Load Banquet weights, extract the queried instrument from `mixture`, and return `{extracted, remainder}`.

    Uses query loudness normalization, self-calibrating STFT fusion with a Mel/STFT spectral-prototype
    fallback for out-of-distribution sounds (e.g. foley FX, flute), and optional reference-slice anchoring.
    """
    def _dl_cb(dl_pct: int, detail: str) -> None:
        if progress:
            mapped = 12 + int(dl_pct * 0.28)  # 12% -> 40%
            progress(mapped, "Downloading Banquet AI model", detail)

    ckpt_path = ensure_banquet_checkpoint(models_dir, progress_cb=_dl_cb)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if progress:
        progress(45, "Loading Banquet AI model", f"Initializing PaSST + Bandit on {device.upper()}...")
    log.info("Running Banquet query-based separation on %s ...", device)
    model = build_banquet_model()
    state = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    cleaned_sd = {
        (k[6:] if k.startswith("model.") else k): v
        for k, v in state.items()
    }
    model.load_state_dict(cleaned_sd, strict=True)
    model.to(device)
    model.eval()

    def _chunk_cb(idx: int, total: int) -> None:
        if progress:
            mapped = 50 + int((idx / max(1, total)) * 32)  # 50% -> 82%
            progress(mapped, "Running Banquet AI Query Separator", f"Processing chunk {idx} / {total}...")

    norm_query = normalize_query_loudness(query_audio)

    try:
        banquet_est = infer_banquet_chunked(
            model,
            mixture,
            norm_query,
            device=device,
            chunk_progress_cb=_chunk_cb,
        )
        if anchor_range is not None:
            a0 = max(0, min(mixture.shape[1], int(anchor_range[0])))
            a1 = max(a0 + 1, min(mixture.shape[1], int(anchor_range[1])))
            q_ref = mixture[:, a0:a1]
            b_ref = banquet_est[:, a0:a1]
        else:
            q_ref = query_audio
            b_ref = infer_banquet_chunked(model, query_audio, norm_query, device=device)
    finally:
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    q_rms = float(np.sqrt(np.mean(np.square(q_ref), dtype=np.float64)))
    b_rms = float(np.sqrt(np.mean(np.square(b_ref), dtype=np.float64)))
    recall = (b_rms / max(q_rms, 1e-8)) if q_rms > 1e-7 else 1.0
    log.info("Banquet query self-recall=%.3f (q_rms=%.5f, b_rms=%.5f)", recall, q_rms, b_rms)

    if recall >= 0.75:
        extracted = banquet_est.astype(np.float32)
    else:
        n_channels, n_samples = mixture.shape
        spec_mask = (
            compute_spectral_prototype_mask(mixture, query_audio)
            if recall < 0.55
            else None
        )
        pad_mode = "constant" if n_samples <= 2048 else "reflect"
        fused_channels: list[np.ndarray] = []
        for ch in range(n_channels):
            S_mix = librosa.stft(mixture[ch], n_fft=2048, hop_length=512, pad_mode=pad_mode)
            S_banq = librosa.stft(banquet_est[ch], n_fft=2048, hop_length=512, pad_mode=pad_mode)
            r_b_raw = np.abs(S_banq) / (np.abs(S_mix) + 1e-8)
            g_b = min(4.0, 0.85 / recall) if recall >= 0.10 else 2.0
            r_b = np.clip(r_b_raw * g_b, 0.0, 1.0)
            if recall >= 0.55 or spec_mask is None:
                mask = r_b
            else:
                w_b = float(np.clip((recall - 0.08) / 0.47, 0.0, 1.0))
                r_b_conf = np.where(r_b_raw >= 0.08, np.clip(r_b_raw * 2.2, 0.0, 1.0), 0.0)
                mask = np.clip(
                    np.maximum(np.maximum(w_b * r_b, r_b_conf), (1.0 - 0.5 * w_b) * spec_mask),
                    0.0,
                    1.0,
                )
            extracted_ch = librosa.istft(mask * S_mix, hop_length=512, win_length=2048, length=n_samples)
            fused_channels.append(extracted_ch.astype(np.float32))
        extracted = np.stack(fused_channels, axis=0).astype(np.float32)

    if anchor_range is not None:
        extracted = anchor_reference_slice(extracted, mixture, anchor_range[0], anchor_range[1])

    remainder = (mixture - extracted).astype(np.float32)
    return {"extracted": extracted.astype(np.float32), "remainder": remainder}
