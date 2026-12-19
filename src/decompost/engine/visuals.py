"""Waveform envelope and Mel-spectrogram heatmap cache generator for DAW lanes."""
from __future__ import annotations

import base64
import json
from pathlib import Path

import librosa
import numpy as np

from ..config import SR


def compute_audio_metrics(stereo: np.ndarray) -> tuple[float, float]:
    """Return (rms_db, peak_db) for a stereo signal."""
    rms = float(np.sqrt(np.mean(stereo ** 2))) + 1e-12
    peak = float(np.max(np.abs(stereo))) + 1e-12
    return round(20.0 * np.log10(rms), 1), round(20.0 * np.log10(peak), 1)


def compute_lane_visual(stereo: np.ndarray, n_wave_bins: int = 1600, n_spec_cols: int = 420, n_mels: int = 48) -> dict:
    """Compute high-resolution waveform peaks + base64 uint8 Mel-spectrogram matrix."""
    mono = stereo.mean(axis=0) if stereo.ndim > 1 else stereo
    n = len(mono)
    if n == 0:
        return {"peaks": [], "spec_b64": "", "spec_rows": n_mels, "spec_cols": 0}

    # 1. Waveform peak envelope (absolute normalized + true scale factor so quiet stems still look truthful)
    edges = np.linspace(0, n, min(n_wave_bins, max(64, n)) + 1, dtype=int)
    peaks = [float(np.max(np.abs(mono[a:b]))) if b > a else 0.0 for a, b in zip(edges[:-1], edges[1:])]
    max_p = max(peaks) if peaks else 1.0
    norm_scale = max(0.18, max_p)  # prevent dead-silent stems from blowing up noise to 100% height
    wave_vals = [round(min(1.0, v / norm_scale), 3) for v in peaks]

    # 2. Compact 48-band log-Mel spectrogram (stored row-major low-to-high freq, uint8 0..255)
    hop = max(256, n // max(32, n_spec_cols))
    mel = librosa.feature.melspectrogram(y=mono, sr=SR, n_fft=2048, hop_length=hop, n_mels=n_mels, fmax=16000)
    mel_db = librosa.power_to_db(mel + 1e-10, ref=1.0)
    # Map [-75 dB .. -5 dB] -> [0 .. 255]
    scaled = np.clip((mel_db + 75.0) / 70.0, 0.0, 1.0)
    u8 = (scaled * 255.0).astype(np.uint8)
    cols = int(u8.shape[1])
    b64 = base64.b64encode(u8.tobytes()).decode("ascii")

    return {
        "peaks": wave_vals,
        "peak_max": round(float(max_p), 4),
        "spec_b64": b64,
        "spec_rows": n_mels,
        "spec_cols": cols,
    }


def save_visuals_cache(project_dir: Path, visuals: dict[str, dict]) -> None:
    out_dir = project_dir / "rendered_stems"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "visuals.json").write_text(json.dumps(visuals), encoding="utf-8")


def load_visuals_cache(project_dir: Path) -> dict[str, dict]:
    p = project_dir / "rendered_stems" / "visuals.json"
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))
