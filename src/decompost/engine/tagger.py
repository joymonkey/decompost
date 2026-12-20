"""Fast OpenMIC-2008 PaSST multi-label instrument tagger for pre-split inspection."""
from __future__ import annotations

import logging
import os
import threading
from typing import Callable

import librosa
import numpy as np
from scipy.signal import resample_poly

log = logging.getLogger("decompost")

TAGGER_SR = 32000

# Canonical alphabetical OpenMIC-2008 output order (20 classes)
OPENMIC_CLASSES: tuple[str, ...] = (
    "accordion",
    "banjo",
    "bass",
    "cello",
    "clarinet",
    "cymbals",
    "drums",
    "flute",
    "guitar",
    "mallet_percussion",
    "mandolin",
    "organ",
    "piano",
    "saxophone",
    "synthesizer",
    "trombone",
    "trumpet",
    "ukulele",
    "violin",
    "voice",
)

OPENMIC_META: dict[str, dict[str, str]] = {
    "trumpet": {"label": "Trumpet", "family": "brass"},
    "trombone": {"label": "Trombone", "family": "brass"},
    "saxophone": {"label": "Saxophone", "family": "brass"},
    "flute": {"label": "Flute", "family": "woodwind"},
    "clarinet": {"label": "Clarinet", "family": "woodwind"},
    "organ": {"label": "Organ", "family": "keys"},
    "piano": {"label": "Piano", "family": "keys"},
    "accordion": {"label": "Accordion", "family": "keys"},
    "synthesizer": {"label": "Synthesizer", "family": "synth"},
    "guitar": {"label": "Guitar", "family": "guitar"},
    "banjo": {"label": "Banjo", "family": "guitar"},
    "mandolin": {"label": "Mandolin", "family": "guitar"},
    "ukulele": {"label": "Ukulele", "family": "guitar"},
    "violin": {"label": "Violin", "family": "strings"},
    "cello": {"label": "Cello", "family": "strings"},
    "voice": {"label": "Vocals", "family": "vocals"},
    "drums": {"label": "Drums", "family": "drums"},
    "cymbals": {"label": "Cymbals / Hi-Hats", "family": "drums"},
    "mallet_percussion": {"label": "Mallet Percussion", "family": "drums"},
    "bass": {"label": "Bass", "family": "bass"},
}

TAGGER_OVERRIDE: Callable[[np.ndarray, int], dict[str, float]] | None = None

_TAGGER_LOCK = threading.Lock()
_TAGGER_BUNDLE: tuple | None = None


def _tag_conf_label(score: float) -> str:
    if score >= 0.55:
        return "strong"
    if score >= 0.38:
        return "moderate"
    return "faint"


def extract_active_windows_32k(
    audio: np.ndarray,
    sr: int = 44100,
    n_windows: int = 8,
    win_sec: float = 10.0,
    min_rms: float = 0.008,
) -> np.ndarray:
    """Resample `audio` to 32 kHz and slice up to `n_windows` evenly spaced active windows.

    Skipping silent windows (`rms < min_rms`, ~ -42 dBFS) prevents OpenMIC PaSST's fixed
    silence-prior bias from producing false positive instrument detections.
    """
    win_samples = int(round(win_sec * TAGGER_SR))
    if audio.size == 0:
        return np.zeros((0, win_samples), dtype=np.float32)

    mono = np.asarray(audio.mean(axis=0) if audio.ndim > 1 else audio, dtype=np.float32)
    if mono.size == 0:
        return np.zeros((0, win_samples), dtype=np.float32)

    if sr == TAGGER_SR:
        mono_32k = mono
    elif sr == 44100:
        mono_32k = resample_poly(mono, 320, 441).astype(np.float32)
    else:
        mono_32k = librosa.resample(mono, orig_sr=sr, target_sr=TAGGER_SR).astype(np.float32)

    if len(mono_32k) <= win_samples:
        starts = [0]
    else:
        max_start = len(mono_32k) - win_samples
        count = max(1, int(n_windows))
        starts = [int(round(i * max_start / max(1, count - 1))) for i in range(count)]

    windows: list[np.ndarray] = []
    for s in starts:
        w = mono_32k[s : s + win_samples]
        if len(w) < win_samples:
            w = np.pad(w, (0, win_samples - len(w)))
        rms = float(np.sqrt(np.mean(np.square(w), dtype=np.float64)))
        if rms >= min_rms:
            windows.append(w.astype(np.float32))

    if not windows:
        return np.zeros((0, win_samples), dtype=np.float32)
    return np.stack(windows, axis=0)


def _get_openmic_passt():
    global _TAGGER_BUNDLE
    if _TAGGER_BUNDLE is not None:
        return _TAGGER_BUNDLE
    with _TAGGER_LOCK:
        if _TAGGER_BUNDLE is not None:
            return _TAGGER_BUNDLE
        import torch
        from hear21passt.base import get_model_passt
        from hear21passt.models.preprocess import AugmentMelSTFT

        device = "cuda" if torch.cuda.is_available() else "cpu"
        mel = AugmentMelSTFT(
            n_mels=128,
            sr=TAGGER_SR,
            win_length=800,
            hopsize=320,
            n_fft=1024,
            freqm=0,
            timem=0,
            htk=False,
            fmin=0.0,
            fmax=15000,
            norm=1,
            fmin_aug_range=1,
            fmax_aug_range=1,
        )
        net = get_model_passt(arch="openmic", n_classes=20)
        mel.to(device).eval()
        net.to(device).eval()
        _TAGGER_BUNDLE = (mel, net, device)
        return _TAGGER_BUNDLE


def tag_stem_instruments(audio: np.ndarray, sr: int = 44100) -> dict[str, float]:
    """Return `{instrument_id: max_probability}` across active 10s windows using OpenMIC-2008 PaSST."""
    if TAGGER_OVERRIDE is not None:
        return dict(TAGGER_OVERRIDE(audio, sr))

    if os.environ.get("DECOMPOST_DISABLE_NEURAL_TAGGER") == "1":
        return {}

    from . import separator as sep_mod

    if sep_mod.MODEL_RUNNER_OVERRIDE is not None:
        return {}

    windows = extract_active_windows_32k(audio, sr=sr)
    if windows.shape[0] == 0:
        return {}

    try:
        import torch

        mel, net, device = _get_openmic_passt()
        with torch.no_grad():
            x = torch.from_numpy(windows).to(device)
            specs = mel(x).unsqueeze(1)
            logits, _ = net(specs)
            probs = torch.sigmoid(logits).cpu().numpy()
        p_max = probs.max(axis=0)
        return {OPENMIC_CLASSES[i]: float(p_max[i]) for i in range(len(OPENMIC_CLASSES))}
    except Exception as exc:
        log.warning("OpenMIC PaSST instrument tagger unavailable: %s", exc)
        return {}


def format_detected_instruments(
    raw_scores: dict[str, float],
    threshold: float = 0.30,
    limit: int = 8,
) -> list[dict]:
    """Filter, rank, and enrich raw tagger probabilities for API/UI display."""
    items = [
        (k, float(v))
        for k, v in raw_scores.items()
        if k in OPENMIC_META and float(v) >= threshold
    ]
    items.sort(key=lambda kv: kv[1], reverse=True)
    out: list[dict] = []
    for k, v in items[:limit]:
        meta = OPENMIC_META[k]
        out.append(
            {
                "id": k,
                "label": meta["label"],
                "family": meta["family"],
                "score": round(v, 2),
                "confidence": _tag_conf_label(v),
            }
        )
    return out
