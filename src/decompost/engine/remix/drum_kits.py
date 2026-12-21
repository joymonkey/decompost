"""Pluggable drum kit registry: 6 built-in procedural kits + drop-in WAV/FLAC sample folders.

Each kit exposes a GM MIDI note map (`gm_midi_map`) derived from Module 2's `DRUM_KIT_META`
so future SoundFont (`.sf2`) / FluidSynth backends can implement `DrumKitBackend` directly.
"""
from __future__ import annotations

import json
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import librosa
import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfilt

from ...config import KITS_DIR, SR
from ...models.remix import DrumKitCategory
from ...models.score import DrumPiece
from ..score.drums import DRUM_KIT_META

KitBackendType = Literal["procedural", "sample_folder", "soundfont"]

# Canonical GM MIDI drum note mapping shared with Module 2 and future SoundFont backends
DEFAULT_GM_MIDI_MAP: dict[str, int] = {
    "kick": int(DRUM_KIT_META["kick"]["midi"]),               # 36
    "snare": int(DRUM_KIT_META["snare"]["midi"]),             # 38
    "tom_floor": int(DRUM_KIT_META["tom_floor"]["midi"]),     # 41
    "hihat": int(DRUM_KIT_META["hihat"]["midi"]),             # 42
    "hihat_open": int(DRUM_KIT_META["hihat"]["midi_open"]),   # 46
    "tom_high": int(DRUM_KIT_META["tom_high"]["midi"]),       # 48
    "crash": int(DRUM_KIT_META["crash"]["midi"]),             # 49
    "ride": int(DRUM_KIT_META["ride"]["midi"]),               # 51
}

_SAMPLE_FILENAME_CANDIDATES: dict[str, list[str]] = {
    "kick": ["kick", "bd", "bassdrum", "bass_drum"],
    "snare": ["snare", "sd"],
    "hihat": ["hihat_closed", "hihat", "hh_closed", "hh", "closed_hat", "hat"],
    "hihat_open": ["hihat_open", "hh_open", "open_hat", "oh"],
    "crash": ["crash", "cc"],
    "ride": ["ride", "rd"],
    "tom_high": ["tom_high", "tom1", "high_tom", "t1", "tom"],
    "tom_floor": ["tom_floor", "floor_tom", "tom_low", "ft"],
}
_SAMPLE_EXTS = (".wav", ".flac")


def get_kits_root() -> Path:
    env_dir = os.environ.get("DECOMPOST_KITS_DIR")
    return Path(env_dir).resolve() if env_dir else KITS_DIR


@dataclass
class DrumKitInfo:
    id: str
    name: str
    category: DrumKitCategory
    backend: KitBackendType
    description: str
    accent_color: str
    gm_midi_map: dict[str, int] = field(default_factory=lambda: dict(DEFAULT_GM_MIDI_MAP))

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "category": self.category,
            "backend": self.backend,
            "description": self.description,
            "accent_color": self.accent_color,
            "gm_midi_map": dict(self.gm_midi_map),
        }


class DrumKitBackend(ABC):
    info: DrumKitInfo

    @abstractmethod
    def render_hit(
        self,
        piece: DrumPiece,
        symbol: str = "o",
        velocity: float = 0.85,
        sr: int = SR,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """Render a single stereo (N, 2) float32 drum hit in [-1, 1]."""


# --------------------------------------------------------------------------- DSP helpers

def _time(dur: float, sr: int) -> np.ndarray:
    n = max(1, int(round(dur * sr)))
    return np.arange(n, dtype=np.float32) / float(sr)


def _sweep_phase(f0: float, f1: float, tau: float, t: np.ndarray) -> np.ndarray:
    """Instantaneous phase for exponential pitch sweep from f0 down to f1."""
    freq = f1 + (f0 - f1) * np.exp(-t / max(tau, 1e-4))
    return (2.0 * np.pi * np.cumsum(freq) / max(1.0, 1.0 / (t[1] - t[0]) if len(t) > 1 else SR)).astype(np.float32)


def _tri(phase: np.ndarray) -> np.ndarray:
    return (2.0 / np.pi * np.arcsin(np.sin(phase))).astype(np.float32)


def _square(phase: np.ndarray) -> np.ndarray:
    return np.where(np.sin(phase) >= 0.0, 1.0, -1.0).astype(np.float32)


def _safe_norm_freq(freq_hz: float, sr: int) -> float:
    nyq = 0.5 * sr
    return float(np.clip(freq_hz / nyq, 1e-4, 0.96))


def _filter(x: np.ndarray, btype: str, cutoff, sr: int, order: int = 4) -> np.ndarray:
    if len(x) < 16:
        return x.astype(np.float32)
    if btype == "band":
        lo = _safe_norm_freq(cutoff[0], sr)
        hi = _safe_norm_freq(cutoff[1], sr)
        if hi <= lo + 1e-4:
            return x.astype(np.float32)
        wn = [lo, hi]
    else:
        wn = _safe_norm_freq(float(cutoff), sr)
    sos = butter(order, wn, btype=btype, output="sos")
    return sosfilt(sos, x).astype(np.float32)


def _bitcrush(x: np.ndarray, bits: int = 6, hold: int = 4) -> np.ndarray:
    y = x.astype(np.float32)
    if hold > 1 and len(y) > hold:
        idx = (np.arange(len(y)) // hold) * hold
        y = y[idx]
    levels = float(2 ** max(1, bits - 1))
    return (np.round(y * levels) / levels).astype(np.float32)


def _lfsr_noise(n: int, hold: int, rng: np.random.Generator) -> np.ndarray:
    """Stepped pseudo-LFSR noise for NES / Game Boy percussion character."""
    step = max(1, hold)
    m = max(1, (n + step - 1) // step)
    raw = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=m)
    return np.repeat(raw, step)[:n].astype(np.float32)


def _stereo_spread(mono: np.ndarray, width_ms: float, sr: int, flip: bool = False) -> np.ndarray:
    """Create gentle stereo width via micro-delay Haas spread."""
    n = len(mono)
    out = np.empty((n, 2), dtype=np.float32)
    delay = int(round(max(0.0, width_ms) * 0.001 * sr))
    if delay <= 0 or n <= delay:
        out[:, 0] = mono
        out[:, 1] = mono
        return out
    delayed = np.zeros(n, dtype=np.float32)
    delayed[delay:] = mono[:-delay] * 0.92
    if flip:
        out[:, 0] = delayed
        out[:, 1] = mono
    else:
        out[:, 0] = mono
        out[:, 1] = delayed
    return out


def _metallic_cluster(t: np.ndarray, base_freqs: list[float]) -> np.ndarray:
    """Classic TR-808 6-oscillator inharmonic metallic square cluster."""
    sig = np.zeros_like(t, dtype=np.float32)
    for f in base_freqs:
        sig += _square(2.0 * np.pi * f * t)
    return sig / float(max(1, len(base_freqs)))


def _vel_gain(velocity: float, symbol: str = "o", floor: float = 0.25) -> float:
    v = float(np.clip(velocity, 0.05, 1.0))
    gain = floor + (1.0 - floor) * (v ** 1.15)
    if symbol == "O":
        gain = min(1.25, gain * 1.16)
    elif symbol == "g":
        gain *= 0.44
    return float(gain)


def _finish(audio: np.ndarray, gain: float) -> np.ndarray:
    y = np.nan_to_num(audio.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    if peak > 0.85:
        y = y * (0.85 / peak)
    y = y * float(np.clip(gain, 0.0, 1.15))
    return np.clip(y, -0.98, 0.98).astype(np.float32)


def _piece_is_open_hh(piece: DrumPiece, symbol: str) -> bool:
    return piece == "hihat" and symbol == "o"


# --------------------------------------------------------------------------- 1. 8-Bit Chiptune

class Chiptune8BitKit(DrumKitBackend):
    info = DrumKitInfo(
        id="chiptune_8bit",
        name="8-Bit Chiptune",
        category="chiptune",
        backend="procedural",
        description="NES & Game Boy style triangle pitch-drop kicks, LFSR noise snares & stepped hats.",
        accent_color="#2dd4bf",
    )

    def render_hit(self, piece: DrumPiece, symbol: str = "o", velocity: float = 0.85, sr: int = SR, rng=None) -> np.ndarray:
        rng = rng or np.random.default_rng(101)
        g = _vel_gain(velocity, symbol)
        if piece == "kick":
            t = _time(0.20, sr)
            # Stepped triangle sweep gives unmistakable NES kick punch
            ph = _sweep_phase(220.0, 48.0, 0.032, t)
            env = np.exp(-t / 0.075) * (1.0 - np.exp(-t / 0.0015))
            click = _lfsr_noise(len(t), 3, rng) * np.exp(-t / 0.008) * 0.45
            mono = _bitcrush((_tri(ph) * 0.95 + click) * env, bits=5, hold=3)
            return _finish(_stereo_spread(mono, 0.0, sr), g * 0.98)

        if piece == "snare":
            dur = 0.14 if symbol == "g" else 0.24
            t = _time(dur, sr)
            tone_ph = _sweep_phase(285.0, 130.0, 0.028, t)
            tone = _tri(tone_ph) * np.exp(-t / 0.045) * (0.35 if symbol == "g" else 0.55)
            hold = 6 if symbol == "g" else 4
            noise = _lfsr_noise(len(t), hold, rng) * np.exp(-t / (0.045 if symbol == "g" else 0.095))
            noise = _filter(noise, "band", (650.0, 6200.0), sr, order=2)
            mono = _bitcrush(tone + noise * 0.95, bits=4, hold=3)
            return _finish(_stereo_spread(mono, 0.6, sr), g * 0.92)

        if _piece_is_open_hh(piece, symbol):
            t = _time(0.32, sr)
            noise = _lfsr_noise(len(t), 2, rng) * np.exp(-t / 0.12)
            mono = _bitcrush(_filter(noise, "high", 3200.0, sr, order=2), bits=4, hold=2)
            return _finish(_stereo_spread(mono, 0.8, sr, flip=True), g * 0.58)

        if piece == "hihat":
            t = _time(0.065, sr)
            noise = _lfsr_noise(len(t), 2, rng) * np.exp(-t / 0.018)
            mono = _bitcrush(_filter(noise, "high", 4200.0, sr, order=2), bits=4, hold=2)
            return _finish(_stereo_spread(mono, 0.4, sr, flip=True), g * 0.52)

        if piece == "crash":
            t = _time(0.95, sr)
            noise = _lfsr_noise(len(t), 2, rng) * np.exp(-t / 0.34)
            ring = _square(2.0 * np.pi * 1180.0 * t) * np.exp(-t / 0.11) * 0.12
            mono = _bitcrush(_filter(noise + ring, "band", (1800.0, 9500.0), sr, order=2), bits=4, hold=2)
            return _finish(_stereo_spread(mono, 1.8, sr), g * 0.68)

        if piece == "ride":
            t = _time(0.42, sr)
            bell = (_square(2.0 * np.pi * 2110.0 * t) + _square(2.0 * np.pi * 3040.0 * t)) * 0.25 * np.exp(-t / 0.14)
            sh = _lfsr_noise(len(t), 2, rng) * np.exp(-t / 0.085) * 0.45
            mono = _bitcrush(_filter(bell + sh, "high", 2400.0, sr, order=2), bits=5, hold=2)
            return _finish(_stereo_spread(mono, 1.2, sr, flip=True), g * 0.55)

        # toms
        f0, f1 = (240.0, 105.0) if piece == "tom_high" else (145.0, 62.0)
        t = _time(0.28, sr)
        ph = _sweep_phase(f0, f1, 0.065, t)
        env = np.exp(-t / 0.11)
        mono = _bitcrush((_tri(ph) * 0.9 + _square(ph) * 0.18) * env, bits=5, hold=3)
        return _finish(_stereo_spread(mono, 0.5, sr), g * 0.88)


# --------------------------------------------------------------------------- 2. Classic Analog 808

class Analog808Kit(DrumKitBackend):
    info = DrumKitInfo(
        id="analog_808",
        name="Classic Analog 808",
        category="electronic",
        backend="procedural",
        description="Deep booming sine sub-kicks, crisp clap/noise snares & metallic 6-oscillator hats.",
        accent_color="#fb923c",
    )

    _HAT_FREQS = [205.3, 304.4, 369.6, 522.7, 540.0, 800.0]

    def render_hit(self, piece: DrumPiece, symbol: str = "o", velocity: float = 0.85, sr: int = SR, rng=None) -> np.ndarray:
        rng = rng or np.random.default_rng(202)
        g = _vel_gain(velocity, symbol)
        if piece == "kick":
            t = _time(0.55, sr)
            ph = _sweep_phase(175.0, 44.0, 0.042, t)
            sub = np.sin(ph) * np.exp(-t / 0.24)
            click = np.sin(2.0 * np.pi * 1200.0 * t) * np.exp(-t / 0.004) * 0.25
            mono = np.tanh((sub * 1.15 + click) * 1.25)
            return _finish(_stereo_spread(mono, 0.0, sr), g * 0.96)

        if piece == "snare":
            dur = 0.18 if symbol == "g" else 0.28
            t = _time(dur, sr)
            body = (
                np.sin(_sweep_phase(220.0, 178.0, 0.02, t)) * 0.55
                + np.sin(_sweep_phase(360.0, 315.0, 0.02, t)) * 0.30
            ) * np.exp(-t / 0.055)
            noise = _filter(rng.standard_normal(len(t)).astype(np.float32), "high", 1200.0, sr, order=3)
            noise *= np.exp(-t / (0.055 if symbol == "g" else 0.115)) * 0.9
            mono = body * (0.65 if symbol == "g" else 1.0) + noise
            return _finish(_stereo_spread(mono, 0.8, sr), g * 0.88)

        if _piece_is_open_hh(piece, symbol):
            t = _time(0.42, sr)
            met = _metallic_cluster(t, self._HAT_FREQS)
            mono = _filter(met, "band", (6800.0, 13800.0), sr, order=3) * np.exp(-t / 0.17) * 1.4
            return _finish(_stereo_spread(mono, 1.0, sr), g * 0.62)

        if piece == "hihat":
            t = _time(0.075, sr)
            met = _metallic_cluster(t, self._HAT_FREQS)
            mono = _filter(met, "band", (7200.0, 14500.0), sr, order=3) * np.exp(-t / 0.022) * 1.5
            return _finish(_stereo_spread(mono, 0.5, sr), g * 0.58)

        if piece == "crash":
            t = _time(1.35, sr)
            met = _metallic_cluster(t, [f * 1.18 for f in self._HAT_FREQS])
            noise = rng.standard_normal(len(t)).astype(np.float32) * 0.35
            mono = _filter(met + noise, "high", 4200.0, sr, order=3) * np.exp(-t / 0.48)
            return _finish(_stereo_spread(mono, 2.4, sr), g * 0.65)

        if piece == "ride":
            t = _time(0.65, sr)
            met = _metallic_cluster(t, [f * 1.55 for f in self._HAT_FREQS])
            mono = _filter(met, "band", (3800.0, 11500.0), sr, order=3) * np.exp(-t / 0.22) * 1.25
            return _finish(_stereo_spread(mono, 1.4, sr, flip=True), g * 0.55)

        f0, f1 = (210.0, 128.0) if piece == "tom_high" else (125.0, 74.0)
        t = _time(0.38, sr)
        mono = np.sin(_sweep_phase(f0, f1, 0.08, t)) * np.exp(-t / 0.16)
        return _finish(_stereo_spread(mono, 0.6, sr), g * 0.90)


# --------------------------------------------------------------------------- 3. Electronic 909 / House

class Electronic909Kit(DrumKitBackend):
    info = DrumKitInfo(
        id="electronic_909",
        name="Electronic 909 / House",
        category="electronic",
        backend="procedural",
        description="Punchy club kick with sharp transient, snappy high-pass snare & crisp dance hats.",
        accent_color="#38bdf8",
    )

    def render_hit(self, piece: DrumPiece, symbol: str = "o", velocity: float = 0.85, sr: int = SR, rng=None) -> np.ndarray:
        rng = rng or np.random.default_rng(303)
        g = _vel_gain(velocity, symbol)
        if piece == "kick":
            t = _time(0.34, sr)
            ph = _sweep_phase(290.0, 52.0, 0.026, t)
            body = np.sin(ph) * np.exp(-t / 0.145)
            atk = _filter(rng.standard_normal(len(t)).astype(np.float32), "band", (900.0, 4200.0), sr, order=2)
            atk *= np.exp(-t / 0.005) * 0.45
            mono = np.tanh((body * 1.2 + atk) * 1.35)
            return _finish(_stereo_spread(mono, 0.0, sr), g * 0.98)

        if piece == "snare":
            dur = 0.16 if symbol == "g" else 0.25
            t = _time(dur, sr)
            body = np.sin(_sweep_phase(245.0, 165.0, 0.024, t)) * np.exp(-t / 0.048) * 0.65
            noise = _filter(rng.standard_normal(len(t)).astype(np.float32), "band", (1800.0, 9500.0), sr, order=3)
            noise *= np.exp(-t / (0.045 if symbol == "g" else 0.095)) * 1.05
            mono = np.tanh((body + noise) * 1.15)
            return _finish(_stereo_spread(mono, 0.9, sr), g * 0.92)

        if _piece_is_open_hh(piece, symbol):
            t = _time(0.45, sr)
            noise = _filter(rng.standard_normal(len(t)).astype(np.float32), "high", 6800.0, sr, order=4)
            mono = noise * np.exp(-t / 0.18) * 0.85
            return _finish(_stereo_spread(mono, 1.3, sr), g * 0.65)

        if piece == "hihat":
            t = _time(0.068, sr)
            noise = _filter(rng.standard_normal(len(t)).astype(np.float32), "high", 7600.0, sr, order=4)
            mono = noise * np.exp(-t / 0.019) * 0.95
            return _finish(_stereo_spread(mono, 0.6, sr), g * 0.58)

        if piece == "crash":
            t = _time(1.5, sr)
            noise = _filter(rng.standard_normal(len(t)).astype(np.float32), "high", 4800.0, sr, order=3)
            mono = noise * np.exp(-t / 0.52) * 0.78
            return _finish(_stereo_spread(mono, 2.8, sr), g * 0.66)

        if piece == "ride":
            t = _time(0.58, sr)
            noise = _filter(rng.standard_normal(len(t)).astype(np.float32), "band", (5000.0, 12500.0), sr, order=3)
            ping = np.sin(2.0 * np.pi * 3420.0 * t) * np.exp(-t / 0.09) * 0.22
            mono = (noise * np.exp(-t / 0.20) * 0.7 + ping)
            return _finish(_stereo_spread(mono, 1.6, sr, flip=True), g * 0.55)

        f0, f1 = (240.0, 118.0) if piece == "tom_high" else (142.0, 68.0)
        t = _time(0.32, sr)
        atk = _filter(rng.standard_normal(len(t)).astype(np.float32), "band", (600.0, 2800.0), sr, order=2) * np.exp(-t / 0.006) * 0.28
        mono = np.sin(_sweep_phase(f0, f1, 0.055, t)) * np.exp(-t / 0.13) + atk
        return _finish(_stereo_spread(mono, 0.7, sr), g * 0.92)


# --------------------------------------------------------------------------- 4. Synthwave / 80s Gated

class Synthwave80sKit(DrumKitBackend):
    info = DrumKitInfo(
        id="synthwave_80s",
        name="Synthwave / 80s Gated",
        category="electronic",
        backend="procedural",
        description="Big gated-reverb snares, punchy LinnDrum kicks & dramatic pitched 80s toms.",
        accent_color="#c084fc",
    )

    def render_hit(self, piece: DrumPiece, symbol: str = "o", velocity: float = 0.85, sr: int = SR, rng=None) -> np.ndarray:
        rng = rng or np.random.default_rng(404)
        g = _vel_gain(velocity, symbol)
        if piece == "kick":
            t = _time(0.32, sr)
            ph = _sweep_phase(250.0, 56.0, 0.028, t)
            body = np.sin(ph) * np.exp(-t / 0.13)
            punch = _filter(rng.standard_normal(len(t)).astype(np.float32), "band", (1400.0, 5000.0), sr, order=2) * np.exp(-t / 0.007) * 0.55
            mono = np.tanh((body * 1.15 + punch) * 1.2)
            return _finish(_stereo_spread(mono, 0.0, sr), g * 0.96)

        if piece == "snare":
            dur = 0.18 if symbol == "g" else 0.34
            t = _time(dur, sr)
            body = np.sin(_sweep_phase(235.0, 148.0, 0.032, t)) * np.exp(-t / 0.075) * 0.75
            crack = _filter(rng.standard_normal(len(t)).astype(np.float32), "band", (900.0, 8200.0), sr, order=2) * np.exp(-t / 0.045) * 0.85
            # Classic gated reverb tail: dense noise held nearly flat then sharply closed
            gate_end = 0.09 if symbol == "g" else 0.22
            gate = np.clip((gate_end - t) / 0.028, 0.0, 1.0)
            verb_l = _filter(rng.standard_normal(len(t)).astype(np.float32), "band", (450.0, 5800.0), sr, order=2) * gate * (0.18 if symbol == "g" else 0.52)
            verb_r = _filter(rng.standard_normal(len(t)).astype(np.float32), "band", (480.0, 6200.0), sr, order=2) * gate * (0.18 if symbol == "g" else 0.52)
            dry = body + crack
            stereo = np.stack([dry + verb_l, dry + verb_r], axis=-1)
            return _finish(stereo, g * 0.88)

        if _piece_is_open_hh(piece, symbol):
            t = _time(0.38, sr)
            noise = _filter(rng.standard_normal(len(t)).astype(np.float32), "high", 6200.0, sr, order=3)
            return _finish(_stereo_spread(noise * np.exp(-t / 0.15) * 0.82, 1.4, sr), g * 0.62)

        if piece == "hihat":
            t = _time(0.075, sr)
            noise = _filter(rng.standard_normal(len(t)).astype(np.float32), "high", 6800.0, sr, order=3)
            return _finish(_stereo_spread(noise * np.exp(-t / 0.021) * 0.9, 0.7, sr), g * 0.56)

        if piece == "crash":
            t = _time(1.45, sr)
            noise = _filter(rng.standard_normal(len(t)).astype(np.float32), "high", 3600.0, sr, order=3) * np.exp(-t / 0.50)
            return _finish(_stereo_spread(noise * 0.78, 3.2, sr), g * 0.66)

        if piece == "ride":
            t = _time(0.55, sr)
            sh = _filter(rng.standard_normal(len(t)).astype(np.float32), "band", (4200.0, 11800.0), sr, order=3) * np.exp(-t / 0.21)
            return _finish(_stereo_spread(sh * 0.75, 1.8, sr, flip=True), g * 0.55)

        f0, f1 = (265.0, 108.0) if piece == "tom_high" else (158.0, 62.0)
        t = _time(0.45, sr)
        gate = np.clip((0.36 - t) / 0.04, 0.0, 1.0)
        body = np.sin(_sweep_phase(f0, f1, 0.09, t)) * np.exp(-t / 0.22)
        verb = _filter(rng.standard_normal(len(t)).astype(np.float32), "band", (220.0, 2600.0), sr, order=2) * gate * 0.24
        return _finish(_stereo_spread(body + verb, 1.5, sr), g * 0.90)


# --------------------------------------------------------------------------- 5. Acoustic Rock Kit

class AcousticRockKit(DrumKitBackend):
    info = DrumKitInfo(
        id="acoustic_rock",
        name="Acoustic Rock Kit",
        category="acoustic",
        backend="procedural",
        description="Layered beater-click kick, modal wood/wire snare, shimmer cymbals & resonant toms.",
        accent_color="#facc15",
    )

    _CYMBAL_RATIOS = [1.0, 1.342, 1.713, 2.281, 2.893, 3.617, 4.491]

    def render_hit(self, piece: DrumPiece, symbol: str = "o", velocity: float = 0.85, sr: int = SR, rng=None) -> np.ndarray:
        rng = rng or np.random.default_rng(505)
        g = _vel_gain(velocity, symbol)
        if piece == "kick":
            t = _time(0.36, sr)
            shell = np.sin(_sweep_phase(155.0, 54.0, 0.036, t)) * np.exp(-t / 0.115)
            sub = np.sin(2.0 * np.pi * 62.0 * t) * np.exp(-t / 0.16) * 0.35
            beater = _filter(rng.standard_normal(len(t)).astype(np.float32), "band", (1800.0, 5500.0), sr, order=2) * np.exp(-t / 0.0065) * 0.65
            mono = np.tanh((shell + sub + beater) * 1.1)
            return _finish(_stereo_spread(mono, 0.0, sr), g * 0.98)

        if piece == "snare":
            dur = 0.18 if symbol == "g" else 0.30
            t = _time(dur, sr)
            body = (
                np.sin(_sweep_phase(205.0, 172.0, 0.02, t)) * 0.55
                + np.sin(2.0 * np.pi * 332.0 * t) * 0.22
            ) * np.exp(-t / (0.042 if symbol == "g" else 0.070))
            wire = _filter(rng.standard_normal(len(t)).astype(np.float32), "band", (1600.0, 10500.0), sr, order=2)
            wire *= np.exp(-t / (0.055 if symbol == "g" else 0.125)) * (0.48 if symbol == "g" else 0.92)
            rim = np.sin(2.0 * np.pi * 1150.0 * t) * np.exp(-t / 0.008) * (0.28 if symbol == "O" else 0.08)
            mono = body + wire + rim
            return _finish(_stereo_spread(mono, 1.1, sr), g * 0.92)

        if _piece_is_open_hh(piece, symbol):
            t = _time(0.55, sr)
            shimmer = sum(np.sin(2.0 * np.pi * (3400.0 * r) * t) for r in self._CYMBAL_RATIOS[:5]) / 5.0
            noise = rng.standard_normal(len(t)).astype(np.float32) * 0.65
            mono = _filter(shimmer * 0.45 + noise, "band", (4500.0, 15500.0), sr, order=3) * np.exp(-t / 0.21)
            return _finish(_stereo_spread(mono, 1.6, sr), g * 0.64)

        if piece == "hihat":
            t = _time(0.085, sr)
            shimmer = sum(np.sin(2.0 * np.pi * (3600.0 * r) * t) for r in self._CYMBAL_RATIOS[:4]) / 4.0
            noise = rng.standard_normal(len(t)).astype(np.float32) * 0.7
            mono = _filter(shimmer * 0.4 + noise, "high", 5200.0, sr, order=3) * np.exp(-t / 0.023)
            return _finish(_stereo_spread(mono, 0.7, sr), g * 0.56)

        if piece == "crash":
            t = _time(1.75, sr)
            shimmer = sum(np.sin(2.0 * np.pi * (2400.0 * r) * t) for r in self._CYMBAL_RATIOS) / float(len(self._CYMBAL_RATIOS))
            noise = rng.standard_normal(len(t)).astype(np.float32) * 0.85
            mono = _filter(shimmer * 0.35 + noise, "high", 2800.0, sr, order=2) * np.exp(-t / 0.62)
            return _finish(_stereo_spread(mono, 3.6, sr), g * 0.68)

        if piece == "ride":
            t = _time(0.95, sr)
            bell = (
                np.sin(2.0 * np.pi * 2480.0 * t) * 0.30
                + np.sin(2.0 * np.pi * 3810.0 * t) * 0.20
            ) * np.exp(-t / 0.26)
            wash = _filter(rng.standard_normal(len(t)).astype(np.float32), "band", (3200.0, 12800.0), sr, order=2) * np.exp(-t / 0.34) * 0.42
            return _finish(_stereo_spread(bell + wash, 2.0, sr, flip=True), g * 0.56)

        f0, f1 = (205.0, 148.0) if piece == "tom_high" else (118.0, 79.0)
        t = _time(0.46, sr)
        head1 = np.sin(_sweep_phase(f0, f1, 0.045, t)) * np.exp(-t / 0.19)
        head2 = np.sin(2.0 * np.pi * (f1 * 1.48) * t) * np.exp(-t / 0.13) * 0.24
        stick = _filter(rng.standard_normal(len(t)).astype(np.float32), "band", (1100.0, 4200.0), sr, order=2) * np.exp(-t / 0.007) * 0.36
        return _finish(_stereo_spread(head1 + head2 + stick, 1.0, sr), g * 0.92)


# --------------------------------------------------------------------------- 6. Lo-Fi / Bitcrushed

class LofiCrushedKit(DrumKitBackend):
    info = DrumKitInfo(
        id="lofi_crushed",
        name="Lo-Fi / Bitcrushed",
        category="lofi",
        backend="procedural",
        description="Warm dusty low-pass thump kicks, crunchy sample-reduced snares & mellow muted hats.",
        accent_color="#f472b6",
    )

    def render_hit(self, piece: DrumPiece, symbol: str = "o", velocity: float = 0.85, sr: int = SR, rng=None) -> np.ndarray:
        rng = rng or np.random.default_rng(606)
        g = _vel_gain(velocity, symbol)
        if piece == "kick":
            t = _time(0.32, sr)
            ph = _sweep_phase(148.0, 49.0, 0.04, t)
            body = np.sin(ph) * np.exp(-t / 0.145)
            dust = rng.standard_normal(len(t)).astype(np.float32) * np.exp(-t / 0.015) * 0.22
            mono = _filter(_bitcrush(body + dust, bits=8, hold=3), "low", 2600.0, sr, order=3)
            return _finish(_stereo_spread(mono, 0.0, sr), g * 0.96)

        if piece == "snare":
            dur = 0.18 if symbol == "g" else 0.26
            t = _time(dur, sr)
            body = np.sin(_sweep_phase(195.0, 140.0, 0.025, t)) * np.exp(-t / 0.06) * 0.6
            noise = rng.standard_normal(len(t)).astype(np.float32) * np.exp(-t / (0.05 if symbol == "g" else 0.105)) * 0.8
            mono = _filter(_bitcrush(body + noise, bits=6, hold=5), "band", (380.0, 4800.0), sr, order=3)
            return _finish(_stereo_spread(mono, 1.0, sr), g * 0.90)

        if _piece_is_open_hh(piece, symbol):
            t = _time(0.30, sr)
            noise = rng.standard_normal(len(t)).astype(np.float32) * np.exp(-t / 0.115)
            mono = _filter(_bitcrush(noise, bits=6, hold=4), "band", (2200.0, 6200.0), sr, order=3)
            return _finish(_stereo_spread(mono, 1.1, sr), g * 0.56)

        if piece == "hihat":
            t = _time(0.065, sr)
            noise = rng.standard_normal(len(t)).astype(np.float32) * np.exp(-t / 0.019)
            mono = _filter(_bitcrush(noise, bits=6, hold=4), "band", (2800.0, 6800.0), sr, order=3)
            return _finish(_stereo_spread(mono, 0.6, sr), g * 0.52)

        if piece == "crash":
            t = _time(1.1, sr)
            noise = rng.standard_normal(len(t)).astype(np.float32) * np.exp(-t / 0.38)
            mono = _filter(_bitcrush(noise, bits=7, hold=4), "band", (1400.0, 5600.0), sr, order=3)
            return _finish(_stereo_spread(mono, 2.2, sr), g * 0.62)

        if piece == "ride":
            t = _time(0.48, sr)
            noise = rng.standard_normal(len(t)).astype(np.float32) * np.exp(-t / 0.16)
            mono = _filter(_bitcrush(noise, bits=7, hold=4), "band", (1800.0, 6000.0), sr, order=3)
            return _finish(_stereo_spread(mono, 1.4, sr, flip=True), g * 0.52)

        f0, f1 = (180.0, 102.0) if piece == "tom_high" else (112.0, 64.0)
        t = _time(0.32, sr)
        mono = _filter(_bitcrush(np.sin(_sweep_phase(f0, f1, 0.06, t)) * np.exp(-t / 0.14), bits=7, hold=4), "low", 2200.0, sr, order=3)
        return _finish(_stereo_spread(mono, 0.8, sr), g * 0.90)


# --------------------------------------------------------------------------- Custom WAV Sample Folder Kit

class SampleFolderDrumKit(DrumKitBackend):
    """Loads custom WAV/FLAC drum samples from a subfolder inside DECOMPOST_KITS_DIR / ./kits/."""

    def __init__(self, folder: Path, fallback: DrumKitBackend):
        self.folder = folder
        self.fallback = fallback
        self._sample_paths: dict[str, Path] = {}
        self._cache: dict[tuple[str, int], np.ndarray] = {}

        meta: dict = {}
        meta_path = folder / "kit.json"
        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except Exception:
                meta = {}

        # 1. Explicit piece mapping in kit.json
        pieces_cfg = meta.get("pieces") if isinstance(meta.get("pieces"), dict) else {}
        for piece_key, rel_file in pieces_cfg.items():
            fp = folder / str(rel_file)
            if fp.is_file():
                self._sample_paths[piece_key] = fp

        # 2. Automatic filename discovery for unmapped pieces
        by_stem = {
            fp.stem.lower(): fp
            for fp in folder.iterdir()
            if fp.is_file() and fp.suffix.lower() in _SAMPLE_EXTS
        }
        for piece_key, aliases in _SAMPLE_FILENAME_CANDIDATES.items():
            if piece_key in self._sample_paths:
                continue
            for alias in aliases:
                if alias in by_stem:
                    self._sample_paths[piece_key] = by_stem[alias]
                    break

        kit_id = f"custom_{folder.name}".lower().replace(" ", "_")
        name = str(meta.get("name") or folder.name.replace("_", " ").replace("-", " ").title())
        desc = str(
            meta.get("description")
            or f"Custom sample folder ({len(self._sample_paths)} mapped piece{'s' if len(self._sample_paths) != 1 else ''})."
        )
        accent = str(meta.get("accent_color") or "#34d399")
        category: DrumKitCategory = "custom"
        self.info = DrumKitInfo(
            id=kit_id,
            name=name,
            category=category,
            backend="sample_folder",
            description=desc,
            accent_color=accent,
            gm_midi_map=dict(DEFAULT_GM_MIDI_MAP),
        )

    @property
    def is_valid(self) -> bool:
        return (self.folder / "kit.json").exists() or len(self._sample_paths) > 0

    def _load_sample(self, piece_key: str, sr: int) -> np.ndarray | None:
        fp = self._sample_paths.get(piece_key)
        if fp is None or not fp.exists():
            return None
        ck = (piece_key, sr)
        if ck in self._cache:
            return self._cache[ck]
        data, orig_sr = sf.read(str(fp), dtype="float32")
        if data.ndim == 1:
            audio = np.stack([data, data], axis=-1)
        elif data.shape[1] == 1:
            audio = np.repeat(data, 2, axis=1)
        else:
            audio = data[:, :2].astype(np.float32)

        if orig_sr != sr and len(audio) > 4:
            left = librosa.resample(audio[:, 0], orig_sr=orig_sr, target_sr=sr)
            right = librosa.resample(audio[:, 1], orig_sr=orig_sr, target_sr=sr)
            n = min(len(left), len(right))
            audio = np.stack([left[:n], right[:n]], axis=-1).astype(np.float32)

        peak = float(np.max(np.abs(audio))) if audio.size else 0.0
        if peak > 1e-5:
            audio = audio / peak * 0.92
        self._cache[ck] = audio.astype(np.float32)
        return self._cache[ck]

    def render_hit(self, piece: DrumPiece, symbol: str = "o", velocity: float = 0.85, sr: int = SR, rng=None) -> np.ndarray:
        key = "hihat_open" if _piece_is_open_hh(piece, symbol) else piece
        sample = self._load_sample(key, sr)
        if sample is None and key == "hihat_open":
            sample = self._load_sample("hihat", sr)
        if sample is None:
            return self.fallback.render_hit(piece, symbol, velocity, sr, rng)
        return _finish(sample, _vel_gain(velocity, symbol))


# --------------------------------------------------------------------------- Registry

BUILTIN_KITS: list[DrumKitBackend] = [
    Chiptune8BitKit(),
    Analog808Kit(),
    Electronic909Kit(),
    Synthwave80sKit(),
    AcousticRockKit(),
    LofiCrushedKit(),
]
_BUILTIN_BY_ID: dict[str, DrumKitBackend] = {k.info.id: k for k in BUILTIN_KITS}
_FALLBACK_KIT: DrumKitBackend = _BUILTIN_BY_ID["acoustic_rock"]


def list_drum_kits() -> list[DrumKitBackend]:
    kits: list[DrumKitBackend] = list(BUILTIN_KITS)
    kits_root = get_kits_root()
    if kits_root.is_dir():
        for entry in sorted(kits_root.iterdir()):
            if not entry.is_dir() or entry.name.lower() in ("instruments", "soundfonts", "sfz"):
                continue
            try:
                sk = SampleFolderDrumKit(entry, fallback=_FALLBACK_KIT)
                if sk.is_valid:
                    kits.append(sk)
            except Exception:
                continue
    try:
        from .soundfont import list_soundfont_drum_kits

        kits.extend(list_soundfont_drum_kits())
    except Exception:
        pass
    try:
        from .sfz import list_sfz_drum_kits

        kits.extend(list_sfz_drum_kits())
    except Exception:
        pass
    return kits


def get_drum_kit(kit_id: str) -> DrumKitBackend:
    if kit_id in _BUILTIN_BY_ID:
        return _BUILTIN_BY_ID[kit_id]
    if kit_id.startswith("sf2drum__"):
        from .soundfont import get_soundfont_drum_kit

        return get_soundfont_drum_kit(kit_id)
    if kit_id.startswith("sfzdrum__"):
        from .sfz import get_sfz_drum_kit

        return get_sfz_drum_kit(kit_id)
    for k in list_drum_kits():
        if k.info.id == kit_id:
            return k
    raise KeyError(f"Unknown drum kit '{kit_id}'")
