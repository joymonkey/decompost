"""Pluggable pitched instrument registry: 18 built-in procedural DSP voices + custom sample folders.

Each voice exposes GM MIDI program metadata (`gm_program`) and a default octave so MIDI export and
future SoundFont (`.sf2`) / FluidSynth backends can implement `InstrumentVoiceBackend` directly.
"""
from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import librosa
import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfilt

from ...config import SR
from ...models.remix import InstrumentCategory, InstrumentFamily, PitchTrackingMode
from ...models.score import TabMode
from .drum_kits import get_kits_root

InstrumentBackendType = Literal["procedural", "sample_folder", "soundfont"]

_SAMPLE_EXTS = (".wav", ".flac")
_NOTE_NAME_RE = re.compile(r"^([A-Ga-g])([#b]?)(-?\d)$")
_NOTE_BASE_SEMI: dict[str, int] = {
    "c": 0,
    "d": 2,
    "e": 4,
    "f": 5,
    "g": 7,
    "a": 9,
    "b": 11,
}


@dataclass
class InstrumentVoiceInfo:
    id: str
    name: str
    family: InstrumentFamily
    category: InstrumentCategory
    backend: InstrumentBackendType
    description: str
    accent_color: str
    gm_program: int
    default_octave: int = 4
    default_chorus: float = 0.0
    monophonic_hint: bool = False

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "family": self.family,
            "category": self.category,
            "backend": self.backend,
            "description": self.description,
            "accent_color": self.accent_color,
            "gm_program": int(self.gm_program),
            "default_octave": int(self.default_octave),
            "default_chorus": float(self.default_chorus),
            "monophonic_hint": bool(self.monophonic_hint),
        }


class InstrumentVoiceBackend(ABC):
    info: InstrumentVoiceInfo

    @abstractmethod
    def render_note(
        self,
        midi_pitch: int,
        duration_sec: float,
        velocity: float = 0.85,
        sr: int = SR,
        brightness: float = 0.0,
        sustain: float = 0.0,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """Render a single stereo (N, 2) float32 note in [-0.98, 0.98] including release tail."""


# --------------------------------------------------------------------------- Vectorized DSP helpers

def _midi_to_hz(midi_pitch: float) -> float:
    return float(440.0 * (2.0 ** ((float(midi_pitch) - 69.0) / 12.0)))


def _brightness_scale(brightness: float) -> float:
    return float(2.0 ** (float(np.clip(brightness, -1.0, 1.0)) * 1.4))


def _sustain_scale(sustain: float) -> float:
    return float(2.0 ** (float(np.clip(sustain, -1.0, 1.0)) * 0.9))


def _safe_norm_freq(freq_hz: float, sr: int) -> float:
    nyq = 0.5 * float(sr)
    return float(np.clip(freq_hz / max(nyq, 1.0), 1e-4, 0.94))


def _lp_filter(x: np.ndarray, cutoff_hz: float, sr: int, order: int = 3) -> np.ndarray:
    if len(x) < 16:
        return x.astype(np.float32)
    sos = butter(order, _safe_norm_freq(cutoff_hz, sr), btype="low", output="sos")
    return sosfilt(sos, x).astype(np.float32)


def _hp_filter(x: np.ndarray, cutoff_hz: float, sr: int, order: int = 2) -> np.ndarray:
    if len(x) < 16:
        return x.astype(np.float32)
    sos = butter(order, _safe_norm_freq(cutoff_hz, sr), btype="high", output="sos")
    return sosfilt(sos, x).astype(np.float32)


def _bp_filter(x: np.ndarray, lo_hz: float, hi_hz: float, sr: int, order: int = 2) -> np.ndarray:
    if len(x) < 16:
        return x.astype(np.float32)
    lo = _safe_norm_freq(lo_hz, sr)
    hi = _safe_norm_freq(hi_hz, sr)
    if hi <= lo + 1e-4:
        return x.astype(np.float32)
    sos = butter(order, [lo, hi], btype="band", output="sos")
    return sosfilt(sos, x).astype(np.float32)


def _env_lp_sweep(
    x: np.ndarray,
    f_peak: float,
    f_sustain: float,
    tau_sec: float,
    sr: int,
    order: int = 3,
) -> np.ndarray:
    """Vectorized filter-envelope sweep by crossfading bright and warm low-pass outputs."""
    if len(x) < 16:
        return x.astype(np.float32)
    f_hi = max(f_peak, f_sustain)
    f_lo = min(f_peak, f_sustain)
    bright = _lp_filter(x, f_hi, sr, order=order)
    warm = _lp_filter(x, f_lo, sr, order=order)
    t = np.arange(len(x), dtype=np.float32) / float(sr)
    amt = np.exp(-t / max(tau_sec, 1e-3)).astype(np.float32)
    return (bright * amt + warm * (1.0 - amt)).astype(np.float32)


def _polyblep(t: np.ndarray, dt: float) -> np.ndarray:
    """Two-sample polynomial band-limited step correction for phase t in [0, 1)."""
    out = np.zeros_like(t, dtype=np.float32)
    dt_f = float(max(1e-6, min(0.45, dt)))
    m1 = t < dt_f
    if np.any(m1):
        u = t[m1] / dt_f
        out[m1] = u + u - u * u - 1.0
    m2 = t > (1.0 - dt_f)
    if np.any(m2):
        u = (t[m2] - 1.0) / dt_f
        out[m2] = u * u + u + u + 1.0
    return out


def _polyblep_saw(phase_01: np.ndarray, dt: float) -> np.ndarray:
    p = np.mod(phase_01, 1.0).astype(np.float32)
    return (2.0 * p - 1.0 - _polyblep(p, dt)).astype(np.float32)


def _polyblep_pulse(phase_01: np.ndarray, dt: float, duty: float = 0.5) -> np.ndarray:
    p = np.mod(phase_01, 1.0).astype(np.float32)
    d = float(np.clip(duty, 0.08, 0.92))
    raw = np.where(p < d, 1.0, -1.0).astype(np.float32)
    raw = raw + _polyblep(p, dt) - _polyblep(np.mod(p - d + 1.0, 1.0), dt)
    return raw.astype(np.float32)


def _tri(phase_01: np.ndarray) -> np.ndarray:
    p = np.mod(phase_01, 1.0).astype(np.float32)
    return (4.0 * np.abs(p - 0.5) - 1.0).astype(np.float32)


def _phase_01(freq_hz: float | np.ndarray, n: int, sr: int, init_phase: float = 0.0) -> np.ndarray:
    if np.ndim(freq_hz) == 0:
        inc = float(freq_hz) / float(sr)
        return np.mod(init_phase + np.arange(n, dtype=np.float64) * inc, 1.0).astype(np.float32)
    f = np.asarray(freq_hz, dtype=np.float64)
    return np.mod(init_phase + np.cumsum(f) / float(sr), 1.0).astype(np.float32)


def _adsr(
    n_note: int,
    n_total: int,
    sr: int,
    attack: float,
    decay: float,
    sustain_lvl: float,
    release: float,
) -> np.ndarray:
    """Click-free ADSR envelope spanning `n_note` held samples + release tail up to `n_total`."""
    env = np.zeros(n_total, dtype=np.float32)
    n_atk = max(int(round(0.002 * sr)), int(round(max(0.002, attack) * sr)))
    n_dec = max(1, int(round(max(0.005, decay) * sr)))
    n_rel = max(int(round(0.002 * sr)), int(round(max(0.002, release) * sr)))
    s_lvl = float(np.clip(sustain_lvl, 0.0, 1.0))

    hold_end = max(1, min(n_note, n_total))
    # Attack
    atk_end = min(hold_end, n_atk)
    if atk_end > 0:
        env[:atk_end] = np.linspace(0.0, 1.0, atk_end, endpoint=False, dtype=np.float32)
    level_at_hold_end = float(env[atk_end - 1]) if atk_end > 0 else 1.0

    # Decay + Sustain during held segment
    if hold_end > atk_end:
        dec_end = min(hold_end, atk_end + n_dec)
        dec_len = dec_end - atk_end
        if dec_len > 0:
            t_d = np.arange(dec_len, dtype=np.float32) / float(max(1, n_dec))
            curve = s_lvl + (1.0 - s_lvl) * np.exp(-4.0 * t_d)
            env[atk_end:dec_end] = curve.astype(np.float32)
            level_at_hold_end = float(env[dec_end - 1])
        if hold_end > dec_end:
            env[dec_end:hold_end] = s_lvl
            level_at_hold_end = s_lvl

    # Release tail
    if hold_end < n_total:
        rel_len = min(n_total - hold_end, n_rel)
        if rel_len > 0:
            rel_curve = np.linspace(1.0, 0.0, rel_len, dtype=np.float32) ** 1.4
            env[hold_end : hold_end + rel_len] = (level_at_hold_end * rel_curve).astype(np.float32)
    elif hold_end >= 4:
        # Ensure clean short fade-out at end if buffer ends with hold
        fade = min(int(round(0.004 * sr)), hold_end)
        if fade > 1:
            env[hold_end - fade : hold_end] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)

    return env


def _bitcrush(x: np.ndarray, bits: int = 6, hold: int = 2) -> np.ndarray:
    y = x.astype(np.float32)
    if hold > 1 and len(y) > hold:
        idx = (np.arange(len(y)) // hold) * hold
        y = y[idx]
    levels = float(2 ** max(1, bits - 1))
    return (np.round(y * levels) / levels).astype(np.float32)


def _stereo_spread(mono: np.ndarray, width_ms: float, sr: int, flip: bool = False) -> np.ndarray:
    n = len(mono)
    out = np.empty((n, 2), dtype=np.float32)
    delay = int(round(max(0.0, width_ms) * 0.001 * sr))
    if delay <= 0 or n <= delay:
        out[:, 0] = mono
        out[:, 1] = mono
        return out
    delayed = np.zeros(n, dtype=np.float32)
    delayed[delay:] = mono[:-delay] * 0.94
    if flip:
        out[:, 0] = delayed
        out[:, 1] = mono
    else:
        out[:, 0] = mono
        out[:, 1] = delayed
    return out


def _karplus_strong(
    freq_hz: float,
    n_samples: int,
    sr: int,
    decay_per_period: float,
    damp: float,
    rng: np.random.Generator,
    pluck_pos: float = 0.22,
    bright_cutoff: float = 5500.0,
) -> np.ndarray:
    """Block-vectorized Karplus-Strong plucked string synthesizer (zero per-sample Python loops)."""
    f = float(max(24.0, min(sr * 0.22, freq_hz)))
    period = max(2, int(round(sr / f)))
    # Seed excitation buffer with filtered noise burst + pick-position comb notch
    seed = rng.standard_normal(period).astype(np.float32)
    if period >= 16:
        seed = _lp_filter(seed, min(bright_cutoff, sr * 0.42), sr, order=2)
    # Remove DC offset so low strings don't drift
    seed = seed - float(np.mean(seed))
    notch = max(1, min(period - 1, int(round(period * float(np.clip(pluck_pos, 0.08, 0.48))))))
    seed = seed - 0.65 * np.roll(seed, notch)
    peak = float(np.max(np.abs(seed)))
    if peak > 1e-5:
        seed = seed / peak

    out = np.empty(n_samples, dtype=np.float32)
    buf = seed.copy()
    d = float(np.clip(damp, 0.05, 0.48))
    dec = float(np.clip(decay_per_period, 0.90, 0.9992))

    # Write first period verbatim, then advance one full pitch period per iteration
    first = min(period, n_samples)
    out[:first] = buf[:first]
    for pos in range(period, n_samples, period):
        prev_buf = buf
        buf = dec * ((1.0 - d) * prev_buf + d * np.roll(prev_buf, 1))
        end = min(n_samples, pos + period)
        out[pos:end] = buf[: end - pos]

    return out


def _vel_scale(velocity: float, floor: float = 0.28) -> float:
    v = float(np.clip(velocity, 0.05, 1.0))
    return float(floor + (1.0 - floor) * (v ** 1.1))


def _alloc_note_lengths(duration_sec: float, release_sec: float, sr: int) -> tuple[int, int, np.ndarray]:
    dur = float(np.clip(duration_sec, 0.03, 18.0))
    rel = float(np.clip(release_sec, 0.015, 2.5))
    n_note = max(1, int(round(dur * sr)))
    n_rel = max(1, int(round(rel * sr)))
    n_total = n_note + n_rel
    t = np.arange(n_total, dtype=np.float32) / float(sr)
    return n_note, n_total, t


def _finish_note(audio: np.ndarray, gain: float) -> np.ndarray:
    y = np.nan_to_num(audio.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    if peak > 0.85:
        y = y * (0.85 / peak)
    y = y * float(np.clip(gain, 0.0, 1.12))
    return np.clip(y, -0.98, 0.98).astype(np.float32)


# --------------------------------------------------------------------------- BASS (4 voices)

class NesTriangleBassVoice(InstrumentVoiceBackend):
    info = InstrumentVoiceInfo(
        id="nes_triangle_bass",
        name="8-Bit NES Triangle Bass",
        family="bass",
        category="chiptune",
        backend="procedural",
        description="Classic stepped 4-bit NES triangle bass with subtle sub-octave pulse punch.",
        accent_color="#2dd4bf",
        gm_program=38,
        default_octave=2,
        monophonic_hint=True,
    )

    def render_note(self, midi_pitch, duration_sec, velocity=0.85, sr=SR, brightness=0.0, sustain=0.0, rng=None):
        f = _midi_to_hz(midi_pitch)
        b = _brightness_scale(brightness)
        s = _sustain_scale(sustain)
        rel = 0.075 * s
        n_note, n_total, t = _alloc_note_lengths(duration_sec, rel, sr)
        ph = _phase_01(f, n_total, sr)
        tri = _tri(ph)
        # Authentic 4-bit DAC staircase on NES triangle channel
        stepped = np.round(tri * 7.5) / 7.5
        click = _polyblep_pulse(_phase_01(f * 2.0, n_total, sr), (f * 2.0) / sr, duty=0.25) * np.exp(-t / 0.018) * 0.16
        raw = stepped * 0.95 + click
        filt = _lp_filter(raw, min(4200.0, max(380.0, 1500.0 * b)), sr, order=2)
        env = _adsr(n_note, n_total, sr, attack=0.004, decay=0.06, sustain_lvl=0.92, release=rel)
        return _finish_note(_stereo_spread(filt * env, 0.0, sr), _vel_scale(velocity, 0.35) * 0.95)


class Acid303BassVoice(InstrumentVoiceBackend):
    info = InstrumentVoiceInfo(
        id="acid_303_bass",
        name="Acid 303 Saw Bass",
        family="bass",
        category="electronic",
        backend="procedural",
        description="Punchy TB-303 style sawtooth bass with snappy envelope filter sweep & drive.",
        accent_color="#fb923c",
        gm_program=38,
        default_octave=2,
        monophonic_hint=True,
    )

    def render_note(self, midi_pitch, duration_sec, velocity=0.85, sr=SR, brightness=0.0, sustain=0.0, rng=None):
        f = _midi_to_hz(midi_pitch)
        b = _brightness_scale(brightness)
        s = _sustain_scale(sustain)
        rel = 0.11 * s
        n_note, n_total, t = _alloc_note_lengths(duration_sec, rel, sr)
        saw = _polyblep_saw(_phase_01(f, n_total, sr), f / sr)
        # Emphasize 2nd/3rd harmonic slightly for classic squelch bite
        bite = np.sin(2.0 * np.pi * f * 3.0 * t) * np.exp(-t / (0.09 * s)) * 0.22 * (0.6 + 0.5 * velocity)
        raw = saw * 0.9 + bite
        f_peak = min(6500.0, max(450.0, (1650.0 + 1400.0 * velocity) * b))
        f_sus = min(2400.0, max(160.0, 340.0 * b))
        filt = _env_lp_sweep(raw, f_peak, f_sus, tau_sec=0.11 * s, sr=sr, order=4)
        driven = np.tanh(filt * 1.45)
        env = _adsr(n_note, n_total, sr, attack=0.004, decay=0.16 * s, sustain_lvl=0.68, release=rel)
        return _finish_note(_stereo_spread(driven * env, 0.35, sr), _vel_scale(velocity) * 0.92)


class MoogSubBassVoice(InstrumentVoiceBackend):
    info = InstrumentVoiceInfo(
        id="moog_sub_bass",
        name="Warm Analog Sub Bass",
        family="bass",
        category="electronic",
        backend="procedural",
        description="Deep detuned analog saw blended with a pure sine sub-oscillator & warm ladder filter.",
        accent_color="#facc15",
        gm_program=39,
        default_octave=2,
        monophonic_hint=True,
    )

    def render_note(self, midi_pitch, duration_sec, velocity=0.85, sr=SR, brightness=0.0, sustain=0.0, rng=None):
        f = _midi_to_hz(midi_pitch)
        b = _brightness_scale(brightness)
        s = _sustain_scale(sustain)
        rel = 0.14 * s
        n_note, n_total, _ = _alloc_note_lengths(duration_sec, rel, sr)
        saw1 = _polyblep_saw(_phase_01(f * 0.997, n_total, sr), (f * 0.997) / sr)
        saw2 = _polyblep_saw(_phase_01(f * 1.003, n_total, sr, init_phase=0.31), (f * 1.003) / sr)
        sub = np.sin(2.0 * np.pi * _phase_01(f, n_total, sr))
        raw = 0.58 * sub + 0.25 * saw1 + 0.25 * saw2
        filt = _env_lp_sweep(raw, min(3200.0, max(280.0, 920.0 * b)), min(1800.0, max(140.0, 290.0 * b)), tau_sec=0.18 * s, sr=sr, order=3)
        warm = np.tanh(filt * 1.25)
        env = _adsr(n_note, n_total, sr, attack=0.008, decay=0.18 * s, sustain_lvl=0.80, release=rel)
        return _finish_note(_stereo_spread(warm * env, 0.0, sr), _vel_scale(velocity, 0.32) * 0.96)


class ElectricFingerBassVoice(InstrumentVoiceBackend):
    info = InstrumentVoiceInfo(
        id="electric_finger_bass",
        name="Fingered Electric Bass",
        family="bass",
        category="acoustic",
        backend="procedural",
        description="Warm woody plucked electric bass with natural string decay & finger transient.",
        accent_color="#34d399",
        gm_program=33,
        default_octave=2,
        monophonic_hint=True,
    )

    def render_note(self, midi_pitch, duration_sec, velocity=0.85, sr=SR, brightness=0.0, sustain=0.0, rng=None):
        rng = rng or np.random.default_rng(701)
        f = _midi_to_hz(midi_pitch)
        b = _brightness_scale(brightness)
        s = _sustain_scale(sustain)
        rel = 0.16 * s
        n_note, n_total, t = _alloc_note_lengths(duration_sec, rel, sr)
        ks = _karplus_strong(f, n_total, sr, decay_per_period=0.992, damp=0.34, rng=rng, pluck_pos=0.28, bright_cutoff=min(3200.0, 1400.0 * b))
        body = np.sin(2.0 * np.pi * f * t) * np.exp(-t / (0.85 * s)) * 0.48
        thump = _lp_filter(rng.standard_normal(n_total).astype(np.float32), 650.0, sr, order=2) * np.exp(-t / 0.009) * 0.18
        raw = ks * 0.72 + body + thump
        filt = _env_lp_sweep(raw, min(4200.0, max(450.0, 1700.0 * b)), min(1800.0, max(220.0, 560.0 * b)), tau_sec=0.14 * s, sr=sr, order=2)
        env = _adsr(n_note, n_total, sr, attack=0.005, decay=0.28 * s, sustain_lvl=0.62, release=rel)
        return _finish_note(_stereo_spread(np.tanh(filt * 1.15) * env, 0.3, sr), _vel_scale(velocity) * 0.94)


# --------------------------------------------------------------------------- STRINGS & PADS (4 voices)

class JunoWarmPadVoice(InstrumentVoiceBackend):
    info = InstrumentVoiceInfo(
        id="juno_warm_pad",
        name="Synthwave Juno Pad",
        family="pads",
        category="electronic",
        backend="procedural",
        description="Lush detuned 80s analog poly-synth pad with slow swell & wide stereo shimmer.",
        accent_color="#c084fc",
        gm_program=89,
        default_octave=3,
        default_chorus=0.35,
    )

    def render_note(self, midi_pitch, duration_sec, velocity=0.85, sr=SR, brightness=0.0, sustain=0.0, rng=None):
        f = _midi_to_hz(midi_pitch)
        b = _brightness_scale(brightness)
        s = _sustain_scale(sustain)
        rel = 0.55 * s
        n_note, n_total, t = _alloc_note_lengths(duration_sec, rel, sr)
        lfo = np.sin(2.0 * np.pi * 0.75 * t).astype(np.float32) * 0.0022
        saw_l = _polyblep_saw(_phase_01(f * (0.994 + lfo), n_total, sr), f / sr)
        saw_r = _polyblep_saw(_phase_01(f * (1.006 - lfo), n_total, sr, init_phase=0.37), f / sr)
        sub_c = _polyblep_pulse(_phase_01(f * 0.5, n_total, sr, init_phase=0.14), (f * 0.5) / sr, duty=0.5) * 0.28
        cut = min(6800.0, max(360.0, (1250.0 + 950.0 * velocity) * b))
        left = _lp_filter(saw_l * 0.75 + sub_c, cut, sr, order=3)
        right = _lp_filter(saw_r * 0.75 + sub_c, cut, sr, order=3)
        atk = min(0.24, max(0.05, duration_sec * 0.35))
        env = _adsr(n_note, n_total, sr, attack=atk, decay=0.35 * s, sustain_lvl=0.82, release=rel)
        stereo = np.stack([left * env, right * env], axis=-1)
        return _finish_note(stereo, _vel_scale(velocity, 0.24) * 0.80)


class StringEnsembleVoice(InstrumentVoiceBackend):
    info = InstrumentVoiceInfo(
        id="string_ensemble",
        name="Warm String Ensemble",
        family="pads",
        category="acoustic",
        backend="procedural",
        description="Multi-voice bowed string section with independent vibrato & gentle rosin warmth.",
        accent_color="#a78bfa",
        gm_program=48,
        default_octave=4,
        default_chorus=0.30,
    )

    def render_note(self, midi_pitch, duration_sec, velocity=0.85, sr=SR, brightness=0.0, sustain=0.0, rng=None):
        f = _midi_to_hz(midi_pitch)
        b = _brightness_scale(brightness)
        s = _sustain_scale(sustain)
        rel = 0.50 * s
        n_note, n_total, t = _alloc_note_lengths(duration_sec, rel, sr)
        vib_fade = np.clip((t - 0.10) / 0.25, 0.0, 1.0).astype(np.float32)
        v1 = np.sin(2.0 * np.pi * 5.1 * t).astype(np.float32) * 0.0045 * vib_fade
        v2 = np.sin(2.0 * np.pi * 5.6 * t + 1.1).astype(np.float32) * 0.0045 * vib_fade
        v3 = np.sin(2.0 * np.pi * 4.7 * t + 2.4).astype(np.float32) * 0.0040 * vib_fade
        s1 = _polyblep_saw(_phase_01(f * (0.995 + v1), n_total, sr, 0.07), f / sr)
        s2 = _polyblep_saw(_phase_01(f * (1.000 + v2), n_total, sr, 0.41), f / sr)
        s3 = _polyblep_saw(_phase_01(f * (1.006 + v3), n_total, sr, 0.73), f / sr)
        cut = min(7200.0, max(500.0, 2100.0 * b))
        left = _hp_filter(_lp_filter(0.65 * s1 + 0.45 * s2 + 0.25 * s3, cut, sr, order=3), 120.0, sr, order=2)
        right = _hp_filter(_lp_filter(0.25 * s1 + 0.45 * s2 + 0.65 * s3, cut, sr, order=3), 120.0, sr, order=2)
        atk = min(0.28, max(0.06, duration_sec * 0.38))
        env = _adsr(n_note, n_total, sr, attack=atk, decay=0.25 * s, sustain_lvl=0.86, release=rel)
        return _finish_note(np.stack([left * env, right * env], axis=-1), _vel_scale(velocity, 0.22) * 0.78)


class ChiptuneArpPadVoice(InstrumentVoiceBackend):
    info = InstrumentVoiceInfo(
        id="chiptune_arp_pad",
        name="8-Bit Chord Pad",
        family="pads",
        category="chiptune",
        backend="procedural",
        description="Retro PWM pulse-wave pad with soft shimmer — ideal for 8-bit chords & arpeggios.",
        accent_color="#2dd4bf",
        gm_program=81,
        default_octave=4,
    )

    def render_note(self, midi_pitch, duration_sec, velocity=0.85, sr=SR, brightness=0.0, sustain=0.0, rng=None):
        f = _midi_to_hz(midi_pitch)
        b = _brightness_scale(brightness)
        s = _sustain_scale(sustain)
        rel = 0.28 * s
        n_note, n_total, t = _alloc_note_lengths(duration_sec, rel, sr)
        p1 = _polyblep_pulse(_phase_01(f * 0.996, n_total, sr), f / sr, duty=0.25)
        p2 = _polyblep_pulse(_phase_01(f * 1.004, n_total, sr, 0.45), f / sr, duty=0.50)
        pwm_mix = 0.5 + 0.35 * np.sin(2.0 * np.pi * 1.4 * t).astype(np.float32)
        mono = _bitcrush(p1 * pwm_mix + p2 * (1.0 - pwm_mix), bits=6, hold=2)
        cut = min(6500.0, max(500.0, 2400.0 * b))
        filt = _lp_filter(mono, cut, sr, order=2)
        atk = min(0.14, max(0.025, duration_sec * 0.22))
        env = _adsr(n_note, n_total, sr, attack=atk, decay=0.18 * s, sustain_lvl=0.76, release=rel)
        return _finish_note(_stereo_spread(filt * env, 2.4, sr), _vel_scale(velocity, 0.24) * 0.72)


class LofiTapePadVoice(InstrumentVoiceBackend):
    info = InstrumentVoiceInfo(
        id="lofi_tape_pad",
        name="Lo-Fi Tape Swell Pad",
        family="pads",
        category="lofi",
        backend="procedural",
        description="Warm muffled cassette pad with gentle pitch wow, soft swell & subtle saturation.",
        accent_color="#f472b6",
        gm_program=90,
        default_octave=3,
        default_chorus=0.25,
    )

    def render_note(self, midi_pitch, duration_sec, velocity=0.85, sr=SR, brightness=0.0, sustain=0.0, rng=None):
        f = _midi_to_hz(midi_pitch)
        b = _brightness_scale(brightness)
        s = _sustain_scale(sustain)
        rel = 0.48 * s
        n_note, n_total, t = _alloc_note_lengths(duration_sec, rel, sr)
        wow = np.sin(2.0 * np.pi * 0.55 * t).astype(np.float32) * 0.0045
        tri_l = _tri(_phase_01(f * (0.996 + wow), n_total, sr))
        saw_r = _polyblep_saw(_phase_01(f * (1.004 + wow), n_total, sr, 0.22), f / sr) * 0.55
        cut = min(3600.0, max(280.0, 950.0 * b))
        left = np.tanh(_lp_filter(tri_l * 0.8 + saw_r * 0.35, cut, sr, order=3) * 1.2)
        right = np.tanh(_lp_filter(tri_l * 0.55 + saw_r * 0.75, cut, sr, order=3) * 1.2)
        atk = min(0.28, max(0.06, duration_sec * 0.38))
        env = _adsr(n_note, n_total, sr, attack=atk, decay=0.28 * s, sustain_lvl=0.78, release=rel)
        return _finish_note(np.stack([left * env, right * env], axis=-1), _vel_scale(velocity, 0.24) * 0.84)


# --------------------------------------------------------------------------- KEYS & PIANO (4 voices)

class GrandPianoVoice(InstrumentVoiceBackend):
    info = InstrumentVoiceInfo(
        id="grand_piano",
        name="Acoustic Grand Piano",
        family="keys",
        category="acoustic",
        backend="procedural",
        description="Harmonic piano voice with velocity-sensitive hammer transient & natural decay.",
        accent_color="#38bdf8",
        gm_program=0,
        default_octave=4,
    )

    def render_note(self, midi_pitch, duration_sec, velocity=0.85, sr=SR, brightness=0.0, sustain=0.0, rng=None):
        rng = rng or np.random.default_rng(801)
        f = _midi_to_hz(midi_pitch)
        b = _brightness_scale(brightness)
        s = _sustain_scale(sustain)
        rel = 0.28 * s
        n_note, n_total, t = _alloc_note_lengths(duration_sec, rel, sr)
        nyq = 0.45 * sr
        sig = np.zeros(n_total, dtype=np.float32)
        # Piano harmonics with slight inharmonic stiffness and faster upper-partial decay
        partials = [(1, 1.0, 1.45), (2, 0.52, 0.92), (3, 0.28, 0.58), (4, 0.16, 0.38), (5, 0.09, 0.25), (6, 0.05, 0.18)]
        for k, amp, tau in partials:
            fk = f * k * (1.0 + 0.00035 * (k * k - 1))
            if fk >= nyq:
                break
            tau_k = tau * s * (1.0 if midi_pitch < 60 else max(0.45, 1.0 - (midi_pitch - 60) * 0.015))
            w = amp * (1.0 if k <= 2 else (0.55 + 0.55 * velocity))
            sig += (np.sin(2.0 * np.pi * fk * t) * np.exp(-t / max(0.05, tau_k)) * w).astype(np.float32)
        hammer = _bp_filter(rng.standard_normal(n_total).astype(np.float32), 600.0, min(6500.0, 3200.0 * b), sr, order=2)
        sig += hammer * np.exp(-t / 0.007) * (0.14 + 0.14 * velocity)
        cut = min(9000.0, max(800.0, (2800.0 + 2200.0 * velocity) * b))
        filt = _lp_filter(sig, cut, sr, order=2)
        env = _adsr(n_note, n_total, sr, attack=0.004, decay=0.9 * s, sustain_lvl=0.42, release=rel)
        # Slight stereo pitch panning (low notes slightly left, high notes slightly right)
        spread_ms = 0.8 + float(np.clip((midi_pitch - 36) / 48.0, 0.0, 1.0)) * 1.4
        return _finish_note(_stereo_spread(filt * env, spread_ms, sr, flip=(midi_pitch < 60)), _vel_scale(velocity) * 0.90)


class RhodesEpVoice(InstrumentVoiceBackend):
    info = InstrumentVoiceInfo(
        id="rhodes_ep",
        name="Classic Rhodes E-Piano",
        family="keys",
        category="electronic",
        backend="procedural",
        description="Warm electric piano tone with sparkling FM bell tine attack & gentle stereo tremolo.",
        accent_color="#60a5fa",
        gm_program=4,
        default_octave=4,
        default_chorus=0.20,
    )

    def render_note(self, midi_pitch, duration_sec, velocity=0.85, sr=SR, brightness=0.0, sustain=0.0, rng=None):
        f = _midi_to_hz(midi_pitch)
        b = _brightness_scale(brightness)
        s = _sustain_scale(sustain)
        rel = 0.34 * s
        n_note, n_total, t = _alloc_note_lengths(duration_sec, rel, sr)
        mod_idx = (1.6 + 2.2 * velocity) * np.exp(-t / (0.12 * s)) * min(1.8, b)
        mod = np.sin(2.0 * np.pi * (f * 7.0) * t) * mod_idx
        tine = np.sin(2.0 * np.pi * f * t + mod) * np.exp(-t / (0.55 * s)) * 0.42
        body = np.sin(2.0 * np.pi * f * t) * np.exp(-t / (1.35 * s)) * 0.72
        bark = np.sin(2.0 * np.pi * (f * 2.0) * t) * np.exp(-t / (0.28 * s)) * 0.16 * velocity
        mono = _lp_filter(body + tine + bark, min(8000.0, max(700.0, 3200.0 * b)), sr, order=2)
        env = _adsr(n_note, n_total, sr, attack=0.005, decay=0.85 * s, sustain_lvl=0.52, release=rel)
        y = mono * env
        trem_l = 0.88 + 0.12 * np.sin(2.0 * np.pi * 4.2 * t).astype(np.float32)
        trem_r = 0.88 - 0.12 * np.sin(2.0 * np.pi * 4.2 * t).astype(np.float32)
        return _finish_note(np.stack([y * trem_l, y * trem_r], axis=-1), _vel_scale(velocity) * 0.88)


class LofiFeltPianoVoice(InstrumentVoiceBackend):
    info = InstrumentVoiceInfo(
        id="lofi_felt_piano",
        name="Lo-Fi Felt / Dusty Keys",
        family="keys",
        category="lofi",
        backend="procedural",
        description="Soft muted upright felt keys with delicate tape drift & warm vintage roll-off.",
        accent_color="#f472b6",
        gm_program=0,
        default_octave=4,
    )

    def render_note(self, midi_pitch, duration_sec, velocity=0.85, sr=SR, brightness=0.0, sustain=0.0, rng=None):
        rng = rng or np.random.default_rng(802)
        f = _midi_to_hz(midi_pitch)
        b = _brightness_scale(brightness)
        s = _sustain_scale(sustain)
        rel = 0.30 * s
        n_note, n_total, t = _alloc_note_lengths(duration_sec, rel, sr)
        wow = np.sin(2.0 * np.pi * 0.8 * t).astype(np.float32) * 0.0038
        ph = _phase_01(f * (1.0 + wow), n_total, sr)
        sig = (
            np.sin(2.0 * np.pi * ph) * np.exp(-t / (1.05 * s)) * 0.85
            + np.sin(4.0 * np.pi * ph) * np.exp(-t / (0.55 * s)) * 0.32
            + np.sin(6.0 * np.pi * ph) * np.exp(-t / (0.28 * s)) * 0.12
        ).astype(np.float32)
        felt = _lp_filter(rng.standard_normal(n_total).astype(np.float32), 700.0, sr, order=2) * np.exp(-t / 0.014) * 0.12
        cut = min(3800.0, max(380.0, 1250.0 * b))
        filt = np.tanh(_lp_filter(sig + felt, cut, sr, order=3) * 1.18)
        env = _adsr(n_note, n_total, sr, attack=0.012, decay=0.72 * s, sustain_lvl=0.45, release=rel)
        return _finish_note(_stereo_spread(filt * env, 1.4, sr), _vel_scale(velocity) * 0.90)


class FmSynthKeysVoice(InstrumentVoiceBackend):
    info = InstrumentVoiceInfo(
        id="fm_synth_keys",
        name="80s FM Synth Keys",
        family="keys",
        category="electronic",
        backend="procedural",
        description="Crystalline DX-style FM electric keys with bright glassy chime attack.",
        accent_color="#818cf8",
        gm_program=5,
        default_octave=4,
        default_chorus=0.25,
    )

    def render_note(self, midi_pitch, duration_sec, velocity=0.85, sr=SR, brightness=0.0, sustain=0.0, rng=None):
        f = _midi_to_hz(midi_pitch)
        b = _brightness_scale(brightness)
        s = _sustain_scale(sustain)
        rel = 0.32 * s
        n_note, n_total, t = _alloc_note_lengths(duration_sec, rel, sr)
        idx1 = (2.1 + 2.4 * velocity) * np.exp(-t / (0.22 * s)) * min(1.8, b)
        idx2 = 1.4 * np.exp(-t / (0.09 * s)) * min(1.8, b)
        m1 = np.sin(2.0 * np.pi * (f * 2.0) * t) * idx1
        m2 = np.sin(2.0 * np.pi * (f * 3.0) * t) * idx2
        c1 = np.sin(2.0 * np.pi * f * t + m1) * 0.72
        c2 = np.sin(2.0 * np.pi * (f * 1.003) * t + m2) * 0.42
        mono = _lp_filter(c1 + c2, min(9500.0, max(900.0, 4800.0 * b)), sr, order=2)
        env = _adsr(n_note, n_total, sr, attack=0.004, decay=0.75 * s, sustain_lvl=0.46, release=rel)
        return _finish_note(_stereo_spread(mono * env, 1.5, sr), _vel_scale(velocity) * 0.86)


# --------------------------------------------------------------------------- GUITAR & PLUCKS (3 voices)

class AcousticPluckGuitarVoice(InstrumentVoiceBackend):
    info = InstrumentVoiceInfo(
        id="acoustic_pluck_guitar",
        name="Acoustic Plucked Guitar",
        family="guitar",
        category="acoustic",
        backend="procedural",
        description="Steel-string plucked guitar via Karplus-Strong physical modeling & wood resonance.",
        accent_color="#34d399",
        gm_program=25,
        default_octave=3,
    )

    def render_note(self, midi_pitch, duration_sec, velocity=0.85, sr=SR, brightness=0.0, sustain=0.0, rng=None):
        rng = rng or np.random.default_rng(901)
        f = _midi_to_hz(midi_pitch)
        b = _brightness_scale(brightness)
        s = _sustain_scale(sustain)
        rel = 0.24 * s
        n_note, n_total, _ = _alloc_note_lengths(duration_sec, rel, sr)
        dec = float(np.clip(0.990 + (s - 1.0) * 0.006, 0.975, 0.997))
        ks = _karplus_strong(f, n_total, sr, decay_per_period=dec, damp=0.22, rng=rng, pluck_pos=0.21, bright_cutoff=min(7500.0, 3800.0 * b))
        wood = _bp_filter(ks, 180.0, 460.0, sr, order=2) * 0.35
        sig = _lp_filter(ks + wood, min(8800.0, max(900.0, 4600.0 * b)), sr, order=2)
        env = _adsr(n_note, n_total, sr, attack=0.003, decay=0.65 * s, sustain_lvl=0.65, release=rel)
        return _finish_note(_stereo_spread(sig * env, 0.9, sr), _vel_scale(velocity) * 0.94)


class ElectricDriveGuitarVoice(InstrumentVoiceBackend):
    info = InstrumentVoiceInfo(
        id="electric_drive_guitar",
        name="Electric Overdrive Guitar",
        family="guitar",
        category="acoustic",
        backend="procedural",
        description="Crunchy amp-driven electric guitar with warm tube saturation & cabinet roll-off.",
        accent_color="#fb7185",
        gm_program=29,
        default_octave=3,
    )

    def render_note(self, midi_pitch, duration_sec, velocity=0.85, sr=SR, brightness=0.0, sustain=0.0, rng=None):
        rng = rng or np.random.default_rng(902)
        f = _midi_to_hz(midi_pitch)
        b = _brightness_scale(brightness)
        s = _sustain_scale(sustain)
        rel = 0.22 * s
        n_note, n_total, _ = _alloc_note_lengths(duration_sec, rel, sr)
        dec = float(np.clip(0.993 + (s - 1.0) * 0.004, 0.980, 0.998))
        ks = _karplus_strong(f, n_total, sr, decay_per_period=dec, damp=0.16, rng=rng, pluck_pos=0.17, bright_cutoff=min(8000.0, 4800.0 * b))
        # Asymmetric tube overdrive
        drive = 2.8 + 1.4 * velocity
        amped = np.tanh(ks * drive + 0.18 * (ks * ks))
        cab = _hp_filter(_lp_filter(amped, min(6200.0, max(900.0, 3600.0 * b)), sr, order=3), 95.0, sr, order=2)
        env = _adsr(n_note, n_total, sr, attack=0.003, decay=0.75 * s, sustain_lvl=0.78, release=rel)
        return _finish_note(_stereo_spread(cab * env, 1.1, sr, flip=True), _vel_scale(velocity) * 0.84)


class ChiptunePluckVoice(InstrumentVoiceBackend):
    info = InstrumentVoiceInfo(
        id="chiptune_pluck",
        name="16-Bit Pluck / Harpsichord",
        family="guitar",
        category="chiptune",
        backend="procedural",
        description="Crisp narrow-pulse retro pluck for chiptune riffs, arps & SNES harpsichord lines.",
        accent_color="#2dd4bf",
        gm_program=6,
        default_octave=4,
    )

    def render_note(self, midi_pitch, duration_sec, velocity=0.85, sr=SR, brightness=0.0, sustain=0.0, rng=None):
        f = _midi_to_hz(midi_pitch)
        b = _brightness_scale(brightness)
        s = _sustain_scale(sustain)
        rel = 0.14 * s
        n_note, n_total, t = _alloc_note_lengths(duration_sec, rel, sr)
        p1 = _polyblep_pulse(_phase_01(f, n_total, sr), f / sr, duty=0.16)
        p2 = _tri(_phase_01(f * 2.0, n_total, sr)) * 0.35
        decay_env = np.exp(-t / max(0.08, 0.28 * s)).astype(np.float32)
        raw = _bitcrush((p1 * 0.82 + p2) * decay_env, bits=6, hold=2)
        cut = min(8800.0, max(900.0, 4400.0 * b))
        filt = _lp_filter(raw, cut, sr, order=2)
        env = _adsr(n_note, n_total, sr, attack=0.002, decay=0.35 * s, sustain_lvl=0.45, release=rel)
        return _finish_note(_stereo_spread(filt * env, 0.8, sr), _vel_scale(velocity) * 0.86)


# --------------------------------------------------------------------------- LEADS & SYNTHS (3 voices)

class GameboyPulseLeadVoice(InstrumentVoiceBackend):
    info = InstrumentVoiceInfo(
        id="gameboy_pulse_lead",
        name="8-Bit Game Boy Pulse Lead",
        family="leads",
        category="chiptune",
        backend="procedural",
        description="Punchy 25% duty square lead with delayed retro vibrato & authentic 6-bit grit.",
        accent_color="#2dd4bf",
        gm_program=80,
        default_octave=4,
        monophonic_hint=True,
    )

    def render_note(self, midi_pitch, duration_sec, velocity=0.85, sr=SR, brightness=0.0, sustain=0.0, rng=None):
        f = _midi_to_hz(midi_pitch)
        b = _brightness_scale(brightness)
        s = _sustain_scale(sustain)
        rel = 0.09 * s
        n_note, n_total, t = _alloc_note_lengths(duration_sec, rel, sr)
        vib_on = np.clip((t - 0.14) / 0.12, 0.0, 1.0).astype(np.float32)
        vib = np.sin(2.0 * np.pi * 6.2 * t).astype(np.float32) * 0.009 * vib_on
        wave = _polyblep_pulse(_phase_01(f * (1.0 + vib), n_total, sr), f / sr, duty=0.25)
        crushed = _bitcrush(wave, bits=6, hold=2)
        cut = min(8500.0, max(900.0, 4200.0 * b))
        filt = _lp_filter(crushed, cut, sr, order=2)
        env = _adsr(n_note, n_total, sr, attack=0.004, decay=0.08 * s, sustain_lvl=0.88, release=rel)
        return _finish_note(_stereo_spread(filt * env, 0.6, sr), _vel_scale(velocity, 0.30) * 0.80)


class SynthwaveLeadVoice(InstrumentVoiceBackend):
    info = InstrumentVoiceInfo(
        id="synthwave_lead",
        name="Synthwave Supersaw Lead",
        family="leads",
        category="electronic",
        backend="procedural",
        description="Bold 5-voice stereo supersaw lead with bright filter bite & expressive vibrato.",
        accent_color="#c084fc",
        gm_program=81,
        default_octave=4,
        default_chorus=0.20,
    )

    def render_note(self, midi_pitch, duration_sec, velocity=0.85, sr=SR, brightness=0.0, sustain=0.0, rng=None):
        f = _midi_to_hz(midi_pitch)
        b = _brightness_scale(brightness)
        s = _sustain_scale(sustain)
        rel = 0.22 * s
        n_note, n_total, t = _alloc_note_lengths(duration_sec, rel, sr)
        vib_on = np.clip((t - 0.16) / 0.18, 0.0, 1.0).astype(np.float32)
        vib = np.sin(2.0 * np.pi * 5.6 * t).astype(np.float32) * 0.006 * vib_on
        detunes = [0.986, 0.993, 1.000, 1.007, 1.014]
        inits = [0.0, 0.23, 0.47, 0.69, 0.88]
        voices = [
            _polyblep_saw(_phase_01(f * (d + vib), n_total, sr, p0), f / sr)
            for d, p0 in zip(detunes, inits)
        ]
        left = (0.36 * voices[0] + 0.26 * voices[1] + 0.24 * voices[2] + 0.14 * voices[3]).astype(np.float32)
        right = (0.14 * voices[1] + 0.24 * voices[2] + 0.26 * voices[3] + 0.36 * voices[4]).astype(np.float32)
        f_hi = min(9200.0, max(1200.0, 4800.0 * b))
        f_lo = min(4600.0, max(450.0, 1950.0 * b))
        left = _env_lp_sweep(left, f_hi, f_lo, tau_sec=0.14 * s, sr=sr, order=3)
        right = _env_lp_sweep(right, f_hi, f_lo, tau_sec=0.14 * s, sr=sr, order=3)
        env = _adsr(n_note, n_total, sr, attack=0.008, decay=0.18 * s, sustain_lvl=0.80, release=rel)
        return _finish_note(np.stack([left * env, right * env], axis=-1), _vel_scale(velocity, 0.28) * 0.80)


class OrganDrawbarVoice(InstrumentVoiceBackend):
    info = InstrumentVoiceInfo(
        id="organ_drawbar",
        name="Vintage Tonewheel Organ",
        family="leads",
        category="acoustic",
        backend="procedural",
        description="Additive Hammond-style drawbars (16', 8', 5-1/3', 4', 2') with subtle rotary shimmer.",
        accent_color="#f59e0b",
        gm_program=16,
        default_octave=4,
        default_chorus=0.25,
    )

    def render_note(self, midi_pitch, duration_sec, velocity=0.85, sr=SR, brightness=0.0, sustain=0.0, rng=None):
        rng = rng or np.random.default_rng(1001)
        f = _midi_to_hz(midi_pitch)
        b = _brightness_scale(brightness)
        s = _sustain_scale(sustain)
        rel = 0.08 * s
        n_note, n_total, t = _alloc_note_lengths(duration_sec, rel, sr)
        nyq = 0.45 * sr
        drawbars = [(0.5, 0.42), (1.0, 0.85), (1.498, 0.38), (2.0, 0.56), (4.0, 0.24)]
        sig = np.zeros(n_total, dtype=np.float32)
        for mult, amp in drawbars:
            if f * mult < nyq:
                sig += (np.sin(2.0 * np.pi * (f * mult) * t) * amp).astype(np.float32)
        click = _bp_filter(rng.standard_normal(n_total).astype(np.float32), 1800.0, 5200.0, sr, order=2)
        sig += click * np.exp(-t / 0.004) * 0.14
        cut = min(7600.0, max(700.0, 3200.0 * b))
        filt = np.tanh(_lp_filter(sig * 0.55, cut, sr, order=2) * 1.15)
        env = _adsr(n_note, n_total, sr, attack=0.006, decay=0.03, sustain_lvl=0.95, release=rel)
        y = filt * env
        rot_l = 0.86 + 0.14 * np.sin(2.0 * np.pi * 5.8 * t).astype(np.float32)
        rot_r = 0.86 + 0.14 * np.sin(2.0 * np.pi * 5.8 * t + 1.9).astype(np.float32)
        return _finish_note(np.stack([y * rot_l, y * rot_r], axis=-1), _vel_scale(velocity, 0.32) * 0.86)


# --------------------------------------------------------------------------- Custom WAV Sample Folder Voice

def _parse_note_name(stem: str) -> int | None:
    m = _NOTE_NAME_RE.match(stem.strip())
    if not m:
        return None
    letter, acc, oct_str = m.group(1).lower(), m.group(2), m.group(3)
    semi = _NOTE_BASE_SEMI[letter]
    if acc == "#":
        semi += 1
    elif acc == "b":
        semi -= 1
    midi = (int(oct_str) + 1) * 12 + semi
    return midi if 0 <= midi <= 127 else None


class SampleFolderInstrumentVoice(InstrumentVoiceBackend):
    """Loads pitched WAV/FLAC multisamples from `kits/instruments/<folder>/`."""

    def __init__(self, folder: Path):
        self.folder = folder
        self._sample_map: dict[int, Path] = {}
        self._cache: dict[tuple[int, int], np.ndarray] = {}

        meta: dict = {}
        meta_path = folder / "instrument.json"
        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except Exception:
                meta = {}

        default_root = int(meta.get("root_midi", 48))
        self._release_sec = float(np.clip(meta.get("release_sec", 0.18), 0.02, 2.0))

        # 1. Explicit sample map in instrument.json (`{"C3": "c3.wav"}` or `{"48": "c3.wav"}`)
        samples_cfg = meta.get("samples") if isinstance(meta.get("samples"), dict) else {}
        for key, rel_file in samples_cfg.items():
            fp = folder / str(rel_file)
            if not fp.is_file():
                continue
            midi_k = int(key) if str(key).isdigit() else _parse_note_name(str(key))
            if midi_k is not None and 0 <= midi_k <= 127:
                self._sample_map[midi_k] = fp

        # 2. Automatic filename discovery (`C3.wav`, `F#2.flac`, `sample.wav`)
        audio_files = [
            fp for fp in sorted(folder.iterdir())
            if fp.is_file() and fp.suffix.lower() in _SAMPLE_EXTS
        ]
        for fp in audio_files:
            midi_k = _parse_note_name(fp.stem)
            if midi_k is not None and midi_k not in self._sample_map:
                self._sample_map[midi_k] = fp

        if not self._sample_map and audio_files:
            preferred = next((fp for fp in audio_files if fp.stem.lower() == "sample"), audio_files[0])
            self._sample_map[int(np.clip(default_root, 0, 127))] = preferred

        voice_id = f"custom_inst_{folder.name}".lower().replace(" ", "_")
        name = str(meta.get("name") or folder.name.replace("_", " ").replace("-", " ").title())
        fam_raw = str(meta.get("family") or "keys").lower()
        family: InstrumentFamily = (
            fam_raw if fam_raw in ("bass", "pads", "keys", "guitar", "leads") else "keys"  # type: ignore[assignment]
        )
        desc = str(
            meta.get("description")
            or f"Custom sample instrument ({len(self._sample_map)} mapped note{'s' if len(self._sample_map) != 1 else ''})."
        )
        accent = str(meta.get("accent_color") or "#34d399")
        def_oct = int(np.clip(meta.get("default_octave", 2 if family == "bass" else 4), 1, 6))
        self.info = InstrumentVoiceInfo(
            id=voice_id,
            name=name,
            family=family,
            category="custom",
            backend="sample_folder",
            description=desc,
            accent_color=accent,
            gm_program=int(np.clip(meta.get("gm_program", 0), 0, 127)),
            default_octave=def_oct,
            default_chorus=float(np.clip(meta.get("default_chorus", 0.0), 0.0, 1.0)),
            monophonic_hint=(family == "bass"),
        )

    @property
    def is_valid(self) -> bool:
        return len(self._sample_map) > 0

    def _load_sample(self, root_midi: int, sr: int) -> np.ndarray:
        ck = (root_midi, sr)
        if ck in self._cache:
            return self._cache[ck]
        fp = self._sample_map[root_midi]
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
            audio = audio / peak * 0.90
        self._cache[ck] = audio.astype(np.float32)
        return self._cache[ck]

    def render_note(self, midi_pitch, duration_sec, velocity=0.85, sr=SR, brightness=0.0, sustain=0.0, rng=None):
        nearest_root = min(self._sample_map.keys(), key=lambda r: abs(r - midi_pitch))
        base = self._load_sample(nearest_root, sr)
        ratio = float(2.0 ** ((float(midi_pitch) - float(nearest_root)) / 12.0))
        b = _brightness_scale(brightness)
        s = _sustain_scale(sustain)
        rel = self._release_sec * s
        n_note, n_total, _ = _alloc_note_lengths(duration_sec, rel, sr)

        src_idx = np.arange(n_total, dtype=np.float64) * ratio
        valid = src_idx < (len(base) - 1)
        idx_clamped = np.clip(src_idx, 0.0, float(max(0, len(base) - 1)))
        base_x = np.arange(len(base), dtype=np.float64)
        left = np.interp(idx_clamped, base_x, base[:, 0]).astype(np.float32)
        right = np.interp(idx_clamped, base_x, base[:, 1]).astype(np.float32)
        # If note exceeds sample length, fade gracefully instead of holding final sample
        left[~valid] = 0.0
        right[~valid] = 0.0

        if abs(brightness) > 0.03:
            cut = min(12000.0, max(500.0, 4200.0 * b))
            left = _lp_filter(left, cut, sr, order=2)
            right = _lp_filter(right, cut, sr, order=2)

        env = _adsr(n_note, n_total, sr, attack=0.004, decay=0.25 * s, sustain_lvl=0.92, release=rel)
        return _finish_note(np.stack([left * env, right * env], axis=-1), _vel_scale(velocity) * 0.94)


# --------------------------------------------------------------------------- Registry & Role Helpers

BUILTIN_INSTRUMENTS: list[InstrumentVoiceBackend] = [
    # Bass (4)
    NesTriangleBassVoice(),
    Acid303BassVoice(),
    MoogSubBassVoice(),
    ElectricFingerBassVoice(),
    # Strings & Pads (4)
    JunoWarmPadVoice(),
    StringEnsembleVoice(),
    ChiptuneArpPadVoice(),
    LofiTapePadVoice(),
    # Keys & Piano (4)
    GrandPianoVoice(),
    RhodesEpVoice(),
    LofiFeltPianoVoice(),
    FmSynthKeysVoice(),
    # Guitar & Plucks (3)
    AcousticPluckGuitarVoice(),
    ElectricDriveGuitarVoice(),
    ChiptunePluckVoice(),
    # Leads & Synths (3)
    GameboyPulseLeadVoice(),
    SynthwaveLeadVoice(),
    OrganDrawbarVoice(),
]
_BUILTIN_BY_ID: dict[str, InstrumentVoiceBackend] = {v.info.id: v for v in BUILTIN_INSTRUMENTS}


def list_instruments() -> list[InstrumentVoiceBackend]:
    voices: list[InstrumentVoiceBackend] = list(BUILTIN_INSTRUMENTS)
    inst_root = get_kits_root() / "instruments"
    if inst_root.is_dir():
        for entry in sorted(inst_root.iterdir()):
            if not entry.is_dir():
                continue
            try:
                sv = SampleFolderInstrumentVoice(entry)
                if sv.is_valid:
                    voices.append(sv)
            except Exception:
                continue
    return voices


def get_instrument(voice_id: str) -> InstrumentVoiceBackend:
    if voice_id in _BUILTIN_BY_ID:
        return _BUILTIN_BY_ID[voice_id]
    if voice_id.startswith("sf2__"):
        from .soundfont import get_soundfont_instrument

        return get_soundfont_instrument(voice_id)
    if voice_id.startswith("sfz__"):
        from .sfz import get_sfz_instrument

        return get_sfz_instrument(voice_id)
    for v in list_instruments():
        if v.info.id == voice_id:
            return v
    raise KeyError(f"Unknown instrument voice '{voice_id}'")


def default_family_for_stem(stem_id: str, stem_role: str) -> InstrumentFamily:
    sid = stem_id.lower()
    role = stem_role.lower()
    if sid == "bass" or role == "bass":
        return "bass"
    if sid == "guitar" or role == "guitar":
        return "guitar"
    if sid == "organ" or role == "keys.organ":
        return "leads"
    if (
        sid in ("piano", "accompaniment", "full_mix")
        or role.startswith("keys")
        or role.startswith("accompaniment")
        or role == "mix.full"
    ):
        return "keys"
    if (
        sid in ("other_synths", "other_winds")
        or role.startswith("vocals")
        or role.startswith("winds")
        or role == "synth.lead_plucks"
    ):
        return "leads"
    if (
        sid in ("other_pads", "other", "strings")
        or role in ("synth.pads_strings", "synth_other", "strings")
    ):
        return "pads"
    return "keys"


def default_instrument_for_stem(stem_id: str, stem_role: str) -> str:
    sid = stem_id.lower()
    role = stem_role.lower()
    if sid == "bass" or role == "bass":
        return "moog_sub_bass"
    if sid == "guitar" or role == "guitar":
        return "acoustic_pluck_guitar"
    if sid == "organ" or role == "keys.organ":
        return "organ_drawbar"
    if (
        sid in ("piano", "accompaniment", "full_mix")
        or role.startswith("keys")
        or role.startswith("accompaniment")
        or role == "mix.full"
    ):
        return "rhodes_ep"
    if (
        sid in ("other_pads", "other", "strings")
        or role in ("synth.pads_strings", "synth_other", "strings")
    ):
        return "juno_warm_pad"
    if (
        sid in ("other_synths", "other_winds")
        or role.startswith("vocals")
        or role.startswith("winds")
        or role == "synth.lead_plucks"
    ):
        return "gameboy_pulse_lead"
    return "rhodes_ep"


def is_monophonic_output(tracking_mode: PitchTrackingMode, stem_id: str, stem_role: str) -> bool:
    """Whether the rendered note stream should enforce single-voice monophonic discipline."""
    if tracking_mode == "mono":
        return True
    if tracking_mode == "poly":
        return False
    sid = stem_id.lower()
    role = stem_role.lower()
    return (
        sid in ("bass", "other_winds", "other_synths")
        or role == "bass"
        or role.startswith("vocals")
        or role.startswith("winds")
        or role == "synth.lead_plucks"
    )


def resolve_tracking_mode(tracking_mode: PitchTrackingMode, stem_id: str, stem_role: str) -> TabMode:
    """Choose the note-transcriber cache (`lead` = CREPE, `poly` = Basic Pitch ONNX).

    Bass always uses Basic Pitch because torchcrepe's short low-frequency window biases C2 bass
    notes down by ~1 semitone (B1); monophonic fundamental cleanup is handled in `condition_pitched_notes`.
    """
    sid = stem_id.lower()
    role = stem_role.lower()
    if sid == "bass" or role == "bass":
        return "poly"
    if tracking_mode == "mono":
        return "lead"
    if tracking_mode == "poly":
        return "poly"
    if (
        sid in ("other_winds", "other_synths")
        or role.startswith("vocals")
        or role.startswith("winds")
        or role == "synth.lead_plucks"
    ):
        return "lead"
    return "poly"
