"""Tempo, beat grid, and downbeat bar alignment."""
from __future__ import annotations

import librosa
import numpy as np

from ..config import SR
from ..models.project import RhythmInfo


def detect_rhythm(mix_stereo: np.ndarray, drums_stereo: np.ndarray | None = None) -> RhythmInfo:
    """Detect BPM, beat timestamps, and 4/4 downbeat phase."""
    mix_mono = mix_stereo.mean(axis=0) if mix_stereo.ndim > 1 else mix_stereo
    duration = len(mix_mono) / float(SR)
    hop = 512

    onset_m = librosa.onset.onset_strength(y=mix_mono, sr=SR, hop_length=hop)
    drums_mono = drums_stereo.mean(axis=0) if (drums_stereo is not None and drums_stereo.ndim > 1) else drums_stereo

    if drums_mono is not None:
        drum_rms = float(np.sqrt(np.mean(drums_mono ** 2)))
        mix_rms = float(np.sqrt(np.mean(mix_mono ** 2))) + 1e-9
        if drum_rms > 0.06 * mix_rms:
            onset_d = librosa.onset.onset_strength(y=drums_mono, sr=SR, hop_length=hop)
            onset = 0.7 * (onset_d / (onset_d.max() + 1e-9)) + 0.3 * (onset_m / (onset_m.max() + 1e-9))
        else:
            onset = onset_m
    else:
        onset = onset_m

    tempo_arr, beats = librosa.beat.beat_track(onset_envelope=onset, sr=SR, hop_length=hop, units="time", tightness=115)
    tempo = float(np.atleast_1d(tempo_arr)[0])
    if len(beats) < 4 or tempo <= 0:
        tempo = 120.0
        beats = np.arange(0.0, duration, 60.0 / tempo)

    while tempo < 68.0:
        tempo *= 2.0
        if len(beats) >= 2:
            mids = 0.5 * (beats[:-1] + beats[1:])
            beats = np.sort(np.concatenate([beats, mids]))
    while tempo > 205.0 and len(beats) >= 8:
        tempo *= 0.5
        beats = beats[::2]

    ibi = float(np.median(np.diff(beats))) if len(beats) >= 2 else (60.0 / tempo)
    tempo = round(60.0 / max(1e-3, ibi), 2)

    # Estimate downbeat phase (0..3) from low-frequency kick energy
    ref_sig = drums_mono if drums_mono is not None else mix_mono
    spec = np.abs(librosa.stft(ref_sig, n_fft=2048, hop_length=hop))
    freqs = librosa.fft_frequencies(sr=SR, n_fft=2048)
    low = spec[(freqs >= 30) & (freqs <= 150)].sum(axis=0)
    low_flux = np.maximum(0.0, np.diff(low, prepend=low[0]))
    t_frames = librosa.frames_to_time(np.arange(len(low_flux)), sr=SR, hop_length=hop)
    beat_flux = np.interp(beats, t_frames, low_flux)
    phase = int(np.argmax([beat_flux[k::4].sum() for k in range(min(4, len(beats)))])) if len(beats) >= 4 else 0

    # Extrapolate beats cleanly to cover [0, duration]
    if len(beats) > 0 and beats[0] > ibi * 0.75:
        n_pre = int(beats[0] // ibi)
        pre = beats[0] - ibi * np.arange(n_pre, 0, -1)
        beats = np.concatenate([pre, beats])
        phase = (phase + n_pre) % 4

    post = []
    t = float(beats[-1]) + ibi if len(beats) else 0.0
    while t < duration + ibi:
        post.append(t)
        t += ibi
    if post:
        beats = np.concatenate([beats, np.asarray(post)])

    return RhythmInfo(
        raw_bpm=tempo,
        bpm_multiplier=1.0,
        beat_shift=0,
        time_signature="4/4",
        beat_times_sec=[round(float(x), 4) for x in beats if 0.0 <= x <= duration + ibi],
        downbeat_offset=phase,
    )


def compute_bar_grid(rhythm: RhythmInfo, duration_sec: float) -> dict:
    """Return adjusted beat_times and bar_times applying bpm_multiplier and beat_shift."""
    beats = np.asarray(rhythm.beat_times_sec, dtype=np.float64)
    if len(beats) < 2:
        bpm = max(40.0, rhythm.raw_bpm * rhythm.bpm_multiplier)
        beats = np.arange(0.0, duration_sec + 1.0, 60.0 / bpm)

    mult = float(rhythm.bpm_multiplier or 1.0)
    if abs(mult - 0.5) < 0.05 and len(beats) >= 4:
        beats = beats[::2]
    elif abs(mult - 2.0) < 0.05 and len(beats) >= 2:
        mids = 0.5 * (beats[:-1] + beats[1:])
        out = np.empty(len(beats) + len(mids), dtype=np.float64)
        out[0::2] = beats
        out[1::2] = mids
        beats = out

    down_idx = (rhythm.downbeat_offset + rhythm.beat_shift) % 4
    bars = beats[down_idx::4]
    return {
        "effective_bpm": round(rhythm.raw_bpm * mult, 2),
        "beats": [round(float(b), 4) for b in beats if b <= duration_sec + 0.5],
        "bars": [round(float(b), 4) for b in bars if b <= duration_sec + 0.5],
    }
