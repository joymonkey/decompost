"""Vectorized drum track sequencer, timing quantizer, hi-hat choke & preview renderer."""
from __future__ import annotations

import io
import math

import numpy as np
import soundfile as sf

from ...config import SR
from ...models.score import DrumHitEvent, DrumKitMode, DrumPiece, DrumSensitivity
from ..score.drums import CORE_KIT_PIECES, DRUM_KIT_META, DRUM_KIT_ORDER, SENSITIVITY_MIN_VELOCITY
from ..score.grid import ScoreGrid
from .drum_kits import DrumKitBackend

# Subtle stereo image per kit piece (-1 = left, 0 = center, +1 = right)
PIECE_PAN: dict[DrumPiece, float] = {
    "kick": 0.0,
    "snare": -0.05,
    "hihat": -0.22,
    "tom_high": -0.18,
    "tom_floor": 0.25,
    "ride": 0.24,
    "crash": -0.12,
}


def _pan_gains(pan: float) -> tuple[float, float]:
    """Constant-power pan law for pan in [-1, 1]."""
    p = float(np.clip(pan, -1.0, 1.0))
    angle = (p + 1.0) * (math.pi / 4.0)
    return float(math.cos(angle) * math.sqrt(2.0)), float(math.sin(angle) * math.sqrt(2.0))


def _ensure_stereo(x: np.ndarray) -> np.ndarray:
    if x.ndim == 1:
        return np.stack([x, x], axis=-1).astype(np.float32)
    if x.shape[1] == 1:
        return np.repeat(x, 2, axis=1).astype(np.float32)
    return x[:, :2].astype(np.float32)


def _soft_limit(audio: np.ndarray) -> np.ndarray:
    """Apply gentle tanh saturation above 0.92 to avoid digital clipping."""
    out = np.nan_to_num(audio.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    peak = float(np.max(np.abs(out))) if out.size else 0.0
    if peak <= 0.92:
        return out
    mag = np.abs(out)
    knee = 0.92
    excess = np.maximum(0.0, mag - knee)
    limited = knee + (1.0 - knee) * np.tanh(excess / (1.0 - knee))
    return (np.sign(out) * np.where(mag > knee, limited, mag)).astype(np.float32)


def render_drum_track(
    hits: list[DrumHitEvent],
    grid: ScoreGrid,
    duration_sec: float,
    kit: DrumKitBackend,
    quantize_strength: float = 0.0,
    sensitivity: DrumSensitivity = "standard",
    kit_mode: DrumKitMode = "full",
    target_rms: float | None = None,
    n_samples_override: int | None = None,
    sr: int = SR,
) -> tuple[np.ndarray, int]:
    """Render DrumHitEvent list into a stereo float32 drum track matching duration/sample count.

    Returns (audio_stereo_float32, rendered_hit_count).
    """
    n_samples = (
        int(n_samples_override)
        if n_samples_override is not None and n_samples_override > 0
        else max(1, int(round(duration_sec * sr)))
    )
    q = float(np.clip(quantize_strength, 0.0, 1.0))
    min_vel = SENSITIVITY_MIN_VELOCITY.get(sensitivity, 0.26)
    max_time = n_samples / float(sr)

    # 1. Filter by sensitivity & kit mode, compute quantized timestamps
    scheduled: list[tuple[float, DrumPiece, str, float]] = []
    for h in hits:
        if h.velocity < min_vel:
            continue
        piece: DrumPiece = h.piece
        if kit_mode == "core":
            if piece == "ride":
                piece = "hihat"
            elif piece not in CORE_KIT_PIECES:
                continue
        t_orig = max(0.0, float(h.time_sec))
        if q > 0.0 and len(grid.t) > 0:
            r = grid.row(t_orig)
            t_grid = float(grid.t[r])
            t_final = (1.0 - q) * t_orig + q * t_grid
        else:
            t_final = t_orig
        t_final = max(0.0, t_final)
        if t_final >= max_time:
            continue
        scheduled.append((t_final, piece, h.symbol or "o", float(h.velocity)))

    scheduled.sort(key=lambda item: (item[0], DRUM_KIT_ORDER.index(item[1])))

    # 2. Deduplicate hits landing within 12 ms for the same piece (keep louder velocity)
    deduped: list[tuple[float, DrumPiece, str, float]] = []
    last_by_piece: dict[DrumPiece, int] = {}
    dedup_window = 0.012
    for item in scheduled:
        t_final, piece, sym, vel = item
        prev_idx = last_by_piece.get(piece)
        if prev_idx is not None and (t_final - deduped[prev_idx][0]) < dedup_window:
            if vel > deduped[prev_idx][3]:
                deduped[prev_idx] = item
        else:
            last_by_piece[piece] = len(deduped)
            deduped.append(item)

    # 3. Render via single-pass C++ stream (SF2/SFZ) or per-hit procedural mixer
    stream_fn = getattr(kit, "render_hits_stream", None)
    if callable(stream_fn):
        mix = stream_fn(deduped, n_samples, sr=sr)
    else:
        main_buf = np.zeros((n_samples, 2), dtype=np.float32)
        hh_open_buf = np.zeros((n_samples, 2), dtype=np.float32)
        choke_samples = max(1, int(round(0.008 * sr)))  # 8 ms fade-out

        for idx, (t_final, piece, sym, vel) in enumerate(deduped):
            start = int(round(t_final * sr))
            if start >= n_samples:
                continue
            seed = (idx * 7919 + DRUM_KIT_ORDER.index(piece) * 131 + 17) & 0xFFFFFFFF
            rng = np.random.default_rng(seed)
            hit_audio = _ensure_stereo(kit.render_hit(piece, sym, vel, sr=sr, rng=rng))
            gl, gr = _pan_gains(PIECE_PAN.get(piece, 0.0))
            hit_audio[:, 0] *= gl
            hit_audio[:, 1] *= gr

            end = min(n_samples, start + len(hit_audio))
            seg = hit_audio[: end - start]

            if piece == "hihat" and sym == "o":
                # Replace tail from previous open hi-hat gently before adding new open hit
                hh_open_buf[start:end] += seg
            else:
                if piece == "hihat":
                    # Closed hi-hat chokes any ringing open hi-hat tail
                    fade_end = min(n_samples, start + choke_samples)
                    fade_len = fade_end - start
                    if fade_len > 0:
                        ramp = np.linspace(1.0, 0.0, fade_len, dtype=np.float32)[:, None]
                        hh_open_buf[start:fade_end] *= ramp
                    if fade_end < n_samples:
                        hh_open_buf[fade_end:] = 0.0
                main_buf[start:end] += seg

        mix = main_buf + hh_open_buf

    # 4. Gentle RMS loudness matching to original drum stem
    if target_rms is not None and target_rms > 1e-5:
        cur_rms = float(np.sqrt(np.mean(mix ** 2)))
        if cur_rms > 1e-6:
            scale = float(np.clip(target_rms / cur_rms, 0.25, 3.0))
            mix *= scale

    return _soft_limit(mix), len(deduped)


def _encode_wav_bytes(audio: np.ndarray, sr: int = SR, subtype: str = "PCM_16") -> bytes:
    buf = io.BytesIO()
    sf.write(buf, _soft_limit(_ensure_stereo(audio)), sr, format="WAV", subtype=subtype)
    return buf.getvalue()


def render_kit_preview_wav(kit: DrumKitBackend, piece: str = "groove", bpm: float = 120.0) -> bytes:
    """Render WAV preview bytes for either a 1-bar groove or a single drum piece."""
    rng = np.random.default_rng(42)
    if piece == "groove":
        eff_bpm = float(np.clip(bpm, 60.0, 200.0))
        step_sec = (60.0 / eff_bpm) / 4.0  # 16th note
        dur_sec = step_sec * 16.0 + 0.55   # leave room for tail decay
        n_samples = int(round(dur_sec * SR))
        grid_times = np.arange(0, 20, dtype=np.float64) * step_sec
        grid = ScoreGrid(grid_times, bpm=eff_bpm, duration_sec=dur_sec)
        pattern: list[tuple[int, DrumPiece, str, float]] = [
            (0, "crash", "X", 0.78),
            (0, "kick", "o", 0.95),
            (0, "hihat", "x", 0.70),
            (2, "hihat", "x", 0.58),
            (4, "snare", "O", 0.92),
            (4, "hihat", "x", 0.70),
            (6, "hihat", "x", 0.58),
            (8, "kick", "o", 0.90),
            (8, "hihat", "x", 0.70),
            (10, "kick", "o", 0.78),
            (10, "hihat", "x", 0.58),
            (12, "snare", "O", 0.95),
            (12, "hihat", "x", 0.72),
            (13, "tom_high", "o", 0.75),
            (14, "hihat", "o", 0.76),
            (15, "tom_floor", "o", 0.85),
        ]
        hits = [
            DrumHitEvent(time_sec=step * step_sec, piece=p, velocity=vel, symbol=sym)
            for step, p, sym, vel in pattern
        ]
        audio, _ = render_drum_track(
            hits=hits,
            grid=grid,
            duration_sec=dur_sec,
            kit=kit,
            quantize_strength=1.0,
            sensitivity="detailed",
            kit_mode="full",
            sr=SR,
        )
        return _encode_wav_bytes(audio, SR, subtype="PCM_16")

    if piece == "hihat_open":
        hit = kit.render_hit("hihat", "o", 0.88, sr=SR, rng=rng)
        return _encode_wav_bytes(hit, SR, subtype="PCM_16")

    if piece in DRUM_KIT_META:
        sym_map: dict[str, str] = {
            "crash": "X",
            "hihat": "x",
            "ride": "x",
            "snare": "O",
            "kick": "o",
            "tom_high": "o",
            "tom_floor": "o",
        }
        hit = kit.render_hit(piece, sym_map.get(piece, "o"), 0.90, sr=SR, rng=rng)  # type: ignore[arg-type]
        return _encode_wav_bytes(hit, SR, subtype="PCM_16")

    raise ValueError(f"Unknown drum preview piece '{piece}'")
