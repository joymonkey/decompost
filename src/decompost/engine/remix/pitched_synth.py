"""Vectorized pitched instrument sequencer, note conditioning, chorus, audition renderer & MIDI encoder."""
from __future__ import annotations

import struct

import numpy as np

from ...config import SR
from ...models.remix import InstrumentFamily, PlayStyle
from ...models.score import DrumSensitivity, NoteEvent
from ..score.grid import ScoreGrid
from .drum_synth import _encode_wav_bytes, _ensure_stereo, _soft_limit
from .instruments import InstrumentVoiceBackend

PITCH_SENSITIVITY_THRESHOLDS: dict[DrumSensitivity, tuple[float, float]] = {
    "tight": (0.34, 0.08),
    "standard": (0.22, 0.05),
    "detailed": (0.12, 0.03),
}

# Pre-transposition pitch bounds per stem role (keeps out-of-range overtone ghosts out
# while leaving explicit user Octave Shift free to transpose anywhere in [24, 108]).
def _role_pitch_bounds(stem_role: str) -> tuple[int, int] | None:
    role = (stem_role or "").lower()
    if role == "bass":
        return (24, 62)  # C1 - D4
    if role == "guitar":
        return (38, 84)  # D2 - C6
    if role in ("synth.pads_strings", "synth_other", "strings"):
        return (36, 81)  # C2 - A5
    if role == "keys" or role.startswith("keys"):
        return (28, 88)  # E1 - E6
    if role.startswith("vocals"):
        return (40, 84)  # E2 - C6
    return None


# Perceptual RMS headroom calibration per instrument family so bright synthetic
# waveforms sit naturally alongside original acoustic & vocal stems.
FAMILY_RMS_HEADROOM: dict[InstrumentFamily, float] = {
    "bass": 0.94,
    "keys": 0.80,
    "guitar": 0.78,
    "pads": 0.70,
    "leads": 0.74,
}


def compute_active_rms(audio: np.ndarray, sr: int = SR) -> float:
    """Compute RMS over active 50 ms frames (above 20% of the 95th-percentile block RMS)."""
    if audio.size == 0:
        return 0.0
    mono = audio.mean(axis=1) if audio.ndim > 1 else audio
    hop = max(1, int(round(0.050 * sr)))
    n_blocks = len(mono) // hop
    if n_blocks < 4:
        return float(np.sqrt(np.mean(mono.astype(np.float32) ** 2)))
    blocks = mono[: n_blocks * hop].reshape(n_blocks, hop).astype(np.float32)
    block_rms = np.sqrt(np.mean(blocks * blocks, axis=1))
    ref = float(np.percentile(block_rms, 95))
    if ref <= 1e-6:
        return float(np.sqrt(np.mean(mono.astype(np.float32) ** 2)))
    active = block_rms[block_rms >= 0.20 * ref]
    if active.size == 0:
        return float(np.sqrt(np.mean(mono.astype(np.float32) ** 2)))
    return float(np.sqrt(np.mean(active * active)))

CHORD_INTERVALS: dict[str, list[int]] = {
    "Cmaj": [0, 4, 7],
    "Am": [-3, 0, 4],
    "Fmaj": [-7, -3, 0],
    "Gmaj": [-5, -1, 2],
    "Dm": [2, 5, 9],
    "Em": [4, 7, 11],
}


def condition_pitched_notes(
    notes: list[NoteEvent],
    grid: ScoreGrid,
    duration_sec: float,
    quantize_strength: float = 0.0,
    sensitivity: DrumSensitivity = "standard",
    octave_shift: int = 0,
    play_style: PlayStyle = "natural",
    is_mono: bool = False,
    stem_role: str = "",
    voice_family: InstrumentFamily | None = None,
) -> list[NoteEvent]:
    """Filter, transpose, quantize, deduplicate, and stylize NoteEvents for synthesis or MIDI export."""
    if not notes:
        return []

    role = (stem_role or "").lower()
    is_pad_context = (
        voice_family == "pads"
        or role in ("synth.pads_strings", "synth_other", "strings")
    ) and play_style != "arp_8bit"
    is_bass_context = role == "bass" or voice_family == "bass"

    min_amp, min_dur = PITCH_SENSITIVITY_THRESHOLDS.get(sensitivity, (0.22, 0.05))
    if is_pad_context:
        pad_min_dur = 0.14 if sensitivity == "standard" else (0.20 if sensitivity == "tight" else 0.08)
        min_dur = max(min_dur, pad_min_dur)

    pitch_bounds = _role_pitch_bounds(role)
    q = float(np.clip(quantize_strength, 0.0, 1.0))
    dur_limit = max(0.05, float(duration_sec))
    shift = int(np.clip(octave_shift, -2, 2)) * 12

    # 1. Filter by amplitude/duration, pre-transposition role pitch bounds, transpose & quantize
    filtered: list[NoteEvent] = []
    for n in notes:
        orig_dur = float(n.end) - float(n.start)
        raw_pitch = int(n.pitch)
        if float(n.amp) < min_amp or orig_dur < min_dur:
            continue
        if pitch_bounds is not None and not (pitch_bounds[0] <= raw_pitch <= pitch_bounds[1]):
            continue
        t_orig = max(0.0, float(n.start))
        if q > 0.0 and len(grid.t) > 0:
            r = grid.row(t_orig)
            t_grid = float(grid.t[r])
            t_start = (1.0 - q) * t_orig + q * t_grid
        else:
            t_start = t_orig
        t_start = max(0.0, t_start)
        if t_start >= dur_limit - 0.02:
            continue
        note_dur = max(0.045, orig_dur)
        t_end = min(dur_limit, t_start + note_dur)
        if t_end <= t_start + 0.02:
            continue
        pitch = int(np.clip(raw_pitch + shift, 24, 108))
        amp = float(np.clip(float(n.amp), 0.08, 1.0))
        filtered.append(
            NoteEvent(
                start=round(t_start, 4),
                end=round(t_end, 4),
                pitch=pitch,
                amp=round(amp, 4),
            )
        )

    if not filtered:
        return []

    # 2. Deduplicate same-pitch notes starting within 20 ms (keep louder, break ties by longer)
    filtered.sort(key=lambda ev: (ev.start, ev.pitch))
    deduped: list[NoteEvent] = []
    last_by_pitch: dict[int, int] = {}
    for ev in filtered:
        prev_idx = last_by_pitch.get(ev.pitch)
        if prev_idx is not None and (ev.start - deduped[prev_idx].start) < 0.020:
            prev = deduped[prev_idx]
            prev_dur = prev.end - prev.start
            cur_dur = ev.end - ev.start
            if (ev.amp > prev.amp + 1e-4) or (abs(ev.amp - prev.amp) <= 1e-4 and cur_dur > prev_dur):
                deduped[prev_idx] = ev
        else:
            last_by_pitch[ev.pitch] = len(deduped)
            deduped.append(ev)

    # 2b. Merge consecutive same-pitch re-triggers (<120 ms gap) on sustained pad stems
    if is_pad_context:
        merged_by_pitch: list[NoteEvent] = []
        active_same: dict[int, int] = {}
        for ev in deduped:
            prev_idx = active_same.get(ev.pitch)
            if prev_idx is not None and (ev.start - merged_by_pitch[prev_idx].end) < 0.12:
                prev = merged_by_pitch[prev_idx]
                merged_by_pitch[prev_idx] = prev.model_copy(
                    update={
                        "end": round(max(prev.end, ev.end), 4),
                        "amp": round(max(prev.amp, ev.amp), 4),
                    }
                )
            else:
                active_same[ev.pitch] = len(merged_by_pitch)
                merged_by_pitch.append(ev)
        deduped = merged_by_pitch

    # 3. Monophonic fundamental extraction & overlap trimming (keeps basslines & leads tight)
    if is_mono:
        deduped.sort(key=lambda ev: (ev.start, ev.pitch, -ev.amp))
        # Group simultaneous note starts within 35 ms
        groups: list[list[NoteEvent]] = []
        for ev in deduped:
            if groups and (ev.start - groups[-1][0].start) < 0.035:
                groups[-1].append(ev)
            else:
                groups.append([ev])

        mono_out: list[NoteEvent] = []
        for grp in groups:
            if len(grp) == 1:
                mono_out.append(grp[0])
                continue
            grp_sorted = sorted(grp, key=lambda ev: (ev.pitch, -ev.amp))
            chosen = grp_sorted[0]
            for cand in grp_sorted[1:]:
                diff = cand.pitch - chosen.pitch
                if diff in (12, 19, 24) and chosen.amp >= cand.amp * 0.50:
                    # Prefer lower fundamental over simultaneous octave / 12th overtone
                    continue
                if is_bass_context:
                    if cand.amp > chosen.amp * 1.45:
                        chosen = cand
                elif cand.amp > chosen.amp:
                    chosen = cand
            mono_out.append(chosen)

        trimmed: list[NoteEvent] = []
        for idx, ev in enumerate(mono_out):
            end_t = ev.end
            if idx + 1 < len(mono_out):
                end_t = min(end_t, mono_out[idx + 1].start)
            if end_t - ev.start >= 0.03:
                trimmed.append(ev.model_copy(update={"end": round(end_t, 4)}))
        deduped = trimmed
    elif play_style != "arp_8bit":
        # 3b. Polyphonic overtone ghost pruning & voice-count cap
        deduped.sort(key=lambda ev: (ev.start, ev.pitch))
        pruned: list[NoteEvent] = []
        for ev in deduped:
            if ev.pitch >= 72:
                is_ghost = any(
                    abs(ev.start - prev.start) < 0.035
                    and (ev.pitch - prev.pitch) in (12, 19)
                    and ev.amp < prev.amp * 0.75
                    for prev in reversed(pruned)
                    if (ev.start - prev.start) < 0.04
                )
                if is_ghost:
                    continue
            pruned.append(ev)

        max_poly = 3 if (is_pad_context and sensitivity != "detailed") else 4
        capped: list[NoteEvent] = []
        active_indices: list[int] = []
        for ev in pruned:
            active_indices = [
                ai for ai in active_indices if capped[ai].end > ev.start + 0.01
            ]
            if len(active_indices) < max_poly:
                active_indices.append(len(capped))
                capped.append(ev)
            else:
                # Never evict the lowest active root note if it has reasonable amplitude
                lowest_ai = min(active_indices, key=lambda ai: capped[ai].pitch)
                evict_candidates = [
                    ai for ai in active_indices
                    if not (ai == lowest_ai and capped[ai].amp >= 0.25)
                ]
                if not evict_candidates:
                    evict_candidates = active_indices
                weakest_ai = min(evict_candidates, key=lambda ai: capped[ai].amp)
                if ev.amp > capped[weakest_ai].amp + 0.04:
                    # Shorten evicted note slightly so it exits cleanly before replacement
                    capped[weakest_ai] = capped[weakest_ai].model_copy(
                        update={"end": round(max(capped[weakest_ai].start + 0.04, ev.start), 4)}
                    )
                    active_indices.remove(weakest_ai)
                    active_indices.append(len(capped))
                    capped.append(ev)
        deduped = capped

    # 4. Play style transformation
    if play_style == "staccato":
        styled: list[NoteEvent] = []
        for ev in deduped:
            dur = ev.end - ev.start
            short_dur = max(0.045, min(dur * 0.45, 0.16))
            styled.append(
                ev.model_copy(
                    update={
                        "end": round(min(dur_limit, ev.start + short_dur), 4),
                        "amp": round(min(1.0, ev.amp * 1.08), 4),
                    }
                )
            )
        return styled

    if play_style == "smooth":
        if is_mono:
            smooth_mono: list[NoteEvent] = []
            for idx, ev in enumerate(deduped):
                end_t = ev.end
                if idx + 1 < len(deduped):
                    gap = deduped[idx + 1].start - ev.end
                    if 0.0 < gap < 0.22:
                        end_t = deduped[idx + 1].start
                smooth_mono.append(ev.model_copy(update={"end": round(min(dur_limit, max(ev.start + 0.045, end_t)), 4)}))
            return smooth_mono

        # Polyphonic smooth: extend each note slightly up to next same-pitch onset
        next_same_pitch: dict[int, list[int]] = {}
        for idx, ev in enumerate(deduped):
            next_same_pitch.setdefault(ev.pitch, []).append(idx)
        pos_in_list: dict[int, int] = {p: 0 for p in next_same_pitch}
        smooth_poly: list[NoteEvent] = []
        for idx, ev in enumerate(deduped):
            occ = next_same_pitch[ev.pitch]
            p_idx = pos_in_list[ev.pitch]
            pos_in_list[ev.pitch] = p_idx + 1
            ext_end = min(dur_limit, ev.end + 0.18)
            if p_idx + 1 < len(occ):
                nxt = deduped[occ[p_idx + 1]]
                gap = nxt.start - ev.end
                if 0.0 < gap < 0.22:
                    ext_end = max(ext_end, nxt.start)
                ext_end = min(ext_end, nxt.start)
            smooth_poly.append(ev.model_copy(update={"end": round(max(ev.start + 0.045, ext_end), 4)}))
        return smooth_poly

    if play_style == "arp_8bit":
        if len(grid.t) >= 2:
            base_steps = np.asarray(grid.t, dtype=np.float64)
        else:
            step = (60.0 / max(40.0, float(grid.bpm or 120.0))) / 4.0
            base_steps = np.arange(0.0, dur_limit, step, dtype=np.float64)

        # Subdivide 16th steps into 32nds for slow ballads so arps feel lively
        if float(grid.bpm or 120.0) < 95.0 and len(base_steps) >= 2:
            mids = 0.5 * (base_steps[:-1] + base_steps[1:])
            step_times = np.sort(np.concatenate([base_steps, mids]))
        else:
            step_times = base_steps

        step_times = step_times[step_times < dur_limit]
        if len(step_times) == 0:
            return deduped

        default_step_len = float(np.median(np.diff(step_times))) if len(step_times) > 1 else 0.125
        arp_out: list[NoteEvent] = []
        # Two-pointer window scan over sorted notes for O(N + S) performance
        scan_idx = 0
        active: list[NoteEvent] = []
        for s_idx, t0_raw in enumerate(step_times):
            t0 = float(t0_raw)
            t1 = float(step_times[s_idx + 1]) if (s_idx + 1 < len(step_times)) else min(dur_limit, t0 + default_step_len)
            if t1 <= t0 + 0.015:
                continue
            while scan_idx < len(deduped) and deduped[scan_idx].start <= t0 + 0.015:
                active.append(deduped[scan_idx])
                scan_idx += 1
            active = [ev for ev in active if ev.end > t0 + 0.005]
            if not active:
                continue
            pitches = sorted({ev.pitch for ev in active})
            chosen_pitch = pitches[s_idx % len(pitches)]
            chosen_amp = max(ev.amp for ev in active)
            note_end = min(dur_limit, t0 + (t1 - t0) * 0.92)
            arp_out.append(
                NoteEvent(
                    start=round(t0, 4),
                    end=round(max(t0 + 0.025, note_end), 4),
                    pitch=chosen_pitch,
                    amp=round(float(np.clip(chosen_amp, 0.12, 1.0)), 4),
                )
            )
        return arp_out if arp_out else deduped

    return deduped


def _apply_stereo_chorus(audio: np.ndarray, amount: float, sr: int = SR) -> np.ndarray:
    amt = float(np.clip(amount, 0.0, 1.0))
    if amt <= 0.01 or len(audio) < 64:
        return audio
    n = len(audio)
    t = np.arange(n, dtype=np.float32) / float(sr)
    base_delay = 0.007 * sr
    depth = 0.0019 * sr
    lfo = np.sin(2.0 * np.pi * 0.65 * t).astype(np.float32)
    idx_base = np.arange(n, dtype=np.float32)
    idx_l = np.clip(idx_base - (base_delay + depth * lfo), 0.0, float(n - 1))
    idx_r = np.clip(idx_base - (base_delay - depth * lfo), 0.0, float(n - 1))
    x = np.arange(n, dtype=np.float32)
    wet_l = np.interp(idx_l, x, audio[:, 0]).astype(np.float32)
    wet_r = np.interp(idx_r, x, audio[:, 1]).astype(np.float32)
    mix_amt = amt * 0.45
    out = np.empty_like(audio, dtype=np.float32)
    out[:, 0] = audio[:, 0] * (1.0 - mix_amt * 0.35) + wet_l * mix_amt
    out[:, 1] = audio[:, 1] * (1.0 - mix_amt * 0.35) + wet_r * mix_amt
    return out


def render_pitched_track(
    notes: list[NoteEvent],
    grid: ScoreGrid,
    duration_sec: float,
    voice: InstrumentVoiceBackend,
    quantize_strength: float = 0.0,
    sensitivity: DrumSensitivity = "standard",
    octave_shift: int = 0,
    play_style: PlayStyle = "natural",
    is_mono: bool = False,
    brightness: float = 0.0,
    sustain: float = 0.0,
    chorus: float = 0.0,
    target_rms: float | None = None,
    n_samples_override: int | None = None,
    sr: int = SR,
    stem_role: str = "",
) -> tuple[np.ndarray, int]:
    """Render NoteEvent list into a stereo float32 track matching duration/sample count.

    Returns (audio_stereo_float32, rendered_note_count).
    """
    n_samples = (
        int(n_samples_override)
        if n_samples_override is not None and n_samples_override > 0
        else max(1, int(round(duration_sec * sr)))
    )
    eff_dur = n_samples / float(sr)
    conditioned = condition_pitched_notes(
        notes=notes,
        grid=grid,
        duration_sec=eff_dur,
        quantize_strength=quantize_strength,
        sensitivity=sensitivity,
        octave_shift=octave_shift,
        play_style=play_style,
        is_mono=is_mono,
        stem_role=stem_role,
        voice_family=voice.info.family,
    )
    if not conditioned:
        return np.zeros((n_samples, 2), dtype=np.float32), 0

    b = float(np.clip(brightness, -1.0, 1.0))
    s = float(np.clip(sustain, -1.0, 1.0))

    stream_fn = getattr(voice, "render_notes_stream", None)
    if callable(stream_fn):
        mix = stream_fn(conditioned, n_samples, sr=sr, brightness=b, sustain=s)
    else:
        mix = np.zeros((n_samples, 2), dtype=np.float32)
        voice_scale = 0.90 if is_mono else 0.72
        # Memoize rendered note waveforms for fast repeated/arpeggiated notes
        note_cache: dict[tuple[int, int, int], np.ndarray] = {}
        for idx, ev in enumerate(conditioned):
            start = int(round(ev.start * sr))
            if start >= n_samples:
                continue
            dur = max(0.03, ev.end - ev.start)
            dur_bucket = int(round(dur / 0.025))
            vel_bucket = int(round(ev.amp / 0.08))
            cache_key = (ev.pitch, dur_bucket, vel_bucket)
            rendered = note_cache.get(cache_key)
            if rendered is None:
                seed = (ev.pitch * 977 + dur_bucket * 131 + vel_bucket * 31 + idx) & 0xFFFFFFFF
                rng = np.random.default_rng(seed)
                q_dur = max(0.03, dur_bucket * 0.025)
                q_vel = float(np.clip(vel_bucket * 0.08, 0.12, 1.0))
                rendered = _ensure_stereo(
                    voice.render_note(
                        midi_pitch=ev.pitch,
                        duration_sec=q_dur,
                        velocity=q_vel,
                        sr=sr,
                        brightness=b,
                        sustain=s,
                        rng=rng,
                    )
                )
                if len(note_cache) < 512:
                    note_cache[cache_key] = rendered

            end = min(n_samples, start + len(rendered))
            mix[start:end] += rendered[: end - start] * voice_scale

    eff_chorus = float(np.clip(voice.info.default_chorus + chorus * (1.0 - voice.info.default_chorus), 0.0, 1.0))
    if eff_chorus > 0.01:
        mix = _apply_stereo_chorus(mix, eff_chorus, sr=sr)

    if target_rms is not None and target_rms > 1e-5:
        cur_rms = compute_active_rms(mix, sr=sr)
        if cur_rms > 1e-6:
            headroom = FAMILY_RMS_HEADROOM.get(voice.info.family, 0.80)
            scale = float(np.clip((target_rms * headroom) / cur_rms, 0.25, 2.2))
            mix *= scale

    return _soft_limit(mix), len(conditioned)


def render_instrument_preview_wav(
    voice: InstrumentVoiceBackend,
    mode: str = "phrase",
    midi: int | None = None,
    chord: str | None = None,
    bpm: float = 120.0,
    octave_shift: int = 0,
    brightness: float = 0.0,
    sustain: float = 0.0,
    chorus: float = 0.0,
) -> bytes:
    """Render WAV preview bytes for a musical phrase, single note, or voiced chord."""
    eff_oct = int(np.clip(voice.info.default_octave + octave_shift, 1, 6))
    base_c = int(np.clip((eff_oct + 1) * 12, 24, 84))
    b = float(np.clip(brightness, -1.0, 1.0))
    s = float(np.clip(sustain, -1.0, 1.0))
    eff_chorus = float(np.clip(voice.info.default_chorus + chorus * (1.0 - voice.info.default_chorus), 0.0, 1.0))
    rng = np.random.default_rng(42)

    if mode == "note":
        target = int(np.clip(midi if midi is not None else base_c, 24, 108))
        audio = _ensure_stereo(
            voice.render_note(target, 0.55, velocity=0.88, sr=SR, brightness=b, sustain=s, rng=rng)
        )
        if eff_chorus > 0.01:
            audio = _apply_stereo_chorus(audio, eff_chorus, sr=SR)
        return _encode_wav_bytes(audio, SR, subtype="PCM_16")

    if mode == "chord":
        chord_name = chord or "Cmaj"
        intervals = CHORD_INTERVALS.get(chord_name)
        if intervals is None:
            raise ValueError(f"Unknown preview chord '{chord_name}'")
        dur = 0.90
        n_samples = int(round((dur + 0.65) * SR))
        mix = np.zeros((n_samples, 2), dtype=np.float32)
        strum_sec = 0.018 if voice.info.family in ("guitar", "keys") else 0.0
        for idx, semis in enumerate(intervals):
            p = int(np.clip(base_c + semis, 24, 108))
            start = int(round(idx * strum_sec * SR))
            seg = _ensure_stereo(
                voice.render_note(p, dur, velocity=0.82, sr=SR, brightness=b, sustain=s, rng=np.random.default_rng(100 + idx))
            )
            end = min(n_samples, start + len(seg))
            mix[start:end] += seg[: end - start] * 0.58
        if eff_chorus > 0.01:
            mix = _apply_stereo_chorus(mix, eff_chorus, sr=SR)
        return _encode_wav_bytes(mix, SR, subtype="PCM_16")

    if mode == "phrase":
        eff_bpm = float(np.clip(bpm, 60.0, 200.0))
        beat = 60.0 / eff_bpm
        fam = voice.info.family
        events: list[tuple[float, float, int, float]] = []

        if fam == "bass":
            # 1-bar funky bassline groove
            pattern = [
                (0.0, 0.72, 0, 0.94),
                (0.85, 0.35, 0, 0.78),
                (1.25, 0.45, 3, 0.86),
                (2.0, 0.65, 5, 0.92),
                (2.75, 0.42, 7, 0.90),
                (3.25, 0.35, -2, 0.80),
                (3.65, 0.32, 0, 0.88),
            ]
            events = [(st * beat, ln * beat, base_c + iv, v) for st, ln, iv, v in pattern]
            is_mono = True
        elif fam == "pads":
            # Warm I -> V sustained chord progression
            for iv in (0, 4, 7, 12):
                events.append((0.0, 1.9 * beat, base_c + iv, 0.72))
            for iv in (-5, -1, 2, 7):
                events.append((2.0 * beat, 1.9 * beat, base_c + iv, 0.72))
            is_mono = False
        elif fam == "keys":
            # Expressive broken-chord keys figure
            notes_seq = [
                (0.0, 0.85, 0, 0.84),
                (0.5, 0.70, 4, 0.76),
                (1.0, 0.80, 7, 0.82),
                (1.5, 0.65, 11, 0.74),
                (2.0, 0.85, -3, 0.86),
                (2.5, 0.70, 0, 0.78),
                (3.0, 0.80, 4, 0.84),
                (3.5, 0.70, 7, 0.78),
            ]
            events = [(st * beat, ln * beat, base_c + iv, v) for st, ln, iv, v in notes_seq]
            is_mono = False
        elif fam == "guitar":
            # Strummed Cmaj -> picked arpeggio -> strummed Gmaj
            for i, iv in enumerate((0, 4, 7, 12)):
                events.append((i * 0.02, 1.15 * beat, base_c + iv, 0.82))
            for i, iv in enumerate((7, 4, 0, 4)):
                events.append(((1.2 + i * 0.25) * beat, 0.45 * beat, base_c + iv, 0.74))
            for i, iv in enumerate((-5, -1, 2, 7)):
                events.append((2.4 * beat + i * 0.02, 1.45 * beat, base_c + iv, 0.84))
            is_mono = False
        else:
            # Upbeat melodic hook for leads & synths
            hook = [
                (0.0, 0.45, 0, 0.88),
                (0.5, 0.45, 4, 0.82),
                (1.0, 0.45, 7, 0.86),
                (1.5, 0.70, 9, 0.90),
                (2.25, 0.45, 7, 0.84),
                (2.75, 0.42, 4, 0.80),
                (3.25, 0.38, 2, 0.78),
                (3.65, 0.65, 0, 0.92),
            ]
            events = [(st * beat, ln * beat, base_c + iv, v) for st, ln, iv, v in hook]
            is_mono = bool(voice.info.monophonic_hint)

        end_max = max((st + ln for st, ln, _, _ in events), default=2.0)
        total_dur = end_max + 0.65
        n_samples = int(round(total_dur * SR))
        mix = np.zeros((n_samples, 2), dtype=np.float32)
        gain_scale = 0.88 if is_mono else 0.56
        for idx, (st_sec, ln_sec, pitch, vel) in enumerate(events):
            p = int(np.clip(pitch, 24, 108))
            start = int(round(st_sec * SR))
            if start >= n_samples:
                continue
            seg = _ensure_stereo(
                voice.render_note(
                    p,
                    max(0.08, ln_sec),
                    velocity=vel,
                    sr=SR,
                    brightness=b,
                    sustain=s,
                    rng=np.random.default_rng(200 + idx),
                )
            )
            end = min(n_samples, start + len(seg))
            mix[start:end] += seg[: end - start] * gain_scale
        if eff_chorus > 0.01:
            mix = _apply_stereo_chorus(mix, eff_chorus, sr=SR)
        return _encode_wav_bytes(mix, SR, subtype="PCM_16")

    raise ValueError(f"Unknown instrument preview mode '{mode}'")


# --------------------------------------------------------------------------- Pure-Python SMF Type-0 MIDI Encoder

def _vlq(value: int) -> bytes:
    val = max(0, int(value))
    out = [val & 0x7F]
    val >>= 7
    while val:
        out.append((val & 0x7F) | 0x80)
        val >>= 7
    return bytes(reversed(out))


def encode_notes_to_midi_bytes(
    notes: list[NoteEvent],
    bpm: float = 120.0,
    gm_program: int = 0,
    track_name: str = "DECOMPOST",
) -> bytes:
    """Encode NoteEvent list into a valid Standard MIDI File (Format 0, 480 PPQ)."""
    ppq = 480
    eff_bpm = float(np.clip(bpm or 120.0, 20.0, 300.0))
    us_per_quarter = max(1, int(round(60_000_000.0 / eff_bpm)))
    ticks_per_sec = ppq * (eff_bpm / 60.0)

    track = bytearray()
    # Meta: Track Name (0xFF 0x03)
    safe_name = track_name.encode("ascii", errors="ignore")[:64] or b"DECOMPOST"
    track.extend(b"\x00\xFF\x03" + _vlq(len(safe_name)) + safe_name)
    # Meta: Set Tempo (0xFF 0x51 0x03)
    track.extend(b"\x00\xFF\x51\x03" + us_per_quarter.to_bytes(3, byteorder="big"))
    # Program Change on channel 0
    track.extend(bytes([0x00, 0xC0, int(gm_program) & 0x7F]))

    # Collect (tick, sort_order, status, data1, data2) — note-off (0) before note-on (1) at same tick
    events: list[tuple[int, int, int, int, int]] = []
    for ev in notes:
        t_on = max(0, int(round(max(0.0, float(ev.start)) * ticks_per_sec)))
        t_off = max(t_on + 1, int(round(max(float(ev.start) + 0.01, float(ev.end)) * ticks_per_sec)))
        pitch = int(np.clip(int(ev.pitch), 0, 127))
        vel = max(1, min(127, int(round(float(ev.amp) * 127.0))))
        events.append((t_on, 1, 0x90, pitch, vel))
        events.append((t_off, 0, 0x80, pitch, 0))

    events.sort(key=lambda item: (item[0], item[1], item[3]))
    cur_tick = 0
    for tick, _, status, d1, d2 in events:
        delta = max(0, tick - cur_tick)
        cur_tick = tick
        track.extend(_vlq(delta))
        track.extend(bytes([status, d1, d2]))

    # End of Track meta-event
    track.extend(b"\x00\xFF\x2F\x00")

    header = b"MThd" + struct.pack(">IHHH", 6, 0, 1, ppq)
    chunk = b"MTrk" + struct.pack(">I", len(track)) + bytes(track)
    return header + chunk
