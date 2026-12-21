"""Audio-to-note transcription engines (Basic Pitch ONNX + GPU torchcrepe) with per-stem caching."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Callable

import librosa
import numpy as np
import soundfile as sf

from ...config import SR
from ...models.project import FinalizedManifest, FinalizedStemEntry
from ...models.score import NoteEvent, TabMode

log = logging.getLogger("decompost.score.transcribe")

# Deterministic test hook: (audio_path, stem_role, mode) -> list[NoteEvent]
TRANSCRIBER_OVERRIDE: Callable[[Path, str, str], list[NoteEvent]] | None = None

# Bumped when torchcrepe bass fmin moved off bin 0 (32.0 -> 36.0 Hz) so stale caches auto-refresh.
LEAD_NOTE_CACHE_VERSION = 2
# Bumped when Basic Pitch frequency bounds / min note lengths were tightened to cut overtone ghosts.
POLY_NOTE_CACHE_VERSION = 2


def _expected_cache_version(mode: TabMode) -> int:
    return LEAD_NOTE_CACHE_VERSION if mode == "lead" else POLY_NOTE_CACHE_VERSION


def _cache_path(project_dir: Path, stem_id: str, mode: TabMode) -> Path:
    return project_dir / "score" / "notes" / f"{stem_id}__{mode}.json"


def has_cached_notes(
    project_dir: Path, manifest: FinalizedManifest, stem_id: str, mode: TabMode
) -> bool:
    cp = _cache_path(project_dir, stem_id, mode)
    if not cp.exists():
        return False
    try:
        data = json.loads(cp.read_text(encoding="utf-8"))
        return (
            data.get("finalized_at") == manifest.finalized_at
            and data.get("cache_version", 1) == _expected_cache_version(mode)
        )
    except Exception:
        return False


def load_cached_notes_if_present(
    project_dir: Path, manifest: FinalizedManifest, stem_id: str, mode: TabMode
) -> list[NoteEvent] | None:
    cp = _cache_path(project_dir, stem_id, mode)
    if not cp.exists():
        return None
    try:
        data = json.loads(cp.read_text(encoding="utf-8"))
        if (
            data.get("finalized_at") != manifest.finalized_at
            or data.get("cache_version", 1) != _expected_cache_version(mode)
        ):
            return None
        return [NoteEvent(**n) for n in data.get("notes", [])]
    except Exception:
        return None


def transcribe_poly_basic_pitch(audio_path: Path, stem_role: str) -> list[NoteEvent]:
    """Polyphonic audio-to-note transcription using Basic Pitch ONNX (no TensorFlow)."""
    from basic_pitch import FilenameSuffix, build_icassp_2022_model_path
    from basic_pitch.inference import predict

    y, _ = sf.read(str(audio_path), dtype="float32")
    mono = y.mean(axis=1) if y.ndim > 1 else y
    if len(mono) == 0 or float(np.sqrt(np.mean(mono ** 2))) < 1e-4:
        return []

    model_path = build_icassp_2022_model_path(FilenameSuffix.onnx)
    params: dict = dict(onset_threshold=0.52, frame_threshold=0.34, minimum_note_length=90)
    if stem_role == "bass":
        params.update(
            minimum_frequency=32,
            maximum_frequency=280,
            onset_threshold=0.45,
            frame_threshold=0.30,
            minimum_note_length=90,
        )
    elif stem_role == "guitar":
        params.update(
            minimum_frequency=75,
            maximum_frequency=1450,
            onset_threshold=0.52,
            frame_threshold=0.32,
            minimum_note_length=85,
        )
    elif stem_role == "keys" or stem_role.startswith("keys"):
        params.update(
            minimum_frequency=55,
            maximum_frequency=2200,
            onset_threshold=0.50,
            frame_threshold=0.32,
            minimum_note_length=85,
        )
    elif stem_role in ("synth.pads_strings", "synth_other", "strings"):
        params.update(
            minimum_frequency=65,
            maximum_frequency=1350,
            onset_threshold=0.55,
            frame_threshold=0.36,
            minimum_note_length=130,
        )
    else:
        params.update(
            minimum_frequency=65,
            maximum_frequency=1800,
            onset_threshold=0.52,
            frame_threshold=0.34,
            minimum_note_length=90,
        )

    _, _, events = predict(str(audio_path), model_path, **params)
    return [
        NoteEvent(
            start=round(float(s), 4),
            end=round(float(e), 4),
            pitch=int(np.clip(int(p), 0, 127)),
            amp=round(float(np.clip(float(a), 0.0, 1.0)), 4),
        )
        for s, e, p, a, *_ in events
    ]


def transcribe_mono_crepe(audio_path: Path, stem_role: str) -> list[NoteEvent]:
    """Monophonic predominant-pitch tracking using GPU torchcrepe."""
    import torch
    import torchcrepe

    y, sr = sf.read(str(audio_path), dtype="float32")
    mono = y.mean(axis=1) if y.ndim > 1 else y
    if len(mono) < 512 or float(np.sqrt(np.mean(mono ** 2))) < 1e-4:
        return []
    if sr != SR:
        mono = librosa.resample(mono, orig_sr=sr, target_sr=SR)

    sr16 = 16000
    hop = 160
    dt = hop / sr16
    y16 = librosa.resample(mono, orig_sr=SR, target_sr=sr16).astype(np.float32)

    # Stem-specific pitch bounds & gating
    if stem_role == "bass":
        fmin, fmax, conf_thr = 36.0, 420.0, 0.42
    elif stem_role.startswith("vocals"):
        fmin, fmax, conf_thr = 80.0, 1100.0, 0.42
    elif stem_role == "guitar":
        fmin, fmax, conf_thr = 82.0, 1450.0, 0.50
    else:
        fmin, fmax, conf_thr = 80.0, 1600.0, 0.50

    # Defensive floor: fmin <= 32.0 Hz maps to torchcrepe bin 0 (31.66 Hz) and traps Viterbi
    # at near-zero confidence across real bass tracks.
    fmin = max(36.0, fmin)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    wav = torch.tensor(y16, dtype=torch.float32)[None]
    pitch, pd = torchcrepe.predict(
        wav,
        sr16,
        hop_length=hop,
        fmin=fmin,
        fmax=fmax,
        model="full",
        batch_size=2048,
        device=device,
        return_periodicity=True,
    )
    pitch = torchcrepe.filter.median(pitch, 5)
    pd = torchcrepe.filter.mean(pd, 3)
    f0 = pitch[0].cpu().numpy()
    conf = pd[0].cpu().numpy()

    rms = librosa.feature.rms(y=y16, frame_length=512, hop_length=hop)[0]
    n_frames = min(len(f0), len(rms))
    f0, conf, rms = f0[:n_frames], conf[:n_frames], rms[:n_frames]

    rms_ref = float(np.percentile(rms, 95)) + 1e-9
    rel_rms = rms / rms_ref
    onset_frames = set(
        int(x)
        for x in librosa.onset.onset_detect(
            y=y16, sr=sr16, hop_length=hop, backtrack=False, delta=0.14, wait=7
        )
    )
    voiced = (conf >= conf_thr) & (rel_rms >= 0.08)
    if not voiced.any():
        return []

    stem_ref = float(np.percentile(rms[voiced], 92)) + 1e-9
    norm_rms = rms / stem_ref
    midi_f = librosa.hz_to_midi(np.maximum(f0, 10.0))

    notes: list[NoteEvent] = []
    cur_start: int | None = None
    cur_vals: list[float] = []
    cur_amps: list[float] = []
    cur_center = 0.0
    drift_count = 0

    def flush(end_idx: int) -> None:
        nonlocal cur_start, cur_vals, cur_amps, drift_count
        if cur_start is not None and (end_idx - cur_start) >= 5 and cur_vals:
            med_p = int(np.clip(int(round(float(np.median(cur_vals)))), 0, 127))
            amp = float(np.clip(np.percentile(cur_amps, 80) * 1.15, 0.15, 1.0))
            notes.append(
                NoteEvent(
                    start=round(cur_start * dt, 4),
                    end=round(end_idx * dt, 4),
                    pitch=med_p,
                    amp=round(amp, 3),
                )
            )
        cur_start, cur_vals, cur_amps, drift_count = None, [], [], 0

    for i in range(n_frames):
        if not voiced[i]:
            flush(i)
            continue
        mf = float(midi_f[i])
        amp_i = float(min(1.0, norm_rms[i] * conf[i]))
        if cur_start is None:
            cur_start, cur_vals, cur_amps, cur_center, drift_count = i, [mf], [amp_i], mf, 0
            continue
        if i in onset_frames and (i - cur_start) >= 6:
            flush(i)
            cur_start, cur_vals, cur_amps, cur_center = i, [mf], [amp_i], mf
            continue
        if abs(mf - cur_center) > 0.72:
            drift_count += 1
            if drift_count >= 3:
                split_at = i - 2
                cur_vals = cur_vals[:-2] if len(cur_vals) > 2 else cur_vals
                cur_amps = cur_amps[:-2] if len(cur_amps) > 2 else cur_amps
                flush(split_at)
                cur_start = split_at
                cur_vals = [float(midi_f[j]) for j in range(split_at, i + 1)]
                cur_amps = [amp_i] * len(cur_vals)
                cur_center = float(np.median(cur_vals))
                continue
        else:
            drift_count = 0
        cur_vals.append(mf)
        cur_amps.append(amp_i)
        cur_center = float(np.median(cur_vals[-15:]))

    flush(n_frames)
    return notes


def get_or_transcribe_notes(
    project_dir: Path,
    manifest: FinalizedManifest,
    stem: FinalizedStemEntry,
    mode: TabMode,
    progress_cb: Callable[[int, str, str], None] | None = None,
) -> list[NoteEvent]:
    """Return cached NoteEvents for `(stem, mode)` or run transcription & persist cache."""
    cached = load_cached_notes_if_present(project_dir, manifest, stem.id, mode)
    if cached is not None:
        return cached

    audio_path = project_dir / "finalized" / stem.path
    if not audio_path.exists():
        raise FileNotFoundError(f"Finalized stem file missing: {audio_path}")

    if TRANSCRIBER_OVERRIDE is not None:
        if progress_cb:
            progress_cb(35, "Transcribing notes...", f"{stem.label} ({mode})")
        notes = TRANSCRIBER_OVERRIDE(audio_path, stem.role, mode)
    elif mode == "lead":
        if progress_cb:
            progress_cb(30, "Tracking melody (CREPE GPU)...", f"Analyzing {stem.label}")
        notes = transcribe_mono_crepe(audio_path, stem.role)
    else:
        if progress_cb:
            progress_cb(30, "Transcribing notes (Basic Pitch ONNX)...", f"Analyzing {stem.label}")
        notes = transcribe_poly_basic_pitch(audio_path, stem.role)

    cp = _cache_path(project_dir, stem.id, mode)
    cp.parent.mkdir(parents=True, exist_ok=True)
    cp.write_text(
        json.dumps(
            {
                "finalized_at": manifest.finalized_at,
                "cache_version": _expected_cache_version(mode),
                "stem_id": stem.id,
                "mode": mode,
                "notes": [n.model_dump() for n in notes],
            }
        ),
        encoding="utf-8",
    )
    return notes
