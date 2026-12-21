"""High-level Module 3 (Song Recomposter) orchestrator consuming Module 1's FinalizedManifest."""
from __future__ import annotations

import io
import math
import time
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from ...config import SR, STEM_META
from ...models.project import FinalizedManifest, FinalizedStemEntry, ProjectState
from ...models.remix import RemixTrackState, RemixWorkspace, UpdateRemixTrackRequest
from ..score.drums import get_or_detect_drum_hits
from ..score.grid import ScoreGrid
from ..score.service import load_finalized_manifest
from ..score.transcribe import get_or_transcribe_notes, has_cached_notes
from .drum_kits import get_drum_kit, list_drum_kits
from .drum_synth import render_drum_track
from .instruments import (
    default_family_for_stem,
    default_instrument_for_stem,
    get_instrument,
    is_monophonic_output,
    list_instruments,
    resolve_tracking_mode,
)
from .pitched_synth import (
    compute_active_rms,
    condition_pitched_notes,
    encode_notes_to_midi_bytes,
    render_pitched_track,
)
from .sfm_importer import scan_pending_sfm_packs
from .sfz import list_sfz_packs_payload
from .soundfont import list_soundfonts_payload, list_starter_soundfonts


def _role_fit_hint(stem_id: str, stem_role: str) -> str:
    sid = stem_id.lower()
    role = stem_role.lower()
    if sid in ("drums", "bass", "guitar", "piano", "organ") or role.startswith(("drums", "keys")) or role in ("bass", "guitar"):
        return "great"
    if sid in ("vocals", "lead_vocals", "backing_vocals", "fx") or role.startswith("vocals") or role == "fx":
        return "original_recommended"
    return "fair"


def evaluate_recompose_fit(
    orig_audio: np.ndarray | None,
    rendered_audio: np.ndarray | None,
    sr: int,
    kind: str,
    event_count: int,
) -> tuple[str, float, str]:
    """Fast (<150 ms) acoustic fit check comparing rendered output against the original stem."""
    if event_count <= 0 or orig_audio is None or rendered_audio is None or orig_audio.size == 0 or rendered_audio.size == 0:
        return ("original_recommended", 0.0, "No clear notes or hits detected — best kept Original.")

    try:
        m1 = orig_audio.mean(axis=1) if orig_audio.ndim > 1 else orig_audio
        m2 = rendered_audio.mean(axis=1) if rendered_audio.ndim > 1 else rendered_audio
        n = min(len(m1), len(m2))
        if n < max(1, int(0.3 * sr)):
            return ("fair", 0.5, "Track too short for reliable fit scoring.")
        orig_rms = float(np.sqrt(np.mean(m1[:n] ** 2)))
        ren_rms = float(np.sqrt(np.mean(m2[:n] ** 2)))
        if orig_rms < 1e-4 or ren_rms < 1e-4:
            return ("original_recommended", 0.0, "Near-silent stem or render — best kept Original.")

        # Sample up to three 20s windows across the track so silent intros don't skew scoring
        win_len = int(20 * sr)
        if n > 3 * win_len:
            starts = [int(n * 0.12), int(n * 0.45), max(0, int(n * 0.78) - win_len // 2)]
            chunks1 = [m1[s : min(n, s + win_len)] for s in starts]
            chunks2 = [m2[s : min(n, s + win_len)] for s in starts]
            s1 = np.concatenate(chunks1).astype(np.float32)
            s2 = np.concatenate(chunks2).astype(np.float32)
        else:
            s1 = m1[:n].astype(np.float32)
            s2 = m2[:n].astype(np.float32)

        # Downsample lightly for fast onset & chroma evaluation
        eval_sr = sr
        if sr > 22050:
            s1 = s1[::2]
            s2 = s2[::2]
            eval_sr = sr // 2

        o1 = librosa.onset.onset_strength(y=s1, sr=eval_sr, hop_length=512)
        o2 = librosa.onset.onset_strength(y=s2, sr=eval_sr, hop_length=512)
        if np.std(o1) < 1e-6 or np.std(o2) < 1e-6:
            onset_corr = 0.0
        else:
            onset_corr = float(np.clip(np.corrcoef(o1, o2)[0, 1], 0.0, 1.0))

        if kind == "drums":
            score = round(onset_corr, 3)
            pct = int(round(score * 100))
            if score >= 0.55:
                return ("great", score, f"Tight rhythm match ({pct}%)")
            if score >= 0.32:
                return (
                    "fair",
                    score,
                    f"Moderate rhythm match ({pct}%) — try Tight/Detailed sensitivity or blending with Original",
                )
            return (
                "original_recommended",
                score,
                f"Weak transient match ({pct}%) — best kept Original or lightly blended",
            )

        # Pitched stems: combine chroma pitch cosine similarity with rhythmic onset correlation
        c1 = librosa.feature.chroma_stft(y=s1, sr=eval_sr, n_fft=2048, hop_length=1024)
        c2 = librosa.feature.chroma_stft(y=s2, sr=eval_sr, n_fft=2048, hop_length=1024)
        e1 = librosa.feature.rms(y=s1, frame_length=2048, hop_length=1024)[0]
        e2 = librosa.feature.rms(y=s2, frame_length=2048, hop_length=1024)[0]
        cols = min(c1.shape[1], c2.shape[1], len(e1), len(e2))
        c1, c2, e1, e2 = c1[:, :cols], c2[:, :cols], e1[:cols], e2[:cols]
        mask = (e1 > float(np.percentile(e1, 50))) & (e2 > float(np.percentile(e2, 50)))
        if int(np.sum(mask)) < 4:
            chroma_sim = 0.0
        else:
            n1 = np.linalg.norm(c1[:, mask], axis=0) + 1e-8
            n2 = np.linalg.norm(c2[:, mask], axis=0) + 1e-8
            chroma_sim = float(np.clip(np.mean(np.sum(c1[:, mask] * c2[:, mask], axis=0) / (n1 * n2)), 0.0, 1.0))

        score = round(float(np.clip(0.65 * chroma_sim + 0.35 * onset_corr, 0.0, 1.0)), 3)
        pct_p = int(round(chroma_sim * 100))
        pct_t = int(round(onset_corr * 100))
        if (chroma_sim >= 0.80 and onset_corr >= 0.30) or score >= 0.70:
            return ("great", score, f"Strong pitch ({pct_p}%) & timing ({pct_t}%) match")
        if score >= 0.56 and chroma_sim >= 0.70 and onset_corr >= 0.14:
            return (
                "fair",
                score,
                f"Moderate fit (pitch {pct_p}%, timing {pct_t}%) — try blending with Original",
            )
        return (
            "original_recommended",
            score,
            f"Low pitch/timing match ({pct_p}% / {pct_t}% — gliding notes, reverb, or FX). Best Original or lightly blended.",
        )
    except Exception:
        return ("fair", 0.5, "Fit check unavailable")


def stem_remix_capabilities(stem: FinalizedStemEntry) -> dict:
    hint = _role_fit_hint(stem.id, stem.role)
    if stem.role.startswith("drums") or stem.id == "drums":
        return {
            "supported": True,
            "kind": "drums",
            "label": "Drum Kit Re-Synthesizer",
            "role_fit_hint": hint,
        }
    return {
        "supported": True,
        "kind": "pitched",
        "label": "Pitched Instrument Synthesizer",
        "default_family": default_family_for_stem(stem.id, stem.role),
        "default_instrument_id": default_instrument_for_stem(stem.id, stem.role),
        "default_tracking": "mono" if is_monophonic_output("auto", stem.id, stem.role) else "poly",
        "role_fit_hint": hint,
    }


def rendered_stem_path(project_dir: Path, stem_id: str) -> Path:
    return project_dir / "remix" / "rendered" / f"{stem_id}.wav"


def reconcile_workspace(project_dir: Path, manifest: FinalizedManifest) -> RemixWorkspace:
    ws = RemixWorkspace.load(project_dir)
    changed = False
    if ws.finalized_at_snapshot != manifest.finalized_at:
        ws.finalized_at_snapshot = manifest.finalized_at
        for tr in ws.tracks.values():
            tr.rendered_version = ""
            tr.source_mode = "original"
            tr.blend = 0.0
            tr.fit_tier = ""
            tr.fit_score = 0.0
            tr.fit_reason = ""
            tr.hit_count = 0
            tr.note_count = 0
        changed = True

    manifest_ids = {s.id for s in manifest.stems}
    for stem in manifest.stems:
        caps = stem_remix_capabilities(stem)
        if stem.id not in ws.tracks:
            ws.tracks[stem.id] = RemixTrackState(
                stem_id=stem.id,
                instrument_id=(
                    default_instrument_for_stem(stem.id, stem.role)
                    if caps["kind"] == "pitched"
                    else ""
                ),
            )
            changed = True
        else:
            tr = ws.tracks[stem.id]
            if caps["kind"] == "pitched":
                if not tr.instrument_id:
                    tr.instrument_id = default_instrument_for_stem(stem.id, stem.role)
                    changed = True
                elif tr.instrument_id.startswith(("sf2__", "sfz__")):
                    try:
                        get_instrument(tr.instrument_id)
                    except KeyError:
                        tr.instrument_id = default_instrument_for_stem(stem.id, stem.role)
                        tr.rendered_version = ""
                        tr.source_mode = "original"
                        tr.blend = 0.0
                        tr.fit_tier = ""
                        tr.fit_score = 0.0
                        tr.fit_reason = ""
                        tr.note_count = 0
                        changed = True
            elif caps["kind"] == "drums" and tr.kit_id.startswith(("sf2drum__", "sfzdrum__")):
                try:
                    get_drum_kit(tr.kit_id)
                except KeyError:
                    tr.kit_id = "chiptune_8bit"
                    tr.rendered_version = ""
                    tr.source_mode = "original"
                    tr.blend = 0.0
                    tr.fit_tier = ""
                    tr.fit_score = 0.0
                    tr.fit_reason = ""
                    tr.hit_count = 0
                    changed = True
            rp = rendered_stem_path(project_dir, stem.id)
            if tr.rendered_version and not rp.exists():
                tr.rendered_version = ""
                tr.source_mode = "original"
                tr.blend = 0.0
                tr.fit_tier = ""
                tr.fit_score = 0.0
                tr.fit_reason = ""
                changed = True
            if caps["kind"] == "pitched" and tr.rendered_version:
                tab_mode = resolve_tracking_mode(tr.tracking_mode, stem.id, stem.role)
                if not has_cached_notes(project_dir, manifest, stem.id, tab_mode):
                    tr.rendered_version = ""
                    tr.source_mode = "original"
                    tr.blend = 0.0
                    tr.fit_tier = ""
                    tr.fit_score = 0.0
                    tr.fit_reason = ""
                    tr.note_count = 0
                    changed = True
            # Backwards-compat: existing recomposed tracks without blend default to 100% wet
            if tr.source_mode == "recomposed" and tr.rendered_version and tr.blend <= 0.001:
                tr.blend = 1.0
                changed = True

    stale_ids = [sid for sid in ws.tracks if sid not in manifest_ids]
    for sid in stale_ids:
        del ws.tracks[sid]
        changed = True

    if changed:
        ws.save(project_dir)
    return ws


def reset_remix_workspace(project_dir: Path, state: ProjectState) -> dict:
    """Clear all rendered Module 3 stems and reset remix_workspace.json back to Original defaults."""
    ws_path = project_dir / "remix" / "remix_workspace.json"
    if ws_path.exists():
        ws_path.unlink()
    rendered_dir = project_dir / "remix" / "rendered"
    if rendered_dir.is_dir():
        for fp in rendered_dir.iterdir():
            if fp.is_file():
                fp.unlink()
    return get_remix_workspace_payload(project_dir, state)


def _stem_color(stem: FinalizedStemEntry) -> str:
    meta = STEM_META.get(stem.id)
    if meta and meta.get("color"):
        return str(meta["color"])
    if stem.role.startswith("drums"):
        return "#fb923c"
    if stem.role == "bass":
        return "#facc15"
    if stem.role.startswith("vocals"):
        return "#f472b6"
    if stem.role == "guitar":
        return "#34d399"
    return "#38bdf8"


def get_remix_workspace_payload(project_dir: Path, state: ProjectState) -> dict:
    kits = [k.info.to_dict() for k in list_drum_kits()]
    instruments = [v.info.to_dict() for v in list_instruments()]
    soundfonts = list_soundfonts_payload() + list_sfz_packs_payload()
    starter_soundfonts = list_starter_soundfonts()
    pending_sfz_imports = scan_pending_sfm_packs()
    manifest = load_finalized_manifest(project_dir)
    if manifest is None:
        return {
            "is_finalized": False,
            "project_id": state.project_id,
            "title": state.title,
            "kits": kits,
            "instruments": instruments,
            "soundfonts": soundfonts,
            "starter_soundfonts": starter_soundfonts,
            "pending_sfz_imports": pending_sfz_imports,
            "stems": [],
            "workspace": None,
        }

    ws = reconcile_workspace(project_dir, manifest)
    stems_out = []
    for s in manifest.stems:
        rp = rendered_stem_path(project_dir, s.id)
        tr = ws.tracks.get(s.id)
        caps = stem_remix_capabilities(s)
        if caps["kind"] == "pitched":
            tm = tr.tracking_mode if tr else "auto"
            tab_mode = resolve_tracking_mode(tm, s.id, s.role)
            notes_cached = has_cached_notes(project_dir, manifest, s.id, tab_mode)
        else:
            notes_cached = True
        stems_out.append(
            {
                "id": s.id,
                "label": s.label,
                "role": s.role,
                "color": _stem_color(s),
                "has_rendered": bool(tr and tr.rendered_version and rp.exists()),
                "notes_cached": notes_cached,
                "capabilities": caps,
            }
        )

    rhythm = manifest.rhythm or {}
    return {
        "is_finalized": True,
        "project_id": manifest.project_id,
        "title": state.title,
        "finalized_at": manifest.finalized_at,
        "duration_sec": manifest.duration_sec,
        "bpm": float(rhythm.get("bpm") or 120.0),
        "time_signature": str(rhythm.get("time_signature") or "4/4"),
        "kits": kits,
        "instruments": instruments,
        "soundfonts": soundfonts,
        "starter_soundfonts": starter_soundfonts,
        "pending_sfz_imports": pending_sfz_imports,
        "stems": stems_out,
        "workspace": ws.model_dump(),
    }


def _read_audio_stereo_rms_and_len(
    audio_path: Path, active_only: bool = False
) -> tuple[float, int, int, np.ndarray]:
    info = sf.info(str(audio_path))
    data, sr = sf.read(str(audio_path), dtype="float32")
    if not data.size:
        return 0.0, int(info.frames), int(sr), data
    if active_only:
        rms = compute_active_rms(data, sr=int(sr))
    else:
        rms = float(np.sqrt(np.mean(data ** 2)))
    return rms, int(info.frames), int(sr), data


def update_and_render_track(
    project_dir: Path,
    state: ProjectState,
    stem_id: str,
    req: UpdateRemixTrackRequest,
) -> dict:
    manifest = load_finalized_manifest(project_dir)
    if manifest is None:
        raise ValueError("Finalize stems in Module 1 before using Module 3.")

    stem = next((s for s in manifest.stems if s.id == stem_id), None)
    if stem is None:
        raise FileNotFoundError(f"Stem '{stem_id}' not found in finalized/manifest.json")

    ws = reconcile_workspace(project_dir, manifest)
    track = ws.tracks[stem_id]
    caps = stem_remix_capabilities(stem)
    synth_param_changed = False

    if req.kit_id is not None:
        # Validate kit exists up front
        get_drum_kit(req.kit_id)
        if req.kit_id != track.kit_id:
            track.kit_id = req.kit_id
            synth_param_changed = True

    if req.quantize_strength is not None:
        q = float(np.clip(req.quantize_strength, 0.0, 1.0))
        if abs(q - track.quantize_strength) > 1e-4:
            track.quantize_strength = q
            synth_param_changed = True

    if req.sensitivity is not None and req.sensitivity != track.sensitivity:
        track.sensitivity = req.sensitivity
        synth_param_changed = True

    if req.kit_mode is not None and req.kit_mode != track.kit_mode:
        track.kit_mode = req.kit_mode
        synth_param_changed = True

    if req.instrument_id is not None:
        get_instrument(req.instrument_id)
        if req.instrument_id != track.instrument_id:
            track.instrument_id = req.instrument_id
            synth_param_changed = True

    if req.tracking_mode is not None and req.tracking_mode != track.tracking_mode:
        track.tracking_mode = req.tracking_mode
        synth_param_changed = True

    if req.octave_shift is not None:
        oct_s = int(np.clip(req.octave_shift, -2, 2))
        if oct_s != track.octave_shift:
            track.octave_shift = oct_s
            synth_param_changed = True

    if req.play_style is not None and req.play_style != track.play_style:
        track.play_style = req.play_style
        synth_param_changed = True

    if req.brightness is not None:
        br = float(np.clip(req.brightness, -1.0, 1.0))
        if abs(br - track.brightness) > 1e-4:
            track.brightness = br
            synth_param_changed = True

    if req.sustain is not None:
        su = float(np.clip(req.sustain, -1.0, 1.0))
        if abs(su - track.sustain) > 1e-4:
            track.sustain = su
            synth_param_changed = True

    if req.chorus is not None:
        ch = float(np.clip(req.chorus, 0.0, 1.0))
        if abs(ch - track.chorus) > 1e-4:
            track.chorus = ch
            synth_param_changed = True

    if req.blend is not None:
        b = float(np.clip(req.blend, 0.0, 1.0))
        if b > 0.01 and not caps["supported"]:
            raise ValueError(f"Re-composition is not yet supported for stem '{stem.label}'.")
        track.blend = 0.0 if b <= 0.01 else b
        track.source_mode = "recomposed" if track.blend > 0.01 else "original"
    elif req.source_mode is not None:
        if req.source_mode == "recomposed" and not caps["supported"]:
            raise ValueError(f"Re-composition is not yet supported for stem '{stem.label}'.")
        track.source_mode = req.source_mode
        if req.source_mode == "original":
            track.blend = 0.0
        elif track.blend <= 0.01:
            track.blend = 1.0

    if req.gain is not None:
        track.gain = float(np.clip(req.gain, 0.0, 1.5))
    if req.pan is not None:
        track.pan = float(np.clip(req.pan, -1.0, 1.0))
    if req.muted is not None:
        track.muted = bool(req.muted)

    out_path = rendered_stem_path(project_dir, stem_id)
    needs_render = (
        caps["supported"]
        and (
            req.force_render
            or (
                track.source_mode == "recomposed"
                and (not out_path.exists() or not track.rendered_version or synth_param_changed)
            )
            or (synth_param_changed and out_path.exists())
        )
    )

    if needs_render and caps["kind"] == "drums":
        kit = get_drum_kit(track.kit_id)
        grid = ScoreGrid.from_manifest(manifest)
        hits = get_or_detect_drum_hits(project_dir, manifest, stem)
        orig_path = project_dir / "finalized" / stem.path
        target_rms: float | None = None
        n_frames: int | None = None
        orig_sr = SR
        orig_data: np.ndarray | None = None
        if orig_path.exists():
            target_rms, n_frames, orig_sr, orig_data = _read_audio_stereo_rms_and_len(orig_path)
            if orig_sr != SR:
                n_frames = max(1, int(round(n_frames * (SR / float(orig_sr)))))

        audio, hit_count = render_drum_track(
            hits=hits,
            grid=grid,
            duration_sec=manifest.duration_sec,
            kit=kit,
            quantize_strength=track.quantize_strength,
            sensitivity=track.sensitivity,
            kit_mode=track.kit_mode,
            target_rms=target_rms if (target_rms is not None and target_rms > 1e-4) else None,
            n_samples_override=n_frames,
            sr=SR,
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(out_path), audio, SR, format="WAV", subtype="PCM_24")
        track.rendered_version = f"{time.time_ns()}"
        track.hit_count = hit_count
        tier, score, reason = evaluate_recompose_fit(orig_data, audio, SR, "drums", hit_count)
        track.fit_tier = tier  # type: ignore[assignment]
        track.fit_score = score
        track.fit_reason = reason
    elif needs_render and caps["kind"] == "pitched":
        if not track.instrument_id:
            track.instrument_id = default_instrument_for_stem(stem.id, stem.role)
        voice = get_instrument(track.instrument_id)
        grid = ScoreGrid.from_manifest(manifest)
        tab_mode = resolve_tracking_mode(track.tracking_mode, stem.id, stem.role)
        is_mono = is_monophonic_output(track.tracking_mode, stem.id, stem.role)
        notes = get_or_transcribe_notes(project_dir, manifest, stem, tab_mode)
        orig_path = project_dir / "finalized" / stem.path
        target_rms = None
        n_frames = None
        orig_sr = SR
        orig_data = None
        if orig_path.exists():
            target_rms, n_frames, orig_sr, orig_data = _read_audio_stereo_rms_and_len(orig_path, active_only=True)
            if orig_sr != SR:
                n_frames = max(1, int(round(n_frames * (SR / float(orig_sr)))))

        audio, note_count = render_pitched_track(
            notes=notes,
            grid=grid,
            duration_sec=manifest.duration_sec,
            voice=voice,
            quantize_strength=track.quantize_strength,
            sensitivity=track.sensitivity,
            octave_shift=track.octave_shift,
            play_style=track.play_style,
            is_mono=is_mono,
            brightness=track.brightness,
            sustain=track.sustain,
            chorus=track.chorus,
            target_rms=target_rms if (target_rms is not None and target_rms > 1e-4) else None,
            n_samples_override=n_frames,
            sr=SR,
            stem_role=stem.role,
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(out_path), audio, SR, format="WAV", subtype="PCM_24")
        track.rendered_version = f"{time.time_ns()}"
        track.note_count = note_count
        tier, score, reason = evaluate_recompose_fit(orig_data, audio, SR, "pitched", note_count)
        track.fit_tier = tier  # type: ignore[assignment]
        track.fit_score = score
        track.fit_reason = reason

    ws.save(project_dir)
    return get_remix_workspace_payload(project_dir, state)


def export_pitched_track_midi(
    project_dir: Path,
    state: ProjectState,
    stem_id: str,
) -> tuple[bytes, str]:
    """Return (midi_bytes, voice_id) for a pitched finalized stem using current conditioning settings."""
    manifest = load_finalized_manifest(project_dir)
    if manifest is None:
        raise ValueError("Finalize stems in Module 1 before exporting MIDI.")

    stem = next((s for s in manifest.stems if s.id == stem_id), None)
    if stem is None:
        raise FileNotFoundError(f"Stem '{stem_id}' not found in finalized/manifest.json")

    caps = stem_remix_capabilities(stem)
    if caps["kind"] != "pitched":
        raise ValueError(f"MIDI export is currently available for pitched stems (got '{stem.label}').")

    ws = reconcile_workspace(project_dir, manifest)
    track = ws.tracks[stem_id]
    voice_id = track.instrument_id or default_instrument_for_stem(stem.id, stem.role)
    voice = get_instrument(voice_id)
    grid = ScoreGrid.from_manifest(manifest)
    tab_mode = resolve_tracking_mode(track.tracking_mode, stem.id, stem.role)
    is_mono = is_monophonic_output(track.tracking_mode, stem.id, stem.role)
    notes = get_or_transcribe_notes(project_dir, manifest, stem, tab_mode)
    conditioned = condition_pitched_notes(
        notes=notes,
        grid=grid,
        duration_sec=manifest.duration_sec,
        quantize_strength=track.quantize_strength,
        sensitivity=track.sensitivity,
        octave_shift=track.octave_shift,
        play_style=track.play_style,
        is_mono=is_mono,
        stem_role=stem.role,
        voice_family=voice.info.family,
    )
    midi_bytes = encode_notes_to_midi_bytes(
        notes=conditioned,
        bpm=float((manifest.rhythm or {}).get("bpm") or 120.0),
        gm_program=voice.info.gm_program,
        track_name=f"{state.title} - {stem.label}",
    )
    return midi_bytes, voice_id


def _pan_gains(pan: float) -> tuple[float, float]:
    p = float(np.clip(pan, -1.0, 1.0))
    angle = (p + 1.0) * (math.pi / 4.0)
    return float(math.cos(angle) * math.sqrt(2.0)), float(math.sin(angle) * math.sqrt(2.0))


def _ensure_stereo(x: np.ndarray) -> np.ndarray:
    if x.ndim == 1:
        return np.stack([x, x], axis=-1).astype(np.float32)
    if x.shape[1] == 1:
        return np.repeat(x, 2, axis=1).astype(np.float32)
    return x[:, :2].astype(np.float32)


def _blend_gains(blend: float) -> tuple[float, float]:
    """Equal-power dry/wet crossfade gains for blend in [0, 1] (0=Original, 1=Re-Composed)."""
    b = float(np.clip(blend, 0.0, 1.0))
    if b <= 1e-4:
        return 1.0, 0.0
    if b >= 1.0 - 1e-4:
        return 0.0, 1.0
    return float(math.cos(b * math.pi * 0.5)), float(math.sin(b * math.pi * 0.5))


def render_remix_mix_wav(
    project_dir: Path,
    state: ProjectState,
    overrides: dict[str, dict] | None = None,
) -> bytes:
    """Sum finalized stems (equal-power blending rendered stems) into 24-bit WAV."""
    manifest = load_finalized_manifest(project_dir)
    if manifest is None:
        raise ValueError("Finalize stems in Module 1 before exporting a re-composed mix.")

    ws = reconcile_workspace(project_dir, manifest)
    ov = overrides or {}
    layers: list[np.ndarray] = []
    max_len = 0

    for stem in manifest.stems:
        tr = ws.tracks.get(stem.id) or RemixTrackState(stem_id=stem.id)
        patch = ov.get(stem.id) or {}
        muted = bool(patch.get("muted", tr.muted))
        if muted:
            continue
        gain = float(np.clip(patch.get("gain", tr.gain), 0.0, 1.5))
        if gain <= 1e-5:
            continue
        pan = float(np.clip(patch.get("pan", tr.pan), -1.0, 1.0))
        source_mode = str(patch.get("source_mode", tr.source_mode))

        if "blend" in patch and patch["blend"] is not None:
            raw_blend = float(patch["blend"])
        elif source_mode == "original":
            raw_blend = 0.0
        else:
            raw_blend = tr.blend if tr.blend > 0.01 else 1.0

        orig_path = project_dir / "finalized" / stem.path
        rpath = rendered_stem_path(project_dir, stem.id)
        eff_blend = float(np.clip(raw_blend, 0.0, 1.0)) if (rpath.exists() and source_mode != "original") else 0.0
        g_orig, g_recomp = _blend_gains(eff_blend)

        orig_st: np.ndarray | None = None
        recomp_st: np.ndarray | None = None
        if g_orig > 1e-4 and orig_path.exists():
            d_o, _ = sf.read(str(orig_path), dtype="float32")
            orig_st = _ensure_stereo(d_o)
        if g_recomp > 1e-4 and rpath.exists():
            d_r, _ = sf.read(str(rpath), dtype="float32")
            recomp_st = _ensure_stereo(d_r)

        if orig_st is None and recomp_st is None:
            continue
        st_len = max(len(orig_st) if orig_st is not None else 0, len(recomp_st) if recomp_st is not None else 0)
        st = np.zeros((st_len, 2), dtype=np.float32)
        if orig_st is not None:
            st[: len(orig_st)] += orig_st * g_orig
        if recomp_st is not None:
            st[: len(recomp_st)] += recomp_st * g_recomp

        gl, gr = _pan_gains(pan)
        st[:, 0] *= gain * gl
        st[:, 1] *= gain * gr
        layers.append(st)
        if len(st) > max_len:
            max_len = len(st)

    if max_len == 0:
        max_len = max(1, int(round(manifest.duration_sec * SR)))
    mix = np.zeros((max_len, 2), dtype=np.float32)
    for layer in layers:
        mix[: len(layer)] += layer

    peak = float(np.max(np.abs(mix))) if mix.size else 0.0
    if peak > 0.98:
        mix = mix * (0.96 / peak)

    buf = io.BytesIO()
    sf.write(buf, mix, SR, format="WAV", subtype="PCM_24")
    return buf.getvalue()
