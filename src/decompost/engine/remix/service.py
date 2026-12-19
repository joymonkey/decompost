"""High-level Module 3 (Re-Composer) orchestrator consuming Module 1's FinalizedManifest."""
from __future__ import annotations

import io
import math
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from ...config import SR, STEM_META
from ...models.project import FinalizedManifest, FinalizedStemEntry, ProjectState
from ...models.remix import RemixTrackState, RemixWorkspace, UpdateRemixTrackRequest
from ..score.drums import get_or_detect_drum_hits
from ..score.grid import ScoreGrid
from ..score.service import load_finalized_manifest
from .drum_kits import get_drum_kit, list_drum_kits
from .drum_synth import render_drum_track


def stem_remix_capabilities(stem: FinalizedStemEntry) -> dict:
    if stem.role.startswith("drums") or stem.id == "drums":
        return {
            "supported": True,
            "kind": "drums",
            "label": "Drum Kit Re-Synthesizer",
        }
    return {
        "supported": False,
        "kind": None,
        "label": "Coming Soon",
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
            tr.hit_count = 0
        changed = True

    manifest_ids = {s.id for s in manifest.stems}
    for stem in manifest.stems:
        if stem.id not in ws.tracks:
            ws.tracks[stem.id] = RemixTrackState(stem_id=stem.id)
            changed = True
        else:
            tr = ws.tracks[stem.id]
            rp = rendered_stem_path(project_dir, stem.id)
            if tr.rendered_version and not rp.exists():
                tr.rendered_version = ""
                changed = True

    stale_ids = [sid for sid in ws.tracks if sid not in manifest_ids]
    for sid in stale_ids:
        del ws.tracks[sid]
        changed = True

    if changed:
        ws.save(project_dir)
    return ws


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
    manifest = load_finalized_manifest(project_dir)
    if manifest is None:
        return {
            "is_finalized": False,
            "project_id": state.project_id,
            "title": state.title,
            "kits": kits,
            "stems": [],
            "workspace": None,
        }

    ws = reconcile_workspace(project_dir, manifest)
    stems_out = []
    for s in manifest.stems:
        rp = rendered_stem_path(project_dir, s.id)
        tr = ws.tracks.get(s.id)
        stems_out.append(
            {
                "id": s.id,
                "label": s.label,
                "role": s.role,
                "color": _stem_color(s),
                "has_rendered": bool(tr and tr.rendered_version and rp.exists()),
                "capabilities": stem_remix_capabilities(s),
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
        "stems": stems_out,
        "workspace": ws.model_dump(),
    }


def _read_audio_stereo_rms_and_len(audio_path: Path) -> tuple[float, int, int]:
    info = sf.info(str(audio_path))
    data, sr = sf.read(str(audio_path), dtype="float32")
    rms = float(np.sqrt(np.mean(data ** 2))) if data.size else 0.0
    return rms, int(info.frames), int(sr)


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

    if req.source_mode is not None:
        if req.source_mode == "recomposed" and not caps["supported"]:
            raise ValueError(f"Re-composition is not yet supported for stem '{stem.label}'.")
        track.source_mode = req.source_mode

    if req.gain is not None:
        track.gain = float(np.clip(req.gain, 0.0, 1.5))
    if req.pan is not None:
        track.pan = float(np.clip(req.pan, -1.0, 1.0))
    if req.muted is not None:
        track.muted = bool(req.muted)

    out_path = rendered_stem_path(project_dir, stem_id)
    needs_render = (
        caps["supported"]
        and caps["kind"] == "drums"
        and (
            req.force_render
            or (
                track.source_mode == "recomposed"
                and (not out_path.exists() or not track.rendered_version or synth_param_changed)
            )
            or (synth_param_changed and out_path.exists())
        )
    )

    if needs_render:
        kit = get_drum_kit(track.kit_id)
        grid = ScoreGrid.from_manifest(manifest)
        hits = get_or_detect_drum_hits(project_dir, manifest, stem)
        orig_path = project_dir / "finalized" / stem.path
        target_rms: float | None = None
        n_frames: int | None = None
        orig_sr = SR
        if orig_path.exists():
            target_rms, n_frames, orig_sr = _read_audio_stereo_rms_and_len(orig_path)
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

    ws.save(project_dir)
    return get_remix_workspace_payload(project_dir, state)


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


def render_remix_mix_wav(
    project_dir: Path,
    state: ProjectState,
    overrides: dict[str, dict] | None = None,
) -> bytes:
    """Sum finalized stems (substituting rendered stems for recomposed tracks) into 24-bit WAV."""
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

        rpath = rendered_stem_path(project_dir, stem.id)
        use_rendered = source_mode == "recomposed" and rpath.exists()
        audio_path = rpath if use_rendered else (project_dir / "finalized" / stem.path)
        if not audio_path.exists():
            continue

        data, _ = sf.read(str(audio_path), dtype="float32")
        st = _ensure_stereo(data)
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
