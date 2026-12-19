"""FastAPI endpoints for DECOMPOST Module 3 (Electronic & Chiptune Re-Composer)."""
from __future__ import annotations

import re

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, Response

from ..engine.remix.drum_kits import get_drum_kit
from ..engine.remix.drum_synth import render_kit_preview_wav
from ..engine.remix.service import (
    get_remix_workspace_payload,
    render_remix_mix_wav,
    rendered_stem_path,
    update_and_render_track,
)
from ..engine.score.service import load_finalized_manifest
from ..models.project import ProjectState
from ..models.remix import ExportRemixMixRequest, RemixWorkspace, UpdateRemixTrackRequest
from .projects import get_project_dir

router = APIRouter(prefix="/api/projects/{project_id}/remix", tags=["remix"])


def _ascii_filename(title: str, suffix: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9 ._-]+", "", title).strip() or "decompost"
    return f"{clean}{suffix}"


@router.get("")
@router.get("/workspace")
def get_workspace(project_id: str):
    pdir = get_project_dir(project_id)
    st = ProjectState.load(pdir)
    return get_remix_workspace_payload(pdir, st)


@router.put("/tracks/{stem_id}")
def update_track(project_id: str, stem_id: str, req: UpdateRemixTrackRequest):
    if not re.match(r"^[a-z0-9_]+$", stem_id):
        raise HTTPException(400, "Invalid stem ID")
    pdir = get_project_dir(project_id)
    st = ProjectState.load(pdir)
    try:
        return update_and_render_track(pdir, st, stem_id, req)
    except KeyError as exc:
        raise HTTPException(400, str(exc))
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc))
    except ValueError as exc:
        raise HTTPException(400, str(exc))


@router.get("/audio/finalized/{stem_id}")
def stream_finalized_stem(project_id: str, stem_id: str):
    if not re.match(r"^[a-z0-9_]+$", stem_id):
        raise HTTPException(400, "Invalid stem ID")
    pdir = get_project_dir(project_id)
    manifest = load_finalized_manifest(pdir)
    if manifest is None:
        raise HTTPException(400, "Project stems are not finalized yet.")
    stem = next((s for s in manifest.stems if s.id == stem_id), None)
    if stem is None:
        raise HTTPException(404, f"Stem '{stem_id}' not found in finalized/manifest.json")
    fp = pdir / "finalized" / stem.path
    if not fp.exists():
        raise HTTPException(404, f"Finalized audio missing for stem '{stem_id}'")
    return FileResponse(str(fp), media_type="audio/flac")


@router.get("/audio/rendered/{stem_id}")
def stream_rendered_stem(project_id: str, stem_id: str):
    if not re.match(r"^[a-z0-9_]+$", stem_id):
        raise HTTPException(400, "Invalid stem ID")
    pdir = get_project_dir(project_id)
    fp = rendered_stem_path(pdir, stem_id)
    if not fp.exists():
        raise HTTPException(404, f"Rendered track '{stem_id}' not found")
    return FileResponse(
        str(fp),
        media_type="audio/wav",
        headers={"Cache-Control": "no-store"},
    )


@router.get("/kits/{kit_id}/preview")
def preview_kit(project_id: str, kit_id: str, piece: str = "groove", bpm: float = 120.0):
    # Ensure project exists so path scoping matches router contract
    get_project_dir(project_id)
    try:
        kit = get_drum_kit(kit_id)
    except KeyError as exc:
        raise HTTPException(404, str(exc))
    try:
        wav_bytes = render_kit_preview_wav(kit, piece=piece, bpm=bpm)
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    return Response(
        content=wav_bytes,
        media_type="audio/wav",
        headers={"Cache-Control": "no-store"},
    )


@router.post("/export/mix.wav")
def export_mix(project_id: str, req: ExportRemixMixRequest | None = None):
    pdir = get_project_dir(project_id)
    st = ProjectState.load(pdir)
    try:
        wav_bytes = render_remix_mix_wav(pdir, st, overrides=req.tracks if req else None)
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    fname = _ascii_filename(st.title, "_recomposed_mix.wav")
    return Response(
        content=wav_bytes,
        media_type="audio/wav",
        headers={"Content-Disposition": f'attachment; filename="{fname}"'},
    )


@router.get("/export/stem/{stem_id}.wav")
def export_stem(project_id: str, stem_id: str):
    if not re.match(r"^[a-z0-9_]+$", stem_id):
        raise HTTPException(400, "Invalid stem ID")
    pdir = get_project_dir(project_id)
    st = ProjectState.load(pdir)
    fp = rendered_stem_path(pdir, stem_id)
    if not fp.exists():
        raise HTTPException(404, f"Rendered stem '{stem_id}' not found. Switch it to Re-Composed first.")
    ws = RemixWorkspace.load(pdir)
    tr = ws.tracks.get(stem_id)
    kit_tag = tr.kit_id if tr else "recomposed"
    fname = _ascii_filename(st.title, f"_{stem_id}_{kit_tag}.wav")
    return FileResponse(
        str(fp),
        media_type="audio/wav",
        headers={"Content-Disposition": f'attachment; filename="{fname}"'},
    )
