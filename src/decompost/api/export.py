"""Audio track streaming, DAW Stem Pack (.zip), custom Sub-Mix WAV, and Finalized Stems contract endpoints."""
from __future__ import annotations

import re

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field

from ..engine.exporter import (
    build_stem_pack_zip,
    finalize_project_stems,
    render_custom_submix_wav,
)
from ..models.project import ProjectState
from .projects import build_project_payload, get_project_dir

router = APIRouter(prefix="/api/projects/{project_id}", tags=["export"])


def _ascii_filename(title: str, suffix: str) -> str:
    clean = re.sub(r'[^A-Za-z0-9 ._-]+', '', title).strip() or "decompost"
    return f"{clean}{suffix}"


@router.get("/audio/{track_id}")
def stream_track_audio(project_id: str, track_id: str):
    pdir = get_project_dir(project_id)
    if track_id == "original":
        fp = pdir / "original.flac"
        if not fp.exists():
            raise HTTPException(404, "Original audio file missing")
        return FileResponse(str(fp), media_type="audio/flac")

    if not re.match(r"^[a-z0-9_]+$", track_id):
        raise HTTPException(400, "Invalid track ID")

    fp = pdir / "rendered_stems" / f"{track_id}.wav"
    if not fp.exists():
        raise HTTPException(404, f"Rendered stem '{track_id}' not found")
    return FileResponse(
        str(fp),
        media_type="audio/wav",
        headers={"Cache-Control": "no-store"},
    )


@router.get("/export/stems.zip")
def download_stem_pack(project_id: str, fmt: str = "wav"):
    pdir = get_project_dir(project_id)
    st = ProjectState.load(pdir)
    zip_bytes = build_stem_pack_zip(pdir, st, fmt=fmt)
    fname = _ascii_filename(st.title, f"_stems_{fmt.lower()}.zip")
    return Response(
        content=zip_bytes,
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{fname}"'},
    )


class SubmixRequest(BaseModel):
    gains: dict[str, float] = Field(default_factory=dict)
    pans: dict[str, float] = Field(default_factory=dict)


@router.post("/export/submix.wav")
def download_submix(project_id: str, req: SubmixRequest):
    pdir = get_project_dir(project_id)
    st = ProjectState.load(pdir)
    try:
        wav_bytes = render_custom_submix_wav(pdir, st, req.gains, req.pans)
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    fname = _ascii_filename(st.title, "_submix.wav")
    return Response(
        content=wav_bytes,
        media_type="audio/wav",
        headers={"Content-Disposition": f'attachment; filename="{fname}"'},
    )


@router.post("/finalize")
def finalize_stems(project_id: str):
    pdir = get_project_dir(project_id)
    st = ProjectState.load(pdir)
    manifest = finalize_project_stems(pdir, st)
    payload = build_project_payload(pdir, st)
    payload["manifest"] = manifest.model_dump()
    return payload
