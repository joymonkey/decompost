"""Project library, import with presets, job polling/SSE, rhythm adjustment, and Undo/Redo."""
from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import uuid
from datetime import datetime
from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from ..config import AUDIO_EXTENSIONS, PRESET_BY_ID, PROJECTS_DIR
from ..engine.rhythm import compute_bar_grid
from ..engine.separator import rebuild_rendered_stems, run_initial_import
from ..engine.visuals import load_visuals_cache
from ..models.jobs import JOBS
from ..models.project import (
    BleedExtractPatch,
    CustomStemDef,
    DereverbPatch,
    FinalizedManifest,
    PassState,
    ProjectState,
    RegionPatch,
    RescuePatch,
)

router = APIRouter(prefix="/api", tags=["projects"])


def get_projects_root() -> Path:
    env_dir = os.environ.get("DECOMPOST_PROJECTS_DIR")
    root = Path(env_dir).resolve() if env_dir else PROJECTS_DIR
    root.mkdir(parents=True, exist_ok=True)
    return root


def get_project_dir(project_id: str) -> Path:
    if not re.match(r"^[A-Za-z0-9._-]+$", project_id):
        raise HTTPException(400, "Invalid project ID")
    d = get_projects_root() / project_id
    if not d.is_dir() or not (d / "project.decompost.json").exists():
        raise HTTPException(404, f"Project '{project_id}' not found")
    return d


def build_project_payload(project_dir: Path, state: ProjectState | None = None) -> dict:
    st = state or ProjectState.load(project_dir)
    visuals = load_visuals_cache(project_dir)
    grid = compute_bar_grid(st.rhythm, st.duration_sec)
    data = st.model_dump()
    # Keep undo/redo payload lightweight by exposing counts, labels & chronological history entries
    data["can_undo"] = len(st.undo_stack) > 0
    data["can_redo"] = len(st.redo_stack) > 0
    data["undo_label"] = st.undo_stack[-1].description if st.undo_stack else ""
    data["redo_label"] = st.redo_stack[-1].description if st.redo_stack else ""
    history_entries = [
        {"step": i + 1, "description": snap.description, "status": "applied"}
        for i, snap in enumerate(st.undo_stack)
    ]
    for j, snap in enumerate(reversed(st.redo_stack)):
        history_entries.append(
            {"step": len(st.undo_stack) + j + 1, "description": snap.description, "status": "undone"}
        )
    data["history_entries"] = history_entries
    data.pop("undo_stack", None)
    data.pop("redo_stack", None)
    return {
        "project": data,
        "grid": grid,
        "visuals": visuals,
    }


@router.get("/projects")
def list_projects():
    root = get_projects_root()
    items = []
    for entry in sorted(root.iterdir(), reverse=True):
        meta_file = entry / "project.decompost.json"
        if entry.is_dir() and meta_file.exists():
            try:
                st = ProjectState.load(entry)
                items.append(
                    {
                        "project_id": st.project_id,
                        "title": st.title,
                        "original_filename": st.original_filename,
                        "preset_id": st.preset_id,
                        "duration_sec": st.duration_sec,
                        "bpm": st.rhythm.effective_bpm,
                        "stem_count": len(st.active_stems),
                        "stems": [{"id": t.id, "label": t.label, "color": t.color} for t in st.active_stems],
                        "finalized_at": st.finalized_at,
                        "updated_at": st.updated_at,
                    }
                )
            except Exception:
                continue
    return {"projects": items}


@router.post("/projects/import")
async def import_project(
    file: UploadFile = File(...),
    preset_id: str = Form("band_6s"),
    title: str = Form(""),
):
    raw_name = os.path.basename(file.filename or "track.wav")
    ext = os.path.splitext(raw_name)[1].lower()
    if ext not in AUDIO_EXTENSIONS:
        raise HTTPException(400, f"Unsupported audio format '{ext}'. Supported: {', '.join(sorted(AUDIO_EXTENSIONS))}")
    if preset_id not in PRESET_BY_ID:
        raise HTTPException(400, f"Unknown preset '{preset_id}'")

    clean_title = title.strip() or os.path.splitext(raw_name)[0]
    slug = re.sub(r"[^a-z0-9]+", "-", clean_title.lower()).strip("-")[:28] or "track"
    date_tag = datetime.now().strftime("%Y%m%d")
    project_id = f"{date_tag}_{slug}_{uuid.uuid4().hex[:6]}"

    pdir = get_projects_root() / project_id
    pdir.mkdir(parents=True, exist_ok=True)
    upload_tmp = pdir / f"_upload{ext}"
    with open(upload_tmp, "wb") as out:
        shutil.copyfileobj(file.file, out)

    def task_fn(progress):
        try:
            run_initial_import(
                project_dir=pdir,
                source_audio_path=upload_tmp,
                project_id=project_id,
                title=clean_title,
                original_filename=raw_name,
                preset_id=preset_id,
                progress=progress,
            )
        finally:
            upload_tmp.unlink(missing_ok=True)

    job = JOBS.launch(project_id=project_id, kind="import", fn=task_fn)
    return {"job": job.model_dump(), "project_id": project_id}


@router.get("/jobs/{job_id}")
def get_job(job_id: str):
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(404, f"Job '{job_id}' not found")
    return job.model_dump()


@router.get("/jobs/{job_id}/events")
async def stream_job_events(job_id: str):
    """Server-Sent Events stream for live separation progress."""
    if not JOBS.get(job_id):
        raise HTTPException(404, f"Job '{job_id}' not found")

    async def gen():
        while True:
            j = JOBS.get(job_id)
            if not j:
                break
            yield f"data: {json.dumps(j.model_dump())}\n\n"
            if j.status in ("completed", "failed"):
                break
            await asyncio.sleep(0.25)

    return StreamingResponse(gen(), media_type="text/event-stream")


@router.get("/projects/{project_id}")
def get_project(project_id: str):
    pdir = get_project_dir(project_id)
    return build_project_payload(pdir)


class RenameRequest(BaseModel):
    title: str


@router.patch("/projects/{project_id}")
def rename_project(project_id: str, req: RenameRequest):
    pdir = get_project_dir(project_id)
    st = ProjectState.load(pdir)
    new_title = req.title.strip()
    if new_title:
        st.title = new_title
        st.save(pdir)
        man_path = pdir / "finalized" / "manifest.json"
        if man_path.exists():
            try:
                manifest = FinalizedManifest.model_validate_json(man_path.read_text(encoding="utf-8"))
                manifest.title = st.title
                man_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
            except Exception:
                pass
    return build_project_payload(pdir, st)


class RhythmUpdateRequest(BaseModel):
    bpm_multiplier: float | None = None
    beat_shift: int | None = None


@router.patch("/projects/{project_id}/rhythm")
def update_rhythm(project_id: str, req: RhythmUpdateRequest):
    pdir = get_project_dir(project_id)
    st = ProjectState.load(pdir)
    if req.bpm_multiplier is not None and req.bpm_multiplier in (0.5, 1.0, 2.0):
        st.rhythm.bpm_multiplier = req.bpm_multiplier
    if req.beat_shift is not None:
        st.rhythm.beat_shift = max(-3, min(3, int(req.beat_shift)))
    st.save(pdir)
    return build_project_payload(pdir, st)


@router.delete("/projects/{project_id}")
def delete_project(project_id: str):
    pdir = get_project_dir(project_id)
    shutil.rmtree(pdir, ignore_errors=True)
    return {"deleted": project_id}


@router.post("/projects/{project_id}/undo")
def undo_edit(project_id: str):
    pdir = get_project_dir(project_id)
    st = ProjectState.load(pdir)
    if not st.undo_stack:
        return build_project_payload(pdir, st)

    snap = st.undo_stack.pop()
    st.redo_stack.append(
        type(snap)(
            description=snap.description,
            passes={k: PassState.model_validate(v.model_dump()) for k, v in st.passes.items()},
            patches=[RegionPatch.model_validate(p.model_dump()) for p in st.patches],
            rescues=[RescuePatch.model_validate(r.model_dump()) for r in st.rescues],
            bleed_extracts=[BleedExtractPatch.model_validate(b.model_dump()) for b in st.bleed_extracts],
            dereverbs=[DereverbPatch.model_validate(d.model_dump()) for d in st.dereverbs],
            custom_stems={k: CustomStemDef.model_validate(v.model_dump()) for k, v in st.custom_stems.items()},
            stem_labels=dict(st.stem_labels),
            merges=dict(st.merges),
            hidden_stems=list(st.hidden_stems),
        )
    )
    st.passes = {k: PassState.model_validate(v) for k, v in snap.passes.items()}
    st.patches = [RegionPatch.model_validate(p) for p in snap.patches]
    st.rescues = [RescuePatch.model_validate(r) for r in snap.rescues]
    st.bleed_extracts = [BleedExtractPatch.model_validate(b) for b in snap.bleed_extracts]
    st.dereverbs = [DereverbPatch.model_validate(d) for d in snap.dereverbs]
    st.custom_stems = {k: CustomStemDef.model_validate(v) for k, v in snap.custom_stems.items()}
    st.stem_labels = dict(snap.stem_labels)
    st.merges = dict(snap.merges)
    st.hidden_stems = list(snap.hidden_stems)
    st.finalized_at = None
    st = rebuild_rendered_stems(pdir, st)
    return build_project_payload(pdir, st)


@router.post("/projects/{project_id}/redo")
def redo_edit(project_id: str):
    pdir = get_project_dir(project_id)
    st = ProjectState.load(pdir)
    if not st.redo_stack:
        return build_project_payload(pdir, st)

    snap = st.redo_stack.pop()
    st.undo_stack.append(
        type(snap)(
            description=snap.description,
            passes={k: PassState.model_validate(v.model_dump()) for k, v in st.passes.items()},
            patches=[RegionPatch.model_validate(p.model_dump()) for p in st.patches],
            rescues=[RescuePatch.model_validate(r.model_dump()) for r in st.rescues],
            bleed_extracts=[BleedExtractPatch.model_validate(b.model_dump()) for b in st.bleed_extracts],
            dereverbs=[DereverbPatch.model_validate(d.model_dump()) for d in st.dereverbs],
            custom_stems={k: CustomStemDef.model_validate(v.model_dump()) for k, v in st.custom_stems.items()},
            stem_labels=dict(st.stem_labels),
            merges=dict(st.merges),
            hidden_stems=list(st.hidden_stems),
        )
    )
    st.passes = {k: PassState.model_validate(v) for k, v in snap.passes.items()}
    st.patches = [RegionPatch.model_validate(p) for p in snap.patches]
    st.rescues = [RescuePatch.model_validate(r) for r in snap.rescues]
    st.bleed_extracts = [BleedExtractPatch.model_validate(b) for b in snap.bleed_extracts]
    st.dereverbs = [DereverbPatch.model_validate(d) for d in snap.dereverbs]
    st.custom_stems = {k: CustomStemDef.model_validate(v) for k, v in snap.custom_stems.items()}
    st.stem_labels = dict(snap.stem_labels)
    st.merges = dict(snap.merges)
    st.hidden_stems = list(snap.hidden_stems)
    st.finalized_at = None
    st = rebuild_rendered_stems(pdir, st)
    return build_project_payload(pdir, st)
