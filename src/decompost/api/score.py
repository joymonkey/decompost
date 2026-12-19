"""FastAPI endpoints for DECOMPOST Module 2 (Score, Tab & Lyrics)."""
from __future__ import annotations

import re
import uuid

from fastapi import APIRouter, HTTPException
from fastapi.responses import Response

from ..engine.score.service import (
    compute_sheet_data,
    ensure_workspace_key,
    export_sheet_bytes,
    get_score_workspace_payload,
    load_finalized_manifest,
    load_sheet_payload,
    recommend_for_stem,
    save_sheet_payload,
    sheet_json_path,
    touch_now,
)
from ..engine.score.tablature import TUNINGS
from ..engine.score.transcribe import has_cached_notes
from ..models.jobs import JOBS
from ..models.project import ProjectState
from ..models.score import (
    CreateSheetRequest,
    ScoreSheetMeta,
    ScoreSheetSettings,
    ScoreWorkspace,
    UpdateSheetRequest,
    UpdateWorkspaceKeyRequest,
)
from .projects import get_project_dir

router = APIRouter(prefix="/api/projects/{project_id}/score", tags=["score"])


def _ascii_filename(title: str, suffix: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9 ._-]+", "", title).strip() or "decompost"
    return f"{clean}{suffix}"


def _find_sheet(ws: ScoreWorkspace, sheet_id: str) -> ScoreSheetMeta:
    for sh in ws.sheets:
        if sh.id == sheet_id:
            return sh
    raise HTTPException(404, f"Score sheet '{sheet_id}' not found")


@router.get("")
def get_workspace(project_id: str):
    pdir = get_project_dir(project_id)
    st = ProjectState.load(pdir)
    manifest = load_finalized_manifest(pdir)
    if manifest is not None:
        ws = ScoreWorkspace.load(pdir)
        ensure_workspace_key(pdir, manifest, ws)
    return get_score_workspace_payload(pdir, st)


@router.post("/sheets")
def create_sheet(project_id: str, req: CreateSheetRequest):
    pdir = get_project_dir(project_id)
    manifest = load_finalized_manifest(pdir)
    if manifest is None:
        raise HTTPException(400, "Finalize stems in Module 1 before converting to notation.")

    stem = next((s for s in manifest.stems if s.id == req.stem_id), None)
    if stem is None:
        raise HTTPException(404, f"Stem '{req.stem_id}' not found in finalized/manifest.json")

    rec = recommend_for_stem(stem)
    eff_tuning = req.tuning if (req.tuning and req.tuning in TUNINGS) else rec["default_tuning"]
    eff_mode = req.tab_mode or rec["default_tab_mode"]
    eff_capo = 0 if (req.format == "tab" and TUNINGS[eff_tuning]["instrument"] == "Bass") else req.capo

    if req.format == "drums":
        fmt_label = "Drums"
    elif req.format == "chords":
        fmt_label = "Chords"
    else:
        fmt_label = "Bass TAB" if TUNINGS[eff_tuning]["instrument"] == "Bass" else "TAB"
    sheet_title = (req.title or f"{stem.label} — {fmt_label}").strip()
    sheet_id = uuid.uuid4().hex[:10]
    ts = touch_now()

    meta = ScoreSheetMeta(
        id=sheet_id,
        stem_id=stem.id,
        stem_label=stem.label,
        stem_role=stem.role,
        format=req.format,
        title=sheet_title,
        created_at=ts,
        updated_at=ts,
        settings=ScoreSheetSettings(
            capo=eff_capo,
            chord_detail=req.chord_detail,
            tuning=eff_tuning,
            tab_mode=eff_mode,
            drum_sensitivity=req.drum_sensitivity,
            drum_kit_mode=req.drum_kit_mode,
        ),
    )

    def _run(progress):
        progress(10, "Preparing score workspace...", stem.label)
        ws = ScoreWorkspace.load(pdir)
        ws = ensure_workspace_key(pdir, manifest, ws)
        chords, tab, drums = compute_sheet_data(pdir, manifest, ws, meta, progress_cb=progress)
        progress(94, "Saving sheet...", meta.title)
        save_sheet_payload(pdir, meta, chords, tab, drums)
        ws.sheets.append(meta)
        ws.save(pdir)

    job = JOBS.launch(project_id, "score_convert", _run)
    return {"job_id": job.job_id, "sheet_id": sheet_id}


@router.get("/sheets/{sheet_id}")
def get_sheet(project_id: str, sheet_id: str):
    pdir = get_project_dir(project_id)
    ws = ScoreWorkspace.load(pdir)
    meta = _find_sheet(ws, sheet_id)
    manifest = load_finalized_manifest(pdir)
    return load_sheet_payload(pdir, manifest, ws, meta)


@router.patch("/sheets/{sheet_id}")
def update_sheet(project_id: str, sheet_id: str, req: UpdateSheetRequest):
    pdir = get_project_dir(project_id)
    st = ProjectState.load(pdir)
    manifest = load_finalized_manifest(pdir)
    if manifest is None:
        raise HTTPException(400, "Finalize stems in Module 1 before updating notation sheets.")

    ws = ScoreWorkspace.load(pdir)
    meta = _find_sheet(ws, sheet_id)
    ensure_workspace_key(pdir, manifest, ws)

    prev_mode = meta.settings.tab_mode
    if req.title is not None and req.title.strip():
        meta.title = req.title.strip()
    if req.capo is not None:
        meta.settings.capo = max(0, min(7, int(req.capo)))
    if req.chord_detail is not None:
        meta.settings.chord_detail = req.chord_detail
    if req.tuning is not None and req.tuning in TUNINGS:
        meta.settings.tuning = req.tuning
        if TUNINGS[req.tuning]["instrument"] == "Bass":
            meta.settings.capo = 0
    if req.tab_mode is not None:
        meta.settings.tab_mode = req.tab_mode
    if req.drum_sensitivity is not None:
        meta.settings.drum_sensitivity = req.drum_sensitivity
    if req.drum_kit_mode is not None:
        meta.settings.drum_kit_mode = req.drum_kit_mode
    if req.chord_overrides is not None:
        meta.settings.chord_overrides = {
            str(k): v.strip() for k, v in req.chord_overrides.items() if v and v.strip()
        }
    if req.section_labels is not None:
        meta.settings.section_labels = {
            str(k): v.strip() for k, v in req.section_labels.items() if v and v.strip()
        }
    meta.updated_at = touch_now()

    needs_async = (
        meta.format == "tab"
        and meta.settings.tab_mode != prev_mode
        and not has_cached_notes(pdir, manifest, meta.stem_id, meta.settings.tab_mode)
    )
    if needs_async:
        def _run(progress):
            chords, tab, drums = compute_sheet_data(pdir, manifest, ws, meta, progress_cb=progress)
            save_sheet_payload(pdir, meta, chords, tab, drums)
            ws.save(pdir)

        job = JOBS.launch(project_id, "score_convert", _run)
        return {"job_id": job.job_id, "sheet_id": sheet_id}

    chords, tab, drums = compute_sheet_data(pdir, manifest, ws, meta)
    payload = save_sheet_payload(pdir, meta, chords, tab, drums)
    ws.save(pdir)
    payload["workspace"] = get_score_workspace_payload(pdir, st)
    return payload


@router.delete("/sheets/{sheet_id}")
def delete_sheet(project_id: str, sheet_id: str):
    pdir = get_project_dir(project_id)
    st = ProjectState.load(pdir)
    ws = ScoreWorkspace.load(pdir)
    before = len(ws.sheets)
    ws.sheets = [sh for sh in ws.sheets if sh.id != sheet_id]
    if len(ws.sheets) == before:
        raise HTTPException(404, f"Score sheet '{sheet_id}' not found")
    ws.save(pdir)
    sp = sheet_json_path(pdir, sheet_id)
    sp.unlink(missing_ok=True)
    return get_score_workspace_payload(pdir, st)


@router.patch("/key")
def update_workspace_key(project_id: str, req: UpdateWorkspaceKeyRequest):
    pdir = get_project_dir(project_id)
    st = ProjectState.load(pdir)
    manifest = load_finalized_manifest(pdir)
    if manifest is None:
        raise HTTPException(400, "Finalize stems in Module 1 before changing score key.")

    ws = ScoreWorkspace.load(pdir)
    ws.key_root = int(req.key_root) % 12
    ws.key_mode = req.key_mode
    ws.key_detected = True
    ws.save(pdir)

    for sh in ws.sheets:
        try:
            chords, tab, drums = compute_sheet_data(pdir, manifest, ws, sh)
            save_sheet_payload(pdir, sh, chords, tab, drums)
        except Exception:
            continue

    return get_score_workspace_payload(pdir, st)


@router.get("/sheets/{sheet_id}/export/{fmt}")
def export_sheet(project_id: str, sheet_id: str, fmt: str):
    pdir = get_project_dir(project_id)
    manifest = load_finalized_manifest(pdir)
    if manifest is None:
        raise HTTPException(400, "Finalize stems in Module 1 before exporting.")
    ws = ScoreWorkspace.load(pdir)
    meta = _find_sheet(ws, sheet_id)
    try:
        data, media_type, suffix = export_sheet_bytes(pdir, manifest, ws, meta, fmt)
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    fname = _ascii_filename(f"{manifest.title} - {meta.stem_label}", suffix)
    return Response(
        content=data,
        media_type=media_type,
        headers={"Content-Disposition": f'attachment; filename="{fname}"'},
    )
