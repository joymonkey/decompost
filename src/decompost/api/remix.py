"""FastAPI endpoints for DECOMPOST Module 3 (Song Recomposter)."""
from __future__ import annotations

import re

from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel

from ..engine.remix.drum_kits import get_drum_kit
from ..engine.remix.drum_synth import render_kit_preview_wav
from ..engine.remix.instruments import get_instrument
from ..engine.remix.pitched_synth import render_instrument_preview_wav
from ..engine.remix.service import (
    export_pitched_track_midi,
    get_remix_workspace_payload,
    render_remix_mix_wav,
    rendered_stem_path,
    reset_remix_workspace,
    stem_remix_capabilities,
    update_and_render_track,
)
from ..engine.remix.sfm_importer import import_sfm_pack, scan_pending_sfm_packs
from ..engine.remix.sfz import delete_sfz_pack, save_uploaded_sfz_zip
from ..engine.remix.soundfont import (
    delete_soundfont,
    download_starter_soundfont,
    save_uploaded_soundfont,
)
from ..engine.score.service import load_finalized_manifest
from ..models.project import ProjectState
from ..models.remix import ExportRemixMixRequest, RemixWorkspace, UpdateRemixTrackRequest
from .projects import get_project_dir

router = APIRouter(prefix="/api/projects/{project_id}/remix", tags=["remix"])
global_remix_router = APIRouter(prefix="/api/remix", tags=["remix"])


class ImportEssentialWavRequest(BaseModel):
    folder_name: str
    include_drums: bool = True
    include_percussion: bool = False
    include_synths: bool = True


@global_remix_router.get("/sfz-imports/pending")
def list_pending_sfz_imports():
    return {"pending": scan_pending_sfm_packs()}


@global_remix_router.post("/sfz-imports/essential-wav")
def run_essential_wav_import(req: ImportEssentialWavRequest):
    try:
        imported = import_sfm_pack(
            req.folder_name,
            include_drums=req.include_drums,
            include_percussion=req.include_percussion,
            include_synths=req.include_synths,
        )
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc))
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    return {"imported": imported, "pending": scan_pending_sfm_packs()}


def _ascii_filename(title: str, suffix: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9 ._-]+", "", title).strip() or "decompost"
    return f"{clean}{suffix}"


@router.get("")
@router.get("/workspace")
def get_workspace(project_id: str):
    pdir = get_project_dir(project_id)
    st = ProjectState.load(pdir)
    return get_remix_workspace_payload(pdir, st)


@router.post("/reset")
def reset_workspace(project_id: str):
    pdir = get_project_dir(project_id)
    st = ProjectState.load(pdir)
    return reset_remix_workspace(pdir, st)


@router.post("/soundfonts/upload")
async def upload_soundfont(project_id: str, file: UploadFile = File(...)):
    pdir = get_project_dir(project_id)
    st = ProjectState.load(pdir)
    content = await file.read()
    fname = file.filename or "soundfont.sf2"
    try:
        if fname.lower().endswith(".zip"):
            save_uploaded_sfz_zip(fname, content)
        else:
            save_uploaded_soundfont(fname, content)
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    return get_remix_workspace_payload(pdir, st)


@router.post("/soundfonts/download/{starter_id}")
def download_soundfont(project_id: str, starter_id: str):
    pdir = get_project_dir(project_id)
    st = ProjectState.load(pdir)
    try:
        download_starter_soundfont(starter_id)
    except KeyError as exc:
        raise HTTPException(404, str(exc))
    except Exception as exc:
        raise HTTPException(502, f"Failed to download starter SoundFont: {exc}")
    return get_remix_workspace_payload(pdir, st)


@router.delete("/soundfonts/{slug}")
def remove_soundfont(project_id: str, slug: str):
    if not re.match(r"^[a-z0-9-]+$", slug):
        raise HTTPException(400, "Invalid SoundFont identifier")
    pdir = get_project_dir(project_id)
    st = ProjectState.load(pdir)
    deleted = delete_soundfont(slug) or delete_sfz_pack(slug)
    if not deleted:
        raise HTTPException(404, f"SoundFont '{slug}' not found")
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


@router.get("/instruments/{voice_id}/preview")
def preview_instrument(
    project_id: str,
    voice_id: str,
    mode: str = "phrase",
    midi: int | None = None,
    chord: str | None = None,
    bpm: float = 120.0,
    octave_shift: int = 0,
    brightness: float = 0.0,
    sustain: float = 0.0,
    chorus: float = 0.0,
):
    get_project_dir(project_id)
    try:
        voice = get_instrument(voice_id)
    except KeyError as exc:
        raise HTTPException(404, str(exc))
    try:
        wav_bytes = render_instrument_preview_wav(
            voice,
            mode=mode,
            midi=midi,
            chord=chord,
            bpm=bpm,
            octave_shift=octave_shift,
            brightness=brightness,
            sustain=sustain,
            chorus=chorus,
        )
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
    manifest = load_finalized_manifest(pdir)
    stem_entry = next((s for s in manifest.stems if s.id == stem_id), None) if manifest else None
    is_pitched = bool(stem_entry and stem_remix_capabilities(stem_entry)["kind"] == "pitched")
    tag = ((tr.instrument_id if is_pitched else tr.kit_id) if tr else "recomposed") or "recomposed"
    fname = _ascii_filename(st.title, f"_{stem_id}_{tag}.wav")
    return FileResponse(
        str(fp),
        media_type="audio/wav",
        headers={"Content-Disposition": f'attachment; filename="{fname}"'},
    )


@router.get("/export/midi/{stem_id}.mid")
def export_midi(project_id: str, stem_id: str):
    if not re.match(r"^[a-z0-9_]+$", stem_id):
        raise HTTPException(400, "Invalid stem ID")
    pdir = get_project_dir(project_id)
    st = ProjectState.load(pdir)
    try:
        midi_bytes, voice_id = export_pitched_track_midi(pdir, st, stem_id)
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc))
    except KeyError as exc:
        raise HTTPException(400, str(exc))
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    fname = _ascii_filename(st.title, f"_{stem_id}_{voice_id}.mid")
    return Response(
        content=midi_bytes,
        media_type="audio/midi",
        headers={"Content-Disposition": f'attachment; filename="{fname}"'},
    )
