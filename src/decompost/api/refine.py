"""Stem refinement endpoints: Wiener re-masking, A/B model takes, on-demand sub-splits, and RegionPatches."""
from __future__ import annotations

import re
import uuid

from fastapi import APIRouter, Body, HTTPException
from pydantic import BaseModel

from ..config import DEREVERB_MODELS, PASS_MODELS, STEM_META
from ..engine.inspect_stem import analyze_stem_contents
from ..engine.rescue import scan_rescue_candidates
from ..engine.separator import (
    load_stereo_44k,
    rebuild_rendered_stems,
    resolve_stem_meta,
    run_alternate_take,
    run_dereverb_stem,
    run_on_demand_subsplit,
    run_query_extract_stem,
)
from ..models.jobs import JOBS
from ..models.project import (
    BleedExtractPatch,
    BleedType,
    CustomStemDef,
    FreqBand,
    PassId,
    ProjectState,
    RegionPatch,
    RescuePatch,
    RescueScope,
    WienerParams,
)
from .projects import build_project_payload, get_project_dir

router = APIRouter(prefix="/api/projects/{project_id}", tags=["refine"])


class RemaskRequest(BaseModel):
    pass_id: PassId
    sharpness: float
    stem_bias: dict[str, float]
    debleed_gate: float
    conserve_mix: bool = True


@router.post("/remask")
def apply_remask(project_id: str, req: RemaskRequest):
    pdir = get_project_dir(project_id)
    st = ProjectState.load(pdir)
    if req.pass_id not in st.passes:
        raise HTTPException(400, f"Pass '{req.pass_id}' is not active in this project")

    st.push_undo(f"Adjust De-Bleed & Balance ({req.pass_id})")
    st.passes[req.pass_id].wiener = WienerParams(
        sharpness=float(req.sharpness),
        stem_bias={k: float(v) for k, v in req.stem_bias.items()},
        debleed_gate=float(req.debleed_gate),
        conserve_mix=bool(req.conserve_mix),
    )
    st = rebuild_rendered_stems(pdir, st)
    return build_project_payload(pdir, st)


class SwitchTakeRequest(BaseModel):
    pass_id: PassId
    take_id: str


@router.post("/switch-take")
def switch_take(project_id: str, req: SwitchTakeRequest):
    pdir = get_project_dir(project_id)
    st = ProjectState.load(pdir)
    if req.pass_id not in st.passes:
        raise HTTPException(400, f"Pass '{req.pass_id}' not found")
    pstate = st.passes[req.pass_id]
    if not any(t.take_id == req.take_id for t in pstate.takes):
        raise HTTPException(404, f"Take '{req.take_id}' not found on {req.pass_id}")

    if pstate.active_take != req.take_id:
        st.push_undo(f"Switch {req.pass_id} to {req.take_id}")
        pstate.active_take = req.take_id
        st = rebuild_rendered_stems(pdir, st)
    return build_project_payload(pdir, st)


class RerunPassRequest(BaseModel):
    pass_id: PassId
    model_id: str


@router.post("/rerun-pass")
def rerun_pass_with_model(project_id: str, req: RerunPassRequest):
    pdir = get_project_dir(project_id)
    valid_models = {m["id"] for m in PASS_MODELS.get(req.pass_id, [])}
    if req.model_id not in valid_models:
        raise HTTPException(400, f"Model '{req.model_id}' is not valid for pass '{req.pass_id}'")

    def task_fn(progress):
        run_alternate_take(pdir, req.pass_id, req.model_id, progress)

    job = JOBS.launch(project_id=project_id, kind="rerun_pass", fn=task_fn)
    return {"job": job.model_dump()}


class SubsplitRequest(BaseModel):
    keep_stems: list[str] | None = None
    model_id: str | None = None


_STEM_TO_SUBPASS: dict[str, str] = {
    "accompaniment": "accomp_6s",
    "vocals": "vocals_kara",
    "other": "other_2s",
}


def _validate_subsplit_model(stem_id: str, model_id: str | None) -> None:
    if model_id is None:
        return
    pid = _STEM_TO_SUBPASS.get(stem_id)
    if not pid:
        return
    valid_models = {m["id"] for m in PASS_MODELS.get(pid, [])}
    if model_id not in valid_models:
        raise HTTPException(400, f"Model '{model_id}' is not valid for sub-split pass '{pid}'")


@router.get("/inspect-stem/{stem_id}")
def inspect_stem(project_id: str, stem_id: str):
    """Quick pre-split acoustic inspection of a stem's contents and mixed-in bleed."""
    pdir = get_project_dir(project_id)
    st = ProjectState.load(pdir)
    track = next((t for t in st.active_stems if t.id == stem_id), None)
    if track is None:
        raise HTTPException(404, f"Active stem '{stem_id}' not found")
    wp = pdir / "rendered_stems" / f"{stem_id}.wav"
    if not wp.exists():
        raise HTTPException(404, f"Rendered audio missing for '{stem_id}'")
    arr = load_stereo_44k(wp)
    active_ids = [t.id for t in st.active_stems]
    meta = resolve_stem_meta(st, stem_id)
    res_path = pdir / "rendered_stems" / "residual.wav"
    res_audio = load_stereo_44k(res_path, arr.shape[1]) if (stem_id != "full_mix" and res_path.exists()) else None
    return analyze_stem_contents(
        arr,
        stem_id,
        active_ids,
        can_subsplit=track.can_subsplit,
        residual_audio=res_audio,
        stem_label=meta["label"],
        stem_color=meta["color"],
    )


@router.post("/subsplit/{stem_id}")
def subsplit_stem(project_id: str, stem_id: str, req: SubsplitRequest | None = Body(default=None)):
    pdir = get_project_dir(project_id)
    if stem_id not in ("accompaniment", "vocals", "other"):
        raise HTTPException(400, f"Stem '{stem_id}' cannot be sub-split")

    keep = req.keep_stems if req else None
    model_id = req.model_id if req else None
    _validate_subsplit_model(stem_id, model_id)

    def task_fn(progress):
        run_on_demand_subsplit(pdir, stem_id, progress, keep_stems=keep, model_id=model_id)

    job = JOBS.launch(project_id=project_id, kind="subsplit", fn=task_fn)
    return {"job": job.model_dump()}


class ExtractBleedRequest(BaseModel):
    source_stem: str
    bleed_type: BleedType
    destination_stem: str | None = None
    strength: float = 0.85


@router.post("/extract-bleed")
def add_bleed_extract(project_id: str, req: ExtractBleedRequest):
    """Extract targeted bleed (e.g. drums, sub-bass, or high synth) from a stem."""
    pdir = get_project_dir(project_id)
    st = ProjectState.load(pdir)
    active_ids = {t.id for t in st.active_stems}
    if req.source_stem not in active_ids:
        raise HTTPException(400, f"Source stem '{req.source_stem}' is not active")

    dest = req.destination_stem if (req.destination_stem in active_ids and req.destination_stem != req.source_stem) else None
    src_lbl = resolve_stem_meta(st, req.source_stem)["label"]
    bleed_lbl = {"drums": "Drum bleed", "bass": "Sub-bass bleed", "high_synth": "Synth/high bleed"}[req.bleed_type]
    dest_lbl = resolve_stem_meta(st, dest)["label"] if dest else "Removed"

    st.push_undo(f"Extract {bleed_lbl} from {src_lbl}")
    patch = BleedExtractPatch(
        id=uuid.uuid4().hex[:10],
        source_stem=req.source_stem,
        bleed_type=req.bleed_type,
        destination_stem=dest,
        strength=round(float(req.strength), 2),
        label=f"{bleed_lbl} from {src_lbl} -> {dest_lbl}",
    )
    st.bleed_extracts.append(patch)
    st = rebuild_rendered_stems(pdir, st)
    return build_project_payload(pdir, st)


class BleedSelection(BaseModel):
    bleed_type: BleedType
    destination_stem: str | None = None
    strength: float = 0.85


class ApplyInspectRequest(BaseModel):
    do_subsplit: bool = False
    keep_stems: list[str] | None = None
    bleed_extracts: list[BleedSelection] = []
    split_preset_id: str | None = None
    expand_passes: list[str] | None = None
    high_precision: bool = False
    model_id: str | None = None
    pass_models: dict[str, str] | None = None


@router.post("/apply-inspect/{stem_id}")
def apply_inspect_actions(project_id: str, stem_id: str, req: ApplyInspectRequest):
    """Execute checked pre-split bleed removals FIRST, then optional sub-split, in one atomic Undo step."""
    pdir = get_project_dir(project_id)
    st = ProjectState.load(pdir)
    active_ids = {t.id for t in st.active_stems}
    if stem_id not in active_ids:
        raise HTTPException(400, f"Stem '{stem_id}' is not active")
    if req.do_subsplit and stem_id not in ("full_mix", "accompaniment", "vocals", "other"):
        raise HTTPException(400, f"Stem '{stem_id}' cannot be sub-split")
    if req.do_subsplit:
        _validate_subsplit_model(stem_id, req.model_id)
        if req.pass_models:
            for pid, mid in req.pass_models.items():
                valid_models = {m["id"] for m in PASS_MODELS.get(pid, [])}
                if not valid_models or mid not in valid_models:
                    raise HTTPException(400, f"Model '{mid}' is not valid for pass '{pid}'")
    if not req.do_subsplit and not req.bleed_extracts:
        raise HTTPException(400, "Select at least one bleed cleanup or sub-split action")

    src_lbl = resolve_stem_meta(st, stem_id)["label"]
    bleed_labels = {"drums": "Drum bleed", "bass": "Sub-bass bleed", "high_synth": "Synth/high bleed"}

    new_patches: list[BleedExtractPatch] = []
    for sel in req.bleed_extracts:
        dest = sel.destination_stem if (sel.destination_stem in active_ids and sel.destination_stem != stem_id) else None
        dest_lbl = resolve_stem_meta(st, dest)["label"] if dest else "Removed"
        new_patches.append(
            BleedExtractPatch(
                id=uuid.uuid4().hex[:10],
                source_stem=stem_id,
                bleed_type=sel.bleed_type,
                destination_stem=dest,
                strength=round(float(sel.strength), 2),
                label=f"{bleed_labels[sel.bleed_type]} from {src_lbl} -> {dest_lbl}",
            )
        )

    if req.do_subsplit:
        def task_fn(progress):
            run_on_demand_subsplit(
                pdir,
                stem_id,
                progress,
                keep_stems=req.keep_stems,
                pre_bleed_extracts=new_patches,
                split_preset_id=req.split_preset_id,
                expand_passes=req.expand_passes,
                high_precision=req.high_precision,
                model_id=req.model_id,
                pass_models=req.pass_models,
            )

        job = JOBS.launch(project_id=project_id, kind="subsplit", fn=task_fn)
        return {"mode": "job", "job": job.model_dump()}

    # Bleed cleanup only (fast synchronous single Undo step)
    st.push_undo(f"Clean {len(new_patches)} bleed item(s) on {src_lbl}")
    st.bleed_extracts.extend(new_patches)
    st = rebuild_rendered_stems(pdir, st)
    return {"mode": "sync", "payload": build_project_payload(pdir, st)}


@router.delete("/extract-bleed/{extract_id}")
def remove_bleed_extract(project_id: str, extract_id: str):
    pdir = get_project_dir(project_id)
    st = ProjectState.load(pdir)
    if not any(b.id == extract_id for b in st.bleed_extracts):
        raise HTTPException(404, f"Bleed extract '{extract_id}' not found")
    st.push_undo("Remove bleed extraction")
    st.bleed_extracts = [b for b in st.bleed_extracts if b.id != extract_id]
    st = rebuild_rendered_stems(pdir, st)
    return build_project_payload(pdir, st)


class DereverbRequest(BaseModel):
    source_stem: str
    model_id: str = DEREVERB_MODELS[0]["id"]
    destination_stem: str | None = None
    strength: float = 0.85


@router.post("/dereverb")
def apply_dereverb(project_id: str, req: DereverbRequest):
    """Run non-destructive neural De-Reverb / De-Echo on an active stem."""
    pdir = get_project_dir(project_id)
    st = ProjectState.load(pdir)
    active_ids = {t.id for t in st.active_stems}
    if req.source_stem not in active_ids:
        raise HTTPException(400, f"Source stem '{req.source_stem}' is not active")
    valid_models = {m["id"] for m in DEREVERB_MODELS}
    if req.model_id not in valid_models:
        raise HTTPException(400, f"Model '{req.model_id}' is not a valid de-reverb model")

    def task_fn(progress):
        run_dereverb_stem(
            pdir,
            req.source_stem,
            req.model_id,
            req.destination_stem,
            req.strength,
            progress,
        )

    job = JOBS.launch(project_id=project_id, kind="dereverb", fn=task_fn)
    return {"job": job.model_dump()}


@router.delete("/dereverbs/{dereverb_id}")
def remove_dereverb(project_id: str, dereverb_id: str):
    pdir = get_project_dir(project_id)
    st = ProjectState.load(pdir)
    if not any(d.id == dereverb_id for d in st.dereverbs):
        raise HTTPException(404, f"De-reverb patch '{dereverb_id}' not found")
    st.push_undo("Remove de-reverb / de-echo")
    st.dereverbs = [d for d in st.dereverbs if d.id != dereverb_id]
    st = rebuild_rendered_stems(pdir, st)
    return build_project_payload(pdir, st)


@router.post("/restore-stem/{stem_id}")
def restore_suppressed_stem(project_id: str, stem_id: str):
    """Restore a silent, manually hidden, or merged stem back into the active lanes."""
    pdir = get_project_dir(project_id)
    st = ProjectState.load(pdir)
    st.push_undo(f"Restore {resolve_stem_meta(st, stem_id)['label']} lane")
    st.merges.pop(stem_id, None)
    if stem_id in st.hidden_stems:
        st.hidden_stems = [s for s in st.hidden_stems if s != stem_id]
    if stem_id not in st.force_show_stems:
        st.force_show_stems.append(stem_id)
    st = rebuild_rendered_stems(pdir, st)
    return build_project_payload(pdir, st)


@router.post("/hide-stem/{stem_id}")
def hide_stem(project_id: str, stem_id: str):
    """Manually remove/hide a stem lane from the active workspace (reversible via Restore or Undo)."""
    pdir = get_project_dir(project_id)
    st = ProjectState.load(pdir)
    active_ids = [t.id for t in st.active_stems]
    if stem_id in active_ids and len(active_ids) <= 1:
        raise HTTPException(400, "Cannot remove the last remaining stem lane")

    lbl = resolve_stem_meta(st, stem_id)["label"]
    st.push_undo(f"Remove {lbl} lane")
    st.force_show_stems = [s for s in st.force_show_stems if s != stem_id]
    if stem_id not in st.hidden_stems:
        st.hidden_stems.append(stem_id)
    st = rebuild_rendered_stems(pdir, st)
    return build_project_payload(pdir, st)


class MergeStemRequest(BaseModel):
    from_stem: str
    to_stem: str


@router.post("/merge-stem")
def merge_stem_into(project_id: str, req: MergeStemRequest):
    """Move an entire stem's audio losslessly into another active stem lane."""
    pdir = get_project_dir(project_id)
    st = ProjectState.load(pdir)
    active_ids = {t.id for t in st.active_stems}
    if req.from_stem not in active_ids or req.to_stem not in active_ids:
        raise HTTPException(400, "Both source and destination stems must be active lanes")
    if req.from_stem == req.to_stem:
        raise HTTPException(400, "Cannot merge a stem into itself")

    from_lbl = resolve_stem_meta(st, req.from_stem)["label"]
    to_lbl = resolve_stem_meta(st, req.to_stem)["label"]
    st.push_undo(f"Move {from_lbl} into {to_lbl}")
    # Re-point any existing merges targeting from_stem so chains stay flat
    for k, v in list(st.merges.items()):
        if v == req.from_stem:
            st.merges[k] = req.to_stem
    st.merges[req.from_stem] = req.to_stem
    st.hidden_stems = [s for s in st.hidden_stems if s != req.from_stem]

    # Auto-collapse any sub-split pass whose children are now all consolidated back together
    # (avoids redundant STFT pass and cleanly restores the original parent stem name, e.g. "Vocals")
    silent_ids = {s.id for s in (st.suppressed_stems or []) if s.reason == "silent"}
    hidden_set = set(st.hidden_stems or [])
    referenced_stems: set[str] = set()
    for rp in st.patches:
        referenced_stems.add(rp.from_stem)
        referenced_stems.add(rp.to_stem)
    for rc in st.rescues:
        referenced_stems.add(rc.target_stem)
        referenced_stems.update(rc.donor_stems)
    for ex in st.bleed_extracts:
        referenced_stems.add(ex.source_stem)
        if ex.destination_stem:
            referenced_stems.add(ex.destination_stem)
    for dp in (st.dereverbs or []):
        referenced_stems.add(dp.source_stem)
        if dp.destination_stem:
            referenced_stems.add(dp.destination_stem)

    for pass_id in reversed(list(st.passes.keys())):
        if pass_id in ("root_4s", "raw_import"):
            continue
        pstate = st.passes.get(pass_id)
        if not pstate or not pstate.enabled:
            continue
        children = set(pstate.child_stems)
        if req.to_stem not in children or req.from_stem not in children:
            continue
        # Don't auto-collapse if a child is referenced by an active patch/rescue/bleed rule
        # or was explicitly hidden (removed) by the user
        if (children & referenced_stems) or (children & hidden_set):
            continue
        # Check whether every other sibling is either merged into req.to_stem or was auto-pruned silent
        others = children - {req.to_stem}
        if all(st.merges.get(c) == req.to_stem or c in silent_ids for c in others):
            pstate.enabled = False
            parent_id = pstate.parent_stem
            for c in children:
                st.merges.pop(c, None)
                if pass_id.startswith("query_") and c != parent_id:
                    st.custom_stems.pop(c, None)
            # Re-point any external merge that targeted a child stem to the restored parent stem
            for k, v in list(st.merges.items()):
                if v in children:
                    st.merges[k] = parent_id
            st.force_show_stems = [s for s in st.force_show_stems if s not in children]
            parent_lbl = resolve_stem_meta(st, parent_id)["label"]
            if st.undo_stack:
                st.undo_stack[-1].description = f"Collapse {from_lbl} + {to_lbl} back into {parent_lbl}"
            # If we collapsed other_2s into `other`, update req.to_stem so accomp_6s can also check if needed
            req.to_stem = parent_id

    st = rebuild_rendered_stems(pdir, st)
    return build_project_payload(pdir, st)


class CreatePatchRequest(BaseModel):
    start_sec: float
    end_sec: float
    from_stem: str
    to_stem: str
    band: FreqBand = "full"
    crossfade_ms: float = 15.0


@router.post("/patches")
def add_region_patch(project_id: str, req: CreatePatchRequest):
    pdir = get_project_dir(project_id)
    st = ProjectState.load(pdir)
    active_ids = {t.id for t in st.active_stems}
    if req.from_stem not in active_ids or req.to_stem not in active_ids:
        raise HTTPException(400, "Both source and destination stems must be active tracks")
    if req.from_stem == req.to_stem:
        raise HTTPException(400, "Source and destination stems must differ")
    if req.end_sec <= req.start_sec + 0.02:
        raise HTTPException(400, "Selected time region is too short")

    from_lbl = resolve_stem_meta(st, req.from_stem)["label"]
    to_lbl = resolve_stem_meta(st, req.to_stem)["label"]
    st.push_undo(f"Move {req.start_sec:.1f}s-{req.end_sec:.1f}s ({from_lbl} -> {to_lbl})")
    patch = RegionPatch(
        id=uuid.uuid4().hex[:10],
        start_sec=round(req.start_sec, 4),
        end_sec=round(req.end_sec, 4),
        from_stem=req.from_stem,
        to_stem=req.to_stem,
        band=req.band,
        crossfade_ms=req.crossfade_ms,
        label=f"{from_lbl} -> {to_lbl} ({req.band})",
    )
    st.patches.append(patch)
    st = rebuild_rendered_stems(pdir, st)
    return build_project_payload(pdir, st)


@router.delete("/patches/{patch_id}")
def remove_region_patch(project_id: str, patch_id: str):
    pdir = get_project_dir(project_id)
    st = ProjectState.load(pdir)
    if not any(p.id == patch_id for p in st.patches):
        raise HTTPException(404, f"Patch '{patch_id}' not found")
    st.push_undo("Remove region patch")
    st.patches = [p for p in st.patches if p.id != patch_id]
    st = rebuild_rendered_stems(pdir, st)
    return build_project_payload(pdir, st)


class CarveNewStemRequest(BaseModel):
    start_sec: float
    end_sec: float
    from_stem: str
    label: str
    role: str = "custom"
    color: str = "#2dd4bf"
    band: FreqBand = "full"
    crossfade_ms: float = 15.0


@router.post("/custom-stems/from-region")
def carve_selection_to_new_stem(project_id: str, req: CarveNewStemRequest):
    """Create a new custom stem lane and carve the selected time/band slice into it losslessly."""
    pdir = get_project_dir(project_id)
    st = ProjectState.load(pdir)
    active_ids = {t.id for t in st.active_stems}
    if req.from_stem not in active_ids:
        raise HTTPException(400, f"Source stem '{req.from_stem}' is not active")
    if req.end_sec <= req.start_sec + 0.02:
        raise HTTPException(400, "Selected time region is too short")
    clean_label = req.label.strip()
    if not clean_label:
        raise HTTPException(400, "Custom stem label cannot be empty")

    slug = re.sub(r"[^a-z0-9]+", "_", clean_label.lower()).strip("_")[:18] or "stem"
    new_id = f"custom_{slug}_{uuid.uuid4().hex[:4]}"
    from_lbl = resolve_stem_meta(st, req.from_stem)["label"]

    st.push_undo(f"Carve {req.start_sec:.1f}s-{req.end_sec:.1f}s ({from_lbl} -> New '{clean_label}')")
    next_order = 60 + len(st.custom_stems)
    st.custom_stems[new_id] = CustomStemDef(
        id=new_id,
        label=clean_label,
        role=req.role or "custom",
        color=req.color or "#2dd4bf",
        order=next_order,
        created_from=req.from_stem,
    )
    st.patches.append(
        RegionPatch(
            id=uuid.uuid4().hex[:10],
            start_sec=round(req.start_sec, 4),
            end_sec=round(req.end_sec, 4),
            from_stem=req.from_stem,
            to_stem=new_id,
            band=req.band,
            crossfade_ms=req.crossfade_ms,
            label=f"{from_lbl} -> {clean_label} ({req.band})",
        )
    )
    st = rebuild_rendered_stems(pdir, st)
    return build_project_payload(pdir, st)


class QueryExtractRequest(BaseModel):
    source_stem: str
    query_stem: str | None = None
    start_sec: float
    end_sec: float
    label: str
    role: str = "custom"
    color: str = "#2dd4bf"


@router.post("/custom-stems/query-extract")
def query_extract_new_stem(project_id: str, req: QueryExtractRequest):
    """Extract a queried instrument across `source_stem` using Banquet (PaSST + Bandit)."""
    pdir = get_project_dir(project_id)
    st = ProjectState.load(pdir)
    active_ids = {t.id for t in st.active_stems}
    if req.source_stem not in active_ids:
        raise HTTPException(400, f"Source stem '{req.source_stem}' is not active")
    q_stem = req.query_stem or req.source_stem
    if q_stem not in active_ids:
        raise HTTPException(400, f"Query stem '{q_stem}' is not active")
    if req.end_sec <= req.start_sec + 0.05:
        raise HTTPException(400, "Selected query clip is too short")
    clean_label = req.label.strip()
    if not clean_label:
        raise HTTPException(400, "Extracted stem label cannot be empty")

    def task_fn(progress):
        run_query_extract_stem(
            project_dir=pdir,
            source_stem=req.source_stem,
            query_stem=q_stem,
            query_start_sec=req.start_sec,
            query_end_sec=req.end_sec,
            label=clean_label,
            role=req.role,
            color=req.color,
            progress=progress,
        )

    job = JOBS.launch(project_id=project_id, kind="query_extract", fn=task_fn)
    return {"job": job.model_dump()}


class RenameStemRequest(BaseModel):
    label: str


@router.patch("/stems/{stem_id}")
def rename_stem(project_id: str, stem_id: str, req: RenameStemRequest):
    """Rename any active built-in or custom stem lane (non-destructive & undoable)."""
    pdir = get_project_dir(project_id)
    st = ProjectState.load(pdir)
    active_ids = {t.id for t in st.active_stems}
    if stem_id not in active_ids:
        raise HTTPException(404, f"Active stem '{stem_id}' not found")
    clean_label = req.label.strip()
    if not clean_label:
        raise HTTPException(400, "Stem label cannot be empty")

    old_lbl = resolve_stem_meta(st, stem_id)["label"]
    if old_lbl == clean_label:
        return build_project_payload(pdir, st)

    st.push_undo(f"Rename {old_lbl} to {clean_label}")
    st.stem_labels[stem_id] = clean_label
    if stem_id in st.custom_stems:
        st.custom_stems[stem_id].label = clean_label
    st = rebuild_rendered_stems(pdir, st)
    return build_project_payload(pdir, st)


@router.get("/rescue-scan/{target_stem}")
def get_rescue_scan(project_id: str, target_stem: str):
    """Analyze dropout sections on `target_stem` and rank candidate donor stems."""
    pdir = get_project_dir(project_id)
    st = ProjectState.load(pdir)
    active_ids = [t.id for t in st.active_stems]
    if target_stem not in active_ids:
        raise HTTPException(404, f"Active stem '{target_stem}' not found")

    stems_audio = {}
    for sid in active_ids:
        wp = pdir / "rendered_stems" / f"{sid}.wav"
        if wp.exists():
            stems_audio[sid] = load_stereo_44k(wp)
    if target_stem not in stems_audio:
        raise HTTPException(404, f"Rendered audio missing for '{target_stem}'")

    return scan_rescue_candidates(stems_audio, target_stem)


class CreateRescueRequest(BaseModel):
    target_stem: str
    donor_stems: list[str]
    scope: RescueScope = "dropouts"
    start_sec: float | None = None
    end_sec: float | None = None
    min_freq_hz: float = 25.0
    max_freq_hz: float = 240.0
    strength: float = 0.90
    include_harmonics: bool = True


@router.post("/rescues")
def add_rescue_patch(project_id: str, req: CreateRescueRequest):
    pdir = get_project_dir(project_id)
    st = ProjectState.load(pdir)
    active_ids = {t.id for t in st.active_stems}
    if req.target_stem not in active_ids:
        raise HTTPException(400, f"Target stem '{req.target_stem}' is not active")
    donors = [d for d in req.donor_stems if d in active_ids and d != req.target_stem]
    if not donors:
        raise HTTPException(400, "Select at least one donor stem")

    t_lbl = STEM_META.get(req.target_stem, {}).get("label", req.target_stem)
    d_lbls = ", ".join(STEM_META.get(d, {}).get("label", d) for d in donors)
    st.push_undo(f"Recover {t_lbl} from {d_lbls}")

    patch = RescuePatch(
        id=uuid.uuid4().hex[:10],
        target_stem=req.target_stem,
        donor_stems=donors,
        scope=req.scope,
        start_sec=round(req.start_sec, 3) if req.start_sec is not None else None,
        end_sec=round(req.end_sec, 3) if req.end_sec is not None else None,
        min_freq_hz=round(float(req.min_freq_hz), 1),
        max_freq_hz=round(float(req.max_freq_hz), 1),
        strength=round(float(req.strength), 2),
        include_harmonics=bool(req.include_harmonics),
        label=f"{t_lbl} <- {d_lbls} ({int(req.max_freq_hz)}Hz, {req.scope})",
    )
    st.rescues.append(patch)
    st = rebuild_rendered_stems(pdir, st)
    return build_project_payload(pdir, st)


@router.delete("/rescues/{rescue_id}")
def remove_rescue_patch(project_id: str, rescue_id: str):
    pdir = get_project_dir(project_id)
    st = ProjectState.load(pdir)
    if not any(r.id == rescue_id for r in st.rescues):
        raise HTTPException(404, f"Rescue patch '{rescue_id}' not found")
    st.push_undo("Remove stem rescue")
    st.rescues = [r for r in st.rescues if r.id != rescue_id]
    st = rebuild_rendered_stems(pdir, st)
    return build_project_payload(pdir, st)
