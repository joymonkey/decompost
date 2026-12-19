"""Multi-pass neural stem separator, raw pass cache, and deterministic stem tree renderer."""
from __future__ import annotations

import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import librosa
import numpy as np
import soundfile as sf

from ..config import (
    MODELS_DIR,
    PASS_MODELS,
    PASS_RESIDUAL_SINK,
    PRESET_BY_ID,
    SILENT_STEM_ABS_RMS_DB,
    SILENT_STEM_REL_RMS_DB,
    SR,
    STEM_META,
)
from ..models.project import (
    PassId,
    PassState,
    ProjectState,
    StemTrack,
    SuppressedStem,
    TakeInfo,
    WienerParams,
)
from .inspect_stem import apply_bleed_extract_patches
from .patches import apply_region_patches
from .remask import wiener_remask
from .rescue import apply_rescue_patches
from .rhythm import detect_rhythm
from .visuals import compute_audio_metrics, compute_lane_visual, save_visuals_cache

log = logging.getLogger("decompost")

ProgressFn = Callable[[int, str, str], None]

# Optional test hook: (pass_id, model_id, parent_audio) -> dict[stem_id, np.ndarray]
MODEL_RUNNER_OVERRIDE: Callable[[str, str, np.ndarray], dict[str, np.ndarray]] | None = None


def now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_stereo_44k(path: Path | str, target_samples: int | None = None) -> np.ndarray:
    """Load any audio file as (2, N) float32 at 44.1 kHz."""
    p = str(path)
    try:
        y, sr = sf.read(p, dtype="float32", always_2d=True)
        y = y.T  # (C, N)
        if y.shape[0] == 1:
            y = np.vstack([y, y])
        elif y.shape[0] > 2:
            y = y[:2]
        if sr != SR:
            y = librosa.resample(y, orig_sr=sr, target_sr=SR)
    except Exception:
        y, _ = librosa.load(p, sr=SR, mono=False)
        if y.ndim == 1:
            y = np.stack([y, y])
        elif y.shape[0] > 2:
            y = y[:2]

    if target_samples is not None:
        if y.shape[1] < target_samples:
            y = np.pad(y, ((0, 0), (0, target_samples - y.shape[1])))
        else:
            y = y[:, :target_samples]
    return y.astype(np.float32)


def write_flac(path: Path, stereo: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(stereo.T, -1.0, 0.999969)
    sf.write(str(path), clipped, SR, format="FLAC", subtype="PCM_24")


def write_wav(path: Path, stereo: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(stereo.T, -1.0, 0.999969)
    sf.write(str(path), clipped, SR, format="WAV", subtype="PCM_16")


def _model_label(pass_id: str, model_id: str) -> str:
    for m in PASS_MODELS.get(pass_id, []):
        if m["id"] == model_id:
            return m["label"]
    return model_id


# --------------------------------------------------------------------------- Neural Model Adapters

def _run_demucs_raw(model_name: str, audio: np.ndarray) -> dict[str, np.ndarray]:
    import torch
    from demucs.apply import apply_model
    from demucs.pretrained import get_model

    device = "cuda" if torch.cuda.is_available() else "cpu"
    log.info("Running Demucs '%s' on %s ...", model_name, device)
    model = get_model(model_name)
    model.eval()
    wav = torch.from_numpy(audio)
    ref = wav.mean(0)
    mu, sd = ref.mean(), ref.std() + 1e-8
    wav = (wav - mu) / sd
    with torch.no_grad():
        out = apply_model(model, wav[None], device=device, shifts=1, split=True, overlap=0.25, progress=False)[0]
    out = out * sd + mu
    return {name: out[i].cpu().numpy().astype(np.float32) for i, name in enumerate(model.sources)}


def _run_uvr_vocals_raw(vocals_audio: np.ndarray, model_id: str, scratch_dir: Path) -> dict[str, np.ndarray]:
    from audio_separator.separator import Separator

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    scratch_dir.mkdir(parents=True, exist_ok=True)
    in_wav = scratch_dir / "_vocals_in.wav"
    write_wav(in_wav, vocals_audio)
    n_samples = vocals_audio.shape[1]

    sep = Separator(
        log_level=logging.WARNING,
        model_file_dir=str(MODELS_DIR),
        output_dir=str(scratch_dir),
        output_format="WAV",
    )
    sep.load_model(model_id)
    outs = sep.separate(str(in_wav))

    lead_f, back_f = None, None
    for fn in outs:
        full = Path(fn) if os.path.isabs(fn) else (scratch_dir / fn)
        if "(Vocals)" in fn:
            lead_f = full
        elif "(Instrumental)" in fn:
            back_f = full

    try:
        in_wav.unlink(missing_ok=True)
    except OSError:
        pass

    if not lead_f or not back_f:
        return {"lead_vocals": vocals_audio.copy(), "backing_vocals": np.zeros_like(vocals_audio)}

    lead = load_stereo_44k(lead_f, n_samples)
    back = load_stereo_44k(back_f, n_samples)
    for f in (lead_f, back_f):
        try:
            f.unlink(missing_ok=True)
        except OSError:
            pass
    return {"lead_vocals": lead, "backing_vocals": back}


def _run_other_2s_raw(other_audio: np.ndarray, model_id: str) -> dict[str, np.ndarray]:
    """Sub-split `other` (Synths/Strings) into `other_synths` (Leads/Plucks/Arps) and `other_pads` (Strings/Pads)."""
    n_ch, n_samples = other_audio.shape
    synths = np.zeros_like(other_audio)
    pads = np.zeros_like(other_audio)

    if model_id == "stereo_mid_side" and n_ch >= 2:
        # Spectral Mid/Center coherence (lead synths) vs Stereo Side/Diffuse width (chorused pads/strings)
        S_l = librosa.stft(other_audio[0], n_fft=2048, hop_length=512)
        S_r = librosa.stft(other_audio[1], n_fft=2048, hop_length=512)
        mid_mag = 0.5 * np.abs(S_l + S_r)
        side_mag = 0.5 * np.abs(S_l - S_r)
        # Center-focused & transient/narrowband peaks go to Lead/Synths; wide stereo goes to Pads
        H_mid, P_mid = librosa.decompose.hpss(mid_mag, kernel_size=(29, 17), power=1.5, margin=1.0)
        lead_w = np.clip(mid_mag - 0.85 * side_mag, 0.0, None) + 0.85 * P_mid
        pad_w = 1.35 * side_mag + 0.75 * H_mid
        denom = lead_w + pad_w + 1e-8
        m_lead = lead_w / denom
        m_pad = pad_w / denom
        for ch, S_ch in enumerate((S_l, S_r)):
            synths[ch] = librosa.istft(m_lead * S_ch, hop_length=512, length=n_samples)
            pads[ch] = librosa.istft(m_pad * S_ch, hop_length=512, length=n_samples)
    else:
        # Default `hpss_lead_pad`: fast O(T) multi-scale STFT separation of plucked/arpeggiated/attacking
        # synth lines from sustained strings & harmonic pads (runs in ~2-3s instead of O(T^2) nn_filter).
        from scipy.ndimage import median_filter

        for ch in range(n_ch):
            S = librosa.stft(other_audio[ch], n_fft=2048, hop_length=512)
            H, P = librosa.decompose.hpss(S, kernel_size=(31, 17), power=2.0, margin=1.0)
            mag_h = np.abs(H)
            # Smooth temporal median across ~0.55s (~47 frames) isolates true sustained pads/strings
            smooth_pad = median_filter(mag_h, size=(1, 47), mode="nearest")
            pad_est = 0.45 * mag_h + 0.55 * smooth_pad
            # Melodic plucks/arps = percussive attacks + fast-moving harmonic bursts above the pad floor
            lead_est = np.abs(P) + np.maximum(0.0, np.abs(S) - pad_est)
            denom = lead_est + pad_est + 1e-8
            synths[ch] = librosa.istft((lead_est / denom) * S, hop_length=512, length=n_samples)
            pads[ch] = librosa.istft((pad_est / denom) * S, hop_length=512, length=n_samples)

    return {"other_synths": synths.astype(np.float32), "other_pads": pads.astype(np.float32)}


def execute_neural_pass(
    project_dir: Path,
    pass_id: PassId,
    model_id: str,
    take_id: str,
    parent_audio: np.ndarray,
    original_audio: np.ndarray,
) -> TakeInfo:
    """Execute one neural separation pass and cache its raw unmasked outputs under raw_passes/."""
    raw_dir = project_dir / "raw_passes" / pass_id / take_id
    raw_dir.mkdir(parents=True, exist_ok=True)

    if MODEL_RUNNER_OVERRIDE is not None:
        estimates = MODEL_RUNNER_OVERRIDE(pass_id, model_id, parent_audio)
    elif pass_id == "root_4s":
        res = _run_demucs_raw(model_id, original_audio)
        estimates = {
            "vocals": res["vocals"],
            "drums": res["drums"],
            "bass": res["bass"],
            "accompaniment": res["other"],
        }
    elif pass_id == "accomp_6s":
        # htdemucs_6s expects the full mix as context, then we Wiener-project its guitar/piano/other onto Accompaniment!
        res = _run_demucs_raw(model_id, original_audio)
        estimates = {
            "guitar": res["guitar"],
            "piano": res["piano"],
            "other": res["other"],
        }
    elif pass_id == "vocals_kara":
        estimates = _run_uvr_vocals_raw(parent_audio, model_id, raw_dir)
    elif pass_id == "other_2s":
        estimates = _run_other_2s_raw(parent_audio, model_id)
    else:
        raise ValueError(f"Unknown pass_id: {pass_id}")

    for sid, arr in estimates.items():
        write_flac(raw_dir / f"{sid}.flac", arr)

    return TakeInfo(
        take_id=take_id,
        model_id=model_id,
        model_label=_model_label(pass_id, model_id),
        created_at=now_iso(),
    )


# --------------------------------------------------------------------------- Deterministic Stem Tree Renderer

def _load_raw_take(project_dir: Path, pass_state: PassState, n_samples: int) -> dict[str, np.ndarray]:
    take_dir = project_dir / "raw_passes" / pass_state.pass_id / pass_state.active_take
    out: dict[str, np.ndarray] = {}
    for sid in pass_state.child_stems:
        fp = take_dir / f"{sid}.flac"
        if fp.exists():
            out[sid] = load_stereo_44k(fp, n_samples)
        else:
            out[sid] = np.zeros((2, n_samples), dtype=np.float32)
    return out


def _is_default_unmodified_root(wiener: WienerParams) -> bool:
    """When root_4s uses unmodified default parameters (gate=0, biases=1, sharpness=1.0),
    we can use raw Demucs outputs directly or Wiener-projected outputs."""
    return (
        abs(wiener.sharpness - 1.0) < 1e-3
        and wiener.debleed_gate <= 1e-4
        and all(abs(v - 1.0) < 1e-3 for v in wiener.stem_bias.values())
    )


def rebuild_rendered_stems(project_dir: Path, state: ProjectState) -> ProjectState:
    """Recompute all active stems from cached `raw_passes/` + Wiener params + RegionPatches.

    Runs purely via fast STFT/DSP (zero neural inference) and updates `rendered_stems/` + `visuals.json`.
    """
    orig = load_stereo_44k(project_dir / "original.flac")
    n_samples = orig.shape[1]
    state.duration_sec = round(n_samples / float(SR), 4)

    # 1. Root 4-stem pass (or unsplit Full Mix if imported As-Is)
    root_pass = state.passes.get("root_4s")
    if root_pass and root_pass.enabled:
        root_raw = _load_raw_take(project_dir, root_pass, n_samples)
        if _is_default_unmodified_root(root_pass.wiener):
            # Preserve exact native time-domain Demucs output until user engages Wiener sliders
            tree_audio = dict(root_raw)
        else:
            tree_audio = wiener_remask(
                orig, root_raw, root_pass.wiener, sink_stem=PASS_RESIDUAL_SINK["root_4s"]
            )
        stem_pass_map: dict[str, PassId] = {k: "root_4s" for k in tree_audio}
    else:
        tree_audio = {"full_mix": orig.copy()}
        stem_pass_map = {"full_mix": "raw_import"}

    applied_extract_ids: set[str] = set()

    def _run_stage_extracts(target_parent: str) -> None:
        stage_exs = [
            ex for ex in state.bleed_extracts
            if ex.id not in applied_extract_ids and ex.source_stem == target_parent and target_parent in tree_audio
        ]
        if stage_exs:
            updated = apply_bleed_extract_patches(tree_audio, stage_exs)
            tree_audio.clear()
            tree_audio.update(updated)
            for ex in stage_exs:
                applied_extract_ids.add(ex.id)

    # 2. Optional Accompaniment -> Guitar / Piano / Other sub-split
    accomp_pass = state.passes.get("accomp_6s")
    if accomp_pass and accomp_pass.enabled and "accompaniment" in tree_audio:
        _run_stage_extracts("accompaniment")
        parent_accomp = tree_audio.pop("accompaniment")
        stem_pass_map.pop("accompaniment", None)
        accomp_raw = _load_raw_take(project_dir, accomp_pass, n_samples)
        sub_accomp = wiener_remask(
            parent_accomp, accomp_raw, accomp_pass.wiener, sink_stem=PASS_RESIDUAL_SINK["accomp_6s"]
        )
        tree_audio.update(sub_accomp)
        for k in sub_accomp:
            stem_pass_map[k] = "accomp_6s"

    # 3. Optional Vocals -> Lead / Backing sub-split
    voc_pass = state.passes.get("vocals_kara")
    if voc_pass and voc_pass.enabled and "vocals" in tree_audio:
        _run_stage_extracts("vocals")
        parent_voc = tree_audio.pop("vocals")
        stem_pass_map.pop("vocals", None)
        voc_raw = _load_raw_take(project_dir, voc_pass, n_samples)
        sub_voc = wiener_remask(
            parent_voc, voc_raw, voc_pass.wiener, sink_stem=PASS_RESIDUAL_SINK["vocals_kara"]
        )
        tree_audio.update(sub_voc)
        for k in sub_voc:
            stem_pass_map[k] = "vocals_kara"

    # 3b. Optional Other (Synth/Strings) -> Synth Lead/Plucks + Strings/Sustained Pads sub-split
    other_pass = state.passes.get("other_2s")
    if other_pass and other_pass.enabled and "other" in tree_audio:
        _run_stage_extracts("other")
        parent_other = tree_audio.pop("other")
        stem_pass_map.pop("other", None)
        other_raw = _load_raw_take(project_dir, other_pass, n_samples)
        sub_other = wiener_remask(
            parent_other, other_raw, other_pass.wiener, sink_stem=PASS_RESIDUAL_SINK["other_2s"]
        )
        tree_audio.update(sub_other)
        for k in sub_other:
            stem_pass_map[k] = "other_2s"

    # 4. Apply non-destructive Region Reassignment, Guided Stem Rescue, and remaining leaf Bleed Extractions
    patched_audio = apply_region_patches(tree_audio, state.patches)
    patched_audio = apply_rescue_patches(patched_audio, state.rescues)
    leaf_extracts = [ex for ex in state.bleed_extracts if ex.id not in applied_extract_ids]
    patched_audio = apply_bleed_extract_patches(patched_audio, leaf_extracts)

    suppressed: list[SuppressedStem] = []

    # 4a. Apply full-stem Merges (e.g. move entire Piano/Keys stem into Bass)
    def _resolve_merge_target(sid: str) -> str | None:
        seen = {sid}
        cur = state.merges.get(sid)
        while cur and cur not in seen:
            seen.add(cur)
            nxt = state.merges.get(cur)
            if nxt is None:
                return cur
            cur = nxt
        return None

    for from_id in list(state.merges.keys()):
        if from_id not in patched_audio or len(patched_audio) <= 1:
            continue
        to_id = _resolve_merge_target(from_id)
        if not to_id or to_id == from_id or to_id not in patched_audio:
            continue
        arr = patched_audio.pop(from_id)
        src_pass = stem_pass_map.pop(from_id)
        r_db, _ = compute_audio_metrics(arr)
        patched_audio[to_id] = patched_audio[to_id] + arr
        meta = STEM_META.get(from_id, {"label": from_id.title(), "color": "#64748b"})
        suppressed.append(
            SuppressedStem(
                id=from_id,
                label=meta["label"],
                color=meta["color"],
                source_pass=src_pass,
                rms_db=r_db,
                reason="merged",
                merged_into=to_id,
            )
        )

    # 4b. Apply manual user-removed (hidden) stems
    hidden_set = [sid for sid in (state.hidden_stems or []) if sid in patched_audio]
    if hidden_set and len(hidden_set) < len(patched_audio):
        for sid in hidden_set:
            arr = patched_audio.pop(sid)
            src_pass = stem_pass_map.pop(sid)
            r_db, _ = compute_audio_metrics(arr)
            meta = STEM_META.get(sid, {"label": sid.title(), "color": "#64748b"})
            suppressed.append(
                SuppressedStem(
                    id=sid,
                    label=meta["label"],
                    color=meta["color"],
                    source_pass=src_pass,
                    rms_db=r_db,
                    reason="hidden",
                )
            )

    # 4c. Auto-detect & prune effectively silent/absent stems (e.g. empty Guitar stem on a synth song)
    pre_metrics = {sid: compute_audio_metrics(arr) for sid, arr in patched_audio.items()}
    loudest_rms = max((m[0] for m in pre_metrics.values()), default=-60.0)
    force_keep = set(state.force_show_stems or [])
    # Never auto-prune a stem that is referenced by an active user RegionPatch, RescuePatch, or merge target
    for rp in state.patches:
        force_keep.add(rp.from_stem)
        force_keep.add(rp.to_stem)
    for rc in state.rescues:
        force_keep.add(rc.target_stem)
        for ds in rc.donor_stems:
            force_keep.add(ds)
    for to_id in state.merges.values():
        force_keep.add(to_id)

    silent_ids = [
        sid
        for sid, (r_db, _p_db) in pre_metrics.items()
        if sid not in force_keep
        and (r_db <= SILENT_STEM_ABS_RMS_DB or r_db <= (loudest_rms - SILENT_STEM_REL_RMS_DB))
    ]

    if silent_ids and len(silent_ids) < len(patched_audio):
        remaining_ids = [s for s in patched_audio if s not in silent_ids]
        for sid in silent_ids:
            arr = patched_audio.pop(sid)
            src_pass = stem_pass_map.pop(sid)
            r_db, _ = pre_metrics[sid]
            meta = STEM_META.get(sid, {"label": sid.title(), "color": "#64748b"})
            suppressed.append(
                SuppressedStem(
                    id=sid,
                    label=meta["label"],
                    color=meta["color"],
                    source_pass=src_pass,
                    rms_db=r_db,
                    reason="silent",
                )
            )
            # Preserve 100% mix sum when conserve_mix is enabled on the stem's pass
            p_cfg = state.passes.get(src_pass)
            if p_cfg and p_cfg.wiener.conserve_mix and remaining_ids:
                pref_sink = PASS_RESIDUAL_SINK.get(src_pass, "")
                if pref_sink in patched_audio:
                    sink_target = pref_sink
                elif pref_sink == "other" and "other_pads" in patched_audio:
                    sink_target = "other_pads"
                else:
                    same_pass = [r for r in remaining_ids if stem_pass_map.get(r) == src_pass]
                    pool = same_pass if same_pass else remaining_ids
                    sink_target = max(pool, key=lambda r: pre_metrics[r][0])
                patched_audio[sink_target] = patched_audio[sink_target] + arr

    state.suppressed_stems = sorted(suppressed, key=lambda s: STEM_META.get(s.id, {}).get("order", 99))

    # 5. Write active WAV stems, compute RMS/Peak dB + Waveform/Spectrogram cache
    rendered_dir = project_dir / "rendered_stems"
    rendered_dir.mkdir(parents=True, exist_ok=True)
    # Remove stale WAVs from collapsed or pruned stems
    for old_wav in rendered_dir.glob("*.wav"):
        if old_wav.stem not in patched_audio and old_wav.stem != "residual":
            old_wav.unlink(missing_ok=True)

    ordered_ids = sorted(patched_audio.keys(), key=lambda s: STEM_META.get(s, {}).get("order", 99))
    visuals: dict[str, dict] = {"original": compute_lane_visual(orig)}

    sum_stems = np.zeros_like(orig)
    tracks: list[StemTrack] = []
    for sid in ordered_ids:
        arr = patched_audio[sid]
        sum_stems += arr
        write_wav(rendered_dir / f"{sid}.wav", arr)
        rms_db, peak_db = compute_audio_metrics(arr)
        visuals[sid] = compute_lane_visual(arr)
        meta = STEM_META.get(sid, {"label": sid.title(), "role": sid, "color": "#38bdf8"})
        can_sub = (
            sid == "full_mix"
            or (sid == "accompaniment" and not (accomp_pass and accomp_pass.enabled))
            or (sid == "vocals" and not (voc_pass and voc_pass.enabled))
            or (sid == "other" and not (other_pass and other_pass.enabled))
        )
        tracks.append(
            StemTrack(
                id=sid,
                label=meta["label"],
                role=meta["role"],
                color=meta["color"],
                source_pass=stem_pass_map[sid],
                rms_db=rms_db,
                peak_db=peak_db,
                can_subsplit=can_sub,
            )
        )

    # Also write `residual.wav` = Original - Sum(Active Stems) for accurate Residual monitoring!
    residual = orig - sum_stems
    write_wav(rendered_dir / "residual.wav", residual)
    res_rms, _ = compute_audio_metrics(residual)
    visuals["residual"] = {**compute_lane_visual(residual), "rms_db": res_rms}

    save_visuals_cache(project_dir, visuals)
    state.active_stems = tracks
    state.updated_at = now_iso()
    state.save(project_dir)
    return state


# --------------------------------------------------------------------------- High-Level Workflows

def run_initial_import(
    project_dir: Path,
    source_audio_path: Path,
    project_id: str,
    title: str,
    original_filename: str,
    preset_id: str,
    progress: ProgressFn,
) -> ProjectState:
    """Import source audio, run all separation passes for `preset_id`, detect rhythm, and render stems."""
    preset = PRESET_BY_ID.get(preset_id, PRESET_BY_ID["band_6s"])
    passes_cfg: dict[str, str] = preset["passes"]

    progress(5, "Decoding audio", f"Loading {original_filename} at 44.1 kHz stereo...")
    orig = load_stereo_44k(source_audio_path)
    write_flac(project_dir / "original.flac", orig)
    n_samples = orig.shape[1]

    passes_state: dict[str, PassState] = {}

    if not passes_cfg:
        # Fast "Import As-Is" mode: no neural separation yet; user inspects & splits from the studio
        progress(55, "Analyzing rhythm grid", "Detecting BPM, beats & downbeat barlines...")
        rhythm = detect_rhythm(orig, orig)
    else:
        # Pass 1: Root 4-Stem
        root_model = passes_cfg["root_4s"]
        progress(18, "Separating core stems", f"Running {_model_label('root_4s', root_model)}...")
        t_root = execute_neural_pass(project_dir, "root_4s", root_model, "takeA", orig, orig)
        passes_state["root_4s"] = PassState(
            pass_id="root_4s",
            parent_stem="original",
            child_stems=["vocals", "drums", "bass", "accompaniment"],
            active_take="takeA",
            takes=[t_root],
            # Native time-domain Demucs at default (sharpness=1.0, gate=0.0)
            wiener=WienerParams(sharpness=1.0, debleed_gate=0.0, conserve_mix=True),
        )

        # Pass 2: Optional Accompaniment 6-Stem sub-split
        if "accomp_6s" in passes_cfg:
            acc_model = passes_cfg["accomp_6s"]
            progress(48, "Sub-splitting accompaniment", "Separating Guitar, Piano/Keys & Other...")
            parent_acc = load_stereo_44k(project_dir / "raw_passes" / "root_4s" / "takeA" / "accompaniment.flac", n_samples)
            t_acc = execute_neural_pass(project_dir, "accomp_6s", acc_model, "takeA", parent_acc, orig)
            passes_state["accomp_6s"] = PassState(
                pass_id="accomp_6s",
                parent_stem="accompaniment",
                child_stems=["guitar", "piano", "other"],
                active_take="takeA",
                takes=[t_acc],
                wiener=WienerParams(sharpness=1.25, debleed_gate=0.0, conserve_mix=True),
            )

        # Pass 3: Optional Vocals Lead/Backing sub-split
        if "vocals_kara" in passes_cfg:
            voc_model = passes_cfg["vocals_kara"]
            progress(72, "Splitting vocals", "Isolating Lead Vocals from Backing Harmonies...")
            parent_voc = load_stereo_44k(project_dir / "raw_passes" / "root_4s" / "takeA" / "vocals.flac", n_samples)
            t_voc = execute_neural_pass(project_dir, "vocals_kara", voc_model, "takeA", parent_voc, orig)
            passes_state["vocals_kara"] = PassState(
                pass_id="vocals_kara",
                parent_stem="vocals",
                child_stems=["lead_vocals", "backing_vocals"],
                active_take="takeA",
                takes=[t_voc],
                wiener=WienerParams(sharpness=1.2, debleed_gate=0.0, conserve_mix=True),
            )

        progress(86, "Analyzing rhythm grid", "Detecting BPM, beats & downbeat barlines...")
        drums_raw = load_stereo_44k(project_dir / "raw_passes" / "root_4s" / "takeA" / "drums.flac", n_samples)
        rhythm = detect_rhythm(orig, drums_raw)

    ts = now_iso()
    state = ProjectState(
        project_id=project_id,
        title=title,
        original_filename=original_filename,
        preset_id=preset["id"],
        created_at=ts,
        updated_at=ts,
        sample_rate=SR,
        duration_sec=round(n_samples / float(SR), 4),
        rhythm=rhythm,
        passes=passes_state,
    )

    progress(93, "Rendering waveforms & spectrograms", "Building multi-track DAW lane cache...")
    return rebuild_rendered_stems(project_dir, state)


def _resolve_parent_audio(project_dir: Path, state: ProjectState, parent_stem: str, orig: np.ndarray) -> np.ndarray:
    """Resolve the stereo audio array of `parent_stem` for downstream sub-split passes."""
    n_samples = orig.shape[1]
    if parent_stem == "original":
        return orig
    root_take = state.passes["root_4s"].active_take
    if parent_stem in ("accompaniment", "vocals", "drums", "bass"):
        return load_stereo_44k(project_dir / "raw_passes" / "root_4s" / root_take / f"{parent_stem}.flac", n_samples)
    if parent_stem == "other":
        rendered_other = project_dir / "rendered_stems" / "other.wav"
        if rendered_other.exists():
            return load_stereo_44k(rendered_other, n_samples)
        accomp_parent = load_stereo_44k(
            project_dir / "raw_passes" / "root_4s" / root_take / "accompaniment.flac", n_samples
        )
        accomp_pass = state.passes["accomp_6s"]
        accomp_raw = _load_raw_take(project_dir, accomp_pass, n_samples)
        sub = wiener_remask(accomp_parent, accomp_raw, accomp_pass.wiener, sink_stem=PASS_RESIDUAL_SINK["accomp_6s"])
        return sub["other"]
    raise ValueError(f"Cannot resolve parent stem '{parent_stem}'")


def run_alternate_take(
    project_dir: Path,
    pass_id: PassId,
    model_id: str,
    progress: ProgressFn,
) -> ProjectState:
    """Run an alternate AI model on `pass_id` into a new Take (e.g. Take B) and activate it."""
    state = ProjectState.load(project_dir)
    if pass_id not in state.passes:
        raise ValueError(f"Pass {pass_id} is not active in this project")

    pstate = state.passes[pass_id]
    # Reuse existing take if same model was already run
    existing = next((t for t in pstate.takes if t.model_id == model_id), None)
    if existing:
        state.push_undo(f"Switch {pass_id} to {existing.take_id}")
        pstate.active_take = existing.take_id
        return rebuild_rendered_stems(project_dir, state)

    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    take_id = f"take{letters[min(len(letters) - 1, len(pstate.takes))]}"

    orig = load_stereo_44k(project_dir / "original.flac")
    parent = _resolve_parent_audio(project_dir, state, pstate.parent_stem, orig)

    progress(20, f"Running {_model_label(pass_id, model_id)}", f"Creating {take_id} for {pass_id}...")
    tinfo = execute_neural_pass(project_dir, pass_id, model_id, take_id, parent, orig)

    state.push_undo(f"Create {take_id} ({tinfo.model_label})")
    pstate.takes.append(tinfo)
    pstate.active_take = take_id

    progress(85, "Updating stems & visuals", "Rendering new take...")
    return rebuild_rendered_stems(project_dir, state)


def run_on_demand_subsplit(
    project_dir: Path,
    stem_id: str,
    progress: ProgressFn,
    keep_stems: list[str] | None = None,
    pre_bleed_extracts: list | None = None,
    split_preset_id: str | None = None,
    expand_passes: list[str] | None = None,
    high_precision: bool = False,
) -> ProjectState:
    """Expand `full_mix`, `accompaniment`, `vocals`, or `other` on demand,
    optionally cleaning checked mixed-in bleed on the parent stem FIRST in one atomic Undo step.
    """
    state = ProjectState.load(project_dir)
    orig = load_stereo_44k(project_dir / "original.flac")
    n_samples = orig.shape[1]

    if stem_id == "full_mix":
        # Support either explicit expandable-tree `expand_passes` + `high_precision` OR legacy `split_preset_id`
        if expand_passes is not None:
            exp_set = set(expand_passes)
            passes_cfg: dict[str, str] = {
                "root_4s": "htdemucs_ft" if high_precision else "htdemucs",
            }
            if "accomp_6s" in exp_set or "other_2s" in exp_set:
                passes_cfg["accomp_6s"] = "htdemucs_6s"
            if "vocals_kara" in exp_set:
                passes_cfg["vocals_kara"] = "UVR_MDXNET_KARA_2.onnx"
            if "other_2s" in exp_set:
                passes_cfg["other_2s"] = "hpss_lead_pad"
            # Determine resulting leaf stem IDs for accurate undo label & keep_stems filtering
            leaf_ids: list[str] = []
            leaf_ids.extend(["lead_vocals", "backing_vocals"] if "vocals_kara" in passes_cfg else ["vocals"])
            leaf_ids.extend(["drums", "bass"])
            if "accomp_6s" in passes_cfg:
                leaf_ids.extend(["guitar", "piano"])
                leaf_ids.extend(["other_synths", "other_pads"] if "other_2s" in passes_cfg else ["other"])
            else:
                leaf_ids.append("accompaniment")
            n_selected = len([s for s in leaf_ids if keep_stems is None or s in keep_stems])
            prec_lbl = "High Precision" if high_precision else "Standard"
            state.push_undo(f"Split Full Mix into {n_selected} stems ({prec_lbl})")
            preset_tag = "custom_tree"
        else:
            preset = PRESET_BY_ID.get(split_preset_id or "quick_4s", PRESET_BY_ID["quick_4s"])
            if not preset.get("passes"):
                preset = PRESET_BY_ID["quick_4s"]
            passes_cfg = dict(preset["passes"])
            leaf_ids = []
            leaf_ids.extend(["lead_vocals", "backing_vocals"] if "vocals_kara" in passes_cfg else ["vocals"])
            leaf_ids.extend(["drums", "bass"])
            if "accomp_6s" in passes_cfg:
                leaf_ids.extend(["guitar", "piano", "other"])
            else:
                leaf_ids.append("accompaniment")
            state.push_undo(f"Split Full Mix ({preset['label']})")
            preset_tag = preset["id"]

        root_model = passes_cfg["root_4s"]
        progress(16, "Separating core stems", f"Running {_model_label('root_4s', root_model)}...")
        t_root = execute_neural_pass(project_dir, "root_4s", root_model, "takeA", orig, orig)
        state.passes["root_4s"] = PassState(
            pass_id="root_4s",
            parent_stem="original",
            child_stems=["vocals", "drums", "bass", "accompaniment"],
            active_take="takeA",
            takes=[t_root],
            wiener=WienerParams(sharpness=1.0, debleed_gate=0.0, conserve_mix=True),
            enabled=True,
        )

        parent_acc: np.ndarray | None = None
        if "accomp_6s" in passes_cfg:
            acc_model = passes_cfg["accomp_6s"]
            progress(42, "Sub-splitting accompaniment", "Separating Guitar, Piano/Keys & Other...")
            parent_acc = load_stereo_44k(project_dir / "raw_passes" / "root_4s" / "takeA" / "accompaniment.flac", n_samples)
            t_acc = execute_neural_pass(project_dir, "accomp_6s", acc_model, "takeA", parent_acc, orig)
            state.passes["accomp_6s"] = PassState(
                pass_id="accomp_6s",
                parent_stem="accompaniment",
                child_stems=["guitar", "piano", "other"],
                active_take="takeA",
                takes=[t_acc],
                wiener=WienerParams(sharpness=1.25, debleed_gate=0.0, conserve_mix=True),
                enabled=True,
            )

        if "other_2s" in passes_cfg and parent_acc is not None:
            other_model = passes_cfg["other_2s"]
            progress(58, "Splitting Other into Synths & Strings", "Separating Synth Lead/Plucks from Strings/Pads...")
            accomp_pass = state.passes["accomp_6s"]
            accomp_raw = _load_raw_take(project_dir, accomp_pass, n_samples)
            sub_acc = wiener_remask(parent_acc, accomp_raw, accomp_pass.wiener, sink_stem=PASS_RESIDUAL_SINK["accomp_6s"])
            parent_other = sub_acc["other"]
            t_other = execute_neural_pass(project_dir, "other_2s", other_model, "takeA", parent_other, orig)
            state.passes["other_2s"] = PassState(
                pass_id="other_2s",
                parent_stem="other",
                child_stems=["other_synths", "other_pads"],
                active_take="takeA",
                takes=[t_other],
                wiener=WienerParams(sharpness=1.35, debleed_gate=0.0, conserve_mix=True),
                enabled=True,
            )

        if "vocals_kara" in passes_cfg:
            voc_model = passes_cfg["vocals_kara"]
            progress(72, "Splitting vocals", "Isolating Lead Vocals from Backing Harmonies...")
            parent_voc = load_stereo_44k(project_dir / "raw_passes" / "root_4s" / "takeA" / "vocals.flac", n_samples)
            t_voc = execute_neural_pass(project_dir, "vocals_kara", voc_model, "takeA", parent_voc, orig)
            state.passes["vocals_kara"] = PassState(
                pass_id="vocals_kara",
                parent_stem="vocals",
                child_stems=["lead_vocals", "backing_vocals"],
                active_take="takeA",
                takes=[t_voc],
                wiener=WienerParams(sharpness=1.2, debleed_gate=0.0, conserve_mix=True),
                enabled=True,
            )

        progress(84, "Refining rhythm grid", "Locking BPM & barlines to isolated drums...")
        drums_raw = load_stereo_44k(project_dir / "raw_passes" / "root_4s" / "takeA" / "drums.flac", n_samples)
        state.rhythm = detect_rhythm(orig, drums_raw)
        state.preset_id = preset_tag

        if keep_stems is not None:
            keep_set = set(keep_stems)
            # Hide any resulting leaf stem that was unchecked in the tree
            for cid in leaf_ids:
                if cid not in keep_set and cid not in state.hidden_stems:
                    state.hidden_stems.append(cid)

        progress(92, "Rendering stems & visuals", "Building multi-track DAW lanes...")
        return rebuild_rendered_stems(project_dir, state)

    if stem_id == "accompaniment":
        pass_id: PassId = "accomp_6s"
        model_id = "htdemucs_6s"
        children = ["guitar", "piano", "other"]
        sharp = 1.25
    elif stem_id == "vocals":
        pass_id = "vocals_kara"
        model_id = "UVR_MDXNET_KARA_2.onnx"
        children = ["lead_vocals", "backing_vocals"]
        sharp = 1.2
    elif stem_id == "other":
        pass_id = "other_2s"
        model_id = "hpss_lead_pad"
        children = ["other_synths", "other_pads"]
        sharp = 1.35
    else:
        raise ValueError(f"Stem '{stem_id}' does not support sub-splitting")

    undo_lbl = f"Clean & sub-split {stem_id}" if pre_bleed_extracts else f"Sub-split {stem_id}"
    state.push_undo(undo_lbl)

    if pre_bleed_extracts:
        progress(12, f"Cleaning bleed on {stem_id}", "Removing selected bleed before sub-splitting...")
        state.bleed_extracts.extend(pre_bleed_extracts)

    if pass_id in state.passes and state.passes[pass_id].takes and not pre_bleed_extracts:
        state.passes[pass_id].enabled = True
    else:
        progress(22, f"Preparing {stem_id}", "Loading parent stem audio...")
        parent = _resolve_parent_audio(project_dir, state, stem_id, orig)
        # Apply pre-split bleed removals directly to the parent signal before splitting!
        parent_extracts = [ex for ex in state.bleed_extracts if ex.source_stem == stem_id]
        if parent_extracts:
            cleaned_map = apply_bleed_extract_patches({stem_id: parent}, parent_extracts)
            parent = cleaned_map[stem_id]
        progress(44, f"Sub-splitting {stem_id}", f"Running {_model_label(pass_id, model_id)}...")
        tinfo = execute_neural_pass(project_dir, pass_id, model_id, "takeA", parent, orig)
        progress(74, f"Caching {stem_id} sub-stems", "Applying Wiener mask & saving takes...")
        state.passes[pass_id] = PassState(
            pass_id=pass_id,
            parent_stem=stem_id,
            child_stems=children,
            active_take="takeA",
            takes=[tinfo],
            wiener=WienerParams(sharpness=sharp, debleed_gate=0.0, conserve_mix=True),
            enabled=True,
        )

    # If user unchecked certain child stems in the pre-split confirmation dialog, hide them cleanly
    if keep_stems is not None:
        keep_set = set(keep_stems)
        for cid in children:
            if cid not in keep_set and cid not in state.hidden_stems:
                state.hidden_stems.append(cid)
            elif cid in keep_set and cid in state.hidden_stems:
                state.hidden_stems = [s for s in state.hidden_stems if s != cid]

    progress(88, "Rendering expanded stems", "Updating waveform & spectrogram lanes...")
    return rebuild_rendered_stems(project_dir, state)
