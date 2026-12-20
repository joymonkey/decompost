"""Multi-pass neural stem separator, raw pass cache, and deterministic stem tree renderer."""
from __future__ import annotations

import inspect
import logging
import os
import re
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import librosa
import numpy as np
import soundfile as sf

from ..config import (
    DEREVERB_MODELS,
    MODEL_DOWNLOAD_FILES,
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
    CustomStemDef,
    DereverbPatch,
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
    if pass_id == "dereverb":
        for m in DEREVERB_MODELS:
            if m["id"] == model_id:
                return m["label"]
        return model_id
    for m in PASS_MODELS.get(pass_id, []):
        if m["id"] == model_id:
            return m["label"]
    return model_id


def _ensure_model_files(filenames: list[str], models_dir: Path | None = None) -> None:
    """Download required model/config files into `models_dir` using reliable mirrors."""
    if not filenames:
        return
    target_dir = models_dir or MODELS_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    for fn in filenames:
        dest = target_dir / fn
        if dest.exists() and dest.stat().st_size > 100:
            continue
        urls = [
            f"https://github.com/nomadkaraoke/python-audio-separator/releases/download/model-configs/{fn}",
            f"https://github.com/TRvlvr/model_repo/releases/download/all_public_uvr_models/{fn}",
        ]
        if fn == "BS-Roformer-SW.ckpt":
            urls.append(
                "https://huggingface.co/lainlives/audio-separator-models-old/resolve/main/BS-Roformer-SW.ckpt"
            )
        tmp = target_dir / f"{fn}.tmp"
        last_err: Exception | None = None
        for url in urls:
            try:
                log.info("Downloading model asset %s from %s ...", fn, url)
                req = urllib.request.Request(url, headers={"User-Agent": "decompost"})
                with urllib.request.urlopen(req, timeout=180) as resp, open(tmp, "wb") as out:
                    while True:
                        chunk = resp.read(1024 * 1024)
                        if not chunk:
                            break
                        out.write(chunk)
                if tmp.stat().st_size > 100:
                    tmp.replace(dest)
                    last_err = None
                    break
            except Exception as exc:
                last_err = exc
                tmp.unlink(missing_ok=True)
        if last_err is not None or not dest.exists():
            raise RuntimeError(f"Failed to download model file '{fn}': {last_err}")


def _infer_roformer_chunked(
    model,
    audio: np.ndarray,
    chunk_size: int = 588800,
    num_overlap: int = 2,
    device: str = "cpu",
) -> np.ndarray:
    """Run overlap-add chunked inference on a multi-stem RoFormer model.

    Input `audio`: (2, N) float32. Returns `(S, 2, N)` float32 matching exact input length `N`.
    """
    import torch

    n_channels, n_samples = audio.shape
    if n_samples == 0:
        num_stems = int(getattr(model, "num_stems", 6))
        return np.zeros((num_stems, n_channels, 0), dtype=np.float32)

    chunk_size = max(512, int(chunk_size))
    step = max(512, chunk_size // max(1, int(num_overlap)))

    # Smooth trapezoid fade window clamped above zero so edges never divide by zero
    win = np.ones(chunk_size, dtype=np.float32)
    fade = max(1, chunk_size // 10)
    ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
    win[:fade] = ramp
    win[-fade:] = ramp[::-1]
    win = np.maximum(win, 1e-4)

    if n_samples <= chunk_size:
        starts = [0]
    else:
        starts = list(range(0, n_samples - chunk_size + 1, step))
        if starts[-1] + chunk_size < n_samples:
            starts.append(n_samples - chunk_size)

    out_acc: np.ndarray | None = None
    weight_acc = np.zeros(n_samples, dtype=np.float32)

    model.eval()
    with torch.no_grad():
        for start in starts:
            end = min(n_samples, start + chunk_size)
            valid = end - start
            chunk = audio[:, start:end]
            if valid < chunk_size:
                chunk = np.pad(chunk, ((0, 0), (0, chunk_size - valid)))
            x = torch.from_numpy(chunk[None]).to(device)
            if device == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    pred = model(x)
            else:
                pred = model(x)
            pred_np = pred[0].float().cpu().numpy()  # (S, 2, T_out)
            if pred_np.ndim == 2:
                pred_np = pred_np[None]
            t_out = pred_np.shape[-1]
            copy_len = min(valid, t_out)

            if out_acc is None:
                out_acc = np.zeros((pred_np.shape[0], pred_np.shape[1], n_samples), dtype=np.float32)

            w = win[:copy_len]
            out_acc[:, :, start:start + copy_len] += pred_np[:, :, :copy_len] * w[None, None, :]
            weight_acc[start:start + copy_len] += w

    assert out_acc is not None
    out_acc /= np.maximum(weight_acc[None, None, :], 1e-8)
    return out_acc.astype(np.float32)


def _run_bs_roformer_sw_raw(audio: np.ndarray) -> dict[str, np.ndarray]:
    """Run 6-stem BS-RoFormer-SW directly via PyTorch using audio-separator's BSRoformer class."""
    import torch
    import yaml
    from audio_separator.separator.uvr_lib_v5.roformer.bs_roformer import BSRoformer

    _ensure_model_files(MODEL_DOWNLOAD_FILES["BS-Roformer-SW.ckpt"], MODELS_DIR)
    ckpt_path = MODELS_DIR / "BS-Roformer-SW.ckpt"
    yaml_path = MODELS_DIR / "BS-Roformer-SW.yaml"

    with open(yaml_path, encoding="utf-8") as f:
        cfg = yaml.load(f, Loader=yaml.FullLoader)

    valid_params = set(inspect.signature(BSRoformer.__init__).parameters.keys()) - {"self"}
    model_kwargs = {k: v for k, v in cfg["model"].items() if k in valid_params}
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_kwargs["flash_attn"] = bool(model_kwargs.get("flash_attn", True) and torch.cuda.is_available())

    log.info("Running BS-RoFormer SW (6-stem) on %s ...", device)
    model = BSRoformer(**model_kwargs)
    state = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    cleaned_sd = {
        (k[7:] if k.startswith("module.") else k): v
        for k, v in state.items()
    }
    model.load_state_dict(cleaned_sd, strict=True)
    model.to(device)
    model.eval()

    chunk_size = int(cfg.get("audio", {}).get("chunk_size", 588800))
    num_overlap = int(cfg.get("inference", {}).get("num_overlap", 2))
    instruments: list[str] = list(
        cfg.get("training", {}).get("instruments", ["bass", "drums", "other", "vocals", "guitar", "piano"])
    )

    try:
        out_arr = _infer_roformer_chunked(model, audio, chunk_size=chunk_size, num_overlap=num_overlap, device=device)
    finally:
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return {name: out_arr[i].astype(np.float32) for i, name in enumerate(instruments)}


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


def _run_audio_separator_2stem(
    audio: np.ndarray,
    model_id: str,
    scratch_dir: Path,
    primary_tokens: tuple[str, ...],
    secondary_tokens: tuple[str, ...],
) -> tuple[np.ndarray, np.ndarray]:
    """Generic 2-stem runner via audio-separator with reliable mirror prefetch and case-insensitive matching."""
    from audio_separator.separator import Separator

    _ensure_model_files(MODEL_DOWNLOAD_FILES.get(model_id, []), MODELS_DIR)
    scratch_dir.mkdir(parents=True, exist_ok=True)
    in_wav = scratch_dir / "_sep_in.wav"
    write_wav(in_wav, audio)
    n_samples = audio.shape[1]

    sep = Separator(
        log_level=logging.WARNING,
        model_file_dir=str(MODELS_DIR),
        output_dir=str(scratch_dir),
        output_format="WAV",
    )
    sep.load_model(model_id)
    outs = sep.separate(str(in_wav))

    primary_f: Path | None = None
    secondary_f: Path | None = None
    out_paths = [Path(fn) if os.path.isabs(fn) else (scratch_dir / fn) for fn in outs]

    for full in out_paths:
        low = full.name.lower()
        if primary_f is None and any(tok in low for tok in primary_tokens):
            primary_f = full
        elif secondary_f is None and any(tok in low for tok in secondary_tokens):
            secondary_f = full

    if len(out_paths) == 2:
        if primary_f is not None and secondary_f is None:
            secondary_f = next(p for p in out_paths if p != primary_f)
        elif secondary_f is not None and primary_f is None:
            primary_f = next(p for p in out_paths if p != secondary_f)

    try:
        in_wav.unlink(missing_ok=True)
    except OSError:
        pass

    if not primary_f or not secondary_f:
        for f in out_paths:
            try:
                f.unlink(missing_ok=True)
            except OSError:
                pass
        return audio.copy(), np.zeros_like(audio)

    primary_arr = load_stereo_44k(primary_f, n_samples)
    secondary_arr = load_stereo_44k(secondary_f, n_samples)
    for f in out_paths:
        try:
            f.unlink(missing_ok=True)
        except OSError:
            pass
    return primary_arr, secondary_arr


def _run_uvr_vocals_raw(vocals_audio: np.ndarray, model_id: str, scratch_dir: Path) -> dict[str, np.ndarray]:
    lead, back = _run_audio_separator_2stem(
        vocals_audio,
        model_id,
        scratch_dir,
        primary_tokens=("(vocals)",),
        secondary_tokens=("(instrumental)",),
    )
    return {"lead_vocals": lead, "backing_vocals": back}


def _run_uvr_winds_raw(other_audio: np.ndarray, model_id: str, scratch_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    winds, rem = _run_audio_separator_2stem(
        other_audio,
        model_id,
        scratch_dir,
        primary_tokens=("(woodwinds)", "(wind)"),
        secondary_tokens=("(no woodwinds)", "(no wind)", "(instrumental)"),
    )
    return winds, rem


def _run_dereverb_raw(stem_audio: np.ndarray, model_id: str, scratch_dir: Path) -> dict[str, np.ndarray]:
    dry, reverb = _run_audio_separator_2stem(
        stem_audio,
        model_id,
        scratch_dir,
        primary_tokens=("(dry)", "(no reverb)", "(noreverb)", "(no echo)"),
        secondary_tokens=("(no dry)", "(reverb)", "(echo)"),
    )
    return {"dry": dry, "reverb": reverb}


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
    child_stems: list[str] | None = None,
) -> TakeInfo:
    """Execute one neural separation pass and cache its raw unmasked outputs under raw_passes/."""
    raw_dir = project_dir / "raw_passes" / pass_id / take_id
    raw_dir.mkdir(parents=True, exist_ok=True)

    if MODEL_RUNNER_OVERRIDE is not None:
        estimates = MODEL_RUNNER_OVERRIDE(pass_id, model_id, parent_audio)
        if pass_id == "other_2s" and child_stems and len(child_stems) == 2:
            c0, c1 = child_stems[0], child_stems[1]
            if c0 not in estimates and "other_synths" in estimates:
                estimates = {c0: estimates["other_synths"], c1: estimates.get("other_pads", np.zeros_like(parent_audio))}
    elif pass_id == "root_4s":
        if model_id == "BS-Roformer-SW.ckpt":
            res = _run_bs_roformer_sw_raw(original_audio)
            estimates = {
                "vocals": res["vocals"],
                "drums": res["drums"],
                "bass": res["bass"],
                "accompaniment": (res["guitar"] + res["piano"] + res["other"]).astype(np.float32),
            }
        else:
            res = _run_demucs_raw(model_id, original_audio)
            estimates = {
                "vocals": res["vocals"],
                "drums": res["drums"],
                "bass": res["bass"],
                "accompaniment": res["other"],
            }
    elif pass_id == "accomp_6s":
        if model_id == "BS-Roformer-SW.ckpt":
            res = _run_bs_roformer_sw_raw(original_audio)
        else:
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
        if child_stems and len(child_stems) == 2:
            c0, c1 = child_stems[0], child_stems[1]
        elif model_id == "17_HP-Wind_Inst-UVR.pth":
            c0, c1 = "other_winds", "other_pads"
        else:
            c0, c1 = "other_synths", "other_pads"

        if model_id == "17_HP-Wind_Inst-UVR.pth":
            winds, rem = _run_uvr_winds_raw(parent_audio, model_id, raw_dir)
            estimates = {c0: winds, c1: rem}
        else:
            raw_other = _run_other_2s_raw(parent_audio, model_id)
            estimates = {c0: raw_other["other_synths"], c1: raw_other["other_pads"]}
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


def resolve_stem_meta(state: ProjectState, stem_id: str) -> dict:
    """Resolve effective display metadata (label, role, color, order) for built-in or custom stems."""
    custom_def = (state.custom_stems or {}).get(stem_id)
    if custom_def is not None:
        meta = {
            "label": custom_def.label,
            "role": custom_def.role,
            "color": custom_def.color,
            "order": custom_def.order,
        }
    else:
        base = STEM_META.get(stem_id)
        if base is not None:
            meta = dict(base)
        else:
            meta = {"label": stem_id.title(), "role": stem_id, "color": "#38bdf8", "order": 99}
    override_lbl = (state.stem_labels or {}).get(stem_id)
    if override_lbl:
        meta["label"] = override_lbl
    return meta


def _apply_dereverb_patches(
    project_dir: Path,
    stems: dict[str, np.ndarray],
    patches: list[DereverbPatch],
    n_samples: int,
) -> dict[str, np.ndarray]:
    """Project cached dry/reverb splits onto live stems non-destructively."""
    out = {k: v.copy() for k, v in stems.items()}
    if not patches:
        return out
    for dp in patches:
        if dp.source_stem not in out:
            continue
        cache_dir = project_dir / "raw_passes" / "dereverb" / dp.cache_key
        dry_fp = cache_dir / "dry.flac"
        rev_fp = cache_dir / "reverb.flac"
        if not dry_fp.exists() or not rev_fp.exists():
            continue
        dry = load_stereo_44k(dry_fp, n_samples)
        rev = load_stereo_44k(rev_fp, n_samples)
        proj = wiener_remask(
            out[dp.source_stem],
            {"dry": dry, "reverb": rev},
            WienerParams(sharpness=1.2, debleed_gate=0.0, conserve_mix=True),
            sink_stem="reverb",
        )
        strength = float(np.clip(dp.strength, 0.0, 1.0))
        extracted = strength * proj["reverb"]
        out[dp.source_stem] = out[dp.source_stem] - extracted
        dest = dp.destination_stem
        if dest and dest != dp.source_stem and dest in out:
            out[dest] = out[dest] + extracted
    return out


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
    applied_dereverb_ids: set[str] = set()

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

        stage_drs = [
            dp for dp in (state.dereverbs or [])
            if dp.id not in applied_dereverb_ids and dp.source_stem == target_parent and target_parent in tree_audio
        ]
        if stage_drs:
            updated = _apply_dereverb_patches(project_dir, tree_audio, stage_drs, n_samples)
            tree_audio.clear()
            tree_audio.update(updated)
            for dp in stage_drs:
                applied_dereverb_ids.add(dp.id)

    # 2. Topological pass expansion loop (supports arbitrary recursive depth)
    applied_passes: set[str] = {"root_4s", "raw_import"}
    while True:
        progressed = False
        for pstate in list(state.passes.values()):
            if not pstate.enabled or pstate.pass_id in applied_passes:
                continue
            if pstate.parent_stem not in tree_audio:
                continue
            _run_stage_extracts(pstate.parent_stem)
            parent_audio = tree_audio.pop(pstate.parent_stem)
            stem_pass_map.pop(pstate.parent_stem, None)
            raw_take = _load_raw_take(project_dir, pstate, n_samples)
            sink = PASS_RESIDUAL_SINK.get(
                pstate.pass_id, pstate.child_stems[-1] if pstate.child_stems else None
            )
            sub_audio = wiener_remask(parent_audio, raw_take, pstate.wiener, sink_stem=sink)
            tree_audio.update(sub_audio)
            for k in sub_audio:
                stem_pass_map[k] = pstate.pass_id
            applied_passes.add(pstate.pass_id)
            progressed = True
        if not progressed:
            break

    # Initialize user-created custom stem lanes before applying region patches
    for cid in (state.custom_stems or {}):
        if cid not in tree_audio:
            tree_audio[cid] = np.zeros((2, n_samples), dtype=np.float32)
            stem_pass_map[cid] = "custom"

    accomp_pass = state.passes.get("accomp_6s")
    voc_pass = state.passes.get("vocals_kara")
    other_pass = state.passes.get("other_2s")

    # 4. Apply non-destructive Region Reassignment, Guided Stem Rescue, remaining leaf Bleed Extractions & De-Reverb
    patched_audio = apply_region_patches(tree_audio, state.patches)
    patched_audio = apply_rescue_patches(patched_audio, state.rescues)
    leaf_extracts = [ex for ex in state.bleed_extracts if ex.id not in applied_extract_ids]
    patched_audio = apply_bleed_extract_patches(patched_audio, leaf_extracts)
    leaf_dereverbs = [dp for dp in (state.dereverbs or []) if dp.id not in applied_dereverb_ids]
    patched_audio = _apply_dereverb_patches(project_dir, patched_audio, leaf_dereverbs, n_samples)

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
        meta = resolve_stem_meta(state, from_id)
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
            meta = resolve_stem_meta(state, sid)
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
    force_keep.update((state.custom_stems or {}).keys())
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
    for dp in (state.dereverbs or []):
        force_keep.add(dp.source_stem)
        if dp.destination_stem:
            force_keep.add(dp.destination_stem)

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
            meta = resolve_stem_meta(state, sid)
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

    state.suppressed_stems = sorted(suppressed, key=lambda s: resolve_stem_meta(state, s.id).get("order", 99))

    # 5. Write active WAV stems, compute RMS/Peak dB + Waveform/Spectrogram cache
    rendered_dir = project_dir / "rendered_stems"
    rendered_dir.mkdir(parents=True, exist_ok=True)
    # Remove stale WAVs from collapsed or pruned stems
    for old_wav in rendered_dir.glob("*.wav"):
        if old_wav.stem not in patched_audio and old_wav.stem != "residual":
            old_wav.unlink(missing_ok=True)

    ordered_ids = sorted(patched_audio.keys(), key=lambda s: resolve_stem_meta(state, s).get("order", 99))
    visuals: dict[str, dict] = {"original": compute_lane_visual(orig)}

    sum_stems = np.zeros_like(orig)
    tracks: list[StemTrack] = []
    for sid in ordered_ids:
        arr = patched_audio[sid]
        sum_stems += arr
        write_wav(rendered_dir / f"{sid}.wav", arr)
        rms_db, peak_db = compute_audio_metrics(arr)
        visuals[sid] = compute_lane_visual(arr)
        meta = resolve_stem_meta(state, sid)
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
    tinfo = execute_neural_pass(
        project_dir, pass_id, model_id, take_id, parent, orig, child_stems=pstate.child_stems
    )

    state.push_undo(f"Create {take_id} ({tinfo.model_label})")
    pstate.takes.append(tinfo)
    pstate.active_take = take_id

    progress(85, "Updating stems & visuals", "Rendering new take...")
    return rebuild_rendered_stems(project_dir, state)


def run_dereverb_stem(
    project_dir: Path,
    stem_id: str,
    model_id: str,
    destination_stem: str | None,
    strength: float,
    progress: ProgressFn,
) -> ProjectState:
    """Run non-destructive neural De-Reverb / De-Echo on any active stem and cache raw dry/reverb."""
    import uuid

    state = ProjectState.load(project_dir)
    active_ids = {t.id for t in state.active_stems}
    if stem_id not in active_ids:
        raise ValueError(f"Active stem '{stem_id}' not found")

    wp = project_dir / "rendered_stems" / f"{stem_id}.wav"
    if not wp.exists():
        raise ValueError(f"Rendered audio missing for '{stem_id}'")

    src_audio = load_stereo_44k(wp)
    safe_model = re.sub(r"[^A-Za-z0-9._-]+", "_", model_id)
    cache_key = f"{stem_id}__{safe_model}"
    cache_dir = project_dir / "raw_passes" / "dereverb" / cache_key
    dry_fp = cache_dir / "dry.flac"
    rev_fp = cache_dir / "reverb.flac"

    if not dry_fp.exists() or not rev_fp.exists():
        cache_dir.mkdir(parents=True, exist_ok=True)
        progress(25, f"Running {_model_label('dereverb', model_id)}", f"Separating dry signal & reverb/echo on {stem_id}...")
        if MODEL_RUNNER_OVERRIDE is not None:
            res = MODEL_RUNNER_OVERRIDE("dereverb", model_id, src_audio)
        else:
            res = _run_dereverb_raw(src_audio, model_id, cache_dir)
        write_flac(dry_fp, res["dry"])
        write_flac(rev_fp, res["reverb"])
    else:
        progress(55, "Using cached de-reverb pass", f"Reapplying {_model_label('dereverb', model_id)}...")

    dest = destination_stem if (destination_stem in active_ids and destination_stem != stem_id) else None
    src_lbl = STEM_META.get(stem_id, {}).get("label", stem_id)
    dest_lbl = STEM_META.get(dest, {}).get("label", dest) if dest else "Removed"
    state.push_undo(f"De-Reverb / De-Echo {src_lbl}")
    state.dereverbs.append(
        DereverbPatch(
            id=uuid.uuid4().hex[:10],
            source_stem=stem_id,
            model_id=model_id,
            cache_key=cache_key,
            destination_stem=dest,
            strength=round(float(np.clip(strength, 0.0, 1.0)), 2),
            label=f"De-Reverb {src_lbl} -> {dest_lbl} ({_model_label('dereverb', model_id).split('(')[0].strip()})",
        )
    )
    progress(85, "Rendering cleaned stems", "Updating waveforms & spectrograms...")
    return rebuild_rendered_stems(project_dir, state)


def run_query_extract_stem(
    project_dir: Path,
    source_stem: str,
    query_stem: str,
    query_start_sec: float,
    query_end_sec: float,
    label: str,
    role: str,
    color: str,
    progress: ProgressFn,
) -> ProjectState:
    """Extract a queried instrument across `source_stem` using Banquet (PaSST + Bandit)."""
    import uuid

    state = ProjectState.load(project_dir)
    active_ids = {t.id for t in state.active_stems}
    if source_stem not in active_ids:
        raise ValueError(f"Source stem '{source_stem}' is not active")
    if query_stem not in active_ids:
        raise ValueError(f"Query stem '{query_stem}' is not active")

    clean_label = label.strip()
    if not clean_label:
        raise ValueError("Extracted stem label cannot be empty")

    src_wav = project_dir / "rendered_stems" / f"{source_stem}.wav"
    qry_wav = project_dir / "rendered_stems" / f"{query_stem}.wav"
    if not src_wav.exists():
        raise ValueError(f"Rendered audio missing for '{source_stem}'")
    if not qry_wav.exists():
        raise ValueError(f"Rendered audio missing for '{query_stem}'")

    progress(10, "Preparing audio query", f"Loading {source_stem} & reference clip...")
    source_audio = load_stereo_44k(src_wav)
    query_full = load_stereo_44k(qry_wav)
    n_q = query_full.shape[1]
    s0 = max(0, min(n_q, int(round(query_start_sec * SR))))
    s1 = max(s0 + 1, min(n_q, int(round(query_end_sec * SR))))
    query_slice = query_full[:, s0:s1]

    slug = re.sub(r"[^a-z0-9]+", "_", clean_label.lower()).strip("_")[:18] or "stem"
    new_id = f"custom_{slug}_{uuid.uuid4().hex[:4]}"
    pass_id = f"query_{new_id}"
    raw_dir = project_dir / "raw_passes" / pass_id / "takeA"

    progress(12, "Running Banquet AI Query Separator", f"Extracting '{clean_label}' from {source_stem}...")
    anchor_range = (s0, s1) if query_stem == source_stem else None
    if MODEL_RUNNER_OVERRIDE is not None:
        res = MODEL_RUNNER_OVERRIDE("query_extract", "banquet_ev-pre-aug.ckpt", source_audio)
        extracted = res["extracted"].astype(np.float32)
        if anchor_range is not None:
            from .banquet import anchor_reference_slice

            extracted = anchor_reference_slice(extracted, source_audio, s0, s1)
            remainder = (source_audio - extracted).astype(np.float32)
        else:
            remainder = res["remainder"].astype(np.float32)
    else:
        from .banquet import run_banquet_query_separation

        res = run_banquet_query_separation(
            source_audio, query_slice, MODELS_DIR, progress=progress, anchor_range=anchor_range
        )
        extracted = res["extracted"].astype(np.float32)
        remainder = res["remainder"].astype(np.float32)

    raw_dir.mkdir(parents=True, exist_ok=True)
    write_flac(raw_dir / f"{new_id}.flac", extracted)
    write_flac(raw_dir / f"{source_stem}.flac", remainder)

    src_lbl = resolve_stem_meta(state, source_stem)["label"]
    state.push_undo(f"AI Extract '{clean_label}' from {src_lbl} (Banquet)")
    state.custom_stems[new_id] = CustomStemDef(
        id=new_id,
        label=clean_label,
        role=role or "custom",
        color=color or "#2dd4bf",
        order=60 + len(state.custom_stems),
        created_from=source_stem,
    )
    state.passes[pass_id] = PassState(
        pass_id=pass_id,
        parent_stem=source_stem,
        child_stems=[new_id, source_stem],
        active_take="takeA",
        takes=[
            TakeInfo(
                take_id="takeA",
                model_id="banquet_ev-pre-aug.ckpt",
                model_label="Banquet Query Separator (PaSST + Bandit)",
                created_at=now_iso(),
            )
        ],
        wiener=WienerParams(sharpness=1.15, debleed_gate=0.0, conserve_mix=True),
        enabled=True,
    )

    progress(85, "Rendering extracted stem", "Updating waveforms & spectrograms...")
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
    model_id: str | None = None,
    pass_models: dict[str, str] | None = None,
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
                passes_cfg["accomp_6s"] = "BS-Roformer-SW.ckpt" if high_precision else "htdemucs_6s"
            if "vocals_kara" in exp_set:
                passes_cfg["vocals_kara"] = (
                    "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt"
                    if high_precision
                    else "UVR_MDXNET_KARA_2.onnx"
                )
            if "other_2s" in exp_set:
                passes_cfg["other_2s"] = "hpss_lead_pad"
            for pid, mid in (pass_models or {}).items():
                if pid in passes_cfg and mid:
                    passes_cfg[pid] = mid
            other_children = (
                ["other_winds", "other_pads"]
                if passes_cfg.get("other_2s") == "17_HP-Wind_Inst-UVR.pth"
                else ["other_synths", "other_pads"]
            )
            # Determine resulting leaf stem IDs for accurate undo label & keep_stems filtering
            leaf_ids: list[str] = []
            leaf_ids.extend(["lead_vocals", "backing_vocals"] if "vocals_kara" in passes_cfg else ["vocals"])
            leaf_ids.extend(["drums", "bass"])
            if "accomp_6s" in passes_cfg:
                leaf_ids.extend(["guitar", "piano"])
                leaf_ids.extend(other_children if "other_2s" in passes_cfg else ["other"])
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
            other_children = (
                ["other_winds", "other_pads"]
                if other_model == "17_HP-Wind_Inst-UVR.pth"
                else ["other_synths", "other_pads"]
            )
            other_detail = (
                "Separating Winds/Brass/Flute from Synths/Pads/FX..."
                if other_model == "17_HP-Wind_Inst-UVR.pth"
                else "Separating Synth Lead/Plucks from Strings/Pads..."
            )
            progress(58, "Splitting Other sub-stems", other_detail)
            accomp_pass = state.passes["accomp_6s"]
            accomp_raw = _load_raw_take(project_dir, accomp_pass, n_samples)
            sub_acc = wiener_remask(parent_acc, accomp_raw, accomp_pass.wiener, sink_stem=PASS_RESIDUAL_SINK["accomp_6s"])
            parent_other = sub_acc["other"]
            t_other = execute_neural_pass(
                project_dir, "other_2s", other_model, "takeA", parent_other, orig, child_stems=other_children
            )
            state.passes["other_2s"] = PassState(
                pass_id="other_2s",
                parent_stem="other",
                child_stems=other_children,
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
        selected_model = model_id or "htdemucs_6s"
        children = ["guitar", "piano", "other"]
        sharp = 1.25
    elif stem_id == "vocals":
        pass_id = "vocals_kara"
        selected_model = model_id or "UVR_MDXNET_KARA_2.onnx"
        children = ["lead_vocals", "backing_vocals"]
        sharp = 1.2
    elif stem_id == "other":
        pass_id = "other_2s"
        selected_model = model_id or "hpss_lead_pad"
        children = ["other_winds", "other_pads"] if selected_model == "17_HP-Wind_Inst-UVR.pth" else ["other_synths", "other_pads"]
        sharp = 1.35
    else:
        raise ValueError(f"Stem '{stem_id}' does not support sub-splitting")

    undo_lbl = f"Clean & sub-split {stem_id}" if pre_bleed_extracts else f"Sub-split {stem_id}"
    state.push_undo(undo_lbl)

    if pre_bleed_extracts:
        progress(12, f"Cleaning bleed on {stem_id}", "Removing selected bleed before sub-splitting...")
        state.bleed_extracts.extend(pre_bleed_extracts)

    existing_pass = state.passes.get(pass_id)
    matching_take = (
        next((t for t in existing_pass.takes if t.model_id == selected_model), None)
        if existing_pass
        else None
    )
    if existing_pass and matching_take and not pre_bleed_extracts and existing_pass.child_stems == children:
        existing_pass.active_take = matching_take.take_id
        existing_pass.enabled = True
    else:
        progress(22, f"Preparing {stem_id}", "Loading parent stem audio...")
        parent = _resolve_parent_audio(project_dir, state, stem_id, orig)
        # Apply pre-split bleed removals directly to the parent signal before splitting!
        parent_extracts = [ex for ex in state.bleed_extracts if ex.source_stem == stem_id]
        if parent_extracts:
            cleaned_map = apply_bleed_extract_patches({stem_id: parent}, parent_extracts)
            parent = cleaned_map[stem_id]
        parent_dereverbs = [dp for dp in (state.dereverbs or []) if dp.source_stem == stem_id]
        if parent_dereverbs:
            cleaned_dr = _apply_dereverb_patches(project_dir, {stem_id: parent}, parent_dereverbs, n_samples)
            parent = cleaned_dr[stem_id]
        progress(44, f"Sub-splitting {stem_id}", f"Running {_model_label(pass_id, selected_model)}...")
        tinfo = execute_neural_pass(
            project_dir, pass_id, selected_model, "takeA", parent, orig, child_stems=children
        )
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
