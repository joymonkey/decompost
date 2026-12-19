"""DAW Stem Pack (.zip) exporter, custom stereo sub-mix renderer, and Finalized Manifest writer."""
from __future__ import annotations

import io
import math
import re
import zipfile
from pathlib import Path

import numpy as np
import soundfile as sf

from ..config import SR
from ..models.project import FinalizedManifest, FinalizedStemEntry, ProjectState
from .rhythm import compute_bar_grid
from .separator import load_stereo_44k, now_iso, write_flac


def _safe_slug(text: str) -> str:
    s = re.sub(r"[^A-Za-z0-9._-]+", "_", text.strip())
    return s.strip("_") or "track"


def build_stem_pack_zip(project_dir: Path, state: ProjectState, fmt: str = "wav") -> bytes:
    """Package all active stems into an aligned DAW-ready .zip archive (24-bit WAV or FLAC)."""
    ext = "flac" if fmt.lower() == "flac" else "wav"
    sf_fmt = "FLAC" if ext == "flac" else "WAV"
    bpm_tag = f"{int(round(state.rhythm.effective_bpm))}bpm"
    slug = _safe_slug(state.title)

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for idx, track in enumerate(state.active_stems, start=1):
            wav_path = project_dir / "rendered_stems" / f"{track.id}.wav"
            if not wav_path.exists():
                continue
            stereo = load_stereo_44k(wav_path)
            item_buf = io.BytesIO()
            sf.write(item_buf, np.clip(stereo.T, -1.0, 0.999969), SR, format=sf_fmt, subtype="PCM_24")
            fname = f"{idx:02d}_{_safe_slug(track.label)}_{bpm_tag}.{ext}"
            zf.writestr(f"{slug}_stems/{fname}", item_buf.getvalue())

    return buf.getvalue()


def render_custom_submix_wav(
    project_dir: Path,
    state: ProjectState,
    gains: dict[str, float],
    pans: dict[str, float] | None = None,
) -> bytes:
    """Render a stereo WAV sub-mix applying per-stem linear gain and constant-power stereo pan (-1..+1)."""
    pans = pans or {}
    mix: np.ndarray | None = None

    for track in state.active_stems:
        g = float(gains.get(track.id, 1.0))
        if g <= 1e-4:
            continue
        wav_path = project_dir / "rendered_stems" / f"{track.id}.wav"
        if not wav_path.exists():
            continue
        stereo = load_stereo_44k(wav_path)
        pan = float(np.clip(pans.get(track.id, 0.0), -1.0, 1.0))
        angle = (pan + 1.0) * (math.pi / 4.0)  # [0 .. pi/2]
        l_gain = g * math.cos(angle) * math.sqrt(2.0) * 0.7071
        r_gain = g * math.sin(angle) * math.sqrt(2.0) * 0.7071
        # At pan=0: angle=pi/4 -> cos=sin=0.7071 -> l_gain = r_gain = g
        panned = np.vstack([stereo[0] * l_gain, stereo[1] * r_gain])
        if mix is None:
            mix = panned
        else:
            n = min(mix.shape[1], panned.shape[1])
            mix[:, :n] += panned[:, :n]

    if mix is None:
        raise ValueError("All stems are muted — enable at least one stem to export a sub-mix.")

    peak = float(np.max(np.abs(mix)))
    if peak > 0.99:
        mix = mix * (0.98 / peak)

    out = io.BytesIO()
    sf.write(out, mix.T, SR, format="WAV", subtype="PCM_24")
    return out.getvalue()


def finalize_project_stems(project_dir: Path, state: ProjectState) -> FinalizedManifest:
    """Write lossless finalized FLAC stems and `finalized/manifest.json` for downstream modules."""
    fin_dir = project_dir / "finalized"
    fin_dir.mkdir(parents=True, exist_ok=True)
    for old_f in fin_dir.glob("*.flac"):
        old_f.unlink(missing_ok=True)

    entries: list[FinalizedStemEntry] = []
    for track in state.active_stems:
        src = project_dir / "rendered_stems" / f"{track.id}.wav"
        if not src.exists():
            continue
        stereo = load_stereo_44k(src)
        fname = f"{track.id}.flac"
        write_flac(fin_dir / fname, stereo)
        entries.append(
            FinalizedStemEntry(
                id=track.id,
                label=track.label,
                role=track.role,
                path=fname,
                rms_db=track.rms_db,
            )
        )

    grid = compute_bar_grid(state.rhythm, state.duration_sec)
    ts = now_iso()
    manifest = FinalizedManifest(
        project_id=state.project_id,
        title=state.title,
        finalized_at=ts,
        sample_rate=state.sample_rate,
        duration_sec=state.duration_sec,
        rhythm={
            "bpm": grid["effective_bpm"],
            "time_signature": state.rhythm.time_signature,
            "beat_times_sec": grid["beats"],
            "bar_times_sec": grid["bars"],
        },
        stems=entries,
    )
    (fin_dir / "manifest.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")

    state.finalized_at = ts
    state.save(project_dir)
    return manifest
