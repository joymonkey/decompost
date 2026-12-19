"""Drum hit detection, Drum TAB grid & 5-line percussion staff data model."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import librosa
import numpy as np
import soundfile as sf
from scipy.signal import find_peaks

from ...config import SR
from ...models.project import FinalizedManifest, FinalizedStemEntry
from ...models.score import DrumHitEvent, DrumKitMode, DrumPiece, DrumSensitivity
from .grid import BAR, ScoreGrid

# Top-to-bottom order matching both 5-line Percussion Staff and Drum TAB grid
DRUM_KIT_ORDER: list[DrumPiece] = [
    "crash",
    "hihat",
    "ride",
    "tom_high",
    "snare",
    "tom_floor",
    "kick",
]

CORE_KIT_PIECES: set[DrumPiece] = {"crash", "hihat", "snare", "kick"}

# staff_pos = diatonic half-steps above bottom line of 5-line percussion staff (0=bottom line, 8=top line)
DRUM_KIT_META: dict[str, dict] = {
    "crash": {
        "code": "CC",
        "label": "Crash Cymbal",
        "midi": 49,
        "staff_pos": 10,
        "notehead": "x_circle",
        "voice": "hands",
        "xml_step": "A",
        "xml_oct": 5,
    },
    "hihat": {
        "code": "HH",
        "label": "Hi-Hat",
        "midi": 42,
        "midi_open": 46,
        "staff_pos": 9,
        "notehead": "x",
        "voice": "hands",
        "xml_step": "G",
        "xml_oct": 5,
    },
    "ride": {
        "code": "RD",
        "label": "Ride Cymbal",
        "midi": 51,
        "staff_pos": 8,
        "notehead": "x",
        "voice": "hands",
        "xml_step": "F",
        "xml_oct": 5,
    },
    "tom_high": {
        "code": "T1",
        "label": "High Tom",
        "midi": 48,
        "staff_pos": 7,
        "notehead": "normal",
        "voice": "hands",
        "xml_step": "E",
        "xml_oct": 5,
    },
    "snare": {
        "code": "SD",
        "label": "Snare Drum",
        "midi": 38,
        "staff_pos": 5,
        "notehead": "normal",
        "voice": "hands",
        "xml_step": "C",
        "xml_oct": 5,
    },
    "tom_floor": {
        "code": "FT",
        "label": "Floor Tom",
        "midi": 41,
        "staff_pos": 3,
        "notehead": "normal",
        "voice": "hands",
        "xml_step": "A",
        "xml_oct": 4,
    },
    "kick": {
        "code": "BD",
        "label": "Kick / Bass Drum",
        "midi": 36,
        "staff_pos": 1,
        "notehead": "normal",
        "voice": "feet",
        "xml_step": "F",
        "xml_oct": 4,
    },
}

SENSITIVITY_MIN_VELOCITY: dict[DrumSensitivity, float] = {
    "tight": 0.42,
    "standard": 0.26,
    "detailed": 0.15,
}

# Deterministic test hook: (audio_path, stem_role) -> list[DrumHitEvent]
DRUM_TRANSCRIBER_OVERRIDE: Callable[[Path, str], list[DrumHitEvent]] | None = None


@dataclass
class DrumGridHit:
    row: int
    step: int       # 0..15 within bar
    piece: DrumPiece
    symbol: str     # "X", "x", "o", "O", "g"
    velocity: float
    midi: int


@dataclass
class DrumBar:
    bar_idx: int
    start_sec: float
    end_sec: float
    hits: list[DrumGridHit] = field(default_factory=list)


@dataclass
class DrumSheetData:
    title: str
    project_id: str
    stem_id: str
    stem_label: str
    bpm: float
    time_sig: str
    duration: float
    total_bars: int
    hit_count: int
    sensitivity: DrumSensitivity
    kit_mode: DrumKitMode
    active_pieces: list[DrumPiece]
    primary_groove: dict[str, list[str]]
    primary_feel: str
    bars: list[DrumBar]

    def to_dict(self) -> dict:
        return {
            "title": self.title,
            "project_id": self.project_id,
            "stem_id": self.stem_id,
            "stem_label": self.stem_label,
            "bpm": self.bpm,
            "time_sig": self.time_sig,
            "duration": round(self.duration, 2),
            "total_bars": self.total_bars,
            "hit_count": self.hit_count,
            "sensitivity": self.sensitivity,
            "kit_mode": self.kit_mode,
            "active_pieces": list(self.active_pieces),
            "pieces_meta": [
                {
                    "id": p,
                    "code": DRUM_KIT_META[p]["code"],
                    "label": DRUM_KIT_META[p]["label"],
                    "staff_pos": DRUM_KIT_META[p]["staff_pos"],
                    "notehead": DRUM_KIT_META[p]["notehead"],
                    "voice": DRUM_KIT_META[p]["voice"],
                }
                for p in self.active_pieces
            ],
            "primary_groove": self.primary_groove,
            "primary_feel": self.primary_feel,
            "bars": [
                {
                    "bar_idx": b.bar_idx,
                    "start_sec": round(b.start_sec, 3),
                    "end_sec": round(b.end_sec, 3),
                    "hits": [
                        {
                            "step": h.step,
                            "piece": h.piece,
                            "symbol": h.symbol,
                            "velocity": round(h.velocity, 3),
                            "midi": h.midi,
                        }
                        for h in b.hits
                    ],
                }
                for b in self.bars
            ],
        }


# --------------------------------------------------------------------------- Hit Detection & Cache

def _cache_path(project_dir: Path, stem_id: str) -> Path:
    return project_dir / "score" / "notes" / f"{stem_id}__drums.json"


def _band_flux(S: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if not np.any(mask):
        z = np.zeros(S.shape[1], dtype=np.float32)
        return z, z
    energy = np.mean(S[mask], axis=0).astype(np.float32)
    flux = np.maximum(0.0, np.diff(energy, prepend=energy[0])).astype(np.float32)
    return energy, flux


def _norm_pos(x: np.ndarray, pct: float = 98.0) -> np.ndarray:
    pos = x[x > 1e-6]
    if len(pos) == 0:
        return np.zeros_like(x)
    denom = float(np.percentile(pos, pct)) + 1e-9
    return np.clip(x / denom, 0.0, 1.5)


def detect_drum_hits(audio_path: Path) -> list[DrumHitEvent]:
    """Detect Kick, Snare (accent/normal/ghost), Hi-Hat (closed/open), Crash, Ride & Toms from a drum stem."""
    if not audio_path.exists():
        return []
    y, sr = sf.read(str(audio_path), dtype="float32")
    mono = y.mean(axis=1) if y.ndim > 1 else y
    if len(mono) < 1024 or float(np.sqrt(np.mean(mono ** 2))) < 1e-4:
        return []
    if sr != SR:
        mono = librosa.resample(mono, orig_sr=sr, target_sr=SR).astype(np.float32)

    n_fft = 2048
    hop = 256
    dt = hop / float(SR)
    S = np.abs(librosa.stft(mono, n_fft=n_fft, hop_length=hop)).astype(np.float32)
    n_frames = S.shape[1]
    if n_frames < 4:
        return []
    freqs = librosa.fft_frequencies(sr=SR, n_fft=n_fft)

    e_kick, f_kick = _band_flux(S, (freqs >= 35) & (freqs <= 115))
    e_ftom, f_ftom = _band_flux(S, (freqs >= 75) & (freqs <= 150))
    e_htom, f_htom = _band_flux(S, (freqs >= 140) & (freqs <= 320))
    e_sn_body, f_sn_body = _band_flux(S, (freqs >= 150) & (freqs <= 320))
    e_wire, f_wire = _band_flux(S, (freqs >= 1800) & (freqs <= 7500))
    e_ride, f_ride = _band_flux(S, (freqs >= 2800) & (freqs <= 6500))
    e_hh, f_hh = _band_flux(S, (freqs >= 6500) & (freqs <= 16500))
    e_crash, f_crash = _band_flux(S, (freqs >= 2500) & (freqs <= 16500))

    # Spectral flatness in 1.5–8 kHz distinguishes broadband snare crack from tonal toms
    flat_mask = (freqs >= 1500) & (freqs <= 8000)
    if np.any(flat_mask):
        sub_flat = S[flat_mask] + 1e-8
        geo = np.exp(np.mean(np.log(sub_flat), axis=0))
        arith = np.mean(sub_flat, axis=0)
        flatness = (geo / arith).astype(np.float32)
    else:
        flatness = np.zeros(n_frames, dtype=np.float32)

    nf_kick = _norm_pos(f_kick, 99.0)
    nf_mid = _norm_pos(0.55 * f_sn_body + 0.45 * f_wire, 99.0)
    nf_tom = _norm_pos(0.55 * f_htom + 0.45 * f_ftom, 99.0)
    nf_cym = _norm_pos(0.60 * f_hh + 0.40 * f_ride, 99.0)
    nf_crash = _norm_pos(f_crash, 99.0)

    e_kick_ref = float(np.percentile(e_kick[e_kick > 1e-6], 98)) + 1e-9 if np.any(e_kick > 1e-6) else 1.0
    e_wire_ref = float(np.percentile(e_wire[e_wire > 1e-6], 98)) + 1e-9 if np.any(e_wire > 1e-6) else 1.0
    e_hh_ref = float(np.percentile(e_hh[e_hh > 1e-6], 98)) + 1e-9 if np.any(e_hh > 1e-6) else 1.0
    e_ride_ref = float(np.percentile(e_ride[e_ride > 1e-6], 98)) + 1e-9 if np.any(e_ride > 1e-6) else 1.0

    # Window helpers (frames) for energy peak & cymbal decay tail
    tail_s = max(1, int(round(0.080 / dt)))
    tail_e = max(tail_s + 2, int(round(0.220 / dt)))

    min_dist = 6  # ~35 ms debounce
    hits: list[DrumHitEvent] = []

    # 1. Kick peaks
    kick_peaks, _ = find_peaks(nf_kick, height=0.14, distance=min_dist, prominence=0.06)
    kick_frames: set[int] = set()
    for p in kick_peaks:
        w0, w1 = max(0, p - 1), min(n_frames, p + 3)
        ek = float(np.max(e_kick[w0:w1])) / e_kick_ref
        ew = float(np.max(e_wire[w0:w1])) / e_wire_ref
        if ek > 0.14 and ek >= ew * 0.35:
            vel = float(np.clip(0.55 * min(1.0, nf_kick[p]) + 0.45 * min(1.0, ek), 0.14, 1.0))
            hits.append(DrumHitEvent(time_sec=round(float(p * dt), 4), piece="kick", velocity=round(vel, 3), symbol="o"))
            kick_frames.add(int(p))

    # 2. Snare vs Toms
    mid_peaks, _ = find_peaks(nf_mid, height=0.13, distance=min_dist, prominence=0.05)
    snare_frames: set[int] = set()
    for p in mid_peaks:
        w0, w1 = max(0, p - 1), min(n_frames, p + 3)
        eb = float(np.max(e_sn_body[w0:w1]))
        ew = float(np.max(e_wire[w0:w1]))
        ef = float(np.max(flatness[w0:w1]))
        wire_ratio = ew / (eb + 1e-6)
        vel = float(np.clip(0.60 * min(1.0, nf_mid[p]) + 0.40 * min(1.0, ew / e_wire_ref), 0.14, 1.0))
        is_snare = (wire_ratio > 0.08 or ef > 0.12) and (ew / e_wire_ref > 0.10)
        if is_snare:
            sym = "O" if vel >= 0.78 else ("o" if vel >= 0.38 else "g")
            hits.append(DrumHitEvent(time_sec=round(float(p * dt), 4), piece="snare", velocity=round(vel, 3), symbol=sym))
            snare_frames.add(int(p))

    tom_peaks, _ = find_peaks(nf_tom, height=0.18, distance=min_dist + 2, prominence=0.08)
    for p in tom_peaks:
        if any(abs(int(p) - kf) <= 4 for kf in kick_frames):
            continue
        if any(abs(int(p) - sf_) <= 4 for sf_ in snare_frames):
            continue
        w0, w1 = max(0, p - 1), min(n_frames, p + 3)
        eh = float(np.max(e_htom[w0:w1]))
        efl = float(np.max(e_ftom[w0:w1]))
        ew = float(np.max(e_wire[w0:w1]))
        # Skip if broadband cymbal/snare crack dominates
        if ew / (max(eh, efl) + 1e-6) > 0.25:
            continue
        piece: DrumPiece = "tom_high" if eh >= efl * 0.95 else "tom_floor"
        vel = float(np.clip(min(1.0, nf_tom[p]), 0.14, 1.0))
        hits.append(DrumHitEvent(time_sec=round(float(p * dt), 4), piece=piece, velocity=round(vel, 3), symbol="o"))

    # 3. Cymbals: Crash vs Ride vs Hi-Hat (open/closed)
    cym_peaks, _ = find_peaks(nf_cym, height=0.13, distance=min_dist, prominence=0.05)
    for p in cym_peaks:
        w0, w1 = max(0, p - 1), min(n_frames, p + 3)
        ehh = float(np.max(e_hh[w0:w1]))
        erd = float(np.max(e_ride[w0:w1]))
        ecr = float(np.max(e_crash[w0:w1]))
        # Decay tail ratio
        t0, t1 = min(n_frames - 1, p + tail_s), min(n_frames, p + tail_e)
        tail_hh = float(np.mean(e_hh[t0:t1])) if t1 > t0 else 0.0
        tail_cr = float(np.mean(e_crash[t0:t1])) if t1 > t0 else 0.0
        tail_ratio_hh = tail_hh / (ehh + 1e-6)
        tail_ratio_cr = tail_cr / (ecr + 1e-6)

        vel_cym = float(np.clip(0.55 * min(1.0, nf_cym[p]) + 0.45 * min(1.0, ehh / e_hh_ref), 0.14, 1.0))
        vel_cr = float(np.clip(nf_crash[p], 0.0, 1.0))
        if vel_cr >= 0.72 and tail_ratio_cr > 0.34 and (ehh / e_hh_ref > 0.45):
            hits.append(DrumHitEvent(time_sec=round(float(p * dt), 4), piece="crash", velocity=round(vel_cym, 3), symbol="X"))
        elif (erd / e_ride_ref) > (ehh / e_hh_ref) * 1.25 and erd > ehh * 1.15:
            hits.append(DrumHitEvent(time_sec=round(float(p * dt), 4), piece="ride", velocity=round(vel_cym, 3), symbol="x"))
        else:
            # Skip quiet high-frequency splash from a loud snare crack with weak hi-hat energy
            if any(abs(int(p) - sf_) <= 2 for sf_ in snare_frames) and (ehh / e_hh_ref) < 0.25:
                continue
            sym = "o" if (tail_ratio_hh > 0.28 and vel_cym >= 0.35) else "x"
            hits.append(DrumHitEvent(time_sec=round(float(p * dt), 4), piece="hihat", velocity=round(vel_cym, 3), symbol=sym))

    hits.sort(key=lambda h: (h.time_sec, DRUM_KIT_ORDER.index(h.piece)))
    return hits


def get_or_detect_drum_hits(
    project_dir: Path,
    manifest: FinalizedManifest,
    stem: FinalizedStemEntry,
    progress_cb: Callable[[int, str, str], None] | None = None,
) -> list[DrumHitEvent]:
    cp = _cache_path(project_dir, stem.id)
    if cp.exists():
        try:
            data = json.loads(cp.read_text(encoding="utf-8"))
            if data.get("finalized_at") == manifest.finalized_at:
                return [DrumHitEvent(**h) for h in data.get("hits", [])]
        except Exception:
            pass

    audio_path = project_dir / "finalized" / stem.path
    if not audio_path.exists():
        raise FileNotFoundError(f"Finalized stem file missing: {audio_path}")

    if DRUM_TRANSCRIBER_OVERRIDE is not None:
        if progress_cb:
            progress_cb(35, "Detecting drum hits...", stem.label)
        hits = DRUM_TRANSCRIBER_OVERRIDE(audio_path, stem.role)
    else:
        if progress_cb:
            progress_cb(35, "Detecting kick, snare, cymbals & toms...", stem.label)
        hits = detect_drum_hits(audio_path)

    cp.parent.mkdir(parents=True, exist_ok=True)
    cp.write_text(
        json.dumps(
            {
                "finalized_at": manifest.finalized_at,
                "stem_id": stem.id,
                "hits": [h.model_dump() for h in hits],
            }
        ),
        encoding="utf-8",
    )
    return hits


# --------------------------------------------------------------------------- Quantize, Summarize & Export

def _classify_drum_feel(groove: dict[str, list[str]]) -> str:
    hh = groove.get("hihat") or groove.get("ride") or ["-"] * 16
    sd = groove.get("snare") or ["-"] * 16
    bd = groove.get("kick") or ["-"] * 16
    cym_hits = sum(1 for c in hh if c != "-")
    bd_quarters = sum(1 for i in (0, 4, 8, 12) if bd[i] != "-")
    sd_backbeat = sd[4] != "-" and sd[12] != "-"
    sd_halftime = sd[8] != "-" and sd[4] == "-" and sd[12] == "-"

    if cym_hits == 0 and sum(1 for c in bd if c != "-") == 0 and sum(1 for c in sd if c != "-") == 0:
        return "Sparse / Rest"
    if bd_quarters == 4 and sd_backbeat:
        return "Four-on-the-floor dance groove"
    if sd_halftime:
        return "Half-time backbeat groove"
    if cym_hits >= 12:
        return "Driving 16th-note groove"
    if cym_hits >= 6 and sd_backbeat:
        return "Straight 8th-note rock groove"
    if sd_backbeat:
        return "Quarter-note backbeat groove"
    return "Syncopated percussion groove"


def _compute_primary_groove(
    bars: list[DrumBar], active_pieces: list[DrumPiece]
) -> tuple[dict[str, list[str]], str]:
    non_empty = [b for b in bars if b.hits]
    if not non_empty:
        return {p: ["-"] * 16 for p in active_pieces}, "Rest / Tacet"

    n = len(non_empty)
    groove: dict[str, list[str]] = {}
    for p in active_pieces:
        row = ["-"] * 16
        for step in range(16):
            syms = [h.symbol for b in non_empty for h in b.hits if h.piece == p and h.step == step]
            if len(syms) / n >= 0.34:
                # Pick most common symbol for this step
                row[step] = max(set(syms), key=syms.count)
        groove[p] = row
    return groove, _classify_drum_feel(groove)


def build_drum_sheet(
    hits: list[DrumHitEvent],
    grid: ScoreGrid,
    manifest: FinalizedManifest,
    stem_id: str,
    stem_label: str,
    sensitivity: DrumSensitivity = "standard",
    kit_mode: DrumKitMode = "full",
    title: str | None = None,
) -> DrumSheetData:
    min_vel = SENSITIVITY_MIN_VELOCITY.get(sensitivity, 0.26)
    total_bars = grid.total_bars
    max_row = total_bars * BAR

    # Filter & optionally collapse kit
    dedup: dict[tuple[int, DrumPiece], DrumGridHit] = {}
    for h in hits:
        if h.velocity < min_vel:
            continue
        piece = h.piece
        if kit_mode == "core":
            if piece == "ride":
                piece = "hihat"
            elif piece not in CORE_KIT_PIECES:
                continue
        row = grid.row(h.time_sec)
        if row < 0 or row >= max_row:
            continue
        step = row % BAR
        meta = DRUM_KIT_META[piece]
        midi = int(meta.get("midi_open", meta["midi"])) if (piece == "hihat" and h.symbol == "o") else int(meta["midi"])
        key = (row, piece)
        prev = dedup.get(key)
        if prev is None or h.velocity > prev.velocity:
            dedup[key] = DrumGridHit(row=row, step=step, piece=piece, symbol=h.symbol, velocity=h.velocity, midi=midi)

    all_hits = list(dedup.values())
    present = {h.piece for h in all_hits}
    if kit_mode == "core":
        active_pieces: list[DrumPiece] = [p for p in DRUM_KIT_ORDER if p in CORE_KIT_PIECES]
    else:
        active_pieces = [p for p in DRUM_KIT_ORDER if p in present or p in ("hihat", "snare", "kick")]

    by_bar: dict[int, list[DrumGridHit]] = {}
    for gh in all_hits:
        b = gh.row // BAR
        if 0 <= b < total_bars:
            by_bar.setdefault(b, []).append(gh)

    bars: list[DrumBar] = []
    for b in range(total_bars):
        t0, t1 = grid.bar_span_sec(b)
        b_hits = sorted(by_bar.get(b, []), key=lambda x: (x.step, DRUM_KIT_ORDER.index(x.piece)))
        bars.append(DrumBar(bar_idx=b, start_sec=t0, end_sec=t1, hits=b_hits))

    groove, feel = _compute_primary_groove(bars, active_pieces)
    return DrumSheetData(
        title=title or manifest.title,
        project_id=manifest.project_id,
        stem_id=stem_id,
        stem_label=stem_label,
        bpm=round(grid.bpm, 1),
        time_sig=str((manifest.rhythm or {}).get("time_signature") or "4/4"),
        duration=manifest.duration_sec,
        total_bars=total_bars,
        hit_count=len(all_hits),
        sensitivity=sensitivity,
        kit_mode=kit_mode,
        active_pieces=active_pieces,
        primary_groove=groove,
        primary_feel=feel,
        bars=bars,
    )


def render_ascii_drum_tab(sheet: DrumSheetData, bars_per_line: int = 4) -> str:
    """Render DrumSheetData as clean monospace ASCII Drum TAB."""
    lines: list[str] = [
        sheet.title,
        f"Instrument: Drum Kit TAB  |  Stem: {sheet.stem_label}  |  BPM: {sheet.bpm}  |  Time: {sheet.time_sig}  |  Hits: {sheet.hit_count}",
        f"Feel: {sheet.primary_feel}  |  Sensitivity: {sheet.sensitivity}  |  Kit: {sheet.kit_mode}",
        "Legend: CC=Crash (X)  HH=Hi-Hat (x=closed, o=open)  RD=Ride (x)  T1=High Tom  SD=Snare (o=hit, O=accent, g=ghost)  FT=Floor Tom  BD=Kick",
        "=" * 84,
        "",
    ]

    count_pat = "1e&a2e&a3e&a4e&a"
    for start_b in range(0, sheet.total_bars, bars_per_line):
        chunk = sheet.bars[start_b:start_b + bars_per_line]
        if all(not b.hits for b in chunk):
            lines.append(f"[Bars {start_b + 1}-{start_b + len(chunk)}: Rest / Tacet]")
            lines.append("")
            continue

        bar_hdr = "   " + "".join(f"B{b.bar_idx + 1:<16}" for b in chunk)
        cnt_hdr = "   " + "".join(f"{count_pat}|" for _ in chunk)
        lines.append(bar_hdr.rstrip())
        lines.append(cnt_hdr)

        for p in sheet.active_pieces:
            code = DRUM_KIT_META[p]["code"]
            row_str = f"{code:>2}|"
            for b in chunk:
                chars = ["-"] * 16
                for h in b.hits:
                    if h.piece == p and 0 <= h.step < 16:
                        chars[h.step] = h.symbol[:1]
                row_str += "".join(chars) + "|"
            lines.append(row_str)
        lines.append("")

    return "\n".join(lines)
