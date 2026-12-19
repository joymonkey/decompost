"""16th-note musical grid built from FinalizedManifest rhythm metadata, plus fast key detection."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import librosa
import numpy as np
import soundfile as sf

from ...models.project import FinalizedManifest
from ...models.score import NoteEvent

ROWS_PER_BEAT = 4
BAR = 16  # 16th-note rows per 4/4 bar
ANALYSIS_SR = 22050

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
MAJOR_SCALE = {0, 2, 4, 5, 7, 9, 11}
MINOR_SCALE = {0, 2, 3, 5, 7, 8, 10}

_KS_MAJ = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
_KS_MIN = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])

KEY_ROLE_WEIGHTS: dict[str, float] = {
    "bass": 1.8,
    "guitar": 1.2,
    "keys": 1.2,
    "accompaniment.full": 1.2,
    "mix.full": 1.2,
    "synth_other": 1.0,
    "synth.lead_plucks": 1.0,
    "synth.pads_strings": 1.0,
    "vocals.lead": 0.6,
    "vocals.full": 0.6,
    "vocals.backing": 0.6,
}


@dataclass
class QNote:
    row: int      # 16th-note grid index
    length: int   # duration in 16th-note rows
    pitch: int    # MIDI 0..127
    amp: float
    source: str = ""


class ScoreGrid:
    """Maps seconds <-> 16th-note grid rows aligned to FinalizedManifest bar downbeats."""

    def __init__(self, row_times: list[float] | np.ndarray, bpm: float, duration_sec: float):
        self.t = np.asarray(row_times, dtype=np.float64)
        self.bpm = round(float(bpm), 2)
        self.duration_sec = float(duration_sec)
        self.total_bars = max(1, self.row(self.duration_sec) // BAR) if self.duration_sec > 0 else 1

    @staticmethod
    def from_manifest(manifest: FinalizedManifest) -> "ScoreGrid":
        rhythm = manifest.rhythm or {}
        bpm = float(rhythm.get("bpm") or 120.0)
        if bpm <= 10.0 or not np.isfinite(bpm):
            bpm = 120.0
        ibi = 60.0 / max(40.0, bpm)
        duration = max(0.25, float(manifest.duration_sec or 0.0))

        raw_beats = np.asarray(rhythm.get("beat_times_sec") or [], dtype=np.float64)
        raw_bars = np.asarray(rhythm.get("bar_times_sec") or [], dtype=np.float64)

        if len(raw_beats) < 2:
            beats = np.arange(0.0, duration + ibi * 4.0, ibi, dtype=np.float64)
        else:
            # Ensure monotonically increasing
            beats = np.sort(raw_beats)
            keep = np.concatenate([[True], np.diff(beats) > 1e-3])
            beats = beats[keep]
            if len(beats) < 2:
                beats = np.arange(0.0, duration + ibi * 4.0, ibi, dtype=np.float64)
            else:
                ibi = float(np.median(np.diff(beats)))
                if ibi <= 0.1:
                    ibi = 60.0 / max(40.0, bpm)

            # Align beat 0 to first bar downbeat if available
            if len(raw_bars) > 0:
                first_bar = float(raw_bars[0])
                down_idx = int(np.argmin(np.abs(beats - first_bar)))
                beats = beats[down_idx:]

            # Pre-pad in whole 4-beat bars back to <= 0.0
            if len(beats) > 0 and beats[0] > 0.0:
                n_pre = int(np.ceil(beats[0] / ibi))
                n_pre = ((n_pre + 3) // 4) * 4
                pre = beats[0] - ibi * np.arange(n_pre, 0, -1)
                beats = np.concatenate([pre, beats])

            # Post-pad past duration + 1 bar
            if len(beats) == 0:
                beats = np.arange(0.0, duration + ibi * 4.0, ibi, dtype=np.float64)
            else:
                post = []
                t = float(beats[-1]) + ibi
                while t < duration + ibi * 4.0:
                    post.append(t)
                    t += ibi
                if post:
                    beats = np.concatenate([beats, np.asarray(post, dtype=np.float64)])

        rows: list[float] = []
        for a, b in zip(beats[:-1], beats[1:]):
            rows.extend((a + (b - a) * np.arange(ROWS_PER_BEAT) / ROWS_PER_BEAT).tolist())

        # Guarantee at least 1 full bar + trailing boundary
        while len(rows) < BAR + 1:
            last = rows[-1] if rows else 0.0
            rows.append(last + ibi / ROWS_PER_BEAT)

        return ScoreGrid(rows, bpm=bpm, duration_sec=duration)

    def row(self, sec: float) -> int:
        if len(self.t) == 0:
            return 0
        idx = int(np.searchsorted(self.t, sec))
        if idx <= 0:
            return 0
        if idx >= len(self.t):
            return len(self.t) - 1
        return idx if (self.t[idx] - sec) < (sec - self.t[idx - 1]) else idx - 1

    def bar_span_sec(self, bar_idx: int) -> tuple[float, float]:
        r0 = min(bar_idx * BAR, len(self.t) - 1)
        t0 = float(self.t[r0])
        r1 = (bar_idx + 1) * BAR
        t1 = float(self.t[r1]) if r1 < len(self.t) else self.duration_sec
        if t1 <= t0:
            t1 = max(self.duration_sec, t0 + 0.25)
        return max(0.0, t0), t1

    def quantize(self, notes: list[NoteEvent], min_amp: float = 0.15, source: str = "") -> list[QNote]:
        out: list[QNote] = []
        for n in notes:
            if n.amp < min_amp:
                continue
            r0 = self.row(n.start)
            r1 = max(r0 + 1, self.row(n.end))
            out.append(QNote(r0, r1 - r0, n.pitch, n.amp, source=source))
        return out


def monophonic(notes: list[QNote], highest: bool = True, min_len: int = 1) -> list[QNote]:
    """Collapse overlapping quantized notes to a single monophonic line."""
    by_row: dict[int, QNote] = {}
    for n in notes:
        if n.length < min_len:
            continue
        cur = by_row.get(n.row)
        if cur is None:
            by_row[n.row] = QNote(n.row, n.length, n.pitch, n.amp, n.source)
        else:
            better = (n.pitch > cur.pitch) if highest else (n.pitch < cur.pitch)
            if better or (n.pitch == cur.pitch and n.amp > cur.amp):
                by_row[n.row] = QNote(n.row, n.length, n.pitch, n.amp, n.source)
    ordered = [by_row[r] for r in sorted(by_row)]
    for i in range(len(ordered) - 1):
        max_len = ordered[i + 1].row - ordered[i].row
        if ordered[i].length > max_len:
            ordered[i].length = max(1, max_len)
    return ordered


def load_mono_22k(path: Path) -> np.ndarray | None:
    if not path.exists():
        return None
    y, sr = sf.read(str(path), dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    if len(y) == 0:
        return None
    if sr != ANALYSIS_SR:
        y = librosa.resample(y, orig_sr=sr, target_sr=ANALYSIS_SR)
    return y.astype(np.float32)


def detect_key_from_stems(
    finalized_dir: Path, manifest: FinalizedManifest
) -> tuple[int, Literal["major", "minor"]]:
    """Fast Krumhansl-Schmuckler key estimation from finalized harmonic/bass FLAC stems."""
    chroma_sum = np.zeros(12, dtype=np.float64)
    hop = 512

    for stem in manifest.stems:
        w = KEY_ROLE_WEIGHTS.get(stem.role, 0.0)
        if w <= 0.0:
            continue
        y = load_mono_22k(finalized_dir / stem.path)
        if y is None or len(y) < 1024:
            continue
        rms = float(np.sqrt(np.mean(y ** 2)))
        if rms < 1e-4:
            continue
        try:
            if stem.role == "bass":
                chroma = librosa.feature.chroma_cqt(
                    y=y, sr=ANALYSIS_SR, hop_length=hop, fmin=librosa.note_to_hz("C1"), n_octaves=3
                )
            else:
                chroma = librosa.feature.chroma_cqt(
                    y=y, sr=ANALYSIS_SR, hop_length=hop, bins_per_octave=36, n_chroma=12
                )
            frame_rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=hop)[0]
            n = min(chroma.shape[1], len(frame_rms))
            if n > 0:
                vec = chroma[:, :n] @ frame_rms[:n]
                norm = float(np.linalg.norm(vec))
                if norm > 1e-6:
                    chroma_sum += (vec / norm) * w
        except Exception:
            continue

    if chroma_sum.sum() < 1e-6:
        return 0, "major"

    best_score, best_root, best_mode = -1e9, 0, "major"
    for r in range(12):
        sm = float(np.corrcoef(chroma_sum, np.roll(_KS_MAJ, r))[0, 1])
        sn = float(np.corrcoef(chroma_sum, np.roll(_KS_MIN, r))[0, 1])
        if np.isfinite(sm) and sm > best_score:
            best_score, best_root, best_mode = sm, r, "major"
        if np.isfinite(sn) and sn > best_score:
            best_score, best_root, best_mode = sn, r, "minor"
    return best_root, best_mode  # type: ignore[return-value]
