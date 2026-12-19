"""Whole-song chord progression, strumming pattern, capo advisor, and guitar voicing engine.

Ported and adapted from discompile/chords.py to consume DECOMPOST's FinalizedManifest stems.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np

from ...models.project import FinalizedManifest
from ...models.score import NoteEvent
from .grid import ANALYSIS_SR, BAR, MAJOR_SCALE, MINOR_SCALE, ScoreGrid, load_mono_22k

SHARP_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
FLAT_NAMES = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]

FLAT_MAJOR_KEYS = {5, 10, 3, 8, 1, 6}   # F, Bb, Eb, Ab, Db, Gb
FLAT_MINOR_KEYS = {2, 7, 0, 5, 10, 3}   # Dm, Gm, Cm, Fm, Bbm, Ebm

# (quality_key, suffix, intervals, prior_bonus, min_detail_level)
CHORD_TEMPLATES: list[tuple[str, str, tuple[int, ...], float, int]] = [
    ("maj", "", (0, 4, 7), 0.055, 0),
    ("min", "m", (0, 3, 7), 0.055, 0),
    ("5", "5", (0, 7), -0.015, 1),
    ("7", "7", (0, 4, 7, 10), -0.030, 1),
    ("m7", "m7", (0, 3, 7, 10), -0.030, 1),
    ("maj7", "maj7", (0, 4, 7, 11), -0.042, 2),
    ("sus4", "sus4", (0, 5, 7), -0.045, 2),
    ("sus2", "sus2", (0, 2, 7), -0.048, 2),
    ("dim", "dim", (0, 3, 6), -0.055, 2),
]

OPEN_GUITAR_CHORDS = {
    (0, "maj"), (7, "maj"), (2, "maj"), (9, "maj"), (4, "maj"),
    (9, "min"), (4, "min"), (2, "min"),
    (4, "7"), (9, "7"), (2, "7"), (7, "7"), (0, "7"), (11, "7"),
    (0, "maj7"), (5, "maj7"), (7, "maj7"), (2, "maj7"), (9, "maj7"),
    (9, "m7"), (4, "m7"), (2, "m7"),
    (9, "sus2"), (2, "sus2"), (9, "sus4"), (2, "sus4"), (4, "sus4"),
    (4, "5"), (9, "5"), (2, "5"), (7, "5"),
}


# --------------------------------------------------------------------------- Data Models

@dataclass(frozen=True)
class ChordSymbol:
    root: int      # 0..11, or -1 for N.C.
    quality: str   # "maj", "min", "5", "7", "m7", "maj7", "sus4", "sus2", "dim", "nc"

    @property
    def is_nc(self) -> bool:
        return self.root < 0 or self.quality == "nc"

    def label(self, use_flats: bool = False) -> str:
        if self.is_nc:
            return "N.C."
        names = FLAT_NAMES if use_flats else SHARP_NAMES
        suffix = "" if self.quality == "maj" else ("m" if self.quality == "min" else self.quality)
        return f"{names[self.root % 12]}{suffix}"

    def transpose(self, semitones: int) -> "ChordSymbol":
        if self.is_nc:
            return self
        return ChordSymbol((self.root + semitones) % 12, self.quality)


NC_CHORD = ChordSymbol(-1, "nc")

_NOTE_PARSE = {
    "C": 0, "C#": 1, "DB": 1, "D": 2, "D#": 3, "EB": 3, "E": 4, "F": 5,
    "F#": 6, "GB": 6, "G": 7, "G#": 8, "AB": 8, "A": 9, "A#": 10, "BB": 10, "B": 11,
}
_QUAL_MAP = {
    "": "maj", "maj": "maj", "M": "maj",
    "m": "min", "min": "min", "-": "min",
    "5": "5", "7": "7", "m7": "m7", "min7": "m7",
    "maj7": "maj7", "M7": "maj7", "sus4": "sus4", "sus": "sus4",
    "sus2": "sus2", "dim": "dim", "o": "dim",
}


def parse_chord_label(text: str) -> ChordSymbol:
    """Parse a user-typed chord string like 'Am', 'F#m7', 'Bb', 'E5', 'N.C.'."""
    s = text.strip()
    if not s or s.upper() in ("N.C.", "NC", "REST", "-"):
        return NC_CHORD
    m = re.match(r"^([A-Ga-g])([#b]?)(.*)$", s)
    if not m:
        return NC_CHORD
    root_str = m.group(1).upper() + (m.group(2).upper() if m.group(2).lower() == "b" else m.group(2))
    root = _NOTE_PARSE.get(root_str)
    if root is None:
        return NC_CHORD
    q = _QUAL_MAP.get(m.group(3).strip(), "maj")
    return ChordSymbol(root, q)


@dataclass
class GuitarVoicing:
    frets: tuple[int, int, int, int, int, int]  # -1 muted, 0 open, >0 fret (E A D G B e)
    base_fret: int = 1
    barre: tuple[int, int, int] | None = None   # (fret, from_str, to_str)


@dataclass
class BarChordInfo:
    bar_idx: int
    start_sec: float
    end_sec: float
    chords: tuple[ChordSymbol, ...]
    strum: list[str]                  # 8 slots: "D", "U", "x", "-"
    accents: list[bool]
    rms: float


@dataclass
class SectionChart:
    name: str
    start_bar: int
    end_bar: int
    start_sec: float
    end_sec: float
    bars: list[BarChordInfo]
    strum_pattern: list[str]
    strum_accents: list[bool]
    strum_feel: str
    progression_summary: str


@dataclass
class ChordSheetData:
    title: str
    project_id: str
    stem_id: str
    stem_label: str
    bpm: float
    time_sig: str
    key_root: int
    key_mode: str
    use_flats: bool
    duration: float
    total_bars: int
    applied_capo: int
    suggested_capo: int
    capo_note: str
    primary_strum: list[str]
    primary_accents: list[bool]
    primary_feel: str
    unique_chords: list[ChordSymbol]
    sections: list[SectionChart]
    bars: list[BarChordInfo]

    def to_dict(self) -> dict:
        names = FLAT_NAMES if self.use_flats else SHARP_NAMES
        played_root = (self.key_root - self.applied_capo) % 12
        played_flats = (
            (played_root in FLAT_MAJOR_KEYS) if self.key_mode == "major" else (played_root in FLAT_MINOR_KEYS)
        )
        use_f = played_flats if self.applied_capo > 0 else self.use_flats
        return {
            "title": self.title,
            "project_id": self.project_id,
            "stem_id": self.stem_id,
            "stem_label": self.stem_label,
            "bpm": self.bpm,
            "time_sig": self.time_sig,
            "key_name": f"{names[self.key_root % 12]} {self.key_mode.capitalize()}",
            "applied_capo": self.applied_capo,
            "suggested_capo": self.suggested_capo,
            "capo_note": self.capo_note,
            "duration": round(self.duration, 2),
            "total_bars": self.total_bars,
            "primary_strum": self.primary_strum,
            "primary_accents": self.primary_accents,
            "primary_feel": self.primary_feel,
            "unique_chords": [
                {
                    "label": c.label(use_f),
                    "voicing": {
                        "frets": list(get_guitar_voicing(c).frets),
                        "base_fret": get_guitar_voicing(c).base_fret,
                        "barre": list(get_guitar_voicing(c).barre) if get_guitar_voicing(c).barre else None,
                    },
                }
                for c in self.unique_chords[:16]
            ],
            "sections": [
                {
                    "name": s.name,
                    "start_bar": s.start_bar,
                    "end_bar": s.end_bar,
                    "start_sec": round(s.start_sec, 2),
                    "end_sec": round(s.end_sec, 2),
                    "strum_pattern": s.strum_pattern,
                    "strum_feel": s.strum_feel,
                    "progression_summary": s.progression_summary,
                    "bars": [
                        {
                            "bar_idx": b.bar_idx,
                            "start_sec": round(b.start_sec, 3),
                            "end_sec": round(b.end_sec, 3),
                            "chords": [c.label(use_f) for c in b.chords],
                            "strum": b.strum,
                        }
                        for b in s.bars
                    ],
                }
                for s in self.sections
            ],
        }


# --------------------------------------------------------------------------- Guitar Voicings

_OPEN_VOICINGS: dict[tuple[int, str], GuitarVoicing] = {
    (0, "maj"): GuitarVoicing((-1, 3, 2, 0, 1, 0)),
    (2, "maj"): GuitarVoicing((-1, -1, 0, 2, 3, 2)),
    (4, "maj"): GuitarVoicing((0, 2, 2, 1, 0, 0)),
    (5, "maj"): GuitarVoicing((1, 3, 3, 2, 1, 1), 1, (1, 0, 5)),
    (7, "maj"): GuitarVoicing((3, 2, 0, 0, 0, 3)),
    (9, "maj"): GuitarVoicing((-1, 0, 2, 2, 2, 0)),
    (2, "min"): GuitarVoicing((-1, -1, 0, 2, 3, 1)),
    (4, "min"): GuitarVoicing((0, 2, 2, 0, 0, 0)),
    (9, "min"): GuitarVoicing((-1, 0, 2, 2, 1, 0)),
    (0, "7"): GuitarVoicing((-1, 3, 2, 3, 1, 0)),
    (2, "7"): GuitarVoicing((-1, -1, 0, 2, 1, 2)),
    (4, "7"): GuitarVoicing((0, 2, 0, 1, 0, 0)),
    (7, "7"): GuitarVoicing((3, 2, 0, 0, 0, 1)),
    (9, "7"): GuitarVoicing((-1, 0, 2, 0, 2, 0)),
    (11, "7"): GuitarVoicing((-1, 2, 1, 2, 0, 2)),
    (2, "m7"): GuitarVoicing((-1, -1, 0, 2, 1, 1)),
    (4, "m7"): GuitarVoicing((0, 2, 0, 0, 0, 0)),
    (9, "m7"): GuitarVoicing((-1, 0, 2, 0, 1, 0)),
    (0, "maj7"): GuitarVoicing((-1, 3, 2, 0, 0, 0)),
    (2, "maj7"): GuitarVoicing((-1, -1, 0, 2, 2, 2)),
    (4, "maj7"): GuitarVoicing((0, 2, 1, 1, 0, 0)),
    (5, "maj7"): GuitarVoicing((-1, -1, 3, 2, 1, 0)),
    (7, "maj7"): GuitarVoicing((3, 2, 0, 0, 0, 2)),
    (9, "maj7"): GuitarVoicing((-1, 0, 2, 1, 2, 0)),
    (2, "sus2"): GuitarVoicing((-1, -1, 0, 2, 3, 0)),
    (9, "sus2"): GuitarVoicing((-1, 0, 2, 2, 0, 0)),
    (2, "sus4"): GuitarVoicing((-1, -1, 0, 2, 3, 3)),
    (4, "sus4"): GuitarVoicing((0, 2, 2, 2, 0, 0)),
    (9, "sus4"): GuitarVoicing((-1, 0, 2, 2, 3, 0)),
    (7, "sus4"): GuitarVoicing((3, 3, 0, 0, 1, 3)),
    (0, "sus4"): GuitarVoicing((-1, 3, 3, 0, 1, 1)),
    (4, "5"): GuitarVoicing((0, 2, 2, -1, -1, -1)),
    (9, "5"): GuitarVoicing((-1, 0, 2, 2, -1, -1)),
    (2, "5"): GuitarVoicing((-1, -1, 0, 2, 3, -1)),
}


def get_guitar_voicing(chord: ChordSymbol) -> GuitarVoicing:
    key = (chord.root % 12, chord.quality)
    if key in _OPEN_VOICINGS:
        return _OPEN_VOICINGS[key]

    r = chord.root % 12
    q = chord.quality
    e_fret = (r - 4) % 12 or 12
    a_fret = (r - 9) % 12 or 12
    use_a_shape = a_fret <= 5 and (a_fret < e_fret or e_fret > 7)

    if q == "5":
        f = a_fret if use_a_shape else e_fret
        frets = (-1, f, f + 2, f + 2, -1, -1) if use_a_shape else (f, f + 2, f + 2, -1, -1, -1)
        return GuitarVoicing(frets, max(1, f))

    if q == "dim":
        if a_fret <= 7:
            f = a_fret
            return GuitarVoicing((-1, f, f + 1, f + 2, f + 1, -1), max(1, f))
        f = e_fret
        return GuitarVoicing((f, f + 1, f + 2, f + 1, -1, -1), max(1, f))

    if not use_a_shape:
        f = e_fret
        shapes = {
            "maj": ((f, f + 2, f + 2, f + 1, f, f), (f, 0, 5)),
            "min": ((f, f + 2, f + 2, f, f, f), (f, 0, 5)),
            "7": ((f, f + 2, f, f + 1, f, f), (f, 0, 5)),
            "m7": ((f, f + 2, f, f, f, f), (f, 0, 5)),
            "maj7": ((f, -1, f + 1, f + 1, f, -1), None),
            "sus4": ((f, f + 2, f + 2, f + 2, f, f), (f, 0, 5)),
            "sus2": ((f, f + 2, f + 4, f + 4, f, f), (f, 0, 5)),
        }
        frets, barre = shapes.get(q, shapes["maj"])
        return GuitarVoicing(frets, max(1, f), barre)
    else:
        f = a_fret
        shapes = {
            "maj": ((-1, f, f + 2, f + 2, f + 2, f), (f, 1, 5)),
            "min": ((-1, f, f + 2, f + 2, f + 1, f), (f, 1, 5)),
            "7": ((-1, f, f + 2, f, f + 2, f), (f, 1, 5)),
            "m7": ((-1, f, f + 2, f, f + 1, f), (f, 1, 5)),
            "maj7": ((-1, f, f + 2, f + 1, f + 2, f), (f, 1, 5)),
            "sus4": ((-1, f, f + 2, f + 2, f + 3, f), (f, 1, 5)),
            "sus2": ((-1, f, f + 2, f + 2, f, f), (f, 1, 5)),
        }
        frets, barre = shapes.get(q, shapes["maj"])
        return GuitarVoicing(frets, max(1, f), barre)


# --------------------------------------------------------------------------- Chord & Strumming Analysis

def _build_template_matrix(detail: str = "standard") -> tuple[list[ChordSymbol], np.ndarray, np.ndarray]:
    max_lvl = {"simple": 0, "standard": 1, "detailed": 2}.get(detail, 1)
    chords: list[ChordSymbol] = []
    mats, priors = [], []
    for root in range(12):
        for qkey, _suf, ivs, bonus, lvl in CHORD_TEMPLATES:
            if lvl > max_lvl:
                continue
            v = np.zeros(12, dtype=np.float64)
            for idx, iv in enumerate(ivs):
                v[(root + iv) % 12] = 1.15 if idx == 0 else 1.0
            v /= np.linalg.norm(v) + 1e-9
            chords.append(ChordSymbol(root, qkey))
            mats.append(v)
            priors.append(bonus)
    return chords, np.asarray(mats, dtype=np.float64), np.asarray(priors, dtype=np.float64)


def _detect_whole_song_chords(
    y_stem: np.ndarray,
    y_bass: np.ndarray | None,
    cached_notes: list[NoteEvent] | None,
    grid: ScoreGrid,
    total_bars: int,
    stem_role: str,
    key_root: int,
    key_mode: str,
    detail: str = "standard",
) -> tuple[list[tuple[ChordSymbol, ...]], np.ndarray]:
    hop = 512
    n_half = total_bars * 2
    if len(y_stem) < 1024 or float(np.sqrt(np.mean(y_stem ** 2))) < 1e-5:
        return [(NC_CHORD,) for _ in range(total_bars)], np.zeros(total_bars, dtype=np.float64)

    chroma_audio = librosa.feature.chroma_cqt(
        y=y_stem, sr=ANALYSIS_SR, hop_length=hop, bins_per_octave=36, n_chroma=12
    )
    rms_audio = librosa.feature.rms(y=y_stem, frame_length=2048, hop_length=hop)[0]
    frame_times = librosa.frames_to_time(np.arange(chroma_audio.shape[1]), sr=ANALYSIS_SR, hop_length=hop)

    bass_chroma_audio = None
    if y_bass is not None and len(y_bass) >= 1024 and float(np.sqrt(np.mean(y_bass ** 2))) > 0.003:
        bass_chroma_audio = librosa.feature.chroma_cqt(
            y=y_bass, sr=ANALYSIS_SR, hop_length=hop, fmin=librosa.note_to_hz("C1"), n_octaves=3
        )

    half_chroma = np.zeros((n_half, 12), dtype=np.float64)
    half_bass = np.zeros((n_half, 12), dtype=np.float64)
    half_rms = np.zeros(n_half, dtype=np.float64)
    bar_rms = np.zeros(total_bars, dtype=np.float64)

    adj_rows = grid.t
    for hi in range(n_half):
        r0 = hi * 8
        r1 = min(len(adj_rows) - 1, (hi + 1) * 8)
        t0 = float(adj_rows[min(r0, len(adj_rows) - 1)])
        t1 = float(adj_rows[r1])
        if t1 <= t0:
            t1 = t0 + 0.25
        f0 = int(np.searchsorted(frame_times, t0))
        f1 = min(chroma_audio.shape[1], max(f0 + 1, int(np.searchsorted(frame_times, t1))))
        if f0 < f1:
            half_chroma[hi] = chroma_audio[:, f0:f1].mean(axis=1)
            half_rms[hi] = float(rms_audio[f0:min(f1, len(rms_audio))].mean())
            if bass_chroma_audio is not None:
                half_bass[hi] = bass_chroma_audio[:, f0:min(f1, bass_chroma_audio.shape[1])].mean(axis=1)

    for b in range(total_bars):
        bar_rms[b] = 0.5 * (half_rms[2 * b] + half_rms[2 * b + 1])

    note_chroma = np.zeros((n_half, 12), dtype=np.float64)
    if cached_notes:
        for n in grid.quantize(cached_notes, min_amp=0.18):
            r_lo = max(0, n.row)
            r_hi = min(total_bars * BAR, n.row + n.length)
            for r in range(r_lo, r_hi):
                hi = r // 8
                if 0 <= hi < n_half:
                    note_chroma[hi, n.pitch % 12] += n.amp

    active_vals = half_rms[half_rms > 1e-4]
    ref_rms = float(np.percentile(active_vals, 85)) if len(active_vals) else 0.01
    silence_thr = max(0.004, ref_rms * 0.13)

    chords, tmpl_mat, priors = _build_template_matrix(detail)
    n_states = len(chords)
    scale_pcs = {(key_root + s) % 12 for s in (MAJOR_SCALE if key_mode == "major" else MINOR_SCALE)}

    diatonic_bonus = np.zeros(n_states, dtype=np.float64)
    for idx, ch in enumerate(chords):
        ivs = next(t[2] for t in CHORD_TEMPLATES if t[0] == ch.quality)
        if all(((ch.root + iv) % 12) in scale_pcs for iv in ivs):
            diatonic_bonus[idx] = 0.065

    emissions = np.full((n_half, n_states), -1e6, dtype=np.float64)
    is_silent = np.zeros(n_half, dtype=bool)
    bass_weight = 0.20 if stem_role in ("mix.full", "accompaniment.full") else 0.12

    for hi in range(n_half):
        if half_rms[hi] < silence_thr:
            is_silent[hi] = True
            continue
        ca_norm = half_chroma[hi] / (np.linalg.norm(half_chroma[hi]) + 1e-9)
        cn = note_chroma[hi]
        c = (0.80 * ca_norm + 0.20 * (cn / (np.linalg.norm(cn) + 1e-9))) if cn.sum() > 0.1 else ca_norm
        c = c / (np.linalg.norm(c) + 1e-9)

        scores = tmpl_mat @ c + priors + diatonic_bonus
        for idx, ch in enumerate(chords):
            if ch.quality == "5":
                r = ch.root
                third = max(c[(r + 3) % 12], c[(r + 4) % 12])
                rf = 0.5 * (c[r] + c[(r + 7) % 12]) + 1e-6
                if third > 0.30 * rf:
                    scores[idx] -= 0.12
                elif third < 0.16 * rf:
                    scores[idx] += 0.07

        if half_bass[hi].sum() > 0.05:
            b_root = int(np.argmax(half_bass[hi]))
            if float(half_bass[hi, b_root] / (half_bass[hi].sum() + 1e-9)) > 0.22:
                for idx, ch in enumerate(chords):
                    if ch.root == b_root:
                        scores[idx] += bass_weight

        emissions[hi] = scores

    dp = np.zeros((n_half, n_states), dtype=np.float64)
    back = np.zeros((n_half, n_states), dtype=np.int32)
    dp[0] = emissions[0]
    for hi in range(1, n_half):
        if is_silent[hi]:
            dp[hi] = dp[hi - 1]
            back[hi] = np.arange(n_states)
            continue
        if is_silent[hi - 1]:
            best_prev = int(np.argmax(dp[hi - 1]))
            dp[hi] = dp[hi - 1, best_prev] + emissions[hi]
            back[hi] = best_prev
            continue
        stay = 0.16 if (hi % 2 == 1) else 0.06
        prev_best_idx = int(np.argmax(dp[hi - 1]))
        prev_best_val = dp[hi - 1, prev_best_idx]
        for s in range(n_states):
            stay_val = dp[hi - 1, s] + stay
            if stay_val >= prev_best_val:
                dp[hi, s] = stay_val + emissions[hi, s]
                back[hi, s] = s
            else:
                dp[hi, s] = prev_best_val + emissions[hi, s]
                back[hi, s] = prev_best_idx

    path = np.zeros(n_half, dtype=np.int32)
    path[-1] = int(np.argmax(dp[-1]))
    for hi in range(n_half - 2, -1, -1):
        path[hi] = back[hi + 1, path[hi + 1]]

    bar_chords: list[tuple[ChordSymbol, ...]] = []
    for b in range(total_bars):
        h0, h1 = 2 * b, 2 * b + 1
        c0 = NC_CHORD if is_silent[h0] else chords[path[h0]]
        c1 = NC_CHORD if is_silent[h1] else chords[path[h1]]
        if c0 == c1 or (not c0.is_nc and c1.is_nc):
            bar_chords.append((c0,))
        else:
            bar_chords.append((c0, c1))

    return bar_chords, bar_rms


def _detect_strumming_per_bar(
    y_stem: np.ndarray,
    grid: ScoreGrid,
    total_bars: int,
    bar_chords: list[tuple[ChordSymbol, ...]],
) -> tuple[list[list[str]], list[list[bool]]]:
    if len(y_stem) < 1024 or float(np.sqrt(np.mean(y_stem ** 2))) < 1e-5:
        return [["-"] * 8 for _ in range(total_bars)], [[False] * 8 for _ in range(total_bars)]

    hop = 256
    adj_rows = grid.t
    y_harm, y_perc = librosa.effects.hpss(y_stem, margin=1.8)
    onset_env = librosa.onset.onset_strength(y=y_stem, sr=ANALYSIS_SR, hop_length=hop, aggregate=np.median)
    perc_rms = librosa.feature.rms(y=y_perc, frame_length=1024, hop_length=hop)[0]
    harm_rms = librosa.feature.rms(y=y_harm, frame_length=1024, hop_length=hop)[0]
    tot_rms = librosa.feature.rms(y=y_stem, frame_length=1024, hop_length=hop)[0]
    times = librosa.frames_to_time(np.arange(len(onset_env)), sr=ANALYSIS_SR, hop_length=hop)

    pos_onsets = onset_env[onset_env > 1e-4]
    onset_norm = onset_env / ((float(np.percentile(pos_onsets, 88)) if len(pos_onsets) else 1.0) + 1e-9)
    pos_rms = tot_rms[tot_rms > 1e-4]
    rms_ref = float(np.percentile(pos_rms, 85)) if len(pos_rms) else 0.01

    dt_eighth = float(np.median(np.diff(adj_rows))) * 2.0 if len(adj_rows) > 2 else 0.25
    win_half = min(0.065, dt_eighth * 0.34)

    bar_strums, bar_accents = [], []
    for b in range(total_bars):
        if len(bar_chords[b]) == 1 and bar_chords[b][0].is_nc:
            bar_strums.append(["-"] * 8)
            bar_accents.append([False] * 8)
            continue

        slot_scores = np.zeros(8)
        slot_perc = np.zeros(8)
        slot_rms = np.zeros(8)
        for s in range(8):
            r = b * 16 + s * 2
            t = float(adj_rows[min(r, len(adj_rows) - 1)])
            f0 = max(0, int(np.searchsorted(times, t - win_half)))
            f1 = min(len(onset_norm), max(f0 + 1, int(np.searchsorted(times, t + win_half))))
            if f0 < f1:
                slot_scores[s] = float(np.max(onset_norm[f0:f1]))
                p_e, h_e = float(np.mean(perc_rms[f0:f1])), float(np.mean(harm_rms[f0:f1]))
                slot_perc[s] = p_e / (p_e + h_e + 1e-6)
                slot_rms[s] = float(np.max(tot_rms[f0:f1]))

        max_s = float(np.max(slot_scores)) or 1.0
        thr = max(0.24, max_s * 0.32)
        acc_thr = max(0.68, max_s * 0.80)
        strum, accents = ["-"] * 8, [False] * 8
        for s in range(8):
            if slot_rms[s] < rms_ref * 0.11:
                continue
            if slot_scores[s] >= thr:
                strum[s] = (
                    "x"
                    if (slot_perc[s] > 0.64 and slot_rms[s] < rms_ref * 0.75)
                    else ("D" if s % 2 == 0 else "U")
                )
                accents[s] = bool(slot_scores[s] >= acc_thr)
        if all(x == "-" for x in strum):
            strum[0] = "D"
            if len(bar_chords[b]) == 2:
                strum[4] = "D"
        elif len(bar_chords[b]) == 2 and strum[4] == "-":
            strum[4] = "D"
        bar_strums.append(strum)
        bar_accents.append(accents)
    return bar_strums, bar_accents


def _summarize_strum_pattern(
    bar_strums: list[list[str]],
    bar_accents: list[list[bool]],
    active_mask: list[bool],
) -> tuple[list[str], list[bool], str]:
    active = [i for i, ok in enumerate(active_mask) if ok]
    if not active:
        return ["-"] * 8, [False] * 8, "Rest / Tacet"
    n = len(active)
    pat, acc = ["-"] * 8, [False] * 8
    for s in range(8):
        hits = sum(1 for i in active if bar_strums[i][s] != "-")
        mutes = sum(1 for i in active if bar_strums[i][s] == "x")
        accs = sum(1 for i in active if bar_accents[i][s])
        if hits / n >= 0.38:
            pat[s] = "x" if mutes > hits * 0.55 else ("D" if s % 2 == 0 else "U")
            acc[s] = (accs / n) >= 0.45
    if all(x == "-" for x in pat):
        pat[0] = "D"

    n_hits = sum(1 for x in pat if x != "-")
    n_down = sum(1 for x in pat if x == "D")
    n_up = sum(1 for x in pat if x == "U")
    n_mute = sum(1 for x in pat if x == "x")
    if n_hits <= 1:
        feel = "Whole-bar sustained strums"
    elif n_hits == 2 and pat[0] == "D" and pat[4] == "D":
        feel = "Half-note downstrokes (beats 1 & 3)"
    elif n_up >= 3 and n_down <= 1:
        feel = "Off-beat ska / reggae upstrokes"
    elif n_mute >= 2:
        feel = "Percussive / palm-muted groove"
    elif n_hits == 4 and n_down == 4:
        feel = "Steady quarter-note downstrokes"
    elif n_hits >= 7:
        feel = "Driving straight 8th-note strumming"
    elif pat == ["D", "-", "D", "U", "-", "U", "D", "U"]:
        feel = "Classic pop/folk syncopated strum"
    elif n_up >= 1 and n_down >= 2:
        feel = "Syncopated 8th-note down/up groove"
    else:
        feel = "Rhythmic chord strumming"
    return pat, acc, feel


def _suggest_capo(bar_chords: list[tuple[ChordSymbol, ...]]) -> tuple[int, str]:
    weights: dict[ChordSymbol, float] = {}
    for chs in bar_chords:
        w = 1.0 / len(chs)
        for c in chs:
            if not c.is_nc:
                weights[c] = weights.get(c, 0.0) + w
    total_w = sum(weights.values())
    if total_w < 1e-6:
        return 0, "Standard Tuning (E A D G B E)"

    def open_ratio(capo: int) -> float:
        return sum(
            w for c, w in weights.items() if (c.transpose(-capo).root, c.quality) in OPEN_GUITAR_CHORDS
        ) / total_w

    base_ratio = open_ratio(0)
    best_capo, best_ratio = 0, base_ratio
    for capo in range(1, 8):
        r = open_ratio(capo)
        if r > best_ratio + 0.01:
            best_capo, best_ratio = capo, r
    if best_capo == 0 or base_ratio >= 0.78 or (best_ratio - base_ratio) < 0.18:
        return 0, "Standard Tuning (E A D G B E) - No Capo Needed"
    top = sorted(weights.items(), key=lambda kv: kv[1], reverse=True)[:4]
    shapes = ", ".join(c.transpose(-best_capo).label(False) for c, _ in top)
    return best_capo, f"Suggested Capo Fret {best_capo} (open shapes: {shapes})"


def _format_progression_summary(bars: list[BarChordInfo], use_flats: bool) -> str:
    if not bars:
        return ""
    bar_strs = [" / ".join(c.label(use_flats) for c in b.chords) for b in bars]
    if all(s == "N.C." for s in bar_strs):
        return "Rest / Tacet"
    n = len(bar_strs)
    for period in (4, 2):
        if n >= period * 2 and n % period == 0:
            unit = bar_strs[:period]
            if all(bar_strs[i * period:(i + 1) * period] == unit for i in range(n // period)):
                return f"{' -> '.join(unit)}  (x{n // period})"
    compact = []
    for s in bar_strs:
        if not compact or compact[-1] != s:
            compact.append(s)
    return " -> ".join(compact[:6]) + (" ..." if len(compact) > 6 else "")


def _segment_whole_song(
    bars: list[BarChordInfo],
    section_labels: dict[str, str] | None,
    use_flats: bool,
) -> list[SectionChart]:
    total = len(bars)
    if total == 0:
        return []
    custom_labels = (
        {int(k): v for k, v in section_labels.items() if str(k).isdigit()} if section_labels else {}
    )

    chunks: list[tuple[int, int, str]] = []
    b = 0
    while b < total:
        if len(bars[b].chords) == 1 and bars[b].chords[0].is_nc:
            be = b
            while be < total and len(bars[be].chords) == 1 and bars[be].chords[0].is_nc:
                be += 1
            lbl = "Intro (Rest)" if b == 0 else ("Outro (Rest)" if be == total else "Break / Rest")
            chunks.append((b, be, lbl))
            b = be
            continue
        be = min(total, b + 4)
        for k in range(b + 1, be):
            if k in custom_labels or (len(bars[k].chords) == 1 and bars[k].chords[0].is_nc):
                be = k
                break
        chunks.append((b, be, custom_labels.get(b, "")))
        b = be

    seen_progs: list[tuple[tuple[str, ...], str]] = []
    part_names = ["Verse", "Chorus", "Bridge", "Instrumental", "Section B", "Section C", "Section D"]
    named: list[tuple[int, int, str]] = []
    p_idx = 0
    for idx, (s0, s1, lbl) in enumerate(chunks):
        if lbl:
            named.append((s0, s1, lbl))
            continue
        if s0 == 0 and s1 <= 8:
            named.append((s0, s1, "Intro"))
            continue
        if s1 == total and (s1 - s0) <= 8 and idx == len(chunks) - 1:
            named.append((s0, s1, "Outro"))
            continue
        sig = tuple("/".join(c.label(use_flats) for c in bars[k].chords) for k in range(s0, min(s1, s0 + 4)))
        matched = None
        for prev_sig, prev_name in seen_progs:
            if len(prev_sig) == len(sig) and sum(a == c for a, c in zip(prev_sig, sig)) >= max(1, len(sig) - 1):
                matched = prev_name
                break
        if matched:
            named.append((s0, s1, matched))
        else:
            used = {n for _, n in seen_progs}
            chosen = next((pn for pn in part_names if pn not in used), f"Part {p_idx + 1}")
            p_idx += 1
            seen_progs.append((sig, chosen))
            named.append((s0, s1, chosen))

    merged: list[tuple[int, int, str]] = []
    for s0, s1, lbl in named:
        if merged and merged[-1][2] == lbl and (s1 - merged[-1][0]) <= 12:
            merged[-1] = (merged[-1][0], s1, lbl)
        else:
            merged.append((s0, s1, lbl))

    sections: list[SectionChart] = []
    for s0, s1, lbl in merged:
        sb = bars[s0:s1]
        active = [not (len(bb.chords) == 1 and bb.chords[0].is_nc) for bb in sb]
        pat, acc, feel = _summarize_strum_pattern([bb.strum for bb in sb], [bb.accents for bb in sb], active)
        sections.append(
            SectionChart(
                name=lbl,
                start_bar=s0,
                end_bar=s1,
                start_sec=sb[0].start_sec,
                end_sec=sb[-1].end_sec,
                bars=sb,
                strum_pattern=pat,
                strum_accents=acc,
                strum_feel=feel,
                progression_summary=_format_progression_summary(sb, use_flats),
            )
        )
    return sections


def analyze_stem_chords(
    stem_path: Path,
    stem_id: str,
    stem_label: str,
    stem_role: str,
    manifest: FinalizedManifest,
    grid: ScoreGrid,
    key_root: int,
    key_mode: str,
    capo: int = 0,
    detail: str = "standard",
    chord_overrides: dict[str, str] | None = None,
    section_labels: dict[str, str] | None = None,
    bass_path: Path | None = None,
    cached_notes: list[NoteEvent] | None = None,
    title: str | None = None,
) -> ChordSheetData:
    """Analyze chords & strumming for a finalized stem and return structured ChordSheetData."""
    use_flats = (key_root in FLAT_MAJOR_KEYS) if key_mode == "major" else (key_root in FLAT_MINOR_KEYS)
    total_bars = grid.total_bars

    y_stem = load_mono_22k(stem_path)
    if y_stem is None:
        y_stem = np.zeros(0, dtype=np.float32)
    y_bass = load_mono_22k(bass_path) if (bass_path is not None and stem_role != "bass") else None

    bar_chords, bar_rms = _detect_whole_song_chords(
        y_stem=y_stem,
        y_bass=y_bass,
        cached_notes=cached_notes,
        grid=grid,
        total_bars=total_bars,
        stem_role=stem_role,
        key_root=key_root,
        key_mode=key_mode,
        detail=detail,
    )
    bar_strums, bar_accents = _detect_strumming_per_bar(y_stem, grid, total_bars, bar_chords)

    suggested_capo, capo_note = _suggest_capo(bar_chords)
    applied_capo = max(0, min(7, int(capo or 0)))
    if applied_capo > 0:
        capo_note = f"Capo Fret {applied_capo} Applied (chords shown as played shapes)"

    disp_chords: list[tuple[ChordSymbol, ...]] = []
    overrides = chord_overrides or {}
    for b in range(total_bars):
        ov = overrides.get(str(b), "").strip()
        if ov:
            parts = [p.strip() for p in ov.split("/") if p.strip()][:2]
            disp_chords.append(tuple(parse_chord_label(p) for p in parts) or (NC_CHORD,))
        else:
            disp_chords.append(tuple(c.transpose(-applied_capo) for c in bar_chords[b]))

    played_root = (key_root - applied_capo) % 12
    disp_flats = (
        (played_root in FLAT_MAJOR_KEYS) if key_mode == "major" else (played_root in FLAT_MINOR_KEYS)
    )

    bars: list[BarChordInfo] = []
    for b in range(total_bars):
        t0, t1 = grid.bar_span_sec(b)
        bars.append(BarChordInfo(b, t0, t1, disp_chords[b], bar_strums[b], bar_accents[b], float(bar_rms[b])))

    active_mask = [not (len(b.chords) == 1 and b.chords[0].is_nc) for b in bars]
    primary_strum, primary_accents, primary_feel = _summarize_strum_pattern(bar_strums, bar_accents, active_mask)

    counts: dict[ChordSymbol, float] = {}
    for b in bars:
        w = 1.0 / len(b.chords)
        for c in b.chords:
            if not c.is_nc:
                counts[c] = counts.get(c, 0.0) + w
    unique_chords = [c for c, _ in sorted(counts.items(), key=lambda kv: kv[1], reverse=True)]

    sections = _segment_whole_song(bars, section_labels, disp_flats if applied_capo > 0 else use_flats)

    return ChordSheetData(
        title=title or manifest.title,
        project_id=manifest.project_id,
        stem_id=stem_id,
        stem_label=stem_label,
        bpm=round(grid.bpm, 1),
        time_sig=str((manifest.rhythm or {}).get("time_signature") or "4/4"),
        key_root=key_root,
        key_mode=key_mode,
        use_flats=use_flats,
        duration=manifest.duration_sec,
        total_bars=total_bars,
        applied_capo=applied_capo,
        suggested_capo=suggested_capo,
        capo_note=capo_note,
        primary_strum=primary_strum,
        primary_accents=primary_accents,
        primary_feel=primary_feel,
        unique_chords=unique_chords,
        sections=sections,
        bars=bars,
    )


def render_chord_sheet_txt(sheet: ChordSheetData) -> str:
    """Render ChordSheetData as a clean plain-text chord & strumming chart."""
    key_names = FLAT_NAMES if sheet.use_flats else SHARP_NAMES
    played_root = (sheet.key_root - sheet.applied_capo) % 12
    played_flats = (
        (played_root in FLAT_MAJOR_KEYS) if sheet.key_mode == "major" else (played_root in FLAT_MINOR_KEYS)
    )
    use_f = played_flats if sheet.applied_capo > 0 else sheet.use_flats

    lines: list[str] = [
        sheet.title,
        f"Stem: {sheet.stem_label}  |  Key: {key_names[sheet.key_root % 12]} {sheet.key_mode.capitalize()}  |  "
        f"BPM: {sheet.bpm}  |  Time: {sheet.time_sig}",
        sheet.capo_note,
        "=" * 78,
        "",
        f"Primary Strumming Pattern ({sheet.primary_feel}):",
        "  Beat:  1   &   2   &   3   &   4   &",
        "  Strum: " + "   ".join(sheet.primary_strum),
    ]
    if sheet.unique_chords:
        lines.append("")
        lines.append("Chords Used: " + "  ".join(c.label(use_f) for c in sheet.unique_chords[:16]))
    lines.append("")

    for sec in sheet.sections:
        lines.append(f"[{sec.name}]  (Bars {sec.start_bar + 1}-{sec.end_bar})  Strum: {' '.join(sec.strum_pattern)}")
        for i in range(0, len(sec.bars), 4):
            row_bars = sec.bars[i:i + 4]
            cells = []
            for b in row_bars:
                ch = " / ".join(c.label(use_f) for c in b.chords)
                cells.append(f"B{b.bar_idx + 1:<3} {ch:<12}")
            lines.append("  | " + " | ".join(cells) + " |")
        lines.append("")

    return "\n".join(lines)
