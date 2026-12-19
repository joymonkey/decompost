"""Guitar, Bass & Ukulele Tablature engine with dynamic-programming fretboard fingering.

Ported and adapted from discompile/tablature.py for DECOMPOST Module 2.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ...models.project import FinalizedManifest
from ...models.score import NoteEvent, TabMode
from .chords import ChordSheetData, FLAT_MAJOR_KEYS, FLAT_MINOR_KEYS, FLAT_NAMES, SHARP_NAMES
from .grid import BAR, QNote, ScoreGrid, monophonic

TUNINGS: dict[str, dict] = {
    "guitar_std": {
        "label": "Guitar — Standard (E A D G B e)",
        "instrument": "Guitar",
        "clef": "treble",
        "strings": [64, 59, 55, 50, 45, 40],   # e4, B3, G3, D3, A2, E2
        "names": ["e", "B", "G", "D", "A", "E"],
        "max_fret": 19,
    },
    "guitar_drop_d": {
        "label": "Guitar — Drop D (D A D G B e)",
        "instrument": "Guitar",
        "clef": "treble",
        "strings": [64, 59, 55, 50, 45, 38],   # e4, B3, G3, D3, A2, D2
        "names": ["e", "B", "G", "D", "A", "D"],
        "max_fret": 19,
    },
    "guitar_eb": {
        "label": "Guitar — Eb Standard (Eb Ab Db Gb Bb eb)",
        "instrument": "Guitar",
        "clef": "treble",
        "strings": [63, 58, 54, 49, 44, 39],
        "names": ["eb", "Bb", "Gb", "Db", "Ab", "Eb"],
        "max_fret": 19,
    },
    "bass_std": {
        "label": "Bass 4-String — Standard (E A D G)",
        "instrument": "Bass",
        "clef": "bass",
        "strings": [43, 38, 33, 28],           # G2, D2, A1, E1
        "names": ["G", "D", "A", "E"],
        "max_fret": 19,
    },
    "bass_drop_d": {
        "label": "Bass 4-String — Drop D (D A D G)",
        "instrument": "Bass",
        "clef": "bass",
        "strings": [43, 38, 33, 26],           # G2, D2, A1, D1
        "names": ["G", "D", "A", "D"],
        "max_fret": 19,
    },
    "ukulele": {
        "label": "Ukulele — Standard (G C E A)",
        "instrument": "Ukulele",
        "clef": "treble",
        "strings": [69, 64, 60, 67],           # A4, E4, C4, G4
        "names": ["A", "E", "C", "G"],
        "max_fret": 15,
    },
}


@dataclass
class TabEvent:
    row: int
    length: int
    string: int
    fret: int
    midi: int
    amp: float
    tech: str = ""  # "", "h", "p", "/"


@dataclass
class TabBar:
    bar_idx: int
    start_sec: float
    end_sec: float
    chord_labels: list[str]
    events: list[TabEvent] = field(default_factory=list)


@dataclass
class TabData:
    title: str
    project_id: str
    stem_id: str
    stem_label: str
    tuning_id: str
    tuning_label: str
    instrument: str
    clef: str
    string_names: list[str]
    string_midis: list[int]
    capo: int
    tab_mode: str
    bpm: float
    key_name: str
    total_bars: int
    note_count: int
    bars: list[TabBar]

    def to_dict(self) -> dict:
        return {
            "title": self.title,
            "project_id": self.project_id,
            "stem_id": self.stem_id,
            "stem_label": self.stem_label,
            "tuning_id": self.tuning_id,
            "tuning_label": self.tuning_label,
            "instrument": self.instrument,
            "clef": self.clef,
            "string_names": self.string_names,
            "capo": self.capo,
            "tab_mode": self.tab_mode,
            "bpm": self.bpm,
            "key_name": self.key_name,
            "total_bars": self.total_bars,
            "note_count": self.note_count,
            "bars": [
                {
                    "bar_idx": b.bar_idx,
                    "start_sec": round(b.start_sec, 3),
                    "end_sec": round(b.end_sec, 3),
                    "chords": b.chord_labels,
                    "events": [
                        {
                            "step": e.row - b.bar_idx * BAR,
                            "length": e.length,
                            "string": e.string,
                            "fret": e.fret,
                            "midi": e.midi,
                            "tech": e.tech,
                        }
                        for e in b.events
                    ],
                }
                for b in self.bars
            ],
        }


def _select_notes_for_tab(
    notes: list[NoteEvent],
    grid: ScoreGrid,
    stem_id: str,
    stem_role: str,
    tab_mode: TabMode,
    tuning_cfg: dict,
) -> list[QNote]:
    if not notes:
        return []

    if stem_role == "bass":
        q = monophonic(grid.quantize(notes, min_amp=0.18, source=stem_id), highest=False, min_len=1)
    elif stem_role.startswith("vocals") or tab_mode == "lead":
        q = monophonic(grid.quantize(notes, min_amp=0.18, source=stem_id), highest=True, min_len=1)
    else:
        q = grid.quantize(notes, min_amp=0.22, source=stem_id)

    if not q:
        return []

    lo_midi = min(tuning_cfg["strings"])
    hi_midi = max(tuning_cfg["strings"]) + tuning_cfg["max_fret"]
    cleaned: list[QNote] = []
    for n in q:
        p = n.pitch
        while p < lo_midi:
            p += 12
        while p > hi_midi:
            p -= 12
        if lo_midi <= p <= hi_midi:
            cleaned.append(QNote(n.row, min(n.length, BAR), p, n.amp, n.source))

    by_row: dict[int, list[QNote]] = {}
    for n in cleaned:
        by_row.setdefault(n.row, []).append(n)
    out: list[QNote] = []
    max_poly = 1 if (tuning_cfg["instrument"] == "Bass" or tab_mode == "lead") else 4
    for r in sorted(by_row):
        seen_p: dict[int, QNote] = {}
        for n in by_row[r]:
            if n.pitch not in seen_p or n.amp > seen_p[n.pitch].amp:
                seen_p[n.pitch] = n
        top = sorted(seen_p.values(), key=lambda x: x.amp, reverse=True)[:max_poly]
        out.extend(sorted(top, key=lambda x: x.pitch))
    return out


def _candidate_positions(midi: int, open_midis: list[int], max_fret: int) -> list[tuple[int, int]]:
    return [
        (s_idx, midi - open_m)
        for s_idx, open_m in enumerate(open_midis)
        if 0 <= (midi - open_m) <= max_fret
    ]


def _assign_fretboard_dp(
    notes: list[QNote],
    open_midis: list[int],
    max_fret: int,
) -> list[TabEvent]:
    if not notes:
        return []

    rows_sorted = sorted({n.row for n in notes})
    by_row: dict[int, list[QNote]] = {}
    for n in notes:
        by_row.setdefault(n.row, []).append(n)

    events: list[TabEvent] = []
    hand_pos = 3.0

    for r in rows_sorted:
        chord_notes = sorted(by_row[r], key=lambda x: x.pitch)
        used_strings: set[int] = set()
        placed_frets: list[int] = []
        row_events: list[TabEvent] = []

        for n in chord_notes:
            cands = [
                (s, f)
                for s, f in _candidate_positions(n.pitch, open_midis, max_fret)
                if s not in used_strings
            ]
            if not cands:
                for delta in (-12, 12):
                    cands = [
                        (s, f)
                        for s, f in _candidate_positions(n.pitch + delta, open_midis, max_fret)
                        if s not in used_strings
                    ]
                    if cands:
                        break
            if not cands:
                continue

            best_sf = None
            best_cost = 1e9
            for s, f in cands:
                cost = 0.0 if f == 0 else (0.18 * f + (0.45 * (f - 12) if f > 12 else 0.0))
                if f > 0:
                    cost += abs(f - hand_pos) * 0.55
                if f > 0 and placed_frets:
                    span = max(max(placed_frets), f) - min(min(placed_frets), f)
                    cost += (span - 4) * 3.5 if span > 4 else span * 0.35
                if cost < best_cost:
                    best_cost = cost
                    best_sf = (s, f)

            if best_sf is not None:
                s, f = best_sf
                used_strings.add(s)
                if f > 0:
                    placed_frets.append(f)
                row_events.append(TabEvent(r, n.length, s, f, n.pitch, n.amp))

        if placed_frets:
            target = float(np.mean(placed_frets))
            hand_pos = 0.55 * target + 0.45 * hand_pos
        events.extend(row_events)

    for i in range(1, len(events)):
        prev, cur = events[i - 1], events[i]
        if prev.string == cur.string and 0 < (cur.row - prev.row) <= 2 and prev.length >= (cur.row - prev.row):
            diff = cur.fret - prev.fret
            if prev.fret > 0 and cur.fret > 0:
                if 1 <= diff <= 3:
                    cur.tech = "h"
                elif -3 <= diff <= -1:
                    cur.tech = "p"
                elif abs(diff) >= 4:
                    cur.tech = "/"

    return events


def build_stem_tablature(
    notes: list[NoteEvent],
    grid: ScoreGrid,
    manifest: FinalizedManifest,
    stem_id: str,
    stem_label: str,
    stem_role: str,
    tuning_id: str,
    capo: int,
    tab_mode: TabMode,
    key_root: int,
    key_mode: str,
    chord_sheet: ChordSheetData | None = None,
    title: str | None = None,
) -> TabData:
    eff_tuning = tuning_id if tuning_id in TUNINGS else ("bass_std" if stem_role == "bass" else "guitar_std")
    cfg = TUNINGS[eff_tuning]
    eff_capo = 0 if cfg["instrument"] == "Bass" else max(0, min(7, int(capo or 0)))

    total_bars = grid.total_bars
    open_midis = [m + eff_capo for m in cfg["strings"]]
    qnotes = _select_notes_for_tab(notes, grid, stem_id, stem_role, tab_mode, cfg)
    events = _assign_fretboard_dp(qnotes, open_midis, cfg["max_fret"])

    by_bar: dict[int, list[TabEvent]] = {}
    for ev in events:
        b = ev.row // BAR
        if 0 <= b < total_bars:
            by_bar.setdefault(b, []).append(ev)

    use_flats = (key_root in FLAT_MAJOR_KEYS) if key_mode == "major" else (key_root in FLAT_MINOR_KEYS)
    names = FLAT_NAMES if use_flats else SHARP_NAMES
    key_name = f"{names[key_root % 12]} {key_mode.capitalize()}"

    disp_flats = use_flats
    if chord_sheet and eff_capo > 0:
        pr = (chord_sheet.key_root - eff_capo) % 12
        disp_flats = (
            (pr in FLAT_MAJOR_KEYS) if chord_sheet.key_mode == "major" else (pr in FLAT_MINOR_KEYS)
        )

    bars: list[TabBar] = []
    for b in range(total_bars):
        t0, t1 = grid.bar_span_sec(b)
        ch_lbls = (
            [c.label(disp_flats) for c in chord_sheet.bars[b].chords]
            if (chord_sheet and b < len(chord_sheet.bars))
            else []
        )
        bars.append(TabBar(b, t0, t1, ch_lbls, by_bar.get(b, [])))

    return TabData(
        title=title or manifest.title,
        project_id=manifest.project_id,
        stem_id=stem_id,
        stem_label=stem_label,
        tuning_id=eff_tuning,
        tuning_label=cfg["label"],
        instrument=cfg["instrument"],
        clef=cfg["clef"],
        string_names=list(cfg["names"]),
        string_midis=open_midis,
        capo=eff_capo,
        tab_mode=tab_mode,
        bpm=round(grid.bpm, 1),
        key_name=key_name,
        total_bars=total_bars,
        note_count=len(events),
        bars=bars,
    )


def render_ascii_tab(tab: TabData, bars_per_line: int = 4) -> str:
    """Render TabData as clean monospace ASCII guitar/bass tablature."""
    lines: list[str] = [
        tab.title,
        f"Instrument: {tab.tuning_label}  |  Stem: {tab.stem_label}  |  BPM: {tab.bpm}  |  Key: {tab.key_name}",
    ]
    if tab.capo > 0:
        lines.append(f"Capo: Fret {tab.capo} (fret numbers relative to capo)")
    lines.append("Legend: h = hammer-on, p = pull-off, / = slide")
    lines.append("=" * 84)
    lines.append("")

    n_str = len(tab.string_names)
    col_w = 2

    for start_b in range(0, tab.total_bars, bars_per_line):
        chunk = tab.bars[start_b:start_b + bars_per_line]
        if all(not b.events for b in chunk):
            lines.append(f"[Bars {start_b + 1}-{start_b + len(chunk)}: Rest / Tacet]")
            lines.append("")
            continue

        hdr = "   "
        for b in chunk:
            ch = " / ".join(c for c in b.chord_labels if c != "N.C.")
            tag = f"B{b.bar_idx + 1} {ch}".strip()
            bar_chars = 16 * col_w + 1
            hdr += tag[:bar_chars].ljust(bar_chars)
        lines.append(hdr.rstrip())

        str_rows = [f"{name:>2}|" for name in tab.string_names]
        for b in chunk:
            grid_chars = [["-" for _ in range(16 * col_w)] for _ in range(n_str)]
            for ev in b.events:
                step = ev.row - b.bar_idx * BAR
                if 0 <= step < 16 and 0 <= ev.string < n_str:
                    tok = f"{ev.tech}{ev.fret}"
                    pos = step * col_w
                    for ci, ch in enumerate(tok):
                        if pos + ci < len(grid_chars[ev.string]):
                            grid_chars[ev.string][pos + ci] = ch
            for s in range(n_str):
                str_rows[s] += "".join(grid_chars[s]) + "|"

        lines.extend(str_rows)
        lines.append("")

    return "\n".join(lines)
