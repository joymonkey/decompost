"""Pure-Python vector PDF 1.4 generator for DECOMPOST Module 2.

Ported from discompile/pdf.py:
  1. Guitar Chords, Fretboard Diagrams & Strumming Sheet PDF
  2. Guitar / Bass / Ukulele Tablature PDF
  3. Standard Music Notation + Synchronized TAB Lead Sheet PDF
"""
from __future__ import annotations

import math
import zlib

from .chords import (
    FLAT_MAJOR_KEYS,
    FLAT_MINOR_KEYS,
    FLAT_NAMES,
    SHARP_NAMES,
    ChordSheetData,
    ChordSymbol,
    get_guitar_voicing,
)
from .grid import BAR
from .notation import midi_to_step_alter_octave
from .tablature import TabData, TabEvent


def _pdf_escape(text: str) -> str:
    repl = {
        "\u2013": "-", "\u2014": "--", "\u2018": "'", "\u2019": "'",
        "\u201c": '"', "\u201d": '"', "\u2022": "-", "\u2192": "->",
        "\u00d7": "x", "\u00b7": "|", "\u266f": "#", "\u266d": "b",
    }
    for k, v in repl.items():
        text = text.replace(k, v)
    safe = text.encode("latin-1", errors="replace").decode("latin-1")
    return safe.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _fmt_mmss(sec: float) -> str:
    s = max(0, int(round(sec)))
    return f"{s // 60}:{s % 60:02d}"


class _PDFDoc:
    PAGE_W = 612.0
    PAGE_H = 792.0

    def __init__(self) -> None:
        self.pages: list[list[str]] = []
        self._cur: list[str] = []
        self.new_page()

    def new_page(self) -> None:
        self._cur = []
        self.pages.append(self._cur)

    def _y(self, y_top: float) -> float:
        return self.PAGE_H - y_top

    def rect(
        self,
        x: float,
        y_top: float,
        w: float,
        h: float,
        fill: tuple[float, float, float] | None = None,
        stroke: tuple[float, float, float] | None = None,
        lw: float = 0.75,
    ) -> None:
        y = self._y(y_top + h)
        cmds = ["q"]
        if fill is not None:
            cmds.append(f"{fill[0]:.3f} {fill[1]:.3f} {fill[2]:.3f} rg")
        if stroke is not None:
            cmds.append(f"{stroke[0]:.3f} {stroke[1]:.3f} {stroke[2]:.3f} RG {lw:.2f} w")
        cmds.append(f"{x:.2f} {y:.2f} {w:.2f} {h:.2f} re")
        cmds.append("B" if (fill and stroke) else ("f" if fill else "S"))
        cmds.append("Q")
        self._cur.append(" ".join(cmds))

    def line(
        self,
        x1: float,
        y1_top: float,
        x2: float,
        y2_top: float,
        color: tuple[float, float, float] = (0.2, 0.2, 0.2),
        lw: float = 0.75,
    ) -> None:
        self._cur.append(
            f"q {color[0]:.3f} {color[1]:.3f} {color[2]:.3f} RG {lw:.2f} w "
            f"{x1:.2f} {self._y(y1_top):.2f} m {x2:.2f} {self._y(y2_top):.2f} l S Q"
        )

    def ellipse(
        self,
        cx: float,
        cy_top: float,
        rx: float,
        ry: float,
        fill: tuple[float, float, float] | None = None,
        stroke: tuple[float, float, float] | None = None,
        lw: float = 0.8,
    ) -> None:
        cy = self._y(cy_top)
        kx, ky = 0.55228475 * rx, 0.55228475 * ry
        cmds = ["q"]
        if fill is not None:
            cmds.append(f"{fill[0]:.3f} {fill[1]:.3f} {fill[2]:.3f} rg")
        if stroke is not None:
            cmds.append(f"{stroke[0]:.3f} {stroke[1]:.3f} {stroke[2]:.3f} RG {lw:.2f} w")
        cmds.append(
            f"{cx + rx:.2f} {cy:.2f} m "
            f"{cx + rx:.2f} {cy + ky:.2f} {cx + kx:.2f} {cy + ry:.2f} {cx:.2f} {cy + ry:.2f} c "
            f"{cx - kx:.2f} {cy + ry:.2f} {cx - rx:.2f} {cy + ky:.2f} {cx - rx:.2f} {cy:.2f} c "
            f"{cx - rx:.2f} {cy - ky:.2f} {cx - kx:.2f} {cy - ry:.2f} {cx:.2f} {cy - ry:.2f} c "
            f"{cx + kx:.2f} {cy - ry:.2f} {cx + rx:.2f} {cy - ky:.2f} {cx + rx:.2f} {cy:.2f} c"
        )
        cmds.append("B" if (fill and stroke) else ("f" if fill else "S"))
        cmds.append("Q")
        self._cur.append(" ".join(cmds))

    def circle(self, cx: float, cy_top: float, r: float, fill=None, stroke=None, lw: float = 0.8) -> None:
        self.ellipse(cx, cy_top, r, r, fill=fill, stroke=stroke, lw=lw)

    def arrow_down(self, cx: float, y_top: float, h: float, color: tuple[float, float, float], lw: float = 1.3) -> None:
        y0, y1 = y_top, y_top + h
        self.line(cx, y0, cx, y1 - 1.5, color=color, lw=lw)
        self.line(cx - 3.2, y1 - 4.2, cx, y1, color=color, lw=lw)
        self.line(cx + 3.2, y1 - 4.2, cx, y1, color=color, lw=lw)

    def arrow_up(self, cx: float, y_top: float, h: float, color: tuple[float, float, float], lw: float = 1.3) -> None:
        y0, y1 = y_top, y_top + h
        self.line(cx, y0 + 1.5, cx, y1, color=color, lw=lw)
        self.line(cx - 3.2, y0 + 4.2, cx, y0, color=color, lw=lw)
        self.line(cx + 3.2, y0 + 4.2, cx, y0, color=color, lw=lw)

    def text(
        self,
        x: float,
        y_top: float,
        s: str,
        font: str = "F1",
        size: float = 10.0,
        color: tuple[float, float, float] = (0.1, 0.12, 0.16),
        align: str = "left",
    ) -> None:
        esc = _pdf_escape(s)
        if align != "left":
            scale = 0.60 if font in ("F4", "F5") else (0.56 if font == "F2" else 0.52)
            w = len(s) * size * scale
            if align == "center":
                x -= w * 0.5
            elif align == "right":
                x -= w
        self._cur.append(
            f"q {color[0]:.3f} {color[1]:.3f} {color[2]:.3f} rg "
            f"BT /{font} {size:.2f} Tf {x:.2f} {self._y(y_top):.2f} Td ({esc}) Tj ET Q"
        )

    def add_footers(self, left_text: str) -> None:
        total = len(self.pages)
        muted = (0.42, 0.48, 0.56)
        M = 40.0
        W = self.PAGE_W - 2 * M
        for idx, cmds in enumerate(self.pages):
            self._cur = cmds
            fy = self.PAGE_H - 24.0
            self.line(M, fy - 9, M + W, fy - 9, color=(0.85, 0.88, 0.92), lw=0.5)
            self.text(M, fy, left_text, font="F1", size=7.5, color=muted)
            self.text(M + W, fy, f"Page {idx + 1} of {total}", font="F1", size=7.5, color=muted, align="right")

    def build_bytes(self) -> bytes:
        fonts = [
            ("F1", "Helvetica"),
            ("F2", "Helvetica-Bold"),
            ("F3", "Helvetica-Oblique"),
            ("F4", "Courier"),
            ("F5", "Courier-Bold"),
        ]
        objects: list[bytes] = [b"<< /Type /Catalog /Pages 2 0 R >>", b""]
        font_refs = []
        for idx, (fname, basefont) in enumerate(fonts, start=3):
            objects.append(
                f"<< /Type /Font /Subtype /Type1 /BaseFont /{basefont} /Encoding /WinAnsiEncoding >>".encode("ascii")
            )
            font_refs.append(f"/{fname} {idx} 0 R")
        font_dict = "<< " + " ".join(font_refs) + " >>"

        page_ids = []
        for page_cmds in self.pages:
            comp = zlib.compress(("\n".join(page_cmds) + "\n").encode("latin-1", errors="replace"), level=6)
            cid = len(objects) + 1
            objects.append(
                f"<< /Length {len(comp)} /Filter /FlateDecode >>\nstream\n".encode("ascii") + comp + b"\nendstream"
            )
            pid = len(objects) + 1
            objects.append(
                f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {self.PAGE_W:.0f} {self.PAGE_H:.0f}] "
                f"/Resources << /Font {font_dict} >> /Contents {cid} 0 R >>".encode("ascii")
            )
            page_ids.append(pid)

        kids = " ".join(f"{pid} 0 R" for pid in page_ids)
        objects[1] = f"<< /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >>".encode("ascii")

        out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
        offsets = [0]
        for idx, obj in enumerate(objects, start=1):
            offsets.append(len(out))
            out.extend(f"{idx} 0 obj\n".encode("ascii"))
            out.extend(obj)
            out.extend(b"\nendobj\n")

        xref_pos = len(out)
        out.extend(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("ascii"))
        for off in offsets[1:]:
            out.extend(f"{off:010d} 00000 n \n".encode("ascii"))
        out.extend(
            f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii")
        )
        return bytes(out)


def _draw_chord_diagram(doc: _PDFDoc, x: float, y: float, chord: ChordSymbol, use_flats: bool) -> None:
    voicing = get_guitar_voicing(chord)
    grid_w, grid_h = 45.0, 44.0
    gx, gy = x + 12.0, y + 22.0
    str_dx, fret_dy = grid_w / 5.0, grid_h / 4.0
    ink, grid_col, accent = (0.10, 0.14, 0.22), (0.45, 0.50, 0.58), (0.04, 0.42, 0.68)

    doc.text(gx + grid_w * 0.5, y + 10.0, chord.label(use_flats), font="F2", size=10.5, color=ink, align="center")
    if voicing.base_fret == 1:
        doc.line(gx - 0.5, gy, gx + grid_w + 0.5, gy, color=ink, lw=2.4)
    else:
        doc.line(gx, gy, gx + grid_w, gy, color=grid_col, lw=0.8)
        doc.text(gx - 3.0, gy + fret_dy * 0.65, f"{voicing.base_fret}fr", font="F2", size=6.8, color=accent, align="right")

    for f in range(1, 5):
        doc.line(gx, gy + f * fret_dy, gx + grid_w, gy + f * fret_dy, color=grid_col, lw=0.65)
    for s in range(6):
        sx = gx + s * str_dx
        doc.line(sx, gy, sx, gy + grid_h, color=grid_col, lw=0.75 if s < 3 else 0.55)

    if voicing.barre is not None:
        bfret, s_from, s_to = voicing.barre
        rel = bfret - voicing.base_fret + 1
        if 1 <= rel <= 4:
            by = gy + (rel - 0.5) * fret_dy
            bx1, bx2 = gx + s_from * str_dx, gx + s_to * str_dx
            doc.rect(bx1 - 3.0, by - 2.8, (bx2 - bx1) + 6.0, 5.6, fill=ink)

    for s, fret in enumerate(voicing.frets):
        sx = gx + s * str_dx
        if fret == -1:
            my = gy - 5.5
            doc.line(sx - 2.2, my - 2.2, sx + 2.2, my + 2.2, color=(0.55, 0.25, 0.25), lw=0.9)
            doc.line(sx + 2.2, my - 2.2, sx - 2.2, my + 2.2, color=(0.55, 0.25, 0.25), lw=0.9)
        elif fret == 0:
            doc.circle(sx, gy - 5.5, 2.5, fill=None, stroke=ink, lw=0.85)
        else:
            rel = fret - voicing.base_fret + 1
            if 1 <= rel <= 4:
                doc.circle(sx, gy + (rel - 0.5) * fret_dy, 3.1, fill=ink)


def _draw_strum_widget(doc: _PDFDoc, x: float, y: float, w: float, strum: list[str], accents: list[bool], feel: str) -> float:
    h = 68.0
    doc.rect(x, y, w, h, fill=(0.95, 0.97, 0.99), stroke=(0.76, 0.83, 0.90), lw=0.8)
    doc.text(x + 10, y + 14, "PRIMARY STRUMMING PATTERN", font="F2", size=8.5, color=(0.04, 0.42, 0.68))
    doc.text(x + w - 10, y + 14, f"Feel: {feel}", font="F3", size=8.5, color=(0.30, 0.36, 0.44), align="right")

    beats = ["1", "&", "2", "&", "3", "&", "4", "&"]
    slot_w = min(46.0, (w - 190.0) / 8.0)
    gx0 = x + 16.0
    for i in range(8):
        cx = gx0 + (i + 0.5) * slot_w
        sym, is_acc = strum[i], accents[i]
        doc.text(cx, y + 29, beats[i], font="F2" if i % 2 == 0 else "F1", size=8.5,
                 color=(0.15, 0.20, 0.28) if i % 2 == 0 else (0.45, 0.52, 0.60), align="center")
        if sym == "D":
            col = (0.04, 0.42, 0.68) if is_acc else (0.12, 0.16, 0.24)
            doc.arrow_down(cx, y + 34, 14, color=col, lw=1.6 if is_acc else 1.2)
            doc.text(cx, y + 59, "D" + (">" if is_acc else ""), font="F2", size=9.0, color=col, align="center")
        elif sym == "U":
            col = (0.08, 0.50, 0.40) if is_acc else (0.16, 0.42, 0.36)
            doc.arrow_up(cx, y + 34, 14, color=col, lw=1.6 if is_acc else 1.2)
            doc.text(cx, y + 59, "U", font="F2", size=9.0, color=col, align="center")
        elif sym == "x":
            doc.text(cx, y + 46, "X", font="F2", size=11.0, color=(0.68, 0.22, 0.22), align="center")
            doc.text(cx, y + 59, "mute", font="F1", size=6.8, color=(0.58, 0.28, 0.28), align="center")
        else:
            doc.text(cx, y + 45, "-", font="F1", size=11.0, color=(0.65, 0.70, 0.76), align="center")

    lx = gx0 + 8 * slot_w + 14.0
    doc.line(lx - 8, y + 20, lx - 8, y + h - 8, color=(0.82, 0.86, 0.90), lw=0.6)
    doc.text(lx, y + 30, "D  = Downstroke", font="F1", size=7.8, color=(0.25, 0.30, 0.38))
    doc.text(lx, y + 41, "U  = Upstroke", font="F1", size=7.8, color=(0.25, 0.30, 0.38))
    doc.text(lx, y + 52, "X  = Muted chuck", font="F1", size=7.8, color=(0.25, 0.30, 0.38))
    doc.text(lx, y + 63, "-  = Ring / Rest", font="F1", size=7.8, color=(0.25, 0.30, 0.38))
    return h


def render_chord_sheet_pdf(sheet: ChordSheetData) -> bytes:
    doc = _PDFDoc()
    M, W, BOTTOM = 40.0, doc.PAGE_W - 80.0, doc.PAGE_H - 44.0
    ink, muted, accent = (0.10, 0.13, 0.19), (0.40, 0.46, 0.54), (0.04, 0.42, 0.68)

    key_names = FLAT_NAMES if sheet.use_flats else SHARP_NAMES
    key_str = f"{key_names[sheet.key_root % 12]} {sheet.key_mode.capitalize()}"
    played_root = (sheet.key_root - sheet.applied_capo) % 12
    disp_flats = (played_root in FLAT_MAJOR_KEYS) if sheet.key_mode == "major" else (played_root in FLAT_MINOR_KEYS)
    use_f = disp_flats if sheet.applied_capo > 0 else sheet.use_flats

    y = 34.0
    doc.rect(M, y, W, 64.0, fill=(0.09, 0.14, 0.22))
    doc.text(M + 14, y + 24, sheet.title[:56], font="F2", size=17.5, color=(1.0, 1.0, 1.0))
    doc.text(M + 14, y + 40, f"Chord & Strumming Sheet  |  Stem: {sheet.stem_label}", font="F1", size=9.2, color=(0.72, 0.86, 0.98))
    doc.text(M + 14, y + 54,
             f"Key: {key_str}   |   Tempo: {sheet.bpm:.1f} BPM   |   Time: {sheet.time_sig}   |   "
             f"Length: {sheet.total_bars} bars ({_fmt_mmss(sheet.duration)})",
             font="F2", size=8.5, color=(0.90, 0.94, 0.98))
    y += 72.0

    is_green = sheet.applied_capo == 0 and sheet.suggested_capo == 0
    doc.rect(M, y, W, 20.0,
             fill=(0.94, 0.97, 0.94) if is_green else (1.0, 0.97, 0.90),
             stroke=(0.78, 0.87, 0.78) if is_green else (0.92, 0.80, 0.55), lw=0.7)
    doc.text(M + 10, y + 13.5, f"Tuning & Capo:  {sheet.capo_note}", font="F2", size=8.5, color=(0.18, 0.24, 0.20))
    y += 28.0

    y += _draw_strum_widget(doc, M, y, W, sheet.primary_strum, sheet.primary_accents, sheet.primary_feel) + 12.0

    chords_to_show = sheet.unique_chords[:14]
    if chords_to_show:
        doc.text(M, y + 10, f"CHORD SHAPES USED ({len(sheet.unique_chords)} unique chords)", font="F2", size=9.0, color=accent)
        y += 16.0
        cols, row_h = 7, 78.0
        cell_w = W / cols
        for idx, ch in enumerate(chords_to_show):
            col = idx % cols
            if col == 0 and idx > 0:
                y += row_h
            if y + row_h > BOTTOM:
                doc.new_page()
                y = 42.0
            _draw_chord_diagram(doc, M + col * cell_w + (cell_w - 68.0) * 0.5, y, ch, use_f)
        y += row_h + 10.0

    if y + 60 > BOTTOM:
        doc.new_page()
        y = 42.0
    doc.text(M, y + 10, "FULL SONG CHORD PROGRESSION & STRUMMING CHART", font="F2", size=9.5, color=accent)
    doc.line(M, y + 14, M + W, y + 14, color=accent, lw=1.0)
    y += 22.0

    def ensure(needed: float) -> None:
        nonlocal y
        if y + needed > BOTTOM:
            doc.new_page()
            y = 42.0
            doc.text(M, y, f"{sheet.title[:50]} -- Chord Chart (continued)", font="F3", size=8.5, color=muted)
            doc.line(M, y + 5, M + W, y + 5, color=(0.82, 0.85, 0.90), lw=0.6)
            y += 16.0

    for sec in sheet.sections:
        n_rows = math.ceil(len(sec.bars) / 4)
        ensure(60.0)
        doc.rect(M, y, W, 20.0, fill=(0.92, 0.95, 0.98), stroke=(0.78, 0.84, 0.90), lw=0.6)
        doc.text(M + 8, y + 13.5, f"{sec.name.upper()}   (Bars {sec.start_bar + 1}-{sec.end_bar} | {_fmt_mmss(sec.start_sec)}-{_fmt_mmss(sec.end_sec)})",
                 font="F2", size=8.5, color=ink)
        doc.text(M + W - 8, y + 13.5, f"Strum: {' '.join(sec.strum_pattern)}", font="F5", size=8.2, color=accent, align="right")
        y += 22.0
        if sec.progression_summary and sec.progression_summary != "Rest / Tacet":
            doc.text(M + 6, y + 9, f"Pattern: {sec.progression_summary}    [{sec.strum_feel}]", font="F3", size=7.6, color=muted)
            y += 13.0

        bar_w, row_h = W / 4.0, 30.0
        for row_idx in range(n_rows):
            ensure(row_h + 4.0)
            row_bars = sec.bars[row_idx * 4:(row_idx + 1) * 4]
            doc.rect(M, y, bar_w * len(row_bars), row_h, fill=(1.0, 1.0, 1.0), stroke=(0.75, 0.80, 0.86), lw=0.6)
            for ci, bi in enumerate(row_bars):
                bx = M + ci * bar_w
                if ci > 0:
                    doc.line(bx, y, bx, y + row_h, color=(0.55, 0.62, 0.70), lw=0.8)
                doc.text(bx + 4, y + 9, f"B{bi.bar_idx + 1}", font="F1", size=6.6, color=(0.55, 0.60, 0.68))
                if len(bi.chords) == 1:
                    lbl = bi.chords[0].label(use_f)
                    doc.text(bx + bar_w * 0.5, y + 21, lbl, font="F2",
                             size=12.0 if not bi.chords[0].is_nc else 9.5,
                             color=muted if bi.chords[0].is_nc else ink, align="center")
                else:
                    l1, l2 = bi.chords[0].label(use_f), bi.chords[1].label(use_f)
                    doc.line(bx + bar_w * 0.5, y + 9, bx + bar_w * 0.5, y + row_h - 4, color=(0.86, 0.89, 0.93), lw=0.5)
                    doc.text(bx + bar_w * 0.25, y + 21, l1, font="F2", size=10.5, color=muted if bi.chords[0].is_nc else ink, align="center")
                    doc.text(bx + bar_w * 0.75, y + 21, l2, font="F2", size=10.5, color=muted if bi.chords[1].is_nc else ink, align="center")
            y += row_h
        y += 10.0

    doc.add_footers(f"DECOMPOST Studio  |  {sheet.title[:48]} ({sheet.stem_label})")
    return doc.build_bytes()


_STEP_DIATONIC = {"C": 0, "D": 1, "E": 2, "F": 3, "G": 4, "A": 5, "B": 6}


def _midi_to_staff_pos(midi: int, clef: str, use_flats: bool, oct_shift: int = 0) -> tuple[int, int]:
    step, alter, octave = midi_to_step_alter_octave(midi + oct_shift, use_flats)
    dia = octave * 7 + _STEP_DIATONIC[step]
    ref = 18 if clef == "bass" else 30
    return dia - ref, alter


def _draw_tab_system(
    doc: _PDFDoc,
    x: float,
    y_top: float,
    w: float,
    tab: TabData,
    bar_slice,
    include_notation: bool = False,
    use_flats: bool = False,
) -> float:
    ink = (0.10, 0.13, 0.19)
    staff_col = (0.42, 0.48, 0.56)
    accent = (0.04, 0.42, 0.68)
    n_str = len(tab.string_names)
    str_gap = 9.0
    tab_h = (n_str - 1) * str_gap
    label_w = 22.0
    body_x = x + label_w
    body_w = w - label_w
    bar_w = body_w / max(1, len(bar_slice))

    y = y_top
    for ci, b in enumerate(bar_slice):
        bx = body_x + ci * bar_w
        doc.text(bx + 2, y + 8, f"B{b.bar_idx + 1}", font="F1", size=6.8, color=(0.50, 0.55, 0.62))
        if b.chord_labels:
            if len(b.chord_labels) == 1:
                if b.chord_labels[0] != "N.C.":
                    doc.text(bx + 18, y + 9, b.chord_labels[0], font="F2", size=8.8, color=accent)
            else:
                if b.chord_labels[0] != "N.C.":
                    doc.text(bx + 18, y + 9, b.chord_labels[0], font="F2", size=8.4, color=accent)
                if b.chord_labels[1] != "N.C.":
                    doc.text(bx + bar_w * 0.5 + 4, y + 9, b.chord_labels[1], font="F2", size=8.4, color=accent)
    y += 14.0

    if include_notation:
        line_gap = 5.5
        staff_h = 4 * line_gap
        ny_top = y + 10.0
        ny_bot = ny_top + staff_h
        oct_shift = 12 if tab.instrument == "Guitar" else 0

        for i in range(5):
            ly = ny_top + i * line_gap
            doc.line(x, ly, x + w, ly, color=staff_col, lw=0.55)
        clef_txt = "F:" if tab.clef == "bass" else "G"
        doc.text(x + 4, ny_top + 15.5, clef_txt, font="F2", size=12.0, color=ink)
        if tab.instrument == "Guitar":
            doc.text(x + 6, ny_bot + 7.5, "8vb", font="F3", size=5.8, color=(0.45, 0.50, 0.58))

        for ci, b in enumerate(bar_slice):
            bx = body_x + ci * bar_w
            doc.line(bx, ny_top, bx, ny_bot, color=ink, lw=0.65)
            by_step: dict[int, list[TabEvent]] = {}
            for ev in b.events:
                st = ev.row - b.bar_idx * BAR
                if 0 <= st < BAR:
                    by_step.setdefault(st, []).append(ev)
            for st, evs in by_step.items():
                nx = bx + 8.0 + (st / 16.0) * (bar_w - 14.0)
                ys = []
                for ev in evs:
                    pos, alter = _midi_to_staff_pos(ev.midi, tab.clef, use_flats, oct_shift)
                    pos = max(-4, min(12, pos))
                    py = ny_bot - pos * (line_gap * 0.5)
                    ys.append(py)
                    if pos < 0:
                        for lp in range(-2, pos - 1, -2):
                            lly = ny_bot - lp * (line_gap * 0.5)
                            doc.line(nx - 4.5, lly, nx + 4.5, lly, color=staff_col, lw=0.5)
                    elif pos > 8:
                        for lp in range(10, pos + 1, 2):
                            lly = ny_bot - lp * (line_gap * 0.5)
                            doc.line(nx - 4.5, lly, nx + 4.5, lly, color=staff_col, lw=0.5)
                    if alter != 0:
                        doc.text(nx - 6.5, py + 2.2, "#" if alter > 0 else "b", font="F2", size=6.5, color=ink)
                    is_open = ev.length >= 8
                    doc.ellipse(nx, py, 2.7, 2.0, fill=None if is_open else ink, stroke=ink, lw=0.75)
                if ys:
                    avg_y = sum(ys) / len(ys)
                    stem_up = avg_y > (ny_top + staff_h * 0.5)
                    if stem_up:
                        doc.line(nx + 2.5, max(ys), nx + 2.5, min(ys) - 14.0, color=ink, lw=0.65)
                    else:
                        doc.line(nx - 2.5, min(ys), nx - 2.5, max(ys) + 14.0, color=ink, lw=0.65)

        doc.line(x + w, ny_top, x + w, ny_bot, color=ink, lw=0.9)
        y = ny_bot + 16.0

    ty_top = y
    ty_bot = ty_top + tab_h
    for s in range(n_str):
        sy = ty_top + s * str_gap
        doc.line(x, sy, x + w, sy, color=staff_col, lw=0.55)
        doc.text(x + 2, sy + 2.6, tab.string_names[s], font="F5", size=7.2, color=ink)

    doc.text(x + 12, ty_top + tab_h * 0.35, "T", font="F2", size=7.5, color=accent)
    doc.text(x + 12, ty_top + tab_h * 0.62, "A", font="F2", size=7.5, color=accent)
    doc.text(x + 12, ty_top + tab_h * 0.89, "B", font="F2", size=7.5, color=accent)

    for ci, b in enumerate(bar_slice):
        bx = body_x + ci * bar_w
        doc.line(bx, ty_top, bx, ty_bot, color=ink, lw=0.65)
        for ev in b.events:
            st = ev.row - b.bar_idx * BAR
            if 0 <= st < BAR and 0 <= ev.string < n_str:
                nx = bx + 8.0 + (st / 16.0) * (bar_w - 14.0)
                sy = ty_top + ev.string * str_gap
                tok = f"{ev.tech}{ev.fret}"
                bg_w = max(7.0, len(tok) * 4.8 + 2.0)
                doc.rect(nx - bg_w * 0.5, sy - 3.6, bg_w, 7.2, fill=(1.0, 1.0, 1.0))
                doc.text(nx, sy + 2.6, tok, font="F5", size=7.5, color=ink, align="center")

    doc.line(x + w, ty_top, x + w, ty_bot, color=ink, lw=0.9)
    return (ty_bot - y_top) + 14.0


def render_tab_pdf(tab: TabData, include_notation: bool = False, use_flats: bool = False) -> bytes:
    doc = _PDFDoc()
    M, W, BOTTOM = 40.0, doc.PAGE_W - 80.0, doc.PAGE_H - 44.0
    muted = (0.42, 0.48, 0.56)

    kind_title = "Standard Notation & TAB" if include_notation else f"{tab.instrument} Tablature (TAB)"
    y = 34.0
    doc.rect(M, y, W, 62.0, fill=(0.09, 0.14, 0.22))
    doc.text(M + 14, y + 23, tab.title[:56], font="F2", size=17.0, color=(1.0, 1.0, 1.0))
    doc.text(M + 14, y + 39, f"{kind_title}  |  {tab.tuning_label}  |  Stem: {tab.stem_label}", font="F1", size=9.0, color=(0.72, 0.86, 0.98))
    capo_txt = f"Capo Fret {tab.capo}" if tab.capo > 0 else "No Capo"
    doc.text(M + 14, y + 53,
             f"Key: {tab.key_name}   |   Tempo: {tab.bpm:.1f} BPM   |   {capo_txt}   |   "
             f"{tab.total_bars} bars ({tab.note_count} notes)   |   h=hammer  p=pull-off  /=slide",
             font="F2", size=8.0, color=(0.90, 0.94, 0.98))
    y += 74.0

    bars_per_sys = 4
    est_sys_h = 128.0 if include_notation else 76.0

    for start_b in range(0, tab.total_bars, bars_per_sys):
        chunk = tab.bars[start_b:start_b + bars_per_sys]
        if all(not b.events for b in chunk):
            if y + 18.0 > BOTTOM:
                doc.new_page()
                y = 42.0
            doc.rect(M, y, W, 16.0, fill=(0.96, 0.97, 0.98), stroke=(0.86, 0.89, 0.92), lw=0.5)
            doc.text(M + 8, y + 11, f"Bars {start_b + 1}-{start_b + len(chunk)}:  Rest / Tacet", font="F3", size=8.0, color=muted)
            y += 22.0
            continue

        if y + est_sys_h > BOTTOM:
            doc.new_page()
            y = 42.0
            doc.text(M, y, f"{tab.title[:50]} -- {kind_title} (continued)", font="F3", size=8.5, color=muted)
            doc.line(M, y + 5, M + W, y + 5, color=(0.82, 0.85, 0.90), lw=0.6)
            y += 16.0

        y += _draw_tab_system(doc, M, y, W, tab, chunk, include_notation=include_notation, use_flats=use_flats)

    doc.add_footers(f"DECOMPOST Studio  |  {tab.title[:48]} ({tab.tuning_label})")
    return doc.build_bytes()


# --------------------------------------------------------------------------- 4. Drum Notation PDF (5-Line Staff & Drum TAB)

def _draw_drum_x_notehead(doc: _PDFDoc, cx: float, cy: float, r: float = 2.4, color=(0.10, 0.13, 0.19), circled: bool = False) -> None:
    doc.line(cx - r, cy - r, cx + r, cy + r, color=color, lw=0.95)
    doc.line(cx - r, cy + r, cx + r, cy - r, color=color, lw=0.95)
    if circled:
        doc.circle(cx, cy, r + 1.4, fill=None, stroke=color, lw=0.7)


def _draw_drum_groove_widget(doc: _PDFDoc, x: float, y: float, w: float, sheet) -> float:
    from .drums import DRUM_KIT_META

    pieces = sheet.active_pieces[:5]
    row_h = 9.5
    h = 26.0 + len(pieces) * row_h + 6.0
    doc.rect(x, y, w, h, fill=(0.95, 0.97, 0.99), stroke=(0.76, 0.83, 0.90), lw=0.8)
    doc.text(x + 10, y + 13, "PRIMARY 1-BAR GROOVE PATTERN", font="F2", size=8.2, color=(0.04, 0.42, 0.68))
    doc.text(x + w - 10, y + 13, f"Feel: {sheet.primary_feel}", font="F3", size=8.0, color=(0.30, 0.36, 0.44), align="right")

    counts = list("1e&a2e&a3e&a4e&a")
    gx0 = x + 32.0
    slot_w = min(22.0, (w - 170.0) / 16.0)
    for i, c in enumerate(counts):
        doc.text(gx0 + (i + 0.5) * slot_w, y + 23, c, font="F2" if i % 4 == 0 else "F1", size=6.8,
                 color=(0.15, 0.20, 0.28) if i % 4 == 0 else (0.48, 0.54, 0.62), align="center")

    for r_i, p in enumerate(pieces):
        ry = y + 32.0 + r_i * row_h
        code = DRUM_KIT_META[p]["code"]
        doc.text(x + 12, ry, code, font="F5", size=7.2, color=(0.15, 0.20, 0.28))
        row_vals = sheet.primary_groove.get(p, ["-"] * 16)
        for i in range(16):
            sym = row_vals[i]
            cx = gx0 + (i + 0.5) * slot_w
            col = (0.04, 0.42, 0.68) if sym in ("X", "O") else ((0.10, 0.14, 0.22) if sym != "-" else (0.72, 0.76, 0.82))
            doc.text(cx, ry, sym, font="F5", size=7.2, color=col, align="center")

    lx = gx0 + 16 * slot_w + 16.0
    doc.line(lx - 8, y + 20, lx - 8, y + h - 6, color=(0.82, 0.86, 0.90), lw=0.6)
    doc.text(lx, y + 31, "X = Crash   x = Closed HH/Ride", font="F1", size=6.9, color=(0.25, 0.30, 0.38))
    doc.text(lx, y + 41, "o = Hit / Open HH   O = Accent", font="F1", size=6.9, color=(0.25, 0.30, 0.38))
    doc.text(lx, y + 51, "g = Ghost snare   - = Rest", font="F1", size=6.9, color=(0.25, 0.30, 0.38))
    return h


def _draw_drum_system(
    doc: _PDFDoc,
    x: float,
    y_top: float,
    w: float,
    sheet,
    bar_slice,
    include_staff: bool = True,
    include_tab: bool = True,
) -> float:
    from .drums import DRUM_KIT_META

    ink = (0.10, 0.13, 0.19)
    staff_col = (0.42, 0.48, 0.56)
    accent = (0.04, 0.42, 0.68)
    label_w = 24.0
    body_x = x + label_w
    body_w = w - label_w
    bar_w = body_w / max(1, len(bar_slice))

    y = y_top
    for ci, b in enumerate(bar_slice):
        bx = body_x + ci * bar_w
        doc.text(bx + 2, y + 8, f"B{b.bar_idx + 1}", font="F2", size=6.8, color=(0.45, 0.50, 0.58))
    y += 12.0

    if include_staff:
        line_gap = 5.6
        staff_h = 4 * line_gap
        ny_top = y + 10.0
        ny_bot = ny_top + staff_h

        for i in range(5):
            ly = ny_top + i * line_gap
            doc.line(x, ly, x + w, ly, color=staff_col, lw=0.55)
        # Percussion clef (two vertical bars)
        doc.rect(x + 7.0, ny_top + line_gap, 2.2, 2.0 * line_gap, fill=ink)
        doc.rect(x + 11.4, ny_top + line_gap, 2.2, 2.0 * line_gap, fill=ink)

        for ci, b in enumerate(bar_slice):
            bx = body_x + ci * bar_w
            doc.line(bx, ny_top, bx, ny_bot, color=ink, lw=0.7)
            hands_by_step: dict[int, list] = {}
            feet_by_step: dict[int, list] = {}
            for h in b.hits:
                m = DRUM_KIT_META[h.piece]
                if m["voice"] == "feet":
                    feet_by_step.setdefault(h.step, []).append(h)
                else:
                    hands_by_step.setdefault(h.step, []).append(h)

            for st, hs in hands_by_step.items():
                nx = bx + 7.0 + (st / 16.0) * (bar_w - 13.0)
                ys = []
                for h in hs:
                    m = DRUM_KIT_META[h.piece]
                    pos = int(m["staff_pos"])
                    py = ny_bot - pos * (line_gap * 0.5)
                    ys.append(py)
                    if pos > 8:
                        doc.line(nx - 4.2, ny_top - line_gap, nx + 4.2, ny_top - line_gap, color=staff_col, lw=0.5)
                    if m["notehead"] == "x_circle":
                        _draw_drum_x_notehead(doc, nx, py, r=2.3, color=ink, circled=True)
                    elif m["notehead"] == "x":
                        _draw_drum_x_notehead(doc, nx, py, r=2.2, color=ink, circled=False)
                        if h.piece == "hihat" and h.symbol == "o":
                            doc.circle(nx, py - 5.2, 1.8, fill=None, stroke=accent, lw=0.65)
                    else:
                        doc.ellipse(nx, py, 2.5, 1.9, fill=ink, stroke=ink, lw=0.6)
                        if h.symbol == "g":
                            doc.text(nx - 5.2, py + 2.0, "(", font="F1", size=6.8, color=(0.35, 0.40, 0.48))
                            doc.text(nx + 3.2, py + 2.0, ")", font="F1", size=6.8, color=(0.35, 0.40, 0.48))
                    if h.symbol == "O":
                        doc.text(nx, min(ys) - 4.5, ">", font="F2", size=7.2, color=accent, align="center")
                if ys:
                    doc.line(nx + 2.4, max(ys), nx + 2.4, min(ys) - 12.0, color=ink, lw=0.6)

            for st, fs in feet_by_step.items():
                nx = bx + 7.0 + (st / 16.0) * (bar_w - 13.0)
                for h in fs:
                    pos = int(DRUM_KIT_META[h.piece]["staff_pos"])
                    py = ny_bot - pos * (line_gap * 0.5)
                    doc.ellipse(nx, py, 2.5, 1.9, fill=ink, stroke=ink, lw=0.6)
                    doc.line(nx - 2.4, py, nx - 2.4, py + 11.5, color=ink, lw=0.6)

        doc.line(x + w, ny_top, x + w, ny_bot, color=ink, lw=0.9)
        y = ny_bot + 16.0

    if include_tab:
        pieces = sheet.active_pieces
        row_gap = 8.4
        tab_h = (len(pieces) - 1) * row_gap
        ty_top = y + 4.0
        ty_bot = ty_top + tab_h

        for r_i, p in enumerate(pieces):
            sy = ty_top + r_i * row_gap
            doc.line(x, sy, x + w, sy, color=(0.68, 0.73, 0.80), lw=0.45)
            doc.text(x + 2, sy + 2.5, DRUM_KIT_META[p]["code"], font="F5", size=7.0, color=ink)

        counts = list("1e&a2e&a3e&a4e&a")
        for ci, b in enumerate(bar_slice):
            bx = body_x + ci * bar_w
            doc.line(bx, ty_top, bx, ty_bot, color=ink, lw=0.7)
            for i, c in enumerate(counts):
                cx = bx + 6.0 + (i / 16.0) * (bar_w - 10.0)
                doc.text(cx, ty_top - 4.0, c, font="F2" if i % 4 == 0 else "F1", size=5.2,
                         color=(0.32, 0.38, 0.46) if i % 4 == 0 else (0.58, 0.64, 0.70), align="center")
            for h in b.hits:
                if h.piece not in pieces:
                    continue
                r_i = pieces.index(h.piece)
                nx = bx + 6.0 + (h.step / 16.0) * (bar_w - 10.0)
                sy = ty_top + r_i * row_gap
                doc.rect(nx - 3.2, sy - 3.2, 6.4, 6.4, fill=(1.0, 1.0, 1.0))
                col = accent if h.symbol in ("X", "O") else ink
                doc.text(nx, sy + 2.4, h.symbol, font="F5", size=6.8, color=col, align="center")

        doc.line(x + w, ty_top, x + w, ty_bot, color=ink, lw=0.9)
        y = ty_bot + 14.0

    return y - y_top


def render_drum_pdf(sheet, include_staff: bool = True, include_tab: bool = True) -> bytes:
    """Render Drum Notation PDF: 5-Line Percussion Staff, Drum TAB, or both synchronized."""
    doc = _PDFDoc()
    M, W, BOTTOM = 40.0, doc.PAGE_W - 80.0, doc.PAGE_H - 44.0
    muted = (0.42, 0.48, 0.56)

    if include_staff and include_tab:
        kind_title = "Drum Notation (5-Line Staff & Drum TAB)"
    elif include_staff:
        kind_title = "5-Line Drum Staff (Percussion Clef)"
    else:
        kind_title = "Drum Kit TAB"

    y = 34.0
    doc.rect(M, y, W, 62.0, fill=(0.09, 0.14, 0.22))
    doc.text(M + 14, y + 23, sheet.title[:56], font="F2", size=17.0, color=(1.0, 1.0, 1.0))
    doc.text(M + 14, y + 39, f"{kind_title}  |  Stem: {sheet.stem_label}", font="F1", size=9.0, color=(0.72, 0.86, 0.98))
    doc.text(
        M + 14,
        y + 53,
        f"Tempo: {sheet.bpm:.1f} BPM   |   Time: {sheet.time_sig}   |   {sheet.total_bars} bars ({sheet.hit_count} hits)   |   Sensitivity: {sheet.sensitivity}   |   Kit: {sheet.kit_mode}",
        font="F2",
        size=8.0,
        color=(0.90, 0.94, 0.98),
    )
    y += 72.0

    y += _draw_drum_groove_widget(doc, M, y, W, sheet) + 14.0

    bars_per_sys = 4
    est_sys_h = (56.0 if include_staff else 0.0) + (24.0 + len(sheet.active_pieces) * 8.4 if include_tab else 0.0) + 18.0

    for start_b in range(0, sheet.total_bars, bars_per_sys):
        chunk = sheet.bars[start_b:start_b + bars_per_sys]
        if all(not b.hits for b in chunk):
            if y + 18.0 > BOTTOM:
                doc.new_page()
                y = 42.0
            doc.rect(M, y, W, 16.0, fill=(0.96, 0.97, 0.98), stroke=(0.86, 0.89, 0.92), lw=0.5)
            doc.text(M + 8, y + 11, f"Bars {start_b + 1}-{start_b + len(chunk)}:  Rest / Tacet", font="F3", size=8.0, color=muted)
            y += 22.0
            continue

        if y + est_sys_h > BOTTOM:
            doc.new_page()
            y = 42.0
            doc.text(M, y, f"{sheet.title[:50]} -- {kind_title} (continued)", font="F3", size=8.5, color=muted)
            doc.line(M, y + 5, M + W, y + 5, color=(0.82, 0.85, 0.90), lw=0.6)
            y += 16.0

        y += _draw_drum_system(doc, M, y, W, sheet, chunk, include_staff=include_staff, include_tab=include_tab)

    doc.add_footers(f"DECOMPOST Studio  |  {sheet.title[:48]} ({sheet.stem_label})")
    return doc.build_bytes()
