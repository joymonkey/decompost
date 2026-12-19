"""Standard music notation quantization & MusicXML 4.0 exporter.

Ported from discompile/notation.py for DECOMPOST Studio.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET

from .chords import ChordSheetData, ChordSymbol
from .grid import BAR
from .tablature import TabData, TabEvent

_MAJ_FIFTHS = {0: 0, 7: 1, 2: 2, 9: 3, 4: 4, 11: 5, 6: 6, 1: -5, 8: -4, 3: -3, 10: -2, 5: -1}
_MIN_FIFTHS = {9: 0, 4: 1, 11: 2, 6: 3, 1: 4, 8: 5, 3: 6, 10: -5, 5: -4, 0: -3, 7: -2, 2: -1}

_SHARP_PITCHES = [
    ("C", 0), ("C", 1), ("D", 0), ("D", 1), ("E", 0), ("F", 0),
    ("F", 1), ("G", 0), ("G", 1), ("A", 0), ("A", 1), ("B", 0),
]
_FLAT_PITCHES = [
    ("C", 0), ("D", -1), ("D", 0), ("E", -1), ("E", 0), ("F", 0),
    ("G", -1), ("G", 0), ("A", -1), ("A", 0), ("B", -1), ("B", 0),
]

_HARMONY_KINDS = {
    "maj": "major",
    "min": "minor",
    "5": "power",
    "7": "dominant",
    "m7": "minor-seventh",
    "maj7": "major-seventh",
    "sus4": "suspended-fourth",
    "sus2": "suspended-second",
    "dim": "diminished",
}

_DUR_TABLE = [
    (16, "whole", False),
    (12, "half", True),
    (8, "half", False),
    (6, "quarter", True),
    (4, "quarter", False),
    (3, "eighth", True),
    (2, "eighth", False),
    (1, "16th", False),
]


def split_duration(units: int) -> list[tuple[int, str, bool]]:
    out: list[tuple[int, str, bool]] = []
    rem = max(1, min(16, units))
    while rem > 0:
        for d, ntype, dotted in _DUR_TABLE:
            if d <= rem:
                out.append((d, ntype, dotted))
                rem -= d
                break
    return out


def midi_to_step_alter_octave(midi: int, use_flats: bool = False) -> tuple[str, int, int]:
    table = _FLAT_PITCHES if use_flats else _SHARP_PITCHES
    step, alter = table[midi % 12]
    octave = (midi // 12) - 1
    return step, alter, octave


def _add_harmony(measure: ET.Element, chord: ChordSymbol, use_flats: bool) -> None:
    if chord.is_nc:
        return
    harm = ET.SubElement(measure, "harmony")
    root_el = ET.SubElement(harm, "root")
    step, alter = (_FLAT_PITCHES if use_flats else _SHARP_PITCHES)[chord.root % 12]
    ET.SubElement(root_el, "root-step").text = step
    if alter != 0:
        ET.SubElement(root_el, "root-alter").text = str(alter)
    kind_el = ET.SubElement(harm, "kind")
    kind_el.text = _HARMONY_KINDS.get(chord.quality, "major")


def _add_rest(measure: ET.Element, units: int) -> None:
    for d, ntype, dotted in split_duration(units):
        note = ET.SubElement(measure, "note")
        ET.SubElement(note, "rest")
        ET.SubElement(note, "duration").text = str(d)
        ET.SubElement(note, "type").text = ntype
        if dotted:
            ET.SubElement(note, "dot")


def _add_chord_events(
    measure: ET.Element,
    events: list[TabEvent],
    dur_units: int,
    use_flats: bool,
    octave_shift: int = 0,
) -> None:
    parts = split_duration(dur_units)
    for p_idx, (d, ntype, dotted) in enumerate(parts):
        for e_idx, ev in enumerate(events):
            note = ET.SubElement(measure, "note")
            if e_idx > 0:
                ET.SubElement(note, "chord")
            pitch = ET.SubElement(note, "pitch")
            step, alter, octave = midi_to_step_alter_octave(ev.midi + octave_shift, use_flats)
            ET.SubElement(pitch, "step").text = step
            if alter != 0:
                ET.SubElement(pitch, "alter").text = str(alter)
            ET.SubElement(pitch, "octave").text = str(octave)
            ET.SubElement(note, "duration").text = str(d)
            if p_idx > 0:
                ET.SubElement(note, "tie", {"type": "stop"})
            if p_idx < len(parts) - 1:
                ET.SubElement(note, "tie", {"type": "start"})
            ET.SubElement(note, "type").text = ntype
            if dotted:
                ET.SubElement(note, "dot")

            notations = ET.SubElement(note, "notations")
            if p_idx > 0:
                ET.SubElement(notations, "tied", {"type": "stop"})
            if p_idx < len(parts) - 1:
                ET.SubElement(notations, "tied", {"type": "start"})
            tech = ET.SubElement(notations, "technical")
            ET.SubElement(tech, "string").text = str(ev.string + 1)
            ET.SubElement(tech, "fret").text = str(ev.fret)


def export_musicxml(tab: TabData, chord_sheet: ChordSheetData | None = None) -> str:
    """Generate a valid MusicXML 4.0 document string with chords, notes, and TAB markup."""
    root = ET.Element("score-partwise", {"version": "4.0"})

    work = ET.SubElement(root, "work")
    ET.SubElement(work, "work-title").text = tab.title

    ident = ET.SubElement(root, "identification")
    enc = ET.SubElement(ident, "encoding")
    ET.SubElement(enc, "software").text = "DECOMPOST Studio"

    plist = ET.SubElement(root, "part-list")
    sp = ET.SubElement(plist, "score-part", {"id": "P1"})
    ET.SubElement(sp, "part-name").text = f"{tab.instrument} ({tab.stem_label})"

    part = ET.SubElement(root, "part", {"id": "P1"})

    use_flats = chord_sheet.use_flats if chord_sheet else False
    key_root = chord_sheet.key_root if chord_sheet else 0
    key_mode = chord_sheet.key_mode if chord_sheet else "major"
    fifths = (_MAJ_FIFTHS if key_mode == "major" else _MIN_FIFTHS).get(key_root % 12, 0)
    oct_shift = 12 if tab.instrument == "Guitar" else 0

    for b in tab.bars:
        meas = ET.SubElement(part, "measure", {"number": str(b.bar_idx + 1)})
        if b.bar_idx == 0:
            attr = ET.SubElement(meas, "attributes")
            ET.SubElement(attr, "divisions").text = "4"
            key_el = ET.SubElement(attr, "key")
            ET.SubElement(key_el, "fifths").text = str(fifths)
            ET.SubElement(key_el, "mode").text = key_mode
            time_el = ET.SubElement(attr, "time")
            ET.SubElement(time_el, "beats").text = "4"
            ET.SubElement(time_el, "beat-type").text = "4"
            clef = ET.SubElement(attr, "clef")
            if tab.clef == "bass":
                ET.SubElement(clef, "sign").text = "F"
                ET.SubElement(clef, "line").text = "4"
            else:
                ET.SubElement(clef, "sign").text = "G"
                ET.SubElement(clef, "line").text = "2"
                if tab.instrument == "Guitar":
                    ET.SubElement(clef, "clef-octave-change").text = "-1"

            direction = ET.SubElement(meas, "direction", {"placement": "above"})
            dtype = ET.SubElement(direction, "direction-type")
            metro = ET.SubElement(dtype, "metronome")
            ET.SubElement(metro, "beat-unit").text = "quarter"
            ET.SubElement(metro, "per-minute").text = str(int(round(tab.bpm)))
            ET.SubElement(direction, "sound", {"tempo": f"{tab.bpm:.1f}"})

        bar_chords = (
            chord_sheet.bars[b.bar_idx].chords
            if (chord_sheet and b.bar_idx < len(chord_sheet.bars))
            else ()
        )
        by_step: dict[int, list[TabEvent]] = {}
        for ev in b.events:
            st = ev.row - b.bar_idx * BAR
            if 0 <= st < BAR:
                by_step.setdefault(st, []).append(ev)

        if not by_step:
            if bar_chords:
                _add_harmony(meas, bar_chords[0], use_flats)
            if len(bar_chords) == 2:
                _add_rest(meas, 8)
                _add_harmony(meas, bar_chords[1], use_flats)
                _add_rest(meas, 8)
            else:
                _add_rest(meas, 16)
            continue

        steps = sorted(by_step.keys())
        cur = 0
        chord0_added = False
        chord1_added = False

        def maybe_add_chord_at(pos: int) -> None:
            nonlocal chord0_added, chord1_added
            if bar_chords and not chord0_added and pos == 0:
                _add_harmony(meas, bar_chords[0], use_flats)
                chord0_added = True
            if len(bar_chords) == 2 and not chord1_added and pos >= 8:
                _add_harmony(meas, bar_chords[1], use_flats)
                chord1_added = True

        for idx, st in enumerate(steps):
            if st > cur:
                if len(bar_chords) == 2 and cur < 8 < st:
                    maybe_add_chord_at(cur)
                    _add_rest(meas, 8 - cur)
                    cur = 8
                    maybe_add_chord_at(8)
                    _add_rest(meas, st - 8)
                else:
                    maybe_add_chord_at(cur)
                    _add_rest(meas, st - cur)
                cur = st

            maybe_add_chord_at(st)
            nxt = steps[idx + 1] if idx + 1 < len(steps) else BAR
            max_dur = nxt - st
            ev_dur = max(e.length for e in by_step[st])
            dur = max(1, min(max_dur, ev_dur))
            _add_chord_events(meas, by_step[st], dur, use_flats, octave_shift=oct_shift)
            cur = st + dur

        if cur < BAR:
            if len(bar_chords) == 2 and not chord1_added and cur < 8:
                _add_rest(meas, 8 - cur)
                maybe_add_chord_at(8)
                _add_rest(meas, BAR - 8)
            else:
                maybe_add_chord_at(cur)
                _add_rest(meas, BAR - cur)

    ET.indent(root, space="  ")
    return '<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(root, encoding="unicode")


def export_drum_musicxml(sheet) -> str:
    """Generate a valid MusicXML 4.0 percussion score (GM channel 10) for a DrumSheetData."""
    from .drums import DRUM_KIT_META, DrumGridHit

    root = ET.Element("score-partwise", {"version": "4.0"})

    work = ET.SubElement(root, "work")
    ET.SubElement(work, "work-title").text = sheet.title

    ident = ET.SubElement(root, "identification")
    enc = ET.SubElement(ident, "encoding")
    ET.SubElement(enc, "software").text = "DECOMPOST Studio"

    plist = ET.SubElement(root, "part-list")
    sp = ET.SubElement(plist, "score-part", {"id": "P1"})
    ET.SubElement(sp, "part-name").text = f"Drum Kit ({sheet.stem_label})"

    # Declare score-instrument & midi-instrument (channel 10, midi-unpitched = GM + 1)
    inst_specs: list[tuple[str, str, int]] = []
    for p in sheet.active_pieces:
        m = DRUM_KIT_META[p]
        inst_specs.append((f"P1-I-{p}", m["label"], int(m["midi"])))
        if p == "hihat" and "midi_open" in m:
            inst_specs.append(("P1-I-hihat_open", "Hi-Hat (Open)", int(m["midi_open"])))

    for iid, ilabel, _gm in inst_specs:
        si = ET.SubElement(sp, "score-instrument", {"id": iid})
        ET.SubElement(si, "instrument-name").text = ilabel
    for iid, _ilabel, gm in inst_specs:
        mi = ET.SubElement(sp, "midi-instrument", {"id": iid})
        ET.SubElement(mi, "midi-channel").text = "10"
        ET.SubElement(mi, "midi-unpitched").text = str(gm + 1)

    part = ET.SubElement(root, "part", {"id": "P1"})

    for b in sheet.bars:
        meas = ET.SubElement(part, "measure", {"number": str(b.bar_idx + 1)})
        if b.bar_idx == 0:
            attr = ET.SubElement(meas, "attributes")
            ET.SubElement(attr, "divisions").text = "4"
            time_el = ET.SubElement(attr, "time")
            ET.SubElement(time_el, "beats").text = "4"
            ET.SubElement(time_el, "beat-type").text = "4"
            clef = ET.SubElement(attr, "clef")
            ET.SubElement(clef, "sign").text = "percussion"
            ET.SubElement(clef, "line").text = "2"

            direction = ET.SubElement(meas, "direction", {"placement": "above"})
            dtype = ET.SubElement(direction, "direction-type")
            metro = ET.SubElement(dtype, "metronome")
            ET.SubElement(metro, "beat-unit").text = "quarter"
            ET.SubElement(metro, "per-minute").text = str(int(round(sheet.bpm)))
            ET.SubElement(direction, "sound", {"tempo": f"{sheet.bpm:.1f}"})

        by_step: dict[int, list[DrumGridHit]] = {}
        for h in b.hits:
            if 0 <= h.step < BAR:
                by_step.setdefault(h.step, []).append(h)

        if not by_step:
            _add_rest(meas, 16)
            continue

        steps = sorted(by_step.keys())
        cur = 0
        for idx, st in enumerate(steps):
            if st > cur:
                _add_rest(meas, st - cur)
                cur = st
            nxt = steps[idx + 1] if idx + 1 < len(steps) else BAR
            dur = max(1, min(4, nxt - st))
            parts = split_duration(dur)
            for p_idx, (d, ntype, dotted) in enumerate(parts):
                for h_idx, h in enumerate(by_step[st]):
                    if p_idx > 0:
                        continue
                    note = ET.SubElement(meas, "note")
                    if h_idx > 0:
                        ET.SubElement(note, "chord")
                    m = DRUM_KIT_META[h.piece]
                    unp = ET.SubElement(note, "unpitched")
                    ET.SubElement(unp, "display-step").text = m["xml_step"]
                    ET.SubElement(unp, "display-octave").text = str(m["xml_oct"])
                    ET.SubElement(note, "duration").text = str(d)
                    iid = "P1-I-hihat_open" if (h.piece == "hihat" and h.symbol == "o") else f"P1-I-{h.piece}"
                    ET.SubElement(note, "instrument", {"id": iid})
                    ET.SubElement(note, "voice").text = "1"
                    ET.SubElement(note, "type").text = ntype
                    if dotted:
                        ET.SubElement(note, "dot")
                    if m["notehead"] == "x":
                        ET.SubElement(note, "notehead").text = "x"
                    elif m["notehead"] == "x_circle":
                        ET.SubElement(note, "notehead").text = "circle-x"
                    if h.symbol == "g":
                        ET.SubElement(note, "notehead", {"parentheses": "yes"}).text = "normal"
                    if h.symbol == "O":
                        notations = ET.SubElement(note, "notations")
                        arts = ET.SubElement(notations, "articulations")
                        ET.SubElement(arts, "accent")
            cur = st + dur

        if cur < BAR:
            _add_rest(meas, BAR - cur)

    ET.indent(root, space="  ")
    return '<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(root, encoding="unicode")
