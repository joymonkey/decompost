"""Module 2 (Score, Tab & Lyrics) analysis, transcription, rendering, and export package."""
from .chords import ChordSheetData, analyze_stem_chords, render_chord_sheet_txt
from .drums import DrumSheetData, build_drum_sheet, detect_drum_hits, get_or_detect_drum_hits, render_ascii_drum_tab
from .grid import BAR, NOTE_NAMES, ROWS_PER_BEAT, ScoreGrid, detect_key_from_stems
from .notation import export_drum_musicxml, export_musicxml
from .pdf import render_chord_sheet_pdf, render_drum_pdf, render_tab_pdf
from .tablature import TUNINGS, TabData, build_stem_tablature, render_ascii_tab
from .transcribe import get_or_transcribe_notes, has_cached_notes

__all__ = [
    "BAR",
    "NOTE_NAMES",
    "ROWS_PER_BEAT",
    "TUNINGS",
    "ChordSheetData",
    "DrumSheetData",
    "ScoreGrid",
    "TabData",
    "analyze_stem_chords",
    "build_drum_sheet",
    "build_stem_tablature",
    "detect_drum_hits",
    "detect_key_from_stems",
    "export_drum_musicxml",
    "export_musicxml",
    "get_or_detect_drum_hits",
    "get_or_transcribe_notes",
    "has_cached_notes",
    "render_ascii_drum_tab",
    "render_ascii_tab",
    "render_chord_sheet_pdf",
    "render_chord_sheet_txt",
    "render_drum_pdf",
    "render_tab_pdf",
]
