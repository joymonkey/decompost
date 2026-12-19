"""Module 2 (Score, Tab & Lyrics) analysis, transcription, rendering, and export package."""
from .chords import ChordSheetData, analyze_stem_chords, render_chord_sheet_txt
from .grid import BAR, NOTE_NAMES, ROWS_PER_BEAT, ScoreGrid, detect_key_from_stems
from .notation import export_musicxml
from .pdf import render_chord_sheet_pdf, render_tab_pdf
from .tablature import TUNINGS, TabData, build_stem_tablature, render_ascii_tab
from .transcribe import get_or_transcribe_notes, has_cached_notes

__all__ = [
    "BAR",
    "NOTE_NAMES",
    "ROWS_PER_BEAT",
    "TUNINGS",
    "ChordSheetData",
    "ScoreGrid",
    "TabData",
    "analyze_stem_chords",
    "build_stem_tablature",
    "detect_key_from_stems",
    "export_musicxml",
    "get_or_transcribe_notes",
    "has_cached_notes",
    "render_ascii_tab",
    "render_chord_sheet_pdf",
    "render_chord_sheet_txt",
    "render_tab_pdf",
]
