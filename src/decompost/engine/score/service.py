"""Module 2 high-level orchestrator consuming Module 1's FinalizedManifest contract."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

from ...config import STEM_META
from ...models.project import FinalizedManifest, FinalizedStemEntry, ProjectState
from ...models.score import ScoreSheetMeta, ScoreWorkspace
from ..separator import now_iso
from .chords import ChordSheetData, analyze_stem_chords, render_chord_sheet_txt
from .drums import DrumSheetData, build_drum_sheet, get_or_detect_drum_hits, render_ascii_drum_tab
from .grid import NOTE_NAMES, ScoreGrid, detect_key_from_stems
from .notation import export_drum_musicxml, export_musicxml
from .pdf import render_chord_sheet_pdf, render_drum_pdf, render_tab_pdf
from .tablature import TUNINGS, TabData, build_stem_tablature, render_ascii_tab
from .transcribe import get_or_transcribe_notes, load_cached_notes_if_present

SCORE_FORMATS_CATALOG: list[dict] = [
    {
        "id": "chords",
        "label": "Chords & Strumming",
        "status": "active",
        "description": "Whole-song chord progression, strumming pattern, Capo Advisor, fretboard diagrams & PDF/TXT export.",
    },
    {
        "id": "tab",
        "label": "Guitar / Bass TAB",
        "status": "active",
        "description": "Fretboard tablature with Basic Pitch polyphonic & GPU CREPE lead transcription, SVG view, PDF & MusicXML 4.0.",
    },
    {
        "id": "drums",
        "label": "Drum Notation (Staff & TAB)",
        "status": "active",
        "description": "5-line Percussion Staff & Drum TAB grid (Kick, Snare, Hi-Hat, Crash, Ride, Toms) with PDF, TXT & MusicXML 4.0.",
    },
    {
        "id": "sheet_music",
        "label": "Sheet Music (Full Staff)",
        "status": "planned",
        "description": "Dedicated multi-voice treble/bass/grand-staff engraving (Coming Soon).",
    },
    {
        "id": "vocal_lyrics",
        "label": "Vocal Timing & Lyrics",
        "status": "planned",
        "description": "Voice-to-text lyric transcription aligned to vocal phrasing and bar grid (Coming Soon).",
    },
    {
        "id": "midi",
        "label": "MIDI / Piano Roll",
        "status": "planned",
        "description": "Interactive piano roll editor and Standard MIDI File (.mid) export (Coming Soon).",
    },
]

CHORD_DETAILS_CATALOG: list[dict] = [
    {"id": "simple", "label": "Simple (Triads)"},
    {"id": "standard", "label": "Standard (Triads + 5 / 7)"},
    {"id": "detailed", "label": "Detailed (Extensions)"},
]

TAB_MODES_CATALOG: list[dict] = [
    {"id": "poly", "label": "Polyphonic (Chords + Riffs)"},
    {"id": "lead", "label": "Single-Note Lead (CREPE GPU)"},
]

DRUM_SENSITIVITIES_CATALOG: list[dict] = [
    {"id": "tight", "label": "Tight (Core Groove Only)"},
    {"id": "standard", "label": "Standard (Balanced Kit)"},
    {"id": "detailed", "label": "Detailed (Includes Ghost Notes)"},
]

DRUM_KIT_MODES_CATALOG: list[dict] = [
    {"id": "full", "label": "Full Kit (Cymbals + Toms)"},
    {"id": "core", "label": "Core 4-Piece (Crash/HH/Snare/Kick)"},
]


def load_finalized_manifest(project_dir: Path) -> FinalizedManifest | None:
    """Strictly read Module 1's finalized handoff manifest (never raw_passes or rendered_stems)."""
    man_path = project_dir / "finalized" / "manifest.json"
    if not man_path.exists():
        return None
    try:
        return FinalizedManifest.model_validate_json(man_path.read_text(encoding="utf-8"))
    except Exception:
        return None


def recommend_for_stem(stem: FinalizedStemEntry) -> dict:
    role = stem.role
    if role == "bass":
        return {
            "recommended_formats": ["tab"],
            "default_format": "tab",
            "default_tuning": "bass_std",
            "default_tab_mode": "lead",
            "hint": "Best for Bass TAB (single-note groove)",
        }
    if role == "guitar":
        return {
            "recommended_formats": ["chords", "tab"],
            "default_format": "chords",
            "default_tuning": "guitar_std",
            "default_tab_mode": "poly",
            "hint": "Great for Chords & Strumming or Guitar TAB",
        }
    if role in ("keys", "accompaniment.full", "mix.full"):
        return {
            "recommended_formats": ["chords", "tab"],
            "default_format": "chords",
            "default_tuning": "guitar_std",
            "default_tab_mode": "poly",
            "hint": "Great for whole-song Chords & Strumming",
        }
    if role.startswith("synth"):
        return {
            "recommended_formats": ["chords", "tab"],
            "default_format": "chords",
            "default_tuning": "guitar_std",
            "default_tab_mode": "lead",
            "hint": "Works for Chords or Lead TAB",
        }
    if role.startswith("vocals"):
        return {
            "recommended_formats": ["tab"],
            "default_format": "tab",
            "default_tuning": "guitar_std",
            "default_tab_mode": "lead",
            "hint": "Vocal Lyrics coming soon — melody TAB available now",
        }
    if role.startswith("drums"):
        return {
            "recommended_formats": ["drums"],
            "default_format": "drums",
            "default_tuning": "guitar_std",
            "default_tab_mode": "poly",
            "hint": "Best for Drum Notation (5-Line Staff & Drum TAB)",
        }
    return {
        "recommended_formats": ["chords", "tab"],
        "default_format": "chords",
        "default_tuning": "guitar_std",
        "default_tab_mode": "poly",
        "hint": "Convert to Chords or TAB",
    }


def _find_manifest_stem(manifest: FinalizedManifest, stem_id: str) -> FinalizedStemEntry | None:
    for s in manifest.stems:
        if s.id == stem_id:
            return s
    return None


def _find_bass_path(project_dir: Path, manifest: FinalizedManifest, target_stem_id: str) -> Path | None:
    for s in manifest.stems:
        if s.role == "bass" and s.id != target_stem_id:
            p = project_dir / "finalized" / s.path
            if p.exists():
                return p
    return None


def sheet_json_path(project_dir: Path, sheet_id: str) -> Path:
    return project_dir / "score" / "sheets" / f"{sheet_id}.json"


def ensure_workspace_key(
    project_dir: Path, manifest: FinalizedManifest, ws: ScoreWorkspace
) -> ScoreWorkspace:
    if not ws.key_detected or (ws.finalized_at_snapshot != manifest.finalized_at and len(ws.sheets) == 0):
        root, mode = detect_key_from_stems(project_dir / "finalized", manifest)
        ws.key_root = root
        ws.key_mode = mode
        ws.key_detected = True
        ws.finalized_at_snapshot = manifest.finalized_at
        ws.save(project_dir)
    elif not ws.finalized_at_snapshot:
        ws.finalized_at_snapshot = manifest.finalized_at
        ws.save(project_dir)
    return ws


def compute_sheet_data(
    project_dir: Path,
    manifest: FinalizedManifest,
    ws: ScoreWorkspace,
    sheet_meta: ScoreSheetMeta,
    progress_cb: Callable[[int, str, str], None] | None = None,
) -> tuple[ChordSheetData | None, TabData | None, DrumSheetData | None]:
    stem = _find_manifest_stem(manifest, sheet_meta.stem_id)
    if stem is None:
        raise FileNotFoundError(f"Stem '{sheet_meta.stem_id}' is not present in finalized/manifest.json")

    fin_dir = project_dir / "finalized"
    stem_path = fin_dir / stem.path
    bass_path = _find_bass_path(project_dir, manifest, stem.id)
    grid = ScoreGrid.from_manifest(manifest)
    cfg = sheet_meta.settings

    if sheet_meta.format == "drums":
        raw_hits = get_or_detect_drum_hits(
            project_dir=project_dir,
            manifest=manifest,
            stem=stem,
            progress_cb=progress_cb,
        )
        if progress_cb:
            progress_cb(78, "Building drum staff & TAB grid...", stem.label)
        drums = build_drum_sheet(
            hits=raw_hits,
            grid=grid,
            manifest=manifest,
            stem_id=stem.id,
            stem_label=stem.label,
            sensitivity=cfg.drum_sensitivity,
            kit_mode=cfg.drum_kit_mode,
            title=manifest.title,
        )
        return None, None, drums

    if sheet_meta.format == "chords":
        if progress_cb:
            progress_cb(40, "Analyzing chords & strumming...", stem.label)
        cached_poly = load_cached_notes_if_present(project_dir, manifest, stem.id, "poly")
        chords = analyze_stem_chords(
            stem_path=stem_path,
            stem_id=stem.id,
            stem_label=stem.label,
            stem_role=stem.role,
            manifest=manifest,
            grid=grid,
            key_root=ws.key_root,
            key_mode=ws.key_mode,
            capo=cfg.capo,
            detail=cfg.chord_detail,
            chord_overrides=cfg.chord_overrides,
            section_labels=cfg.section_labels,
            bass_path=bass_path,
            cached_notes=cached_poly,
            title=manifest.title,
        )
        return chords, None, None

    # TAB sheet
    notes = get_or_transcribe_notes(
        project_dir=project_dir,
        manifest=manifest,
        stem=stem,
        mode=cfg.tab_mode,
        progress_cb=progress_cb,
    )
    chord_sheet: ChordSheetData | None = None
    if not stem.role.startswith("drums"):
        if progress_cb:
            progress_cb(72, "Syncing chord symbols...", stem.label)
        chord_sheet = analyze_stem_chords(
            stem_path=stem_path,
            stem_id=stem.id,
            stem_label=stem.label,
            stem_role=stem.role,
            manifest=manifest,
            grid=grid,
            key_root=ws.key_root,
            key_mode=ws.key_mode,
            capo=0 if TUNINGS.get(cfg.tuning, {}).get("instrument") == "Bass" else cfg.capo,
            detail=cfg.chord_detail,
            chord_overrides=cfg.chord_overrides,
            section_labels=cfg.section_labels,
            bass_path=bass_path,
            cached_notes=notes,
            title=manifest.title,
        )

    if progress_cb:
        progress_cb(86, "Arranging fretboard fingering...", TUNINGS.get(cfg.tuning, {}).get("label", cfg.tuning))
    tab = build_stem_tablature(
        notes=notes,
        grid=grid,
        manifest=manifest,
        stem_id=stem.id,
        stem_label=stem.label,
        stem_role=stem.role,
        tuning_id=cfg.tuning,
        capo=cfg.capo,
        tab_mode=cfg.tab_mode,
        key_root=ws.key_root,
        key_mode=ws.key_mode,
        chord_sheet=chord_sheet,
        title=manifest.title,
    )
    return chord_sheet, tab, None


def save_sheet_payload(
    project_dir: Path,
    sheet_meta: ScoreSheetMeta,
    chords: ChordSheetData | None,
    tab: TabData | None,
    drums: DrumSheetData | None = None,
) -> dict:
    payload = {
        "meta": sheet_meta.model_dump(),
        "chords": chords.to_dict() if chords is not None else None,
        "tab": tab.to_dict() if tab is not None else None,
        "drums": drums.to_dict() if drums is not None else None,
    }
    sp = sheet_json_path(project_dir, sheet_meta.id)
    sp.parent.mkdir(parents=True, exist_ok=True)
    sp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def load_sheet_payload(
    project_dir: Path,
    manifest: FinalizedManifest | None,
    ws: ScoreWorkspace,
    sheet_meta: ScoreSheetMeta,
) -> dict:
    sp = sheet_json_path(project_dir, sheet_meta.id)
    if sp.exists():
        data = json.loads(sp.read_text(encoding="utf-8"))
        data["meta"] = sheet_meta.model_dump()
        data.setdefault("drums", None)
        if manifest is not None:
            if data.get("chords") is not None:
                data["chords"]["title"] = manifest.title
            if data.get("tab") is not None:
                data["tab"]["title"] = manifest.title
            if data.get("drums") is not None:
                data["drums"]["title"] = manifest.title
        return data
    if manifest is None:
        return {"meta": sheet_meta.model_dump(), "chords": None, "tab": None, "drums": None}
    chords, tab, drums = compute_sheet_data(project_dir, manifest, ws, sheet_meta)
    return save_sheet_payload(project_dir, sheet_meta, chords, tab, drums)


def get_score_workspace_payload(project_dir: Path, state: ProjectState) -> dict:
    manifest = load_finalized_manifest(project_dir)
    ws = ScoreWorkspace.load(project_dir)
    has_unfinalized_edits = bool(
        manifest is not None and (state.finalized_at is None or state.finalized_at != manifest.finalized_at)
    )

    stem_options: list[dict] = []
    if manifest is not None:
        for s in manifest.stems:
            meta = STEM_META.get(s.id, {})
            rec = recommend_for_stem(s)
            stem_options.append(
                {
                    "id": s.id,
                    "label": s.label,
                    "role": s.role,
                    "color": meta.get("color", "#38bdf8"),
                    "rms_db": s.rms_db,
                    **rec,
                }
            )

    return {
        "is_finalized": manifest is not None,
        "has_unfinalized_edits": has_unfinalized_edits,
        "manifest": manifest.model_dump() if manifest is not None else None,
        "stem_options": stem_options,
        "workspace": ws.model_dump(),
        "formats": SCORE_FORMATS_CATALOG,
        "tunings": [
            {"id": k, "label": v["label"], "instrument": v["instrument"]}
            for k, v in TUNINGS.items()
        ],
        "chord_details": CHORD_DETAILS_CATALOG,
        "tab_modes": TAB_MODES_CATALOG,
        "drum_sensitivities": DRUM_SENSITIVITIES_CATALOG,
        "drum_kit_modes": DRUM_KIT_MODES_CATALOG,
        "note_names": NOTE_NAMES,
    }


def export_sheet_bytes(
    project_dir: Path,
    manifest: FinalizedManifest,
    ws: ScoreWorkspace,
    sheet_meta: ScoreSheetMeta,
    fmt: str,
) -> tuple[bytes, str, str]:
    """Return `(bytes, media_type, filename_suffix)` for a requested export format."""
    chords, tab, drums = compute_sheet_data(project_dir, manifest, ws, sheet_meta)
    key = fmt.lower().strip()

    if key == "drums.txt":
        if drums is None:
            raise ValueError("Drum TAB export is only available for Drum Notation sheets.")
        return render_ascii_drum_tab(drums).encode("utf-8"), "text/plain; charset=utf-8", "_drums_tab.txt"

    if key == "drums_tab.pdf":
        if drums is None:
            raise ValueError("Drum TAB PDF export is only available for Drum Notation sheets.")
        return render_drum_pdf(drums, include_staff=False, include_tab=True), "application/pdf", "_drums_tab.pdf"

    if key == "drums_staff.pdf":
        if drums is None:
            raise ValueError("Drum Staff PDF export is only available for Drum Notation sheets.")
        return render_drum_pdf(drums, include_staff=True, include_tab=False), "application/pdf", "_drums_staff.pdf"

    if key == "drums_both.pdf":
        if drums is None:
            raise ValueError("Drum Notation PDF export is only available for Drum Notation sheets.")
        return render_drum_pdf(drums, include_staff=True, include_tab=True), "application/pdf", "_drums_notation.pdf"

    if key == "drums.musicxml":
        if drums is None:
            raise ValueError("Drum MusicXML export is only available for Drum Notation sheets.")
        xml_str = export_drum_musicxml(drums)
        return xml_str.encode("utf-8"), "application/vnd.recordare.musicxml+xml", "_drums.musicxml"

    if key == "chords.txt":
        if chords is None:
            raise ValueError("Chord chart export is unavailable for this sheet.")
        return render_chord_sheet_txt(chords).encode("utf-8"), "text/plain; charset=utf-8", "_chords.txt"

    if key == "chords.pdf":
        if chords is None:
            raise ValueError("Chord PDF export is unavailable for this sheet.")
        return render_chord_sheet_pdf(chords), "application/pdf", "_chords.pdf"

    if key == "tab.txt":
        if tab is None:
            raise ValueError("TAB export is only available for Guitar/Bass TAB sheets.")
        return render_ascii_tab(tab).encode("utf-8"), "text/plain; charset=utf-8", "_tab.txt"

    if key == "tab.pdf":
        if tab is None:
            raise ValueError("TAB PDF export is only available for Guitar/Bass TAB sheets.")
        use_flats = chords.use_flats if chords is not None else False
        return render_tab_pdf(tab, include_notation=False, use_flats=use_flats), "application/pdf", "_tab.pdf"

    if key == "notation_tab.pdf":
        if tab is None:
            raise ValueError("Notation+TAB PDF export is only available for Guitar/Bass TAB sheets.")
        use_flats = chords.use_flats if chords is not None else False
        return (
            render_tab_pdf(tab, include_notation=True, use_flats=use_flats),
            "application/pdf",
            "_notation_tab.pdf",
        )

    if key == "score.musicxml":
        if tab is None:
            raise ValueError("MusicXML export is only available for Guitar/Bass TAB sheets.")
        xml_str = export_musicxml(tab, chord_sheet=chords)
        return xml_str.encode("utf-8"), "application/vnd.recordare.musicxml+xml", "_score.musicxml"

    raise ValueError(f"Unsupported export format: {fmt}")


def touch_now() -> str:
    return now_iso()
