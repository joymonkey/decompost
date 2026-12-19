"""Pydantic schemas for Module 2 (Score, Tab & Lyrics) workspaces, sheets, and API payloads."""
from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

ScoreFormat = Literal["chords", "tab", "drums"]
ChordDetail = Literal["simple", "standard", "detailed"]
TabMode = Literal["poly", "lead"]
KeyMode = Literal["major", "minor"]
DrumSensitivity = Literal["tight", "standard", "detailed"]
DrumKitMode = Literal["full", "core"]
DrumPiece = Literal["crash", "hihat", "ride", "tom_high", "snare", "tom_floor", "kick"]


class NoteEvent(BaseModel):
    start: float  # seconds
    end: float    # seconds
    pitch: int    # MIDI 0..127
    amp: float    # 0..1


class DrumHitEvent(BaseModel):
    time_sec: float
    piece: DrumPiece
    velocity: float = Field(ge=0.0, le=1.0)
    symbol: str = "o"  # "X" crash, "x" closed hh/ride, "o" hit / open hh, "O" accent, "g" ghost


class ScoreSheetSettings(BaseModel):
    capo: int = Field(default=0, ge=0, le=7)
    chord_detail: ChordDetail = "standard"
    tuning: str = "guitar_std"
    tab_mode: TabMode = "poly"
    drum_sensitivity: DrumSensitivity = "standard"
    drum_kit_mode: DrumKitMode = "full"
    chord_overrides: dict[str, str] = Field(default_factory=dict)
    section_labels: dict[str, str] = Field(default_factory=dict)


class ScoreSheetMeta(BaseModel):
    id: str
    stem_id: str
    stem_label: str
    stem_role: str
    format: ScoreFormat
    title: str
    created_at: str
    updated_at: str
    settings: ScoreSheetSettings = Field(default_factory=ScoreSheetSettings)


class ScoreWorkspace(BaseModel):
    schema_version: int = 1
    finalized_at_snapshot: str = ""
    key_root: int = Field(default=0, ge=0, le=11)
    key_mode: KeyMode = "major"
    key_detected: bool = False
    sheets: list[ScoreSheetMeta] = Field(default_factory=list)

    def save(self, project_dir: Path) -> None:
        score_dir = project_dir / "score"
        score_dir.mkdir(parents=True, exist_ok=True)
        (score_dir / "score_workspace.json").write_text(
            self.model_dump_json(indent=2), encoding="utf-8"
        )

    @staticmethod
    def load(project_dir: Path) -> "ScoreWorkspace":
        path = project_dir / "score" / "score_workspace.json"
        if not path.exists():
            return ScoreWorkspace()
        return ScoreWorkspace.model_validate_json(path.read_text(encoding="utf-8"))


class CreateSheetRequest(BaseModel):
    stem_id: str
    format: ScoreFormat
    title: str | None = None
    capo: int = Field(default=0, ge=0, le=7)
    chord_detail: ChordDetail = "standard"
    tuning: str | None = None
    tab_mode: TabMode | None = None
    drum_sensitivity: DrumSensitivity = "standard"
    drum_kit_mode: DrumKitMode = "full"


class UpdateSheetRequest(BaseModel):
    title: str | None = None
    capo: int | None = Field(default=None, ge=0, le=7)
    chord_detail: ChordDetail | None = None
    tuning: str | None = None
    tab_mode: TabMode | None = None
    drum_sensitivity: DrumSensitivity | None = None
    drum_kit_mode: DrumKitMode | None = None
    chord_overrides: dict[str, str] | None = None
    section_labels: dict[str, str] | None = None


class UpdateWorkspaceKeyRequest(BaseModel):
    key_root: int = Field(ge=0, le=11)
    key_mode: KeyMode
