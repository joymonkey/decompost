"""Pydantic schemas for Module 3 (Electronic & Chiptune Re-Composer) workspaces and API payloads."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from .score import DrumKitMode, DrumSensitivity

RemixSourceMode = Literal["original", "recomposed"]
RemixCapabilityKind = Literal["drums", "pitched"]
DrumKitCategory = Literal["chiptune", "electronic", "acoustic", "lofi", "soundfont", "custom"]
InstrumentFamily = Literal["bass", "pads", "keys", "guitar", "leads"]
InstrumentCategory = Literal["chiptune", "electronic", "acoustic", "lofi", "soundfont", "custom"]
PitchTrackingMode = Literal["auto", "mono", "poly"]
PlayStyle = Literal["natural", "staccato", "smooth", "arp_8bit"]
FitTier = Literal["", "great", "fair", "original_recommended"]


class RemixTrackState(BaseModel):
    stem_id: str
    source_mode: RemixSourceMode = "original"
    blend: float = Field(default=0.0, ge=0.0, le=1.0)
    kit_id: str = "chiptune_8bit"
    quantize_strength: float = Field(default=0.0, ge=0.0, le=1.0)
    sensitivity: DrumSensitivity = "standard"
    kit_mode: DrumKitMode = "full"
    # Pitched instrument studio fields (safe defaults for backwards compatibility)
    instrument_id: str = ""
    tracking_mode: PitchTrackingMode = "auto"
    octave_shift: int = Field(default=0, ge=-2, le=2)
    play_style: PlayStyle = "natural"
    brightness: float = Field(default=0.0, ge=-1.0, le=1.0)
    sustain: float = Field(default=0.0, ge=-1.0, le=1.0)
    chorus: float = Field(default=0.0, ge=0.0, le=1.0)
    note_count: int = 0
    # Re-composition fit / note confidence feedback
    fit_tier: FitTier = ""
    fit_score: float = Field(default=0.0, ge=0.0, le=1.0)
    fit_reason: str = ""
    # Shared mixer fields
    gain: float = Field(default=1.0, ge=0.0, le=1.5)
    pan: float = Field(default=0.0, ge=-1.0, le=1.0)
    muted: bool = False
    rendered_version: str = ""
    hit_count: int = 0


class RemixWorkspace(BaseModel):
    schema_version: int = 1
    finalized_at_snapshot: str = ""
    tracks: dict[str, RemixTrackState] = Field(default_factory=dict)

    def save(self, project_dir: Path) -> None:
        remix_dir = project_dir / "remix"
        remix_dir.mkdir(parents=True, exist_ok=True)
        (remix_dir / "remix_workspace.json").write_text(
            self.model_dump_json(indent=2), encoding="utf-8"
        )

    @staticmethod
    def load(project_dir: Path) -> "RemixWorkspace":
        path = project_dir / "remix" / "remix_workspace.json"
        if not path.exists():
            return RemixWorkspace()
        return RemixWorkspace.model_validate_json(path.read_text(encoding="utf-8"))


class UpdateRemixTrackRequest(BaseModel):
    source_mode: RemixSourceMode | None = None
    blend: float | None = Field(default=None, ge=0.0, le=1.0)
    kit_id: str | None = None
    quantize_strength: float | None = Field(default=None, ge=0.0, le=1.0)
    sensitivity: DrumSensitivity | None = None
    kit_mode: DrumKitMode | None = None
    instrument_id: str | None = None
    tracking_mode: PitchTrackingMode | None = None
    octave_shift: int | None = Field(default=None, ge=-2, le=2)
    play_style: PlayStyle | None = None
    brightness: float | None = Field(default=None, ge=-1.0, le=1.0)
    sustain: float | None = Field(default=None, ge=-1.0, le=1.0)
    chorus: float | None = Field(default=None, ge=0.0, le=1.0)
    gain: float | None = Field(default=None, ge=0.0, le=1.5)
    pan: float | None = Field(default=None, ge=-1.0, le=1.0)
    muted: bool | None = None
    force_render: bool = False


class ExportRemixMixRequest(BaseModel):
    tracks: dict[str, dict[str, Any]] | None = None
