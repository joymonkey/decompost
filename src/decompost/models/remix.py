"""Pydantic schemas for Module 3 (Electronic & Chiptune Re-Composer) workspaces and API payloads."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from .score import DrumKitMode, DrumSensitivity

RemixSourceMode = Literal["original", "recomposed"]
DrumKitCategory = Literal["chiptune", "electronic", "acoustic", "lofi", "custom"]


class RemixTrackState(BaseModel):
    stem_id: str
    source_mode: RemixSourceMode = "original"
    kit_id: str = "chiptune_8bit"
    quantize_strength: float = Field(default=0.0, ge=0.0, le=1.0)
    sensitivity: DrumSensitivity = "standard"
    kit_mode: DrumKitMode = "full"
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
    kit_id: str | None = None
    quantize_strength: float | None = Field(default=None, ge=0.0, le=1.0)
    sensitivity: DrumSensitivity | None = None
    kit_mode: DrumKitMode | None = None
    gain: float | None = Field(default=None, ge=0.0, le=1.5)
    pan: float | None = Field(default=None, ge=-1.0, le=1.0)
    muted: bool | None = None
    force_render: bool = False


class ExportRemixMixRequest(BaseModel):
    tracks: dict[str, dict[str, Any]] | None = None
