"""Pydantic schemas for DECOMPOST projects, stem tree passes, non-destructive edits, and finalized manifest."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

PassId = str
FreqBand = Literal["full", "lows", "mids", "highs"]
RescueScope = Literal["dropouts", "whole_song", "range"]
BleedType = Literal["drums", "bass", "high_synth"]


class TakeInfo(BaseModel):
    take_id: str                 # e.g. "takeA", "takeB"
    model_id: str                # e.g. "htdemucs", "htdemucs_ft"
    model_label: str
    created_at: str


class WienerParams(BaseModel):
    sharpness: float = 1.3       # exponent alpha in [0.6, 3.2]
    stem_bias: dict[str, float] = Field(default_factory=dict)   # stem_id -> weight multiplier [0.25 .. 2.5], default 1.0
    debleed_gate: float = 0.0    # [0.0 .. 1.0] soft-knee low-confidence mask threshold
    conserve_mix: bool = True    # route gated energy to pass residual sink so sum == parent


class PassState(BaseModel):
    pass_id: PassId
    parent_stem: str             # "original" | "accompaniment" | "vocals"
    child_stems: list[str]
    active_take: str = "takeA"
    takes: list[TakeInfo] = Field(default_factory=list)
    wiener: WienerParams = Field(default_factory=WienerParams)
    enabled: bool = True


class RegionPatch(BaseModel):
    id: str
    start_sec: float
    end_sec: float
    from_stem: str
    to_stem: str
    band: FreqBand = "full"
    crossfade_ms: float = 15.0
    label: str = ""


class RescuePatch(BaseModel):
    id: str
    target_stem: str
    donor_stems: list[str]
    scope: RescueScope = "dropouts"
    start_sec: float | None = None
    end_sec: float | None = None
    min_freq_hz: float = 25.0
    max_freq_hz: float = 240.0
    strength: float = 0.90
    include_harmonics: bool = True
    label: str = ""


class BleedExtractPatch(BaseModel):
    id: str
    source_stem: str
    bleed_type: BleedType
    destination_stem: str | None = None  # None = remove to residual; stem_id = route back into that stem
    strength: float = 0.85
    label: str = ""


class DereverbPatch(BaseModel):
    id: str
    source_stem: str
    model_id: str
    cache_key: str
    destination_stem: str | None = None
    strength: float = 0.85
    label: str = ""


class CustomStemDef(BaseModel):
    id: str
    label: str
    role: str = "custom"
    color: str = "#2dd4bf"
    order: int = 60
    created_from: str | None = None


class RhythmInfo(BaseModel):
    raw_bpm: float = 120.0
    bpm_multiplier: float = 1.0
    beat_shift: int = 0          # integer beat offset (-3..+3)
    time_signature: str = "4/4"
    beat_times_sec: list[float] = Field(default_factory=list)
    downbeat_offset: int = 0     # index mod 4 in beat_times_sec that is beat 1

    @property
    def effective_bpm(self) -> float:
        return round(self.raw_bpm * self.bpm_multiplier, 2)


class StemTrack(BaseModel):
    id: str
    label: str
    role: str
    color: str
    source_pass: PassId
    rms_db: float = -60.0
    peak_db: float = -60.0
    can_subsplit: bool = False


class SuppressedStem(BaseModel):
    id: str
    label: str
    color: str
    source_pass: PassId
    rms_db: float
    reason: Literal["silent", "hidden", "merged"] = "silent"
    merged_into: str | None = None


class EditSnapshot(BaseModel):
    """Serializable snapshot of non-destructive DSP parameters for Undo / Redo."""
    description: str
    passes: dict[str, PassState]
    patches: list[RegionPatch]
    rescues: list[RescuePatch] = Field(default_factory=list)
    bleed_extracts: list[BleedExtractPatch] = Field(default_factory=list)
    dereverbs: list[DereverbPatch] = Field(default_factory=list)
    custom_stems: dict[str, CustomStemDef] = Field(default_factory=dict)
    stem_labels: dict[str, str] = Field(default_factory=dict)
    merges: dict[str, str] = Field(default_factory=dict)
    hidden_stems: list[str] = Field(default_factory=list)


class ProjectState(BaseModel):
    schema_version: int = 1
    project_id: str
    title: str
    original_filename: str
    preset_id: str
    created_at: str
    updated_at: str
    sample_rate: int = 44100
    duration_sec: float = 0.0
    rhythm: RhythmInfo = Field(default_factory=RhythmInfo)
    passes: dict[str, PassState] = Field(default_factory=dict)
    patches: list[RegionPatch] = Field(default_factory=list)
    rescues: list[RescuePatch] = Field(default_factory=list)
    bleed_extracts: list[BleedExtractPatch] = Field(default_factory=list)
    dereverbs: list[DereverbPatch] = Field(default_factory=list)
    custom_stems: dict[str, CustomStemDef] = Field(default_factory=dict)
    stem_labels: dict[str, str] = Field(default_factory=dict)
    merges: dict[str, str] = Field(default_factory=dict)
    hidden_stems: list[str] = Field(default_factory=list)
    active_stems: list[StemTrack] = Field(default_factory=list)
    suppressed_stems: list[SuppressedStem] = Field(default_factory=list)
    force_show_stems: list[str] = Field(default_factory=list)
    finalized_at: str | None = None
    undo_stack: list[EditSnapshot] = Field(default_factory=list)
    redo_stack: list[EditSnapshot] = Field(default_factory=list)

    def push_undo(self, description: str) -> None:
        snap = EditSnapshot(
            description=description,
            passes=json.loads(json.dumps({k: v.model_dump() for k, v in self.passes.items()})),
            patches=json.loads(json.dumps([p.model_dump() for p in self.patches])),
            rescues=json.loads(json.dumps([r.model_dump() for r in self.rescues])),
            bleed_extracts=json.loads(json.dumps([b.model_dump() for b in self.bleed_extracts])),
            dereverbs=json.loads(json.dumps([d.model_dump() for d in self.dereverbs])),
            custom_stems=json.loads(json.dumps({k: v.model_dump() for k, v in self.custom_stems.items()})),
            stem_labels=dict(self.stem_labels),
            merges=dict(self.merges),
            hidden_stems=list(self.hidden_stems),
        )
        self.undo_stack.append(snap)
        if len(self.undo_stack) > 40:
            self.undo_stack = self.undo_stack[-40:]
        self.redo_stack.clear()
        self.finalized_at = None

    def save(self, project_dir: Path) -> None:
        project_dir.mkdir(parents=True, exist_ok=True)
        path = project_dir / "project.decompost.json"
        path.write_text(self.model_dump_json(indent=2), encoding="utf-8")

    @staticmethod
    def load(project_dir: Path) -> "ProjectState":
        path = project_dir / "project.decompost.json"
        return ProjectState.model_validate_json(path.read_text(encoding="utf-8"))


class FinalizedStemEntry(BaseModel):
    id: str
    label: str
    role: str
    path: str
    rms_db: float


class FinalizedManifest(BaseModel):
    """Canonical handoff contract read by future Module 2 (Chords/TAB/Lyrics) & Module 3 (Synth/Remix)."""
    schema_version: int = 1
    project_id: str
    title: str
    finalized_at: str
    sample_rate: int
    duration_sec: float
    rhythm: dict
    stems: list[FinalizedStemEntry]
