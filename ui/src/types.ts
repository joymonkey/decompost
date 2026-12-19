export type PassId = "raw_import" | "root_4s" | "accomp_6s" | "vocals_kara" | "other_2s";
export type FreqBand = "full" | "lows" | "mids" | "highs";
export type RescueScope = "dropouts" | "whole_song" | "range";
export type BleedType = "drums" | "bass" | "high_synth";
export type UiMode = "basic" | "advanced";
export type MonitorMode = "stems" | "original" | "residual";
export type LaneViewMode = "waveform" | "spectrogram";

export interface SeparationPreset {
  id: string;
  label: string;
  badge: string;
  description: string;
  passes: Record<string, string>;
}

export interface ModelOption {
  id: string;
  label: string;
  description: string;
}

export interface ModuleInfo {
  id: string;
  number: number;
  label: string;
  status: "active" | "planned";
  description: string;
}

export interface MetaPayload {
  version: string;
  presets: SeparationPreset[];
  pass_models: Record<string, ModelOption[]>;
  stem_meta: Record<string, { label: string; role: string; color: string; order: number }>;
  modules: ModuleInfo[];
}

export interface TakeInfo {
  take_id: string;
  model_id: string;
  model_label: string;
  created_at: string;
}

export interface WienerParams {
  sharpness: number;
  stem_bias: Record<string, number>;
  debleed_gate: number;
  conserve_mix: boolean;
}

export interface PassState {
  pass_id: PassId;
  parent_stem: string;
  child_stems: string[];
  active_take: string;
  takes: TakeInfo[];
  wiener: WienerParams;
  enabled: boolean;
}

export interface RegionPatch {
  id: string;
  start_sec: number;
  end_sec: number;
  from_stem: string;
  to_stem: string;
  band: FreqBand;
  crossfade_ms: number;
  label: string;
}

export interface RescuePatch {
  id: string;
  target_stem: string;
  donor_stems: string[];
  scope: RescueScope;
  start_sec: number | null;
  end_sec: number | null;
  min_freq_hz: number;
  max_freq_hz: number;
  strength: number;
  include_harmonics: boolean;
  label: string;
}

export interface RescueDonorCandidate {
  stem_id: string;
  label: string;
  color: string;
  match_score: number;
  bleed_db: number;
  recommended: boolean;
}

export interface RescueScanResult {
  target_stem: string;
  suggested_min_freq_hz: number;
  suggested_max_freq_hz: number;
  dropout_ranges: { start_sec: number; end_sec: number }[];
  donors: RescueDonorCandidate[];
}

export interface BleedExtractPatch {
  id: string;
  source_stem: string;
  bleed_type: BleedType;
  destination_stem: string | null;
  strength: number;
  label: string;
}

export interface SubsplitCandidate {
  id: string;
  label: string;
  color: string;
  score: number;
  confidence: "strong" | "moderate" | "faint";
  default_checked: boolean;
  note: string;
}

export interface MixedBleedCandidate {
  bleed_type: BleedType;
  label: string;
  description: string;
  score: number;
  confidence: "strong" | "moderate" | "faint";
  default_destination: string | null;
}

export interface TreeChildSpec {
  id: string;
  label: string;
  color: string;
  note: string;
}

export interface StemInspectResult {
  stem_id: string;
  label: string;
  color: string;
  can_subsplit: boolean;
  summary: {
    percussive_pct: number;
    sustained_pct: number;
    sub_bass_pct: number;
    stereo_width_pct: number;
  };
  subsplit_targets: SubsplitCandidate[];
  mixed_in_bleed: MixedBleedCandidate[];
  recommended_preset?: string | null;
  recommendation_reason?: string;
  suggested_expansions?: string[];
  tree_children?: Record<string, TreeChildSpec[]>;
}

export interface HistoryEntry {
  step: number;
  description: string;
  status: "applied" | "undone";
}

export interface RhythmInfo {
  raw_bpm: number;
  bpm_multiplier: number;
  beat_shift: number;
  time_signature: string;
  beat_times_sec: number[];
  downbeat_offset: number;
}

export interface StemTrack {
  id: string;
  label: string;
  role: string;
  color: string;
  source_pass: PassId;
  rms_db: number;
  peak_db: number;
  can_subsplit: boolean;
}

export interface SuppressedStem {
  id: string;
  label: string;
  color: string;
  source_pass: PassId;
  rms_db: number;
  reason?: "silent" | "hidden" | "merged";
  merged_into?: string | null;
}

export interface ProjectState {
  project_id: string;
  title: string;
  original_filename: string;
  preset_id: string;
  created_at: string;
  updated_at: string;
  sample_rate: number;
  duration_sec: number;
  rhythm: RhythmInfo;
  passes: Record<string, PassState>;
  patches: RegionPatch[];
  rescues?: RescuePatch[];
  bleed_extracts?: BleedExtractPatch[];
  merges?: Record<string, string>;
  hidden_stems?: string[];
  active_stems: StemTrack[];
  suppressed_stems?: SuppressedStem[];
  force_show_stems?: string[];
  finalized_at: string | null;
  can_undo: boolean;
  can_redo: boolean;
  undo_label: string;
  redo_label: string;
  history_entries?: HistoryEntry[];
}

export interface BarGrid {
  effective_bpm: number;
  beats: number[];
  bars: number[];
}

export interface LaneVisual {
  peaks: number[];
  peak_max?: number;
  spec_b64: string;
  spec_rows: number;
  spec_cols: number;
  rms_db?: number;
}

export interface ProjectPayload {
  project: ProjectState;
  grid: BarGrid;
  visuals: Record<string, LaneVisual>;
}

export interface ProjectSummary {
  project_id: string;
  title: string;
  original_filename: string;
  preset_id: string;
  duration_sec: number;
  bpm: number;
  stem_count: number;
  stems: { id: string; label: string; color: string }[];
  finalized_at: string | null;
  updated_at: string;
}

export interface JobState {
  job_id: string;
  project_id: string;
  kind: string;
  status: "queued" | "running" | "completed" | "failed";
  percent: number;
  stage: string;
  detail: string;
  error: string | null;
}

export interface RegionSelection {
  stemId: string;
  startSec: number;
  endSec: number;
}
