export type PassId = string;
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

export interface CustomStemPreset {
  id: string;
  label: string;
  role: string;
  color: string;
}

export interface CustomStemDef {
  id: string;
  label: string;
  role: string;
  color: string;
  order: number;
  created_from?: string | null;
}

export interface MetaPayload {
  version: string;
  presets: SeparationPreset[];
  pass_models: Record<string, ModelOption[]>;
  dereverb_models?: ModelOption[];
  custom_stem_presets?: CustomStemPreset[];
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

export interface DereverbPatch {
  id: string;
  source_stem: string;
  model_id: string;
  cache_key: string;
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

export interface DetectedInstrument {
  id: string;
  label: string;
  family: string;
  score: number;
  confidence: "strong" | "moderate" | "faint";
}

export interface InspectDiagnostic {
  id: string;
  severity: "warning" | "info" | "tip";
  title: string;
  message: string;
}

export interface SectionHealthWindow {
  start_sec: number;
  end_sec: number;
  stem_rms_db: number;
  residual_rms_db: number | null;
}

export interface SectionDiagnostics {
  duration_sec: number;
  stem_rms_db: number;
  stem_peak_db: number;
  clip_count: number;
  residual_rms_db: number | null;
  worst_residual_section: SectionHealthWindow | null;
  sections: SectionHealthWindow[];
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
  recommended_model_id?: string | null;
  recommended_pass_models?: Record<string, string>;
  recommendation_reason?: string;
  suggested_expansions?: string[];
  tree_children?: Record<string, TreeChildSpec[]>;
  detected_instruments?: DetectedInstrument[];
  diagnostics?: InspectDiagnostic[];
  section_diagnostics?: SectionDiagnostics;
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
  dereverbs?: DereverbPatch[];
  custom_stems?: Record<string, CustomStemDef>;
  stem_labels?: Record<string, string>;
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

// ---------------------------------------------------------------------------
// Module 2: Stem Notatifier Types
// ---------------------------------------------------------------------------

export type ScoreFormat = "chords" | "tab" | "drums";
export type ChordDetail = "simple" | "standard" | "detailed";
export type TabMode = "poly" | "lead";
export type KeyMode = "major" | "minor";
export type ScoreAuditionMode = "stem" | "mix";
export type DrumSensitivity = "tight" | "standard" | "detailed";
export type DrumKitMode = "full" | "core";

export interface ScoreFormatCatalogItem {
  id: string;
  label: string;
  status: "active" | "planned";
  description: string;
}

export interface ScoreStemOption {
  id: string;
  label: string;
  role: string;
  color: string;
  rms_db: number;
  recommended_formats: string[];
  default_format: ScoreFormat;
  default_tuning: string;
  default_tab_mode: TabMode;
  hint: string;
}

export interface ScoreSheetSettings {
  capo: number;
  chord_detail: ChordDetail;
  tuning: string;
  tab_mode: TabMode;
  drum_sensitivity?: DrumSensitivity;
  drum_kit_mode?: DrumKitMode;
  chord_overrides: Record<string, string>;
  section_labels: Record<string, string>;
}

export interface ScoreSheetMeta {
  id: string;
  stem_id: string;
  stem_label: string;
  stem_role: string;
  format: ScoreFormat;
  title: string;
  created_at: string;
  updated_at: string;
  settings: ScoreSheetSettings;
}

export interface ScoreWorkspaceState {
  schema_version: number;
  finalized_at_snapshot: string;
  key_root: number;
  key_mode: KeyMode;
  key_detected: boolean;
  sheets: ScoreSheetMeta[];
}

export interface ScoreTuningOption {
  id: string;
  label: string;
  instrument: string;
}

export interface ScoreWorkspacePayload {
  is_finalized: boolean;
  has_unfinalized_edits: boolean;
  manifest: {
    project_id: string;
    title: string;
    finalized_at: string;
    duration_sec: number;
    rhythm: { bpm: number; time_signature: string; beat_times_sec: number[]; bar_times_sec: number[] };
    stems: { id: string; label: string; role: string; path: string; rms_db: number }[];
  } | null;
  stem_options: ScoreStemOption[];
  workspace: ScoreWorkspaceState;
  formats: ScoreFormatCatalogItem[];
  tunings: ScoreTuningOption[];
  chord_details: { id: ChordDetail; label: string }[];
  tab_modes: { id: TabMode; label: string }[];
  drum_sensitivities?: { id: DrumSensitivity; label: string }[];
  drum_kit_modes?: { id: DrumKitMode; label: string }[];
  note_names: string[];
}

export interface ChordVoicing {
  frets: number[];
  base_fret: number;
  barre: number[] | null;
}

export interface ChordBarInfo {
  bar_idx: number;
  start_sec: number;
  end_sec: number;
  chords: string[];
  strum: string[];
}

export interface ChordSectionInfo {
  name: string;
  start_bar: number;
  end_bar: number;
  start_sec: number;
  end_sec: number;
  strum_pattern: string[];
  strum_feel: string;
  progression_summary: string;
  bars: ChordBarInfo[];
}

export interface ChordSheetPayload {
  title: string;
  project_id: string;
  stem_id: string;
  stem_label: string;
  bpm: number;
  time_sig: string;
  key_name: string;
  applied_capo: number;
  suggested_capo: number;
  capo_note: string;
  duration: number;
  total_bars: number;
  primary_strum: string[];
  primary_accents: boolean[];
  primary_feel: string;
  unique_chords: { label: string; voicing: ChordVoicing }[];
  sections: ChordSectionInfo[];
}

export interface TabEventInfo {
  step: number;
  length: number;
  string: number;
  fret: number;
  midi: number;
  tech: string;
}

export interface TabBarInfo {
  bar_idx: number;
  start_sec: number;
  end_sec: number;
  chords: string[];
  events: TabEventInfo[];
}

export interface TabPayload {
  title: string;
  project_id: string;
  stem_id: string;
  stem_label: string;
  tuning_id: string;
  tuning_label: string;
  instrument: string;
  clef: "treble" | "bass";
  string_names: string[];
  capo: number;
  tab_mode: TabMode;
  bpm: number;
  key_name: string;
  total_bars: number;
  note_count: number;
  bars: TabBarInfo[];
}

export interface DrumPieceMeta {
  id: string;
  code: string;
  label: string;
  staff_pos: number;
  notehead: "x" | "x_circle" | "normal";
  voice: "hands" | "feet";
}

export interface DrumHitInfo {
  step: number;
  piece: string;
  symbol: string;
  velocity: number;
  midi: number;
}

export interface DrumBarInfo {
  bar_idx: number;
  start_sec: number;
  end_sec: number;
  hits: DrumHitInfo[];
}

export interface DrumSheetPayload {
  title: string;
  project_id: string;
  stem_id: string;
  stem_label: string;
  bpm: number;
  time_sig: string;
  duration: number;
  total_bars: number;
  hit_count: number;
  sensitivity: DrumSensitivity;
  kit_mode: DrumKitMode;
  active_pieces: string[];
  pieces_meta: DrumPieceMeta[];
  primary_groove: Record<string, string[]>;
  primary_feel: string;
  bars: DrumBarInfo[];
}

export interface ScoreSheetDetailPayload {
  meta: ScoreSheetMeta;
  chords: ChordSheetPayload | null;
  tab: TabPayload | null;
  drums?: DrumSheetPayload | null;
  workspace?: ScoreWorkspacePayload;
}

// ---------------------------------------------------------------------------
// Module 3: Song Recomposter
// ---------------------------------------------------------------------------

export type RemixSourceMode = "original" | "recomposed";
export type RemixCapabilityKind = "drums" | "pitched";
export type DrumKitCategory = "chiptune" | "electronic" | "acoustic" | "lofi" | "soundfont" | "custom";
export type InstrumentFamily = "bass" | "pads" | "keys" | "guitar" | "leads";
export type InstrumentCategory = "chiptune" | "electronic" | "acoustic" | "lofi" | "soundfont" | "custom";
export type PitchTrackingMode = "auto" | "mono" | "poly";
export type PlayStyle = "natural" | "staccato" | "smooth" | "arp_8bit";
export type FitTier = "" | "great" | "fair" | "original_recommended";

export interface DrumKitInfo {
  id: string;
  name: string;
  category: DrumKitCategory;
  backend: "procedural" | "sample_folder" | "soundfont";
  description: string;
  accent_color: string;
  gm_midi_map: Record<string, number>;
}

export interface InstrumentVoiceInfo {
  id: string;
  name: string;
  family: InstrumentFamily;
  category: InstrumentCategory;
  backend: "procedural" | "sample_folder" | "soundfont";
  description: string;
  accent_color: string;
  gm_program: number;
  default_octave: number;
  default_chorus: number;
  monophonic_hint: boolean;
}

export interface RemixStemCapability {
  supported: boolean;
  kind: RemixCapabilityKind | null;
  label: string;
  default_family?: InstrumentFamily;
  default_instrument_id?: string;
  default_tracking?: "mono" | "poly";
  role_fit_hint?: "great" | "fair" | "original_recommended";
}

export interface RemixStemOption {
  id: string;
  label: string;
  role: string;
  color: string;
  has_rendered: boolean;
  notes_cached?: boolean;
  capabilities: RemixStemCapability;
}

export interface RemixTrackState {
  stem_id: string;
  source_mode: RemixSourceMode;
  blend: number;
  kit_id: string;
  quantize_strength: number;
  sensitivity: DrumSensitivity;
  kit_mode: DrumKitMode;
  instrument_id: string;
  tracking_mode: PitchTrackingMode;
  octave_shift: number;
  play_style: PlayStyle;
  brightness: number;
  sustain: number;
  chorus: number;
  note_count: number;
  fit_tier: FitTier;
  fit_score: number;
  fit_reason: string;
  gain: number;
  pan: number;
  muted: boolean;
  rendered_version: string;
  hit_count: number;
}

export interface RemixWorkspaceData {
  schema_version: number;
  finalized_at_snapshot: string;
  tracks: Record<string, RemixTrackState>;
}

export interface SoundFontPresetInfo {
  id: string;
  name: string;
  soundfont_slug: string;
  soundfont_name: string;
  bank: number;
  program: number;
  family: InstrumentFamily;
  gm_group: string;
  default_octave: number;
  accent_color: string;
}

export interface SoundFontDrumInfo {
  id: string;
  name: string;
  soundfont_slug: string;
  soundfont_name: string;
  bank: number;
  program: number;
}

export interface SoundFontFileInfo {
  slug: string;
  name: string;
  filename: string;
  format?: "sf2" | "sf3" | "sfz";
  size_mb: number;
  preset_count: number;
  drum_count: number;
  presets: SoundFontPresetInfo[];
  drums: SoundFontDrumInfo[];
}

export interface StarterSoundFontInfo {
  id: string;
  name: string;
  filename: string;
  size_mb: number;
  license: string;
  description: string;
  installed: boolean;
}

export interface PendingSfzImportInfo {
  folder_name: string;
  display_name: string;
  bit_depth: string;
  core_drum_kits_count: number;
  percussion_kits_count: number;
  synth_patches_count: number;
  drum_machines_count: number;
  synth_machines_count: number;
}

export interface RemixWorkspacePayload {
  is_finalized: boolean;
  project_id: string;
  title: string;
  finalized_at?: string;
  duration_sec?: number;
  bpm?: number;
  time_signature?: string;
  kits: DrumKitInfo[];
  instruments: InstrumentVoiceInfo[];
  soundfonts: SoundFontFileInfo[];
  starter_soundfonts: StarterSoundFontInfo[];
  pending_sfz_imports?: PendingSfzImportInfo[];
  stems: RemixStemOption[];
  workspace: RemixWorkspaceData | null;
}
