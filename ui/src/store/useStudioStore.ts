import { create } from "zustand";
import { audioEngine, TrackMixSettings } from "../audio/MultiTrackEngine";
import { remixAudioEngine } from "../audio/RemixAudioEngine";
import {
  BleedType,
  ChordDetail,
  DrumKitMode,
  DrumSensitivity,
  FreqBand,
  JobState,
  KeyMode,
  LaneViewMode,
  MetaPayload,
  MonitorMode,
  PassId,
  PendingSfzImportInfo,
  PitchTrackingMode,
  PlayStyle,
  ProjectPayload,
  ProjectSummary,
  RegionSelection,
  RemixSourceMode,
  RemixWorkspacePayload,
  RescueScanResult,
  RescueScope,
  ScoreAuditionMode,
  ScoreFormat,
  ScoreSheetDetailPayload,
  ScoreWorkspacePayload,
  StemInspectResult,
  TabMode,
  UiMode,
} from "../types";

interface StudioStore {
  meta: MetaPayload | null;
  projectsList: ProjectSummary[];
  current: ProjectPayload | null;
  activeJob: JobState | null;
  busyMessage: string;
  errorMessage: string | null;
  clearError: () => void;

  // Modals & Drawers
  uiMode: UiMode;
  libraryOpen: boolean;
  exportOpen: boolean;
  historyOpen: boolean;
  activeModule: string;
  fineTunePassId: PassId | null;
  rescueTargetStem: string | null;
  rescueScan: RescueScanResult | null;
  rescueSelectedDonors: string[];
  inspectResult: StemInspectResult | null;

  // Playback & Mix
  playing: boolean;
  playheadSec: number;
  monitorMode: MonitorMode;
  mix: Record<string, TrackMixSettings>;
  soloStemId: string | null;
  laneView: Record<string, LaneViewMode>;
  loopRange: [number, number] | null;

  // Timeline & Selection
  zoom: number; // 1..12
  snapToGrid: boolean;
  selection: RegionSelection | null;

  // Actions
  init: () => Promise<void>;
  refreshLibrary: () => Promise<void>;
  openProject: (projectId: string) => Promise<void>;
  importTrack: (file: File, presetId: string, title: string) => Promise<void>;
  renameProject: (title: string) => Promise<void>;
  deleteProject: (projectId: string) => Promise<void>;

  togglePlay: () => void;
  stopPlay: () => void;
  seek: (sec: number) => void;
  setMonitorMode: (mode: MonitorMode) => void;
  setLoopRange: (range: [number, number] | null) => void;
  toggleSolo: (stemId: string) => void;
  toggleMute: (stemId: string) => void;
  setStemGain: (stemId: string, gain: number) => void;
  setStemPan: (stemId: string, pan: number) => void;
  toggleLaneView: (stemId: string) => void;

  setZoom: (zoom: number) => void;
  setSnapToGrid: (snap: boolean) => void;
  setSelection: (sel: RegionSelection | null) => void;
  setLibraryOpen: (open: boolean) => void;
  setExportOpen: (open: boolean) => void;
  setHistoryOpen: (open: boolean) => void;
  setUiMode: (mode: UiMode) => void;
  setActiveModule: (modId: string) => void;
  setFineTunePassId: (passId: PassId | null) => void;
  openRescueDrawer: (stemId: string) => Promise<void>;
  closeRescueDrawer: () => void;
  setRescueSelectedDonors: (donors: string[]) => void;
  openInspectModal: (stemId: string) => Promise<void>;
  closeInspectModal: () => void;

  // Non-destructive DSP actions
  updateRhythm: (bpmMult?: number, beatShift?: number) => Promise<void>;
  applyRemask: (
    passId: PassId,
    sharpness: number,
    stemBias: Record<string, number>,
    debleedGate: number,
    conserveMix: boolean
  ) => Promise<void>;
  switchTake: (passId: PassId, takeId: string) => Promise<void>;
  rerunPassWithModel: (passId: PassId, modelId: string) => Promise<void>;
  subsplitStem: (stemId: string, keepStems?: string[]) => Promise<void>;
  applyInspectActions: (params: {
    stemId: string;
    doSubsplit: boolean;
    keepStems?: string[];
    splitPresetId?: string;
    expandPasses?: string[];
    highPrecision?: boolean;
    modelId?: string;
    passModels?: Record<string, string>;
    bleedExtracts: { bleed_type: BleedType; destination_stem: string | null; strength: number }[];
  }) => Promise<void>;
  extractBleed: (
    sourceStem: string,
    bleedType: BleedType,
    destinationStem: string | null,
    strength: number
  ) => Promise<void>;
  removeBleedExtract: (extractId: string) => Promise<void>;
  applyDereverb: (params: {
    sourceStem: string;
    modelId: string;
    destinationStem: string | null;
    strength: number;
  }) => Promise<void>;
  removeDereverb: (dereverbId: string) => Promise<void>;
  restoreSuppressedStem: (stemId: string) => Promise<void>;
  hideForcedStem: (stemId: string) => Promise<void>;
  mergeStem: (fromStem: string, toStem: string) => Promise<void>;
  applyRegionMove: (toStem: string, band: FreqBand) => Promise<void>;
  carveSelectionToNewStem: (params: {
    label: string;
    role: string;
    color: string;
    band: FreqBand;
  }) => Promise<void>;
  extractInstrumentByQuery: (params: {
    label: string;
    role: string;
    color: string;
  }) => Promise<void>;
  renameStem: (stemId: string, label: string) => Promise<void>;
  removePatch: (patchId: string) => Promise<void>;
  applyRescue: (params: {
    donorStems: string[];
    scope: RescueScope;
    startSec?: number | null;
    endSec?: number | null;
    minFreqHz: number;
    maxFreqHz: number;
    strength: number;
    includeHarmonics: boolean;
  }) => Promise<void>;
  removeRescue: (rescueId: string) => Promise<void>;
  undo: () => Promise<void>;
  redo: () => Promise<void>;
  finalizeStems: () => Promise<void>;

  // Module 2: Stem Notatifier
  scoreWorkspace: ScoreWorkspacePayload | null;
  activeSheetId: string | null;
  activeSheet: ScoreSheetDetailPayload | null;
  scoreImportOpen: boolean;
  scoreAuditionMode: ScoreAuditionMode;
  loadScoreWorkspace: () => Promise<void>;
  setScoreImportOpen: (open: boolean) => void;
  setScoreAuditionMode: (mode: ScoreAuditionMode) => void;
  createScoreSheet: (params: {
    stem_id: string;
    format: ScoreFormat;
    title?: string;
    capo?: number;
    chord_detail?: ChordDetail;
    tuning?: string;
    tab_mode?: TabMode;
    drum_sensitivity?: DrumSensitivity;
    drum_kit_mode?: DrumKitMode;
  }) => Promise<void>;
  selectScoreSheet: (sheetId: string) => Promise<void>;
  updateScoreSheet: (
    sheetId: string,
    patch: {
      title?: string;
      capo?: number;
      chord_detail?: ChordDetail;
      tuning?: string;
      tab_mode?: TabMode;
      drum_sensitivity?: DrumSensitivity;
      drum_kit_mode?: DrumKitMode;
      chord_overrides?: Record<string, string>;
      section_labels?: Record<string, string>;
    }
  ) => Promise<void>;
  deleteScoreSheet: (sheetId: string) => Promise<void>;
  updateScoreKey: (keyRoot: number, keyMode: KeyMode) => Promise<void>;
  playScoreFromSec: (sec: number, stemId: string) => void;
  toggleScorePlay: (stemId: string) => void;

  // Module 3: Song Recomposter
  remixWorkspace: RemixWorkspacePayload | null;
  remixSelectedStemId: string | null;
  remixPlaying: boolean;
  remixPlayheadSec: number;
  remixSoloStemId: string | null;
  remixCompareOriginal: boolean;
  remixRenderingStemId: string | null;
  remixAudioReady: boolean;
  loadRemixWorkspace: () => Promise<void>;
  resetRemixWorkspace: () => Promise<void>;
  selectRemixStem: (stemId: string) => void;
  updateRemixTrack: (
    stemId: string,
    patch: {
      source_mode?: RemixSourceMode;
      blend?: number;
      kit_id?: string;
      quantize_strength?: number;
      sensitivity?: DrumSensitivity;
      kit_mode?: DrumKitMode;
      instrument_id?: string;
      tracking_mode?: PitchTrackingMode;
      octave_shift?: number;
      play_style?: PlayStyle;
      brightness?: number;
      sustain?: number;
      chorus?: number;
      gain?: number;
      pan?: number;
      muted?: boolean;
      force_render?: boolean;
    }
  ) => Promise<void>;
  toggleRemixPlay: () => void;
  stopRemixPlay: () => void;
  seekRemix: (sec: number) => void;
  toggleRemixSolo: (stemId: string) => void;
  toggleRemixMute: (stemId: string) => void;
  setRemixStemGain: (stemId: string, gain: number) => void;
  setRemixStemPan: (stemId: string, pan: number) => void;
  setRemixStemBlend: (stemId: string, blend: number) => void;
  setRemixCompareOriginal: (on: boolean) => void;
  auditionDrumKit: (kitId: string, piece?: string) => Promise<void>;
  auditionInstrument: (
    voiceId: string,
    opts?: {
      mode?: "phrase" | "note" | "chord";
      midi?: number;
      chord?: string;
      octaveShift?: number;
      brightness?: number;
      sustain?: number;
      chorus?: number;
    }
  ) => Promise<void>;
  uploadSoundFont: (file: File) => Promise<void>;
  downloadStarterSoundFont: (starterId: string) => Promise<void>;
  deleteSoundFont: (slug: string) => Promise<void>;
  pendingSfzImports: PendingSfzImportInfo[];
  sfzImportModalOpen: boolean;
  checkPendingSfzImports: () => Promise<void>;
  openSfzImportModal: () => void;
  dismissSfzImportModal: () => void;
  importEssentialWavPack: (opts: {
    folder_name: string;
    include_drums: boolean;
    include_percussion: boolean;
    include_synths: boolean;
  }) => Promise<{ name: string; preset_count: number; drum_count: number }>;
}

const DISMISSED_SFZ_KEY = "decompost_dismissed_sfz_imports";

function readDismissedSfzFolders(): Set<string> {
  try {
    const raw = sessionStorage.getItem(DISMISSED_SFZ_KEY);
    if (!raw) return new Set();
    const arr = JSON.parse(raw);
    return new Set(Array.isArray(arr) ? arr.map(String) : []);
  } catch {
    return new Set();
  }
}

function writeDismissedSfzFolders(folders: Set<string>): void {
  try {
    sessionStorage.setItem(DISMISSED_SFZ_KEY, JSON.stringify(Array.from(folders)));
  } catch {
    // ignore storage errors
  }
}

let rafHandle: number | null = null;
let remixRafHandle: number | null = null;
const remixUpdateSeq: Record<string, number> = {};

function startPlayheadLoop(set: (partial: Partial<StudioStore>) => void, get: () => StudioStore) {
  if (rafHandle !== null) cancelAnimationFrame(rafHandle);
  const step = () => {
    if (!audioEngine.playing) {
      set({ playing: false, playheadSec: audioEngine.getCurrentTime() });
      rafHandle = null;
      return;
    }
    set({ playheadSec: audioEngine.getCurrentTime() });
    rafHandle = requestAnimationFrame(step);
  };
  rafHandle = requestAnimationFrame(step);
  void get;
}

function startRemixPlayheadLoop(set: (partial: Partial<StudioStore>) => void) {
  if (remixRafHandle !== null) cancelAnimationFrame(remixRafHandle);
  const step = () => {
    if (!remixAudioEngine.playing) {
      set({ remixPlaying: false, remixPlayheadSec: remixAudioEngine.getCurrentTime() });
      remixRafHandle = null;
      return;
    }
    set({ remixPlayheadSec: remixAudioEngine.getCurrentTime() });
    remixRafHandle = requestAnimationFrame(step);
  };
  remixRafHandle = requestAnimationFrame(step);
}

function buildRemixMixMap(ws: RemixWorkspacePayload | null): Record<string, TrackMixSettings> {
  const out: Record<string, TrackMixSettings> = {};
  if (!ws?.workspace) return out;
  for (const s of ws.stems) {
    const tr = ws.workspace.tracks[s.id];
    out[s.id] = {
      muted: tr?.muted ?? false,
      gain: tr?.gain ?? 1.0,
      pan: tr?.pan ?? 0.0,
    };
  }
  return out;
}

const remixPersistTimers: Record<string, ReturnType<typeof setTimeout>> = {};
function scheduleRemixMixPersist(
  projectId: string,
  stemId: string,
  patch: { gain?: number; pan?: number; muted?: boolean; blend?: number; source_mode?: RemixSourceMode }
) {
  const key = `${projectId}::${stemId}`;
  if (remixPersistTimers[key]) clearTimeout(remixPersistTimers[key]);
  remixPersistTimers[key] = setTimeout(() => {
    void fetch(
      `/api/projects/${encodeURIComponent(projectId)}/remix/tracks/${encodeURIComponent(stemId)}`,
      {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(patch),
      }
    );
  }, 180);
}

export const useStudioStore = create<StudioStore>((set, get) => ({
  meta: null,
  projectsList: [],
  current: null,
  activeJob: null,
  busyMessage: "",
  errorMessage: null,
  clearError: () => set({ errorMessage: null }),

  uiMode: (typeof window !== "undefined" && localStorage.getItem("decompost_ui_mode") === "advanced") ? "advanced" : "basic",
  libraryOpen: false,
  exportOpen: false,
  historyOpen: false,
  activeModule: "stems",
  fineTunePassId: null,
  rescueTargetStem: null,
  rescueScan: null,
  rescueSelectedDonors: [],
  inspectResult: null,

  playing: false,
  playheadSec: 0,
  monitorMode: "stems",
  mix: {},
  soloStemId: null,
  laneView: {},
  loopRange: null,

  zoom: 1,
  snapToGrid: true,
  selection: null,

  scoreWorkspace: null,
  activeSheetId: null,
  activeSheet: null,
  scoreImportOpen: false,
  scoreAuditionMode: "stem",

  remixWorkspace: null,
  remixSelectedStemId: null,
  remixPlaying: false,
  remixPlayheadSec: 0,
  remixSoloStemId: null,
  remixCompareOriginal: false,
  remixRenderingStemId: null,
  remixAudioReady: false,
  pendingSfzImports: [],
  sfzImportModalOpen: false,

  init: async () => {
    const [metaRes, projRes] = await Promise.all([fetch("/api/meta"), fetch("/api/projects")]);
    const meta: MetaPayload = await metaRes.json();
    const { projects } = await projRes.json();
    set({ meta, projectsList: projects });

    void get().checkPendingSfzImports();

    if (projects.length > 0) {
      await get().openProject(projects[0].project_id);
    } else {
      set({ libraryOpen: true });
    }
  },

  refreshLibrary: async () => {
    const res = await fetch("/api/projects");
    if (res.ok) {
      const { projects } = await res.json();
      set({ projectsList: projects });
    }
  },

  openProject: async (projectId: string) => {
    audioEngine.stop();
    remixAudioEngine.clearCache();
    set({ busyMessage: "Loading project stems & audio buffers...", playing: false, remixPlaying: false });
    try {
      const res = await fetch(`/api/projects/${encodeURIComponent(projectId)}`);
      if (!res.ok) throw new Error(await res.text());
      const payload: ProjectPayload = await res.json();

      const nextMix: Record<string, TrackMixSettings> = {};
      for (const s of payload.project.active_stems) {
        nextMix[s.id] = get().mix[s.id] || { muted: false, gain: 1.0, pan: 0.0 };
      }

      set({
        current: payload,
        mix: nextMix,
        soloStemId: null,
        selection: null,
        loopRange: null,
        playheadSec: 0,
        libraryOpen: false,
        fineTunePassId: null,
        rescueTargetStem: null,
        rescueScan: null,
        rescueSelectedDonors: [],
        scoreWorkspace: null,
        activeSheetId: null,
        activeSheet: null,
        scoreImportOpen: false,
        remixWorkspace: null,
        remixSelectedStemId: null,
        remixPlayheadSec: 0,
        remixSoloStemId: null,
        remixCompareOriginal: false,
        remixRenderingStemId: null,
        remixAudioReady: false,
      });

      await audioEngine.loadProjectTracks(
        payload.project.project_id,
        payload.project.active_stems.map((s) => s.id),
        payload.project.updated_at,
        payload.project.duration_sec
      );
      audioEngine.setPosition(0);
      if (get().activeModule === "score") {
        await get().loadScoreWorkspace();
      } else if (get().activeModule === "remix") {
        await get().loadRemixWorkspace();
      }
    } finally {
      set({ busyMessage: "" });
    }
  },

  importTrack: async (file: File, presetId: string, title: string) => {
    audioEngine.stop();
    const fd = new FormData();
    fd.append("file", file);
    fd.append("preset_id", presetId);
    fd.append("title", title);

    const res = await fetch("/api/projects/import", { method: "POST", body: fd });
    if (!res.ok) {
      throw new Error(await res.text());
    }
    const { job, project_id } = await res.json();
    set({ activeJob: job, libraryOpen: false });

    await pollJobUntilDone(job.job_id, (j) => set({ activeJob: j }));
    const finalJob = get().activeJob;
    set({ activeJob: null });
    if (finalJob?.status === "failed") {
      const msg = finalJob.error || "Separation failed";
      set({ errorMessage: msg });
      throw new Error(msg);
    }
    await get().refreshLibrary();
    await get().openProject(project_id);
    if (presetId === "as_is") {
      await get().openInspectModal("full_mix");
    }
  },

  renameProject: async (title: string) => {
    const cur = get().current;
    const trimmed = title.trim();
    if (!cur || !trimmed || trimmed === cur.project.title) return;
    const res = await fetch(`/api/projects/${encodeURIComponent(cur.project.project_id)}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ title: trimmed }),
    });
    if (!res.ok) return;
    const payload: ProjectPayload = await res.json();
    set({ current: payload });
    await get().refreshLibrary();
    if (get().scoreWorkspace || get().activeModule === "score") {
      await get().loadScoreWorkspace();
    }
  },

  deleteProject: async (projectId: string) => {
    await fetch(`/api/projects/${encodeURIComponent(projectId)}`, { method: "DELETE" });
    await get().refreshLibrary();
    if (get().current?.project.project_id === projectId) {
      audioEngine.stop();
      set({ current: null, playing: false, libraryOpen: true });
    }
  },

  togglePlay: () => {
    const cur = get().current;
    if (!cur) return;
    if (audioEngine.playing) {
      const pos = audioEngine.getCurrentTime();
      audioEngine.stop();
      audioEngine.setPosition(pos);
      set({ playing: false, playheadSec: pos });
    } else {
      audioEngine.setMonitorMode(get().monitorMode);
      audioEngine.play(get().playheadSec, get().mix, get().soloStemId);
      set({ playing: true });
      startPlayheadLoop(set, get);
    }
  },

  stopPlay: () => {
    audioEngine.stop();
    const loop = get().loopRange;
    const resetPos = loop ? loop[0] : 0;
    audioEngine.setPosition(resetPos);
    set({ playing: false, playheadSec: resetPos });
  },

  seek: (sec: number) => {
    const dur = get().current?.project.duration_sec || 0;
    const clamped = Math.max(0, Math.min(dur, sec));
    audioEngine.setPosition(clamped);
    set({ playheadSec: clamped });
  },

  setMonitorMode: (mode: MonitorMode) => {
    audioEngine.setMonitorMode(mode);
    set({ monitorMode: mode });
  },

  setLoopRange: (range: [number, number] | null) => {
    audioEngine.setLoopRange(range);
    set({ loopRange: range });
  },

  toggleSolo: (stemId: string) => {
    const nextSolo = get().soloStemId === stemId ? null : stemId;
    set({ soloStemId: nextSolo });
    audioEngine.updateMix(get().mix, nextSolo);
  },

  toggleMute: (stemId: string) => {
    const prev = get().mix[stemId] || { muted: false, gain: 1.0, pan: 0.0 };
    const nextMix = { ...get().mix, [stemId]: { ...prev, muted: !prev.muted } };
    const nextSolo = !prev.muted && get().soloStemId === stemId ? null : get().soloStemId;
    set({ mix: nextMix, soloStemId: nextSolo });
    audioEngine.updateMix(nextMix, nextSolo);
  },

  setStemGain: (stemId: string, gain: number) => {
    const prev = get().mix[stemId] || { muted: false, gain: 1.0, pan: 0.0 };
    const nextMix = { ...get().mix, [stemId]: { ...prev, gain } };
    set({ mix: nextMix });
    audioEngine.updateMix(nextMix, get().soloStemId);
  },

  setStemPan: (stemId: string, pan: number) => {
    const prev = get().mix[stemId] || { muted: false, gain: 1.0, pan: 0.0 };
    const nextMix = { ...get().mix, [stemId]: { ...prev, pan } };
    set({ mix: nextMix });
    audioEngine.updateMix(nextMix, get().soloStemId);
  },

  toggleLaneView: (stemId: string) => {
    const curMode = get().laneView[stemId] || "waveform";
    set({
      laneView: {
        ...get().laneView,
        [stemId]: curMode === "waveform" ? "spectrogram" : "waveform",
      },
    });
  },

  setZoom: (zoom: number) => set({ zoom: Math.max(1, Math.min(20, zoom)) }),
  setSnapToGrid: (snap: boolean) => set({ snapToGrid: snap }),
  setSelection: (sel: RegionSelection | null) => set({ selection: sel }),
  setLibraryOpen: (open: boolean) => set({ libraryOpen: open }),
  setExportOpen: (open: boolean) => set({ exportOpen: open }),
  setHistoryOpen: (open: boolean) => set({ historyOpen: open }),
  setUiMode: (mode: UiMode) => {
    try {
      localStorage.setItem("decompost_ui_mode", mode);
    } catch {
      // ignore storage quota errors
    }
    set({ uiMode: mode });
  },
  setActiveModule: (modId: string) => {
    const prev = get().activeModule;
    if (modId === "remix" && prev !== "remix") {
      audioEngine.stop();
      set({ playing: false });
    } else if (prev === "remix" && modId !== "remix") {
      remixAudioEngine.stop();
      set({ remixPlaying: false });
    }
    set({ activeModule: modId });
    if (modId === "score") {
      if (get().current) {
        void get().loadScoreWorkspace();
      }
    } else if (modId === "remix") {
      if (get().current) {
        void get().loadRemixWorkspace();
      }
    } else if (prev === "score") {
      // Restore Module 1 monitor/mix settings when returning from Score auditioning
      audioEngine.setMonitorMode(get().monitorMode);
      audioEngine.updateMix(get().mix, get().soloStemId);
    }
  },
  setFineTunePassId: (passId: PassId | null) =>
    set(
      passId
        ? { fineTunePassId: passId, rescueTargetStem: null, rescueScan: null, rescueSelectedDonors: [] }
        : { fineTunePassId: null }
    ),

  openRescueDrawer: async (stemId: string) => {
    const cur = get().current;
    if (!cur) return;
    if (get().rescueTargetStem === stemId) {
      set({ rescueTargetStem: null, rescueScan: null, rescueSelectedDonors: [] });
      return;
    }
    set({
      fineTunePassId: null,
      rescueTargetStem: stemId,
      rescueScan: null,
      rescueSelectedDonors: [],
      busyMessage: `Scanning for missing ${stemId} sections across other stems...`,
    });
    try {
      const res = await fetch(
        `/api/projects/${encodeURIComponent(cur.project.project_id)}/rescue-scan/${encodeURIComponent(stemId)}`
      );
      if (!res.ok) throw new Error(await res.text());
      const scan: RescueScanResult = await res.json();
      const rec = scan.donors.filter((d) => d.recommended).map((d) => d.stem_id);
      const fallback = scan.donors[0] ? [scan.donors[0].stem_id] : [];
      set({
        rescueScan: scan,
        rescueSelectedDonors: rec.length > 0 ? rec : fallback,
      });
    } finally {
      set({ busyMessage: "" });
    }
  },

  closeRescueDrawer: () =>
    set({ rescueTargetStem: null, rescueScan: null, rescueSelectedDonors: [] }),

  setRescueSelectedDonors: (donors: string[]) => set({ rescueSelectedDonors: donors }),

  openInspectModal: async (stemId: string) => {
    const cur = get().current;
    if (!cur) return;
    set({ busyMessage: `Analyzing contents & mixed-in bleed inside ${stemId}...` });
    try {
      const res = await fetch(
        `/api/projects/${encodeURIComponent(cur.project.project_id)}/inspect-stem/${encodeURIComponent(stemId)}`
      );
      if (!res.ok) throw new Error(await res.text());
      const result: StemInspectResult = await res.json();
      set({ inspectResult: result });
    } finally {
      set({ busyMessage: "" });
    }
  },

  closeInspectModal: () => set({ inspectResult: null }),

  updateRhythm: async (bpmMult?: number, beatShift?: number) => {
    const cur = get().current;
    if (!cur) return;
    const res = await fetch(`/api/projects/${cur.project.project_id}/rhythm`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ bpm_multiplier: bpmMult, beat_shift: beatShift }),
    });
    if (res.ok) set({ current: await res.json() });
  },

  applyRemask: async (passId, sharpness, stemBias, debleedGate, conserveMix) => {
    const cur = get().current;
    if (!cur) return;
    set({ busyMessage: "Re-masking stems via STFT Wiener projection..." });
    try {
      const res = await fetch(`/api/projects/${cur.project.project_id}/remask`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          pass_id: passId,
          sharpness,
          stem_bias: stemBias,
          debleed_gate: debleedGate,
          conserve_mix: conserveMix,
        }),
      });
      if (!res.ok) throw new Error(await res.text());
      await applyUpdatedProjectPayload(await res.json(), set, get);
    } finally {
      set({ busyMessage: "" });
    }
  },

  switchTake: async (passId, takeId) => {
    const cur = get().current;
    if (!cur) return;
    set({ busyMessage: `Switching ${passId} to ${takeId}...` });
    try {
      const res = await fetch(`/api/projects/${cur.project.project_id}/switch-take`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ pass_id: passId, take_id: takeId }),
      });
      if (!res.ok) throw new Error(await res.text());
      await applyUpdatedProjectPayload(await res.json(), set, get);
    } finally {
      set({ busyMessage: "" });
    }
  },

  rerunPassWithModel: async (passId, modelId) => {
    const cur = get().current;
    if (!cur) return;
    const res = await fetch(`/api/projects/${cur.project.project_id}/rerun-pass`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ pass_id: passId, model_id: modelId }),
    });
    if (!res.ok) throw new Error(await res.text());
    const { job } = await res.json();
    set({ activeJob: job });
    await pollJobUntilDone(job.job_id, (j) => set({ activeJob: j }));
    const finished = get().activeJob;
    set({ activeJob: null });
    if (finished?.status === "failed") {
      const msg = finished.error || "Alternate model separation failed";
      set({ errorMessage: msg });
      throw new Error(msg);
    }
    const fresh = await fetch(`/api/projects/${cur.project.project_id}`);
    if (fresh.ok) {
      await applyUpdatedProjectPayload(await fresh.json(), set, get);
    }
  },

  subsplitStem: async (stemId, keepStems) => {
    const cur = get().current;
    if (!cur) return;
    set({ inspectResult: null });
    const res = await fetch(`/api/projects/${cur.project.project_id}/subsplit/${stemId}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ keep_stems: keepStems ?? null }),
    });
    if (!res.ok) throw new Error(await res.text());
    const { job } = await res.json();
    set({ activeJob: job });
    await pollJobUntilDone(job.job_id, (j) => set({ activeJob: j }));
    const finished = get().activeJob;
    set({ activeJob: null });
    if (finished?.status === "failed") {
      const msg = finished.error || "Sub-split failed";
      set({ errorMessage: msg });
      throw new Error(msg);
    }
    const fresh = await fetch(`/api/projects/${cur.project.project_id}`);
    if (fresh.ok) {
      await applyUpdatedProjectPayload(await fresh.json(), set, get);
      await get().refreshLibrary();
    }
  },

  applyInspectActions: async ({
    stemId,
    doSubsplit,
    keepStems,
    splitPresetId,
    expandPasses,
    highPrecision,
    modelId,
    passModels,
    bleedExtracts,
  }) => {
    const cur = get().current;
    if (!cur) return;
    if (!doSubsplit && bleedExtracts.length === 0) return;

    set({
      inspectResult: null,
      busyMessage: doSubsplit ? "" : `Applying bleed cleanup on ${stemId}...`,
    });
    try {
      const res = await fetch(
        `/api/projects/${encodeURIComponent(cur.project.project_id)}/apply-inspect/${encodeURIComponent(stemId)}`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            do_subsplit: doSubsplit,
            keep_stems: keepStems ?? null,
            split_preset_id: splitPresetId ?? null,
            expand_passes: expandPasses ?? null,
            high_precision: Boolean(highPrecision),
            model_id: modelId ?? null,
            pass_models: passModels ?? null,
            bleed_extracts: bleedExtracts,
          }),
        }
      );
      if (!res.ok) throw new Error(await res.text());
      const data = await res.json();
      if (data.mode === "job" && data.job) {
        set({ activeJob: data.job });
        await pollJobUntilDone(data.job.job_id, (j) => set({ activeJob: j }));
        const finished = get().activeJob;
        set({ activeJob: null });
        if (finished?.status === "failed") {
          throw new Error(finished.error || "Sub-split failed");
        }
        const fresh = await fetch(`/api/projects/${cur.project.project_id}`);
        if (fresh.ok) {
          await applyUpdatedProjectPayload(await fresh.json(), set, get);
          await get().refreshLibrary();
        }
      } else if (data.payload) {
        await applyUpdatedProjectPayload(data.payload, set, get);
      }
    } finally {
      set({ busyMessage: "" });
    }
  },

  extractBleed: async (sourceStem, bleedType, destinationStem, strength) => {
    const cur = get().current;
    if (!cur) return;
    set({ inspectResult: null, busyMessage: `Extracting ${bleedType.replace("_", " ")} bleed from ${sourceStem}...` });
    try {
      const res = await fetch(`/api/projects/${cur.project.project_id}/extract-bleed`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          source_stem: sourceStem,
          bleed_type: bleedType,
          destination_stem: destinationStem,
          strength,
        }),
      });
      if (!res.ok) throw new Error(await res.text());
      await applyUpdatedProjectPayload(await res.json(), set, get);
    } finally {
      set({ busyMessage: "" });
    }
  },

  removeBleedExtract: async (extractId) => {
    const cur = get().current;
    if (!cur) return;
    set({ busyMessage: "Removing bleed extraction..." });
    try {
      const res = await fetch(`/api/projects/${cur.project.project_id}/extract-bleed/${extractId}`, {
        method: "DELETE",
      });
      if (res.ok) await applyUpdatedProjectPayload(await res.json(), set, get);
    } finally {
      set({ busyMessage: "" });
    }
  },

  applyDereverb: async ({ sourceStem, modelId, destinationStem, strength }) => {
    const cur = get().current;
    if (!cur) return;
    set({ inspectResult: null });
    const res = await fetch(`/api/projects/${encodeURIComponent(cur.project.project_id)}/dereverb`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        source_stem: sourceStem,
        model_id: modelId,
        destination_stem: destinationStem,
        strength,
      }),
    });
    if (!res.ok) throw new Error(await res.text());
    const { job } = await res.json();
    set({ activeJob: job });
    await pollJobUntilDone(job.job_id, (j) => set({ activeJob: j }));
    const finished = get().activeJob;
    set({ activeJob: null });
    if (finished?.status === "failed") {
      const msg = finished.error || "De-Reverb / De-Echo failed";
      set({ errorMessage: msg });
      throw new Error(msg);
    }
    const fresh = await fetch(`/api/projects/${encodeURIComponent(cur.project.project_id)}`);
    if (fresh.ok) {
      await applyUpdatedProjectPayload(await fresh.json(), set, get);
    }
  },

  removeDereverb: async (dereverbId) => {
    const cur = get().current;
    if (!cur) return;
    set({ busyMessage: "Removing de-reverb / de-echo..." });
    try {
      const res = await fetch(
        `/api/projects/${encodeURIComponent(cur.project.project_id)}/dereverbs/${encodeURIComponent(dereverbId)}`,
        { method: "DELETE" }
      );
      if (res.ok) await applyUpdatedProjectPayload(await res.json(), set, get);
    } finally {
      set({ busyMessage: "" });
    }
  },

  restoreSuppressedStem: async (stemId) => {
    const cur = get().current;
    if (!cur) return;
    set({ busyMessage: `Restoring ${stemId} lane...` });
    try {
      const res = await fetch(`/api/projects/${cur.project.project_id}/restore-stem/${stemId}`, {
        method: "POST",
      });
      if (res.ok) await applyUpdatedProjectPayload(await res.json(), set, get);
    } finally {
      set({ busyMessage: "" });
    }
  },

  hideForcedStem: async (stemId) => {
    const cur = get().current;
    if (!cur) return;
    set({ busyMessage: `Removing ${stemId} lane...` });
    try {
      const res = await fetch(`/api/projects/${cur.project.project_id}/hide-stem/${stemId}`, {
        method: "POST",
      });
      if (res.ok) {
        if (get().soloStemId === stemId) set({ soloStemId: null });
        if (get().rescueTargetStem === stemId) set({ rescueTargetStem: null, rescueScan: null, rescueSelectedDonors: [] });
        await applyUpdatedProjectPayload(await res.json(), set, get);
      }
    } finally {
      set({ busyMessage: "" });
    }
  },

  mergeStem: async (fromStem, toStem) => {
    const cur = get().current;
    if (!cur || fromStem === toStem) return;
    set({ busyMessage: `Moving ${fromStem} into ${toStem}...` });
    try {
      const res = await fetch(`/api/projects/${cur.project.project_id}/merge-stem`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ from_stem: fromStem, to_stem: toStem }),
      });
      if (!res.ok) throw new Error(await res.text());
      if (get().soloStemId === fromStem) set({ soloStemId: null });
      if (get().rescueTargetStem === fromStem) set({ rescueTargetStem: null, rescueScan: null, rescueSelectedDonors: [] });
      await applyUpdatedProjectPayload(await res.json(), set, get);
    } finally {
      set({ busyMessage: "" });
    }
  },

  applyRegionMove: async (toStem, band) => {
    const cur = get().current;
    const sel = get().selection;
    if (!cur || !sel) return;
    set({ busyMessage: `Moving region to ${toStem} (${band})...` });
    try {
      const res = await fetch(`/api/projects/${cur.project.project_id}/patches`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          start_sec: sel.startSec,
          end_sec: sel.endSec,
          from_stem: sel.stemId,
          to_stem: toStem,
          band,
          crossfade_ms: 15.0,
        }),
      });
      if (!res.ok) throw new Error(await res.text());
      set({ selection: null });
      await applyUpdatedProjectPayload(await res.json(), set, get);
    } finally {
      set({ busyMessage: "" });
    }
  },

  carveSelectionToNewStem: async ({ label, role, color, band }) => {
    const cur = get().current;
    const sel = get().selection;
    const clean = label.trim();
    if (!cur || !sel || !clean) return;
    set({ busyMessage: `Carving selection into new '${clean}' lane...` });
    try {
      const res = await fetch(
        `/api/projects/${encodeURIComponent(cur.project.project_id)}/custom-stems/from-region`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            start_sec: sel.startSec,
            end_sec: sel.endSec,
            from_stem: sel.stemId,
            label: clean,
            role,
            color,
            band,
            crossfade_ms: 15.0,
          }),
        }
      );
      if (!res.ok) throw new Error(await res.text());
      set({ selection: null });
      await applyUpdatedProjectPayload(await res.json(), set, get);
    } finally {
      set({ busyMessage: "" });
    }
  },

  extractInstrumentByQuery: async ({ label, role, color }) => {
    const cur = get().current;
    const sel = get().selection;
    const clean = label.trim();
    if (!cur || !sel || !clean) return;
    const res = await fetch(
      `/api/projects/${encodeURIComponent(cur.project.project_id)}/custom-stems/query-extract`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          source_stem: sel.stemId,
          query_stem: sel.stemId,
          start_sec: sel.startSec,
          end_sec: sel.endSec,
          label: clean,
          role,
          color,
        }),
      }
    );
    if (!res.ok) throw new Error(await res.text());
    const { job } = await res.json();
    set({ activeJob: job, selection: null });
    await pollJobUntilDone(job.job_id, (j) => set({ activeJob: j }));
    const finished = get().activeJob;
    set({ activeJob: null });
    if (finished?.status === "failed") {
      const msg = finished.error || "Banquet query extraction failed";
      set({ errorMessage: msg });
      throw new Error(msg);
    }
    const fresh = await fetch(`/api/projects/${encodeURIComponent(cur.project.project_id)}`);
    if (fresh.ok) {
      await applyUpdatedProjectPayload(await fresh.json(), set, get);
    }
  },

  renameStem: async (stemId, label) => {
    const cur = get().current;
    const clean = label.trim();
    if (!cur || !clean) return;
    const res = await fetch(
      `/api/projects/${encodeURIComponent(cur.project.project_id)}/stems/${encodeURIComponent(stemId)}`,
      {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ label: clean }),
      }
    );
    if (!res.ok) throw new Error(await res.text());
    await applyUpdatedProjectPayload(await res.json(), set, get);
  },

  removePatch: async (patchId) => {
    const cur = get().current;
    if (!cur) return;
    set({ busyMessage: "Removing region patch..." });
    try {
      const res = await fetch(`/api/projects/${cur.project.project_id}/patches/${patchId}`, {
        method: "DELETE",
      });
      if (res.ok) await applyUpdatedProjectPayload(await res.json(), set, get);
    } finally {
      set({ busyMessage: "" });
    }
  },

  applyRescue: async (params) => {
    const cur = get().current;
    const target = get().rescueTargetStem;
    if (!cur || !target || params.donorStems.length === 0) return;
    set({ busyMessage: `Extracting missing ${target} notes from selected donor stem(s)...` });
    try {
      const res = await fetch(`/api/projects/${cur.project.project_id}/rescues`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          target_stem: target,
          donor_stems: params.donorStems,
          scope: params.scope,
          start_sec: params.startSec ?? null,
          end_sec: params.endSec ?? null,
          min_freq_hz: params.minFreqHz,
          max_freq_hz: params.maxFreqHz,
          strength: params.strength,
          include_harmonics: params.includeHarmonics,
        }),
      });
      if (!res.ok) throw new Error(await res.text());
      const updated: ProjectPayload = await res.json();
      await applyUpdatedProjectPayload(updated, set, get);
      // Refresh diagnostic scan so remaining gaps reflect the newly recovered audio
      const scanRes = await fetch(
        `/api/projects/${encodeURIComponent(cur.project.project_id)}/rescue-scan/${encodeURIComponent(target)}`
      );
      if (scanRes.ok) {
        set({ rescueScan: await scanRes.json() });
      }
    } finally {
      set({ busyMessage: "" });
    }
  },

  removeRescue: async (rescueId) => {
    const cur = get().current;
    if (!cur) return;
    set({ busyMessage: "Removing stem rescue..." });
    try {
      const res = await fetch(`/api/projects/${cur.project.project_id}/rescues/${rescueId}`, {
        method: "DELETE",
      });
      if (res.ok) await applyUpdatedProjectPayload(await res.json(), set, get);
    } finally {
      set({ busyMessage: "" });
    }
  },

  undo: async () => {
    const cur = get().current;
    if (!cur || !cur.project.can_undo) return;
    set({ busyMessage: `Undoing: ${cur.project.undo_label}...` });
    try {
      const res = await fetch(`/api/projects/${cur.project.project_id}/undo`, { method: "POST" });
      if (res.ok) await applyUpdatedProjectPayload(await res.json(), set, get);
    } finally {
      set({ busyMessage: "" });
    }
  },

  redo: async () => {
    const cur = get().current;
    if (!cur || !cur.project.can_redo) return;
    set({ busyMessage: `Redoing: ${cur.project.redo_label}...` });
    try {
      const res = await fetch(`/api/projects/${cur.project.project_id}/redo`, { method: "POST" });
      if (res.ok) await applyUpdatedProjectPayload(await res.json(), set, get);
    } finally {
      set({ busyMessage: "" });
    }
  },

  finalizeStems: async () => {
    const cur = get().current;
    if (!cur) return;
    set({ busyMessage: "Writing lossless finalized stems & manifest.json..." });
    try {
      const res = await fetch(`/api/projects/${cur.project.project_id}/finalize`, { method: "POST" });
      if (!res.ok) throw new Error(await res.text());
      const payload = await res.json();
      set({ current: payload });
      await get().refreshLibrary();
      if (get().activeModule === "score") {
        await get().loadScoreWorkspace();
      } else if (get().activeModule === "remix") {
        await get().loadRemixWorkspace();
      }
    } finally {
      set({ busyMessage: "" });
    }
  },

  // ---------------------------------------------------------------------------
  // Module 2: Stem Notatifier
  // ---------------------------------------------------------------------------

  loadScoreWorkspace: async () => {
    const cur = get().current;
    if (!cur) {
      set({ scoreWorkspace: null, activeSheetId: null, activeSheet: null });
      return;
    }
    const res = await fetch(`/api/projects/${encodeURIComponent(cur.project.project_id)}/score`);
    if (!res.ok) return;
    const wsPayload: ScoreWorkspacePayload = await res.json();
    const sheets = wsPayload.workspace.sheets;
    const curId = get().activeSheetId;
    const keepId = curId && sheets.some((s) => s.id === curId) ? curId : (sheets[0]?.id || null);

    set({ scoreWorkspace: wsPayload, activeSheetId: keepId });
    if (keepId) {
      await get().selectScoreSheet(keepId);
    } else {
      set({ activeSheet: null });
    }
  },

  setScoreImportOpen: (open: boolean) => set({ scoreImportOpen: open }),

  setScoreAuditionMode: (mode: ScoreAuditionMode) => {
    set({ scoreAuditionMode: mode });
    const sh = get().activeSheet;
    if (audioEngine.playing && get().activeModule === "score" && sh) {
      const stemId = sh.meta.stem_id;
      if (mode === "stem" && audioEngine.getBuffer(stemId)) {
        audioEngine.setMonitorMode("stems");
        audioEngine.updateMix(get().mix, stemId);
      } else {
        audioEngine.setMonitorMode("original");
        audioEngine.updateMix(get().mix, null);
      }
    }
  },

  createScoreSheet: async (params) => {
    const cur = get().current;
    if (!cur) return;
    const res = await fetch(`/api/projects/${encodeURIComponent(cur.project.project_id)}/score/sheets`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(params),
    });
    if (!res.ok) {
      throw new Error(await res.text());
    }
    const { job_id, sheet_id } = await res.json();
    set({
      scoreImportOpen: false,
      activeJob: {
        job_id,
        project_id: cur.project.project_id,
        kind: "score_convert",
        status: "running",
        percent: 5,
        stage: "Starting notation conversion...",
        detail: "",
        error: null,
      },
    });
    await pollJobUntilDone(job_id, (j) => set({ activeJob: j }));
    const finalJob = get().activeJob;
    set({ activeJob: null });
    if (finalJob?.status === "failed") {
      throw new Error(finalJob.error || "Conversion failed");
    }
    await get().loadScoreWorkspace();
    await get().selectScoreSheet(sheet_id);
  },

  selectScoreSheet: async (sheetId: string) => {
    const cur = get().current;
    if (!cur) return;
    set({ activeSheetId: sheetId });
    const res = await fetch(
      `/api/projects/${encodeURIComponent(cur.project.project_id)}/score/sheets/${encodeURIComponent(sheetId)}`
    );
    if (!res.ok) return;
    const detail: ScoreSheetDetailPayload = await res.json();
    set({ activeSheet: detail, activeSheetId: sheetId });
  },

  updateScoreSheet: async (sheetId: string, patch) => {
    const cur = get().current;
    if (!cur) return;
    set({ busyMessage: "Updating sheet..." });
    try {
      const res = await fetch(
        `/api/projects/${encodeURIComponent(cur.project.project_id)}/score/sheets/${encodeURIComponent(sheetId)}`,
        {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(patch),
        }
      );
      if (!res.ok) throw new Error(await res.text());
      const data = await res.json();
      if (data.job_id) {
        set({
          busyMessage: "",
          activeJob: {
            job_id: data.job_id,
            project_id: cur.project.project_id,
            kind: "score_convert",
            status: "running",
            percent: 5,
            stage: "Re-transcribing stem...",
            detail: "",
            error: null,
          },
        });
        await pollJobUntilDone(data.job_id, (j) => set({ activeJob: j }));
        const finalJob = get().activeJob;
        set({ activeJob: null });
        if (finalJob?.status === "failed") {
          throw new Error(finalJob.error || "Re-transcription failed");
        }
        await get().loadScoreWorkspace();
        await get().selectScoreSheet(sheetId);
      } else {
        set({
          activeSheet: data,
          activeSheetId: sheetId,
          ...(data.workspace ? { scoreWorkspace: data.workspace } : {}),
        });
      }
    } finally {
      set({ busyMessage: "" });
    }
  },

  deleteScoreSheet: async (sheetId: string) => {
    const cur = get().current;
    if (!cur) return;
    const res = await fetch(
      `/api/projects/${encodeURIComponent(cur.project.project_id)}/score/sheets/${encodeURIComponent(sheetId)}`,
      { method: "DELETE" }
    );
    if (!res.ok) return;
    const wsPayload: ScoreWorkspacePayload = await res.json();
    const sheets = wsPayload.workspace.sheets;
    const nextId = get().activeSheetId === sheetId ? (sheets[0]?.id || null) : get().activeSheetId;
    set({ scoreWorkspace: wsPayload, activeSheetId: nextId });
    if (nextId) {
      await get().selectScoreSheet(nextId);
    } else {
      set({ activeSheet: null });
    }
  },

  updateScoreKey: async (keyRoot: number, keyMode: KeyMode) => {
    const cur = get().current;
    if (!cur) return;
    set({ busyMessage: "Updating key & refreshing score sheets..." });
    try {
      const res = await fetch(`/api/projects/${encodeURIComponent(cur.project.project_id)}/score/key`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ key_root: keyRoot, key_mode: keyMode }),
      });
      if (!res.ok) throw new Error(await res.text());
      const wsPayload: ScoreWorkspacePayload = await res.json();
      set({ scoreWorkspace: wsPayload });
      const activeId = get().activeSheetId;
      if (activeId) {
        await get().selectScoreSheet(activeId);
      }
    } finally {
      set({ busyMessage: "" });
    }
  },

  playScoreFromSec: (sec: number, stemId: string) => {
    const cur = get().current;
    if (!cur) return;
    const clamped = Math.max(0, Math.min(cur.project.duration_sec, sec));
    const mode = get().scoreAuditionMode;
    const useStem = mode === "stem" && Boolean(audioEngine.getBuffer(stemId));
    audioEngine.setMonitorMode(useStem ? "stems" : "original");
    audioEngine.play(clamped, get().mix, useStem ? stemId : null);
    set({ playing: true, playheadSec: clamped });
    startPlayheadLoop(set, get);
  },

  toggleScorePlay: (stemId: string) => {
    const cur = get().current;
    if (!cur) return;
    if (audioEngine.playing) {
      const pos = audioEngine.getCurrentTime();
      audioEngine.stop();
      audioEngine.setPosition(pos);
      set({ playing: false, playheadSec: pos });
    } else {
      get().playScoreFromSec(get().playheadSec, stemId);
    }
  },

  // ---------------------------------------------------------------------------
  // Module 3: Song Recomposter
  // ---------------------------------------------------------------------------

  loadRemixWorkspace: async () => {
    const cur = get().current;
    if (!cur) {
      set({ remixWorkspace: null, remixSelectedStemId: null, remixAudioReady: false });
      return;
    }
    const pid = cur.project.project_id;
    const res = await fetch(`/api/projects/${encodeURIComponent(pid)}/remix/workspace`);
    if (!res.ok) return;
    const payload: RemixWorkspacePayload = await res.json();

    const prevSel = get().remixSelectedStemId;
    const firstSupported = payload.stems.find((s) => s.capabilities.supported)?.id || null;
    const keepSel =
      prevSel && payload.stems.some((s) => s.id === prevSel)
        ? prevSel
        : (firstSupported || payload.stems[0]?.id || null);

    set({ remixWorkspace: payload, remixSelectedStemId: keepSel });

    if (Array.isArray(payload.pending_sfz_imports)) {
      const dismissed = readDismissedSfzFolders();
      const shouldOpen = payload.pending_sfz_imports.some((p) => !dismissed.has(p.folder_name));
      set((state) => ({
        pendingSfzImports: payload.pending_sfz_imports!,
        sfzImportModalOpen: state.sfzImportModalOpen || shouldOpen,
      }));
    }

    if (payload.is_finalized && payload.finalized_at && payload.duration_sec) {
      await remixAudioEngine.loadFinalizedTracks(
        pid,
        payload.stems.map((s) => s.id),
        payload.finalized_at,
        payload.duration_sec
      );
      if (payload.workspace) {
        const blends: Record<string, number> = {};
        for (const [sid, tr] of Object.entries(payload.workspace.tracks)) {
          blends[sid] = tr.source_mode === "original" ? 0 : (tr.blend > 0.005 ? tr.blend : 1);
        }
        remixAudioEngine.syncTrackBlends(blends);
        await Promise.all(
          payload.stems
            .filter((s) => s.has_rendered && payload.workspace!.tracks[s.id]?.rendered_version)
            .map((s) =>
              remixAudioEngine.loadRenderedTrack(
                pid,
                s.id,
                payload.workspace!.tracks[s.id].rendered_version
              )
            )
        );
      }
      set({ remixAudioReady: true });
    } else {
      remixAudioEngine.clearCache();
      set({ remixAudioReady: false });
    }
  },

  selectRemixStem: (stemId: string) => set({ remixSelectedStemId: stemId }),

  resetRemixWorkspace: async () => {
    const cur = get().current;
    if (!cur) return;
    const pid = cur.project.project_id;
    const res = await fetch(`/api/projects/${encodeURIComponent(pid)}/remix/reset`, {
      method: "POST",
    });
    if (!res.ok) throw new Error(await res.text());
    const payload: RemixWorkspacePayload = await res.json();
    remixAudioEngine.clearRecomposedBuffers();
    if (payload.workspace) {
      const blends: Record<string, number> = {};
      for (const [sid, tr] of Object.entries(payload.workspace.tracks)) {
        blends[sid] = tr.source_mode === "original" ? 0 : (tr.blend > 0.005 ? tr.blend : 1);
      }
      remixAudioEngine.syncTrackBlends(blends);
    }
    set({
      remixWorkspace: payload,
      remixPlaying: false,
      remixPlayheadSec: 0,
      remixSoloStemId: null,
      remixCompareOriginal: false,
      remixRenderingStemId: null,
    });
  },

  updateRemixTrack: async (stemId, patch) => {
    const cur = get().current;
    const ws = get().remixWorkspace;
    if (!cur || !ws) return;
    const pid = cur.project.project_id;

    // Instant optimistic swap if switching to an already-rendered track
    const existingStem = ws.stems.find((s) => s.id === stemId);
    const willProbablyRender =
      Boolean(existingStem?.capabilities.supported) &&
      (Boolean(patch.force_render) ||
        patch.kit_id !== undefined ||
        patch.instrument_id !== undefined ||
        patch.tracking_mode !== undefined ||
        patch.octave_shift !== undefined ||
        patch.play_style !== undefined ||
        patch.brightness !== undefined ||
        patch.sustain !== undefined ||
        patch.chorus !== undefined ||
        patch.quantize_strength !== undefined ||
        patch.sensitivity !== undefined ||
        patch.kit_mode !== undefined ||
        (patch.source_mode === "recomposed" && !existingStem?.has_rendered));

    if (patch.blend !== undefined && (!willProbablyRender || patch.blend <= 0.01)) {
      remixAudioEngine.setTrackBlend(stemId, patch.blend);
    } else if (patch.source_mode && (!willProbablyRender || patch.source_mode === "original")) {
      remixAudioEngine.setTrackSource(stemId, patch.source_mode);
    }

    const seq = (remixUpdateSeq[stemId] || 0) + 1;
    remixUpdateSeq[stemId] = seq;

    if (willProbablyRender) {
      set({ remixRenderingStemId: stemId });
    }
    try {
      const res = await fetch(
        `/api/projects/${encodeURIComponent(pid)}/remix/tracks/${encodeURIComponent(stemId)}`,
        {
          method: "PUT",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(patch),
        }
      );
      if (!res.ok) throw new Error(await res.text());
      const updated: RemixWorkspacePayload = await res.json();
      if (remixUpdateSeq[stemId] !== seq) return;
      set({ remixWorkspace: updated });

      const tr = updated.workspace?.tracks[stemId];
      if (tr) {
        const effBlend = tr.source_mode === "original" ? 0 : (tr.blend > 0.005 ? tr.blend : 1);
        remixAudioEngine.setTrackBlend(stemId, effBlend);
        if (tr.rendered_version) {
          await remixAudioEngine.loadRenderedTrack(pid, stemId, tr.rendered_version);
        }
        if (remixUpdateSeq[stemId] !== seq) return;
        remixAudioEngine.setTrackBlend(stemId, effBlend);
        remixAudioEngine.updateMix(buildRemixMixMap(updated), get().remixSoloStemId);
      }
    } finally {
      if (remixUpdateSeq[stemId] === seq && get().remixRenderingStemId === stemId) {
        set({ remixRenderingStemId: null });
      }
    }
  },

  toggleRemixPlay: () => {
    const ws = get().remixWorkspace;
    if (!ws || !ws.is_finalized) return;
    if (remixAudioEngine.playing) {
      const pos = remixAudioEngine.getCurrentTime();
      remixAudioEngine.stop();
      remixAudioEngine.setPosition(pos);
      set({ remixPlaying: false, remixPlayheadSec: pos });
    } else {
      audioEngine.stop();
      set({ playing: false });
      remixAudioEngine.play(get().remixPlayheadSec, buildRemixMixMap(ws), get().remixSoloStemId);
      set({ remixPlaying: true });
      startRemixPlayheadLoop(set);
    }
  },

  stopRemixPlay: () => {
    remixAudioEngine.stop();
    remixAudioEngine.setPosition(0);
    set({ remixPlaying: false, remixPlayheadSec: 0 });
  },

  seekRemix: (sec: number) => {
    const dur = get().remixWorkspace?.duration_sec || 0;
    const clamped = Math.max(0, Math.min(dur, sec));
    remixAudioEngine.setPosition(clamped);
    set({ remixPlayheadSec: clamped });
  },

  toggleRemixSolo: (stemId: string) => {
    const nextSolo = get().remixSoloStemId === stemId ? null : stemId;
    set({ remixSoloStemId: nextSolo });
    remixAudioEngine.updateMix(buildRemixMixMap(get().remixWorkspace), nextSolo);
  },

  toggleRemixMute: (stemId: string) => {
    const cur = get().current;
    const ws = get().remixWorkspace;
    if (!cur || !ws?.workspace?.tracks[stemId]) return;
    const tr = ws.workspace.tracks[stemId];
    const nextMuted = !tr.muted;
    const nextWs: RemixWorkspacePayload = {
      ...ws,
      workspace: {
        ...ws.workspace,
        tracks: {
          ...ws.workspace.tracks,
          [stemId]: { ...tr, muted: nextMuted },
        },
      },
    };
    set({ remixWorkspace: nextWs });
    remixAudioEngine.updateMix(buildRemixMixMap(nextWs), get().remixSoloStemId);
    scheduleRemixMixPersist(cur.project.project_id, stemId, { muted: nextMuted });
  },

  setRemixStemGain: (stemId: string, gain: number) => {
    const cur = get().current;
    const ws = get().remixWorkspace;
    if (!cur || !ws?.workspace?.tracks[stemId]) return;
    const tr = ws.workspace.tracks[stemId];
    const clamped = Math.max(0, Math.min(1.5, gain));
    const nextWs: RemixWorkspacePayload = {
      ...ws,
      workspace: {
        ...ws.workspace,
        tracks: {
          ...ws.workspace.tracks,
          [stemId]: { ...tr, gain: clamped },
        },
      },
    };
    set({ remixWorkspace: nextWs });
    remixAudioEngine.updateMix(buildRemixMixMap(nextWs), get().remixSoloStemId);
    scheduleRemixMixPersist(cur.project.project_id, stemId, { gain: clamped });
  },

  setRemixStemPan: (stemId: string, pan: number) => {
    const cur = get().current;
    const ws = get().remixWorkspace;
    if (!cur || !ws?.workspace?.tracks[stemId]) return;
    const tr = ws.workspace.tracks[stemId];
    const clamped = Math.max(-1, Math.min(1, pan));
    const nextWs: RemixWorkspacePayload = {
      ...ws,
      workspace: {
        ...ws.workspace,
        tracks: {
          ...ws.workspace.tracks,
          [stemId]: { ...tr, pan: clamped },
        },
      },
    };
    set({ remixWorkspace: nextWs });
    remixAudioEngine.updateMix(buildRemixMixMap(nextWs), get().remixSoloStemId);
    scheduleRemixMixPersist(cur.project.project_id, stemId, { pan: clamped });
  },

  setRemixStemBlend: (stemId: string, blend: number) => {
    const cur = get().current;
    const ws = get().remixWorkspace;
    if (!cur || !ws?.workspace?.tracks[stemId]) return;
    const tr = ws.workspace.tracks[stemId];
    const stem = ws.stems.find((s) => s.id === stemId);
    const clamped = Math.max(0, Math.min(1, blend));
    const normBlend = clamped <= 0.01 ? 0 : clamped;
    const nextMode: RemixSourceMode = normBlend > 0.01 ? "recomposed" : "original";
    const nextWs: RemixWorkspacePayload = {
      ...ws,
      workspace: {
        ...ws.workspace,
        tracks: {
          ...ws.workspace.tracks,
          [stemId]: { ...tr, blend: normBlend, source_mode: nextMode },
        },
      },
    };
    set({ remixWorkspace: nextWs });
    remixAudioEngine.setTrackBlend(stemId, normBlend);
    if (stem?.has_rendered) {
      scheduleRemixMixPersist(cur.project.project_id, stemId, {
        blend: normBlend,
        source_mode: nextMode,
      });
    } else if (normBlend > 0.01) {
      void get().updateRemixTrack(stemId, { blend: normBlend, source_mode: "recomposed" });
    }
  },

  setRemixCompareOriginal: (on: boolean) => {
    set({ remixCompareOriginal: on });
    remixAudioEngine.setCompareOriginal(on);
  },

  auditionDrumKit: async (kitId: string, piece = "groove") => {
    const cur = get().current;
    if (!cur) return;
    const bpm =
      get().remixWorkspace?.bpm ||
      (cur.project.rhythm.raw_bpm * (cur.project.rhythm.bpm_multiplier || 1)) ||
      120;
    const url = `/api/projects/${encodeURIComponent(cur.project.project_id)}/remix/kits/${encodeURIComponent(kitId)}/preview?piece=${encodeURIComponent(piece)}&bpm=${encodeURIComponent(String(Math.round(bpm)))}`;
    await remixAudioEngine.playOneShot(url, piece === "groove");
  },

  auditionInstrument: async (voiceId, opts) => {
    const cur = get().current;
    if (!cur) return;
    const mode = opts?.mode || "phrase";
    const bpm =
      get().remixWorkspace?.bpm ||
      (cur.project.rhythm.raw_bpm * (cur.project.rhythm.bpm_multiplier || 1)) ||
      120;
    const qs = new URLSearchParams({
      mode,
      bpm: String(Math.round(bpm)),
    });
    if (opts?.midi !== undefined) qs.set("midi", String(opts.midi));
    if (opts?.chord) qs.set("chord", opts.chord);
    if (opts?.octaveShift !== undefined) qs.set("octave_shift", String(opts.octaveShift));
    if (opts?.brightness !== undefined) qs.set("brightness", String(opts.brightness));
    if (opts?.sustain !== undefined) qs.set("sustain", String(opts.sustain));
    if (opts?.chorus !== undefined) qs.set("chorus", String(opts.chorus));
    const url = `/api/projects/${encodeURIComponent(cur.project.project_id)}/remix/instruments/${encodeURIComponent(voiceId)}/preview?${qs.toString()}`;
    await remixAudioEngine.playOneShot(url, mode === "phrase");
  },

  uploadSoundFont: async (file: File) => {
    const cur = get().current;
    if (!cur) return;
    const pid = cur.project.project_id;
    const form = new FormData();
    form.append("file", file);
    const res = await fetch(
      `/api/projects/${encodeURIComponent(pid)}/remix/soundfonts/upload`,
      { method: "POST", body: form }
    );
    if (!res.ok) throw new Error(await res.text());
    const payload: RemixWorkspacePayload = await res.json();
    set({ remixWorkspace: payload });
  },

  downloadStarterSoundFont: async (starterId: string) => {
    const cur = get().current;
    if (!cur) return;
    const pid = cur.project.project_id;
    const res = await fetch(
      `/api/projects/${encodeURIComponent(pid)}/remix/soundfonts/download/${encodeURIComponent(starterId)}`,
      { method: "POST" }
    );
    if (!res.ok) throw new Error(await res.text());
    const payload: RemixWorkspacePayload = await res.json();
    set({ remixWorkspace: payload });
  },

  deleteSoundFont: async (slug: string) => {
    const cur = get().current;
    if (!cur) return;
    const pid = cur.project.project_id;
    const res = await fetch(
      `/api/projects/${encodeURIComponent(pid)}/remix/soundfonts/${encodeURIComponent(slug)}`,
      { method: "DELETE" }
    );
    if (!res.ok) throw new Error(await res.text());
    const payload: RemixWorkspacePayload = await res.json();
    set({ remixWorkspace: payload });
  },

  checkPendingSfzImports: async () => {
    try {
      const res = await fetch("/api/remix/sfz-imports/pending");
      if (!res.ok) return;
      const data: { pending?: PendingSfzImportInfo[] } = await res.json();
      const pending = Array.isArray(data.pending) ? data.pending : [];
      const dismissed = readDismissedSfzFolders();
      const hasUndismissed = pending.some((p) => !dismissed.has(p.folder_name));
      set({
        pendingSfzImports: pending,
        sfzImportModalOpen: hasUndismissed,
      });
    } catch {
      // non-fatal startup check
    }
  },

  openSfzImportModal: () => set({ sfzImportModalOpen: true }),

  dismissSfzImportModal: () => {
    const dismissed = readDismissedSfzFolders();
    for (const p of get().pendingSfzImports) {
      dismissed.add(p.folder_name);
    }
    writeDismissedSfzFolders(dismissed);
    set({ sfzImportModalOpen: false });
  },

  importEssentialWavPack: async (opts) => {
    const res = await fetch("/api/remix/sfz-imports/essential-wav", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(opts),
    });
    if (!res.ok) {
      let msg = await res.text();
      try {
        const parsed = JSON.parse(msg);
        if (parsed?.detail) msg = String(parsed.detail);
      } catch {
        // leave raw text
      }
      throw new Error(msg);
    }
    const data: {
      imported: { name: string; preset_count: number; drum_count: number };
      pending: PendingSfzImportInfo[];
    } = await res.json();
    const pending = Array.isArray(data.pending) ? data.pending : [];
    set({ pendingSfzImports: pending });
    if (get().current && (get().remixWorkspace || get().activeModule === "remix")) {
      await get().loadRemixWorkspace();
    }
    return data.imported;
  },
}));

async function applyUpdatedProjectPayload(
  payload: ProjectPayload,
  set: (partial: Partial<StudioStore>) => void,
  get: () => StudioStore
) {
  const prevMix = get().mix;
  const nextMix: Record<string, TrackMixSettings> = {};
  for (const s of payload.project.active_stems) {
    nextMix[s.id] = prevMix[s.id] || { muted: false, gain: 1.0, pan: 0.0 };
  }
  set({ current: payload, mix: nextMix });
  await audioEngine.loadProjectTracks(
    payload.project.project_id,
    payload.project.active_stems.map((s) => s.id),
    payload.project.updated_at,
    payload.project.duration_sec
  );
}

async function pollJobUntilDone(jobId: string, onUpdate: (j: JobState) => void): Promise<void> {
  while (true) {
    const res = await fetch(`/api/jobs/${encodeURIComponent(jobId)}`);
    if (!res.ok) break;
    const j: JobState = await res.json();
    onUpdate(j);
    if (j.status === "completed" || j.status === "failed") {
      break;
    }
    await new Promise((r) => setTimeout(r, 350));
  }
}
