import {
  CheckCircle2,
  Download,
  FolderPlus,
  Guitar,
  Loader2,
  Mic,
  Music2,
  Piano,
  Play,
  Search,
  Trash2,
  Upload,
  Waves,
} from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { useStudioStore } from "../../store/useStudioStore";
import {
  DrumSensitivity,
  InstrumentFamily,
  InstrumentVoiceInfo,
  PitchTrackingMode,
  PlayStyle,
  RemixStemOption,
  RemixTrackState,
  SoundFontFileInfo,
  SoundFontPresetInfo,
  StarterSoundFontInfo,
  UiMode,
} from "../../types";

type FamilyTabId = InstrumentFamily | "soundfonts" | "all" | "custom";
type SfGroupFilter = "match" | "all" | "guitar" | "bass" | "piano" | "strings" | "brass_winds" | "organ_synth";

const SF_GROUP_FILTERS: { id: SfGroupFilter; label: string }[] = [
  { id: "match", label: "Match Stem" },
  { id: "all", label: "All" },
  { id: "guitar", label: "Guitar" },
  { id: "bass", label: "Bass" },
  { id: "piano", label: "Piano" },
  { id: "strings", label: "Strings / Pads" },
  { id: "brass_winds", label: "Brass / Winds" },
  { id: "organ_synth", label: "Organ / Synth" },
];

const FAMILY_TABS: { id: InstrumentFamily; label: string }[] = [
  { id: "bass", label: "Bass" },
  { id: "pads", label: "Strings & Pads" },
  { id: "keys", label: "Keys & Piano" },
  { id: "guitar", label: "Guitar & Plucks" },
  { id: "leads", label: "Leads & Synths" },
];

const CATEGORY_LABELS: Record<string, string> = {
  chiptune: "Chiptune",
  electronic: "Electronic",
  acoustic: "Acoustic",
  lofi: "Lo-Fi",
  custom: "Custom Folder",
};

const TIMING_PRESETS: { label: string; value: number; hint: string }[] = [
  { label: "Original Feel", value: 0.0, hint: "Keep exact detected timing & human groove" },
  { label: "Tight", value: 0.55, hint: "Pull notes halfway toward the 16th-note bar grid" },
  { label: "Grid-Locked", value: 1.0, hint: "Snap every note strictly to the 16th-note grid" },
];

const WHITE_KEYS: { offset: number; note: string }[] = [
  { offset: 0, note: "C" },
  { offset: 2, note: "D" },
  { offset: 4, note: "E" },
  { offset: 5, note: "F" },
  { offset: 7, note: "G" },
  { offset: 9, note: "A" },
  { offset: 11, note: "B" },
  { offset: 12, note: "C" },
];

// Positioned over the gap between white key index `leftIdx` and `leftIdx + 1`
const BLACK_KEYS: { offset: number; note: string; whiteIdx: number }[] = [
  { offset: 1, note: "C#", whiteIdx: 0 },
  { offset: 3, note: "D#", whiteIdx: 1 },
  { offset: 6, note: "F#", whiteIdx: 3 },
  { offset: 8, note: "G#", whiteIdx: 4 },
  { offset: 10, note: "A#", whiteIdx: 5 },
];

const QUICK_CHORDS = ["Cmaj", "Am", "Fmaj", "Gmaj"];

interface PitchedStudioProps {
  stem: RemixStemOption;
  track: RemixTrackState;
  instruments: InstrumentVoiceInfo[];
  soundfonts: SoundFontFileInfo[];
  starterSoundFonts: StarterSoundFontInfo[];
  uiMode: UiMode;
  isRendering: boolean;
  onUpdate: (
    stemId: string,
    patch: {
      source_mode?: "original" | "recomposed";
      instrument_id?: string;
      quantize_strength?: number;
      sensitivity?: DrumSensitivity;
      tracking_mode?: PitchTrackingMode;
      octave_shift?: number;
      play_style?: PlayStyle;
      brightness?: number;
      sustain?: number;
      chorus?: number;
    }
  ) => Promise<void>;
  onAudition: (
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
  onUploadSoundFont: (file: File) => Promise<void>;
  onDownloadStarterSoundFont: (starterId: string) => Promise<void>;
  onDeleteSoundFont: (slug: string) => Promise<void>;
}

function StemIcon({ stem }: { stem: RemixStemOption }) {
  const role = stem.role.toLowerCase();
  const id = stem.id.toLowerCase();
  if (id === "guitar" || role === "guitar") return <Guitar size={18} />;
  if (id === "piano" || role.startsWith("keys")) return <Piano size={18} />;
  if (role.startsWith("vocals")) return <Mic size={18} />;
  if (id === "other_pads" || id === "other" || role.includes("pads") || role.includes("strings")) {
    return <Waves size={18} />;
  }
  return <Music2 size={18} />;
}

export function PitchedInstrumentStudio({
  stem,
  track,
  instruments,
  soundfonts,
  starterSoundFonts,
  uiMode,
  isRendering,
  onUpdate,
  onAudition,
  onUploadSoundFont,
  onDownloadStarterSoundFont,
  onDeleteSoundFont,
}: PitchedStudioProps) {
  const defaultFam: InstrumentFamily = stem.capabilities.default_family || "keys";
  const initialIsSf = Boolean(track.instrument_id?.startsWith("sf2__") || track.instrument_id?.startsWith("sfz__"));
  const [selectedFamily, setSelectedFamily] = useState<FamilyTabId>(initialIsSf ? "soundfonts" : defaultFam);
  const [activeKey, setActiveKey] = useState<number | null>(null);
  const [activeChord, setActiveChord] = useState<string | null>(null);

  const [selectedSfSlug, setSelectedSfSlug] = useState<string>(soundfonts[0]?.slug || "");
  const [sfSearch, setSfSearch] = useState<string>("");
  const [sfGroup, setSfGroup] = useState<SfGroupFilter>("match");
  const [sfBusy, setSfBusy] = useState<string>("");
  const [sfError, setSfError] = useState<string>("");
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const [quantizeDraft, setQuantizeDraft] = useState<number | null>(null);
  const [brightnessDraft, setBrightnessDraft] = useState<number | null>(null);
  const [sustainDraft, setSustainDraft] = useState<number | null>(null);
  const [chorusDraft, setChorusDraft] = useState<number | null>(null);
  const [pendingVoiceLabel, setPendingVoiceLabel] = useState<string>("");
  const pendingSfzImports = useStudioStore((s) => s.pendingSfzImports);
  const openSfzImportModal = useStudioStore((s) => s.openSfzImportModal);
  const sfWithPresets = soundfonts.filter((sf) => sf.preset_count > 0);

  useEffect(() => {
    if (!isRendering) setPendingVoiceLabel("");
  }, [isRendering]);

  useEffect(() => {
    const isSf = Boolean(track.instrument_id?.startsWith("sf2__") || track.instrument_id?.startsWith("sfz__"));
    setSelectedFamily(isSf ? "soundfonts" : (stem.capabilities.default_family || "keys"));
    if (isSf) {
      const match = soundfonts
        .flatMap((sf) => sf.presets)
        .find((p) => p.id === track.instrument_id);
      if (match) setSelectedSfSlug(match.soundfont_slug);
    }
    setSfGroup("match");
    setSfSearch("");
    setSfError("");
    setQuantizeDraft(null);
    setBrightnessDraft(null);
    setSustainDraft(null);
    setChorusDraft(null);
  }, [stem.id, stem.capabilities.default_family]);

  useEffect(() => {
    if (!sfWithPresets.some((sf) => sf.slug === selectedSfSlug)) {
      setSelectedSfSlug(sfWithPresets[0]?.slug || "");
    }
  }, [sfWithPresets, selectedSfSlug]);

  const allSfPresets: SoundFontPresetInfo[] = sfWithPresets.flatMap((sf) => sf.presets);
  const activeVoiceId =
    track.instrument_id || stem.capabilities.default_instrument_id || instruments[0]?.id || "rhodes_ep";
  const activeBuiltin = instruments.find((v) => v.id === activeVoiceId);
  const activeSfPreset = !activeBuiltin ? allSfPresets.find((p) => p.id === activeVoiceId) : undefined;
  const activeVoice: { id: string; name: string; family: InstrumentFamily; default_octave: number; accent_color: string } | undefined =
    activeBuiltin || activeSfPreset || instruments[0];
  const hasCustom = instruments.some((v) => v.category === "custom");

  const activeSf = sfWithPresets.find((sf) => sf.slug === selectedSfSlug) || sfWithPresets[0] || null;
  const filteredSfPresets = (activeSf?.presets || []).filter((p) => {
    const q = sfSearch.trim().toLowerCase();
    if (q && !p.name.toLowerCase().includes(q) && !`${p.bank}:${p.program}`.includes(q)) {
      return false;
    }
    if (sfGroup === "all") return true;
    if (sfGroup === "match") return p.family === defaultFam;
    if (sfGroup === "organ_synth") return p.gm_group === "organ" || p.gm_group === "synth";
    if (sfGroup === "strings") return p.gm_group === "strings" || p.family === "pads";
    return p.gm_group === sfGroup;
  });

  const handleSfUpload = async (file: File | undefined) => {
    if (!file) return;
    setSfBusy("Uploading SoundFont...");
    setSfError("");
    try {
      await onUploadSoundFont(file);
    } catch (err) {
      setSfError(err instanceof Error ? err.message : String(err));
    } finally {
      setSfBusy("");
      if (fileInputRef.current) fileInputRef.current.value = "";
    }
  };

  const handleSfDownload = async (starterId: string, name: string) => {
    setSfBusy(`Downloading ${name}...`);
    setSfError("");
    try {
      await onDownloadStarterSoundFont(starterId);
    } catch (err) {
      setSfError(err instanceof Error ? err.message : String(err));
    } finally {
      setSfBusy("");
    }
  };

  const handleSfDelete = async () => {
    if (!activeSf) return;
    const ok = window.confirm(`Remove SoundFont "${activeSf.name}" (${activeSf.filename})?`);
    if (!ok) return;
    setSfBusy(`Removing ${activeSf.name}...`);
    setSfError("");
    try {
      await onDeleteSoundFont(activeSf.slug);
    } catch (err) {
      setSfError(err instanceof Error ? err.message : String(err));
    } finally {
      setSfBusy("");
    }
  };

  const visibleVoices = instruments.filter((v) => {
    if (selectedFamily === "all") return true;
    if (selectedFamily === "custom") return v.category === "custom";
    return v.family === selectedFamily;
  });

  const currentQuantize = quantizeDraft ?? track.quantize_strength ?? 0;
  const currentBrightness = brightnessDraft ?? track.brightness ?? 0;
  const currentSustain = sustainDraft ?? track.sustain ?? 0;
  const currentChorus = chorusDraft ?? track.chorus ?? 0;
  const octaveShift = track.octave_shift ?? 0;

  const baseOctave = Math.max(1, Math.min(6, (activeVoice?.default_octave ?? 4) + octaveShift));
  const baseMidi = (baseOctave + 1) * 12;

  const triggerKey = (offset: number) => {
    if (!activeVoice) return;
    const midi = baseMidi + offset;
    setActiveKey(offset);
    void onAudition(activeVoice.id, {
      mode: "note",
      midi,
      brightness: track.brightness,
      sustain: track.sustain,
      chorus: track.chorus,
    });
    window.setTimeout(() => {
      setActiveKey((prev) => (prev === offset ? null : prev));
    }, 180);
  };

  const triggerChord = (chord: string) => {
    if (!activeVoice) return;
    setActiveChord(chord);
    void onAudition(activeVoice.id, {
      mode: "chord",
      chord,
      octaveShift,
      brightness: track.brightness,
      sustain: track.sustain,
      chorus: track.chorus,
    });
    window.setTimeout(() => {
      setActiveChord((prev) => (prev === chord ? null : prev));
    }, 280);
  };

  const commitSlider = (
    field: "quantize_strength" | "brightness" | "sustain" | "chorus",
    draft: number | null,
    clearDraft: () => void
  ) => {
    if (draft === null) return;
    clearDraft();
    void onUpdate(stem.id, { [field]: draft, source_mode: "recomposed" });
  };

  const autoTrackingLabel =
    stem.capabilities.default_tracking === "mono" ? "Auto (Mono)" : "Auto (Poly)";

  return (
    <>
      <div className="remix-panel-head">
        <div>
          <h3>
            <StemIcon stem={stem} />
            <span>{stem.label} Instrument Studio</span>
            {track.fit_tier === "great" && (
              <span className="remix-fit-badge fit-great" title={track.fit_reason}>
                Great Fit
              </span>
            )}
            {track.fit_tier === "fair" && (
              <span className="remix-fit-badge fit-fair" title={track.fit_reason}>
                Fair Fit
              </span>
            )}
            {track.fit_tier === "original_recommended" && (
              <span className="remix-fit-badge fit-orig" title={track.fit_reason}>
                Best Original
              </span>
            )}
          </h3>
          <p>
            {track.fit_reason ? (
              <>
                {track.fit_reason}
                {track.note_count > 0 ? ` · ${track.note_count} notes` : ""}
              </>
            ) : (
              <>
                Pick any voice across families to re-synthesize your detected performance
                {track.note_count > 0
                  ? ` (${track.note_count} notes ready).`
                  : " (auto-transcribes on first render)."}
              </>
            )}
          </p>
        </div>
        {isRendering && (
          <div className="remix-rendering-badge">
            <Loader2 size={14} className="spin" />
            <span>
              {stem.notes_cached ? "Rendering" : "Transcribing & rendering"}{" "}
              {pendingVoiceLabel || activeVoice?.name || "instrument"}...
            </span>
          </div>
        )}
      </div>

      {/* Instrument Family Filter Tabs */}
      <div className="remix-family-tabs" role="tablist" aria-label="Instrument families">
        {FAMILY_TABS.map((tab) => {
          const holdsActive = !activeSfPreset && activeVoice?.family === tab.id;
          return (
            <button
              key={tab.id}
              role="tab"
              aria-selected={selectedFamily === tab.id}
              className={`remix-family-tab ${selectedFamily === tab.id ? "active" : ""}`}
              onClick={() => setSelectedFamily(tab.id)}
            >
              {holdsActive && (
                <span
                  className="remix-family-dot"
                  style={{ background: activeVoice?.accent_color || "var(--accent)" }}
                  title="Contains active voice"
                />
              )}
              <span>{tab.label}</span>
              {tab.id === defaultFam && (
                <span className="remix-family-rec" title="Recommended for this stem">
                  Match
                </span>
              )}
            </button>
          );
        })}
        <button
          role="tab"
          aria-selected={selectedFamily === "soundfonts"}
          className={`remix-family-tab ${selectedFamily === "soundfonts" ? "active" : ""}`}
          onClick={() => setSelectedFamily("soundfonts")}
        >
          {Boolean(activeSfPreset) && (
            <span
              className="remix-family-dot"
              style={{ background: activeSfPreset?.accent_color || "#a78bfa" }}
              title="Active SoundFont preset"
            />
          )}
          <span>SoundFonts / SFZ</span>
          {soundfonts.length > 0 && (
            <span className="remix-family-rec">{allSfPresets.length}</span>
          )}
        </button>
        {hasCustom && (
          <button
            role="tab"
            aria-selected={selectedFamily === "custom"}
            className={`remix-family-tab ${selectedFamily === "custom" ? "active" : ""}`}
            onClick={() => setSelectedFamily("custom")}
          >
            {activeBuiltin?.category === "custom" && (
              <span
                className="remix-family-dot"
                style={{ background: activeBuiltin?.accent_color || "#34d399" }}
              />
            )}
            <span>Custom</span>
          </button>
        )}
        <button
          role="tab"
          aria-selected={selectedFamily === "all"}
          className={`remix-family-tab ${selectedFamily === "all" ? "active" : ""}`}
          onClick={() => setSelectedFamily("all")}
        >
          <span>All ({instruments.length})</span>
        </button>
      </div>

      {/* Voice Picker Grid OR SoundFont (.sf2/.sf3) Browser */}
      {selectedFamily === "soundfonts" ? (
        <div className="remix-section-box remix-sf-panel">
          <input
            ref={fileInputRef}
            type="file"
            accept=".sf2,.sf3,.zip"
            style={{ display: "none" }}
            onChange={(e) => void handleSfUpload(e.target.files?.[0])}
          />

          {sfError && <div className="remix-error-banner"><span>{sfError}</span><button className="btn btn-icon" onClick={() => setSfError("")}>✕</button></div>}

          {pendingSfzImports.length > 0 && (
            <div className="sfm-pending-banner">
              <span>
                <strong>Essential WAV From Mars</strong> folder detected in <code>soundfonts/sfz/</code> — ready to import.
              </span>
              <button type="button" className="btn btn-primary btn-sm" onClick={openSfzImportModal}>
                Import Now
              </button>
            </div>
          )}

          {sfWithPresets.length === 0 ? (
            <div className="remix-sf-empty">
              <div>
                <h4>Load SoundFonts (.sf2 / .sf3) &amp; SFZ Packs (.zip)</h4>
                <p>
                  Upload a <code>.sf2</code>, <code>.sf3</code>, or zipped <code>.sfz</code> instrument pack
                  (or unzip large libraries directly into <code>soundfonts/sfz/</code>) — or grab a free starter pack below.
                </p>
              </div>
              <div className="remix-sf-starters">
                {starterSoundFonts.map((st) => (
                  <div key={st.id} className="remix-sf-starter-card">
                    <div className="remix-sf-starter-top">
                      <strong>{st.name}</strong>
                      <span className="remix-kit-badge">{st.size_mb} MB · {st.license}</span>
                    </div>
                    <p>{st.description}</p>
                    <button
                      className="btn btn-primary"
                      disabled={Boolean(sfBusy)}
                      onClick={() => void handleSfDownload(st.id, st.name)}
                    >
                      {sfBusy === `Downloading ${st.name}...` ? (
                        <Loader2 size={14} className="spin" />
                      ) : (
                        <Download size={14} />
                      )}
                      <span>
                        {sfBusy === `Downloading ${st.name}...`
                          ? `Downloading (${st.size_mb} MB)...`
                          : `Download ${st.name}`}
                      </span>
                    </button>
                  </div>
                ))}
              </div>
              <button
                className="btn btn-outline"
                disabled={Boolean(sfBusy)}
                onClick={() => fileInputRef.current?.click()}
              >
                <Upload size={14} />
                <span>{sfBusy && !sfBusy.startsWith("Downloading") ? sfBusy : "Upload .sf2 / .sf3 / .zip (SFZ)"}</span>
              </button>
            </div>
          ) : (
            <>
              <div className="remix-sf-bar">
                <select
                  className="monitor-select remix-sf-select"
                  value={activeSf?.slug || ""}
                  onChange={(e) => setSelectedSfSlug(e.target.value)}
                  aria-label="Active SoundFont file"
                >
                  {sfWithPresets.map((sf) => (
                    <option key={sf.slug} value={sf.slug}>
                      {sf.format === "sfz" ? "[SFZ] " : ""}{sf.name} ({sf.preset_count} voices{sf.drum_count ? `, ${sf.drum_count} kits` : ""} · {sf.size_mb} MB)
                    </option>
                  ))}
                </select>
                <button
                  className="btn btn-outline remix-reset-btn"
                  disabled={Boolean(sfBusy)}
                  onClick={() => fileInputRef.current?.click()}
                >
                  {sfBusy === "Uploading SoundFont..." ? <Loader2 size={13} className="spin" /> : <Upload size={13} />}
                  <span>Upload .sf2/.sf3/.zip</span>
                </button>
                {starterSoundFonts
                  .filter((st) => !st.installed)
                  .map((st) => (
                    <button
                      key={st.id}
                      className="btn btn-ghost remix-reset-btn"
                      disabled={Boolean(sfBusy)}
                      onClick={() => void handleSfDownload(st.id, st.name)}
                      title={st.description}
                    >
                      {sfBusy === `Downloading ${st.name}...` ? (
                        <Loader2 size={13} className="spin" />
                      ) : (
                        <Download size={13} />
                      )}
                      <span>+ {st.name}</span>
                    </button>
                  ))}
                <button
                  className="btn btn-icon"
                  disabled={Boolean(sfBusy) || !activeSf}
                  onClick={() => void handleSfDelete()}
                  title={`Remove ${activeSf?.filename || "SoundFont"}`}
                >
                  <Trash2 size={14} />
                </button>
              </div>

              <div className="remix-sf-filters">
                <div className="remix-sf-search">
                  <Search size={13} />
                  <input
                    type="text"
                    placeholder="Search presets (e.g. clean, chorus, overdrive, nylon, strings)..."
                    value={sfSearch}
                    onChange={(e) => setSfSearch(e.target.value)}
                  />
                </div>
                <div className="remix-sf-group-pills">
                  {SF_GROUP_FILTERS.map((gf) => (
                    <button
                      key={gf.id}
                      className={sfGroup === gf.id ? "active" : ""}
                      onClick={() => setSfGroup(gf.id)}
                    >
                      {gf.id === "match" ? `Match ${stem.label}` : gf.label}
                    </button>
                  ))}
                </div>
              </div>

              <div className="remix-sf-grid">
                {filteredSfPresets.length === 0 ? (
                  <div className="remix-sf-no-match">
                    No presets match this filter. Try clicking <strong>All</strong> or clearing the search box.
                  </div>
                ) : (
                  filteredSfPresets.map((preset) => {
                    const isActive = activeVoiceId === preset.id;
                    return (
                      <div
                        key={preset.id}
                        className={`remix-sf-card ${isActive ? "active" : ""}`}
                        style={{ ["--kit-accent" as string]: preset.accent_color }}
                        title={`${preset.name} · ${preset.soundfont_name} (Bank ${preset.bank}, Program ${preset.program})`}
                        onClick={() => {
                          setPendingVoiceLabel(preset.name);
                          void onUpdate(stem.id, {
                            instrument_id: preset.id,
                            source_mode: "recomposed",
                          });
                        }}
                        role="button"
                        tabIndex={0}
                        onKeyDown={(e) => {
                          if (e.key === "Enter" || e.key === " ") {
                            e.preventDefault();
                            void onUpdate(stem.id, {
                              instrument_id: preset.id,
                              source_mode: "recomposed",
                            });
                          }
                        }}
                      >
                        <span className="remix-sf-name">{preset.name}</span>
                        <div className="remix-sf-actions">
                          {isActive && (
                            <span className="remix-sf-active-icon" title="Active instrument">
                              <CheckCircle2 size={14} />
                            </span>
                          )}
                          <button
                            type="button"
                            className="remix-sf-preview-icon"
                            title="Preview"
                            aria-label={`Preview ${preset.name}`}
                            onClick={(e) => {
                              e.stopPropagation();
                              void onAudition(preset.id, { mode: "phrase", octaveShift });
                            }}
                          >
                            <Play size={11} />
                          </button>
                        </div>
                      </div>
                    );
                  })
                )}
              </div>
            </>
          )}
        </div>
      ) : (
        <div className="remix-kit-grid">
          {visibleVoices.map((voice) => {
            const isActive = activeVoice?.id === voice.id;
            return (
              <div
                key={voice.id}
                className={`remix-kit-card ${isActive ? "active" : ""}`}
                style={{ ["--kit-accent" as string]: voice.accent_color }}
                onClick={() => {
                  setPendingVoiceLabel(voice.name);
                  void onUpdate(stem.id, {
                    instrument_id: voice.id,
                    source_mode: "recomposed",
                  });
                }}
                role="button"
                tabIndex={0}
                onKeyDown={(e) => {
                  if (e.key === "Enter" || e.key === " ") {
                    e.preventDefault();
                    void onUpdate(stem.id, {
                      instrument_id: voice.id,
                      source_mode: "recomposed",
                    });
                  }
                }}
              >
                <div className="remix-kit-card-top">
                  <span className="remix-kit-badge">
                    {CATEGORY_LABELS[voice.category] || voice.category}
                  </span>
                  <button
                    className="remix-kit-preview-btn"
                    onClick={(e) => {
                      e.stopPropagation();
                      void onAudition(voice.id, {
                        mode: "phrase",
                        octaveShift,
                      });
                    }}
                    title={`Preview ${voice.name} musical phrase`}
                  >
                    <Play size={11} /> Preview
                  </button>
                </div>
                <div className="remix-kit-name">{voice.name}</div>
                <div className="remix-kit-desc">{voice.description}</div>
                {isActive && (
                  <div className="remix-kit-active-tag">
                    <CheckCircle2 size={12} /> Active Voice
                  </div>
                )}
              </div>
            );
          })}
        </div>
      )}

      {/* Interactive 1-Octave Mini-Keyboard & Quick Chord Pads */}
      <div className="remix-section-box">
        <div className="remix-section-label">
          <span>
            Audition Keyboard — {activeVoice?.name} ({`C${baseOctave} – C${baseOctave + 1}`})
          </span>
          <span className="muted-sm">Click any key or chord pad to audition this voice</span>
        </div>
        <div className="remix-audition-row">
          <div
            className="remix-piano"
            style={{ ["--kit-accent" as string]: activeVoice?.accent_color || "#38bdf8" }}
          >
            <div className="remix-piano-whites">
              {WHITE_KEYS.map((wk) => (
                <button
                  key={wk.offset}
                  type="button"
                  className={`remix-piano-white ${activeKey === wk.offset ? "hit" : ""}`}
                  onClick={() => triggerKey(wk.offset)}
                >
                  <span>
                    {wk.note}
                    {wk.offset === 12 ? baseOctave + 1 : baseOctave}
                  </span>
                </button>
              ))}
            </div>
            {BLACK_KEYS.map((bk) => {
              const leftPct = ((bk.whiteIdx + 1) / WHITE_KEYS.length) * 100;
              return (
                <button
                  key={bk.offset}
                  type="button"
                  className={`remix-piano-black ${activeKey === bk.offset ? "hit" : ""}`}
                  style={{ left: `${leftPct}%` }}
                  onClick={() => triggerKey(bk.offset)}
                  title={`${bk.note}${baseOctave}`}
                  aria-label={`${bk.note}${baseOctave}`}
                />
              );
            })}
          </div>

          <div className="remix-chord-pads">
            {QUICK_CHORDS.map((chord) => (
              <button
                key={chord}
                type="button"
                className={`remix-chord-pad ${activeChord === chord ? "hit" : ""}`}
                style={{ ["--kit-accent" as string]: activeVoice?.accent_color || "#38bdf8" }}
                onClick={() => triggerChord(chord)}
              >
                {chord}
              </button>
            ))}
          </div>
        </div>
      </div>

      {/* Musical Controls (Basic + Advanced) */}
      <div className="remix-section-box remix-controls-grid">
        <div className="remix-control-group">
          <label className="remix-control-label">Timing Feel</label>
          <div className="remix-segmented">
            {TIMING_PRESETS.map((tp) => {
              const active = Math.abs(currentQuantize - tp.value) < 0.08;
              return (
                <button
                  key={tp.label}
                  className={active ? "active" : ""}
                  title={tp.hint}
                  onClick={() => {
                    setQuantizeDraft(null);
                    void onUpdate(stem.id, {
                      quantize_strength: tp.value,
                      source_mode: "recomposed",
                    });
                  }}
                >
                  {tp.label}
                </button>
              );
            })}
          </div>
          {uiMode === "advanced" && (
            <div className="remix-quantize-slider">
              <span>Quantize</span>
              <input
                type="range"
                min={0}
                max={1}
                step={0.05}
                value={currentQuantize}
                onChange={(e) => setQuantizeDraft(Number(e.target.value))}
                onMouseUp={() =>
                  commitSlider("quantize_strength", quantizeDraft, () => setQuantizeDraft(null))
                }
                onTouchEnd={() =>
                  commitSlider("quantize_strength", quantizeDraft, () => setQuantizeDraft(null))
                }
                onBlur={() =>
                  commitSlider("quantize_strength", quantizeDraft, () => setQuantizeDraft(null))
                }
              />
              <span className="remix-slider-val">{Math.round(currentQuantize * 100)}%</span>
            </div>
          )}
        </div>

        <div className="remix-control-group">
          <label className="remix-control-label">Note Tracking</label>
          <div className="remix-segmented">
            {(
              [
                ["auto", autoTrackingLabel, "Use the recommended pitch tracker for this stem role"],
                ["mono", "Melody", "Single-note CREPE pitch tracker (best for bass, vocals & solos)"],
                ["poly", "Chords", "Polyphonic Basic Pitch tracker (best for guitar, piano & pads)"],
              ] as [PitchTrackingMode, string, string][]
            ).map(([id, label, hint]) => (
              <button
                key={id}
                className={track.tracking_mode === id ? "active" : ""}
                title={hint}
                onClick={() =>
                  void onUpdate(stem.id, {
                    tracking_mode: id,
                    source_mode: "recomposed",
                  })
                }
              >
                {label}
              </button>
            ))}
          </div>
        </div>

        <div className="remix-control-group">
          <label className="remix-control-label">Octave Shift</label>
          <div className="remix-segmented">
            {[-2, -1, 0, 1, 2].map((oct) => (
              <button
                key={oct}
                className={octaveShift === oct ? "active" : ""}
                onClick={() =>
                  void onUpdate(stem.id, {
                    octave_shift: oct,
                    source_mode: "recomposed",
                  })
                }
              >
                {oct > 0 ? `+${oct}` : oct === 0 ? "0" : String(oct)}
              </button>
            ))}
          </div>
        </div>

        <div className="remix-control-group">
          <label className="remix-control-label">Play Style</label>
          <div className="remix-segmented">
            {(
              [
                ["natural", "Natural", "Keep detected note durations"],
                ["staccato", "Staccato", "Short punchy plucked notes"],
                ["smooth", "Smooth", "Connect short gaps for legato & lush pads"],
                ["arp_8bit", "8-Bit Arp", "Step chords rapidly into classic NES/C64 arpeggios"],
              ] as [PlayStyle, string, string][]
            ).map(([id, label, hint]) => (
              <button
                key={id}
                className={track.play_style === id ? "active" : ""}
                title={hint}
                onClick={() =>
                  void onUpdate(stem.id, {
                    play_style: id,
                    source_mode: "recomposed",
                  })
                }
              >
                {label}
              </button>
            ))}
          </div>
        </div>

        {uiMode === "advanced" && (
          <>
            <div className="remix-control-group">
              <label className="remix-control-label">Note Cleanup</label>
              <div className="remix-segmented">
                {(
                  [
                    ["tight", "Tight"],
                    ["standard", "Standard"],
                    ["detailed", "Detailed"],
                  ] as [DrumSensitivity, string][]
                ).map(([id, label]) => (
                  <button
                    key={id}
                    className={track.sensitivity === id ? "active" : ""}
                    onClick={() =>
                      void onUpdate(stem.id, {
                        sensitivity: id,
                        source_mode: "recomposed",
                      })
                    }
                  >
                    {label}
                  </button>
                ))}
              </div>
            </div>

            <div className="remix-control-group remix-adv-sliders">
              <label className="remix-control-label">Tone Shaping</label>
              <div className="remix-quantize-slider">
                <span>Bright</span>
                <input
                  type="range"
                  min={-1}
                  max={1}
                  step={0.05}
                  value={currentBrightness}
                  onChange={(e) => setBrightnessDraft(Number(e.target.value))}
                  onMouseUp={() =>
                    commitSlider("brightness", brightnessDraft, () => setBrightnessDraft(null))
                  }
                  onTouchEnd={() =>
                    commitSlider("brightness", brightnessDraft, () => setBrightnessDraft(null))
                  }
                  onBlur={() =>
                    commitSlider("brightness", brightnessDraft, () => setBrightnessDraft(null))
                  }
                />
                <span className="remix-slider-val">
                  {currentBrightness > 0 ? `+${Math.round(currentBrightness * 100)}%` : `${Math.round(currentBrightness * 100)}%`}
                </span>
              </div>
              <div className="remix-quantize-slider">
                <span>Sustain</span>
                <input
                  type="range"
                  min={-1}
                  max={1}
                  step={0.05}
                  value={currentSustain}
                  onChange={(e) => setSustainDraft(Number(e.target.value))}
                  onMouseUp={() =>
                    commitSlider("sustain", sustainDraft, () => setSustainDraft(null))
                  }
                  onTouchEnd={() =>
                    commitSlider("sustain", sustainDraft, () => setSustainDraft(null))
                  }
                  onBlur={() =>
                    commitSlider("sustain", sustainDraft, () => setSustainDraft(null))
                  }
                />
                <span className="remix-slider-val">
                  {currentSustain > 0 ? `+${Math.round(currentSustain * 100)}%` : `${Math.round(currentSustain * 100)}%`}
                </span>
              </div>
              <div className="remix-quantize-slider">
                <span>Chorus</span>
                <input
                  type="range"
                  min={0}
                  max={1}
                  step={0.05}
                  value={currentChorus}
                  onChange={(e) => setChorusDraft(Number(e.target.value))}
                  onMouseUp={() =>
                    commitSlider("chorus", chorusDraft, () => setChorusDraft(null))
                  }
                  onTouchEnd={() =>
                    commitSlider("chorus", chorusDraft, () => setChorusDraft(null))
                  }
                  onBlur={() =>
                    commitSlider("chorus", chorusDraft, () => setChorusDraft(null))
                  }
                />
                <span className="remix-slider-val">{Math.round(currentChorus * 100)}%</span>
              </div>
            </div>
          </>
        )}
      </div>

      <div className="remix-custom-tip">
        <FolderPlus size={14} />
        <span>
          Want custom instruments? Drop a subfolder containing pitched samples like{" "}
          <code>C3.wav</code>, <code>F#3.wav</code>, <code>C4.wav</code> (plus optional{" "}
          <code>instrument.json</code>) into <code>kits/instruments/</code> and it will appear automatically.
        </span>
      </div>
    </>
  );
}
