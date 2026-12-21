import {
  CheckCircle2,
  Download,
  Drum,
  FolderPlus,
  Loader2,
  Play,
  Search,
  Trash2,
  Upload,
} from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { useStudioStore } from "../../store/useStudioStore";
import {
  DrumKitInfo,
  DrumKitMode,
  DrumSensitivity,
  RemixStemOption,
  RemixTrackState,
  SoundFontDrumInfo,
  SoundFontFileInfo,
  StarterSoundFontInfo,
  UiMode,
} from "../../types";

type DrumTabId = "builtin" | "soundfonts" | "custom";

const CATEGORY_LABELS: Record<string, string> = {
  chiptune: "Chiptune",
  electronic: "Electronic",
  acoustic: "Acoustic",
  lofi: "Lo-Fi",
  soundfont: "SoundFont",
  custom: "Custom Folder",
};

const TIMING_PRESETS: { label: string; value: number; hint: string }[] = [
  { label: "Original Feel", value: 0.0, hint: "Keep exact detected timing & human groove" },
  { label: "Tight", value: 0.55, hint: "Pull hits halfway toward the 16th-note bar grid" },
  { label: "Grid-Locked", value: 1.0, hint: "Snap every hit strictly to the 16th-note grid" },
];

const AUDITION_PADS: { piece: string; label: string; sub: string }[] = [
  { piece: "kick", label: "Kick", sub: "BD" },
  { piece: "snare", label: "Snare", sub: "SD" },
  { piece: "hihat", label: "Closed HH", sub: "HH" },
  { piece: "hihat_open", label: "Open HH", sub: "OH" },
  { piece: "tom_high", label: "High Tom", sub: "T1" },
  { piece: "tom_floor", label: "Floor Tom", sub: "FT" },
  { piece: "crash", label: "Crash", sub: "CC" },
  { piece: "ride", label: "Ride", sub: "RD" },
];

interface DrumKitStudioProps {
  stem: RemixStemOption;
  track: RemixTrackState;
  kits: DrumKitInfo[];
  soundfonts: SoundFontFileInfo[];
  starterSoundFonts: StarterSoundFontInfo[];
  uiMode: UiMode;
  isRendering: boolean;
  onUpdate: (
    stemId: string,
    patch: {
      source_mode?: "original" | "recomposed";
      kit_id?: string;
      quantize_strength?: number;
      sensitivity?: DrumSensitivity;
      kit_mode?: DrumKitMode;
    }
  ) => Promise<void>;
  onAudition: (kitId: string, piece?: string) => Promise<void>;
  onUploadSoundFont: (file: File) => Promise<void>;
  onDownloadStarterSoundFont: (starterId: string) => Promise<void>;
  onDeleteSoundFont: (slug: string) => Promise<void>;
}

export function DrumKitStudio({
  stem,
  track,
  kits,
  soundfonts,
  starterSoundFonts,
  uiMode,
  isRendering,
  onUpdate,
  onAudition,
  onUploadSoundFont,
  onDownloadStarterSoundFont,
  onDeleteSoundFont,
}: DrumKitStudioProps) {
  const sfWithDrums = soundfonts.filter((sf) => sf.drums.length > 0);
  const allSfDrums: SoundFontDrumInfo[] = sfWithDrums.flatMap((sf) => sf.drums);
  const builtinKits = kits.filter((k) => k.backend === "procedural");
  const customKits = kits.filter((k) => k.backend === "sample_folder");

  const initialTab: DrumTabId =
    track.kit_id?.startsWith("sf2drum__") || track.kit_id?.startsWith("sfzdrum__")
      ? "soundfonts"
      : kits.find((k) => k.id === track.kit_id)?.backend === "sample_folder"
      ? "custom"
      : "builtin";

  const [activeTab, setActiveTab] = useState<DrumTabId>(initialTab);
  const [selectedSfSlug, setSelectedSfSlug] = useState<string>(() => {
    const match = allSfDrums.find((d) => d.id === track.kit_id);
    return match?.soundfont_slug || sfWithDrums[0]?.slug || "";
  });
  const [sfSearch, setSfSearch] = useState("");
  const [sfBusy, setSfBusy] = useState("");
  const [sfError, setSfError] = useState("");
  const [activePad, setActivePad] = useState<string | null>(null);
  const [quantizeDraft, setQuantizeDraft] = useState<number | null>(null);
  const [pendingKitLabel, setPendingKitLabel] = useState<string>("");
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const pendingSfzImports = useStudioStore((s) => s.pendingSfzImports);
  const openSfzImportModal = useStudioStore((s) => s.openSfzImportModal);

  useEffect(() => {
    if (!isRendering) setPendingKitLabel("");
  }, [isRendering]);

  useEffect(() => {
    if (track.kit_id?.startsWith("sf2drum__") || track.kit_id?.startsWith("sfzdrum__")) {
      const match = allSfDrums.find((d) => d.id === track.kit_id);
      if (match) setSelectedSfSlug(match.soundfont_slug);
      setActiveTab("soundfonts");
    }
    setQuantizeDraft(null);
  }, [stem.id]);

  useEffect(() => {
    if (!sfWithDrums.some((sf) => sf.slug === selectedSfSlug)) {
      setSelectedSfSlug(sfWithDrums[0]?.slug || "");
    }
  }, [sfWithDrums, selectedSfSlug]);

  const activeKitId = track.kit_id || builtinKits[0]?.id || "chiptune_8bit";
  const activeKit = kits.find((k) => k.id === activeKitId) || builtinKits[0];
  const activeSfDrum = allSfDrums.find((d) => d.id === activeKitId);
  const activeSf = sfWithDrums.find((sf) => sf.slug === selectedSfSlug) || sfWithDrums[0] || null;
  const currentQuantize = quantizeDraft ?? track.quantize_strength ?? 0;

  const filteredSfDrums = (activeSf?.drums || []).filter((d) => {
    const q = sfSearch.trim().toLowerCase();
    if (!q) return true;
    return d.name.toLowerCase().includes(q) || `${d.bank}:${d.program}`.includes(q);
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

  const triggerPad = (piece: string) => {
    setActivePad(piece);
    void onAudition(activeKitId, piece);
    window.setTimeout(() => {
      setActivePad((prev) => (prev === piece ? null : prev));
    }, 150);
  };

  const visibleStaticKits = activeTab === "custom" ? customKits : builtinKits;

  return (
    <>
      <div className="remix-panel-head">
        <div>
          <h3>
            <Drum size={18} />
            <span>{stem.label} Kit Studio</span>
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
                {track.hit_count > 0 ? ` · ${track.hit_count} hits` : ""}
              </>
            ) : (
              <>
                Click any kit to auto-render using your detected drum hits
                {track.hit_count > 0
                  ? ` (${track.hit_count} hits ready).`
                  : " (auto-detects on first render)."}
              </>
            )}
          </p>
        </div>
        {isRendering && (
          <div className="remix-rendering-badge">
            <Loader2 size={14} className="spin" />
            <span>Rendering {pendingKitLabel || activeKit?.name || "kit"}...</span>
          </div>
        )}
      </div>

      {/* Drum Kit Tabs (mirrors Pitched Instrument Studio) */}
      <div className="remix-family-tabs" role="tablist" aria-label="Drum kit sources">
        <button
          role="tab"
          aria-selected={activeTab === "builtin"}
          className={`remix-family-tab ${activeTab === "builtin" ? "active" : ""}`}
          onClick={() => setActiveTab("builtin")}
        >
          {activeKit?.backend === "procedural" && (
            <span
              className="remix-family-dot"
              style={{ background: activeKit.accent_color || "var(--accent)" }}
            />
          )}
          <span>Built-In Kits ({builtinKits.length})</span>
        </button>

        <button
          role="tab"
          aria-selected={activeTab === "soundfonts"}
          className={`remix-family-tab ${activeTab === "soundfonts" ? "active" : ""}`}
          onClick={() => setActiveTab("soundfonts")}
        >
          {Boolean(activeSfDrum) && (
            <span className="remix-family-dot" style={{ background: "#a78bfa" }} />
          )}
          <span>SoundFonts / SFZ</span>
          {allSfDrums.length > 0 && (
            <span className="remix-family-rec">{allSfDrums.length}</span>
          )}
        </button>

        {customKits.length > 0 && (
          <button
            role="tab"
            aria-selected={activeTab === "custom"}
            className={`remix-family-tab ${activeTab === "custom" ? "active" : ""}`}
            onClick={() => setActiveTab("custom")}
          >
            {activeKit?.backend === "sample_folder" && (
              <span
                className="remix-family-dot"
                style={{ background: activeKit.accent_color || "#34d399" }}
              />
            )}
            <span>Custom Folders ({customKits.length})</span>
          </button>
        )}
      </div>

      {/* Kit Picker Grid OR SoundFont Drum Bank Browser */}
      {activeTab === "soundfonts" ? (
        <div className="remix-section-box remix-sf-panel">
          <input
            ref={fileInputRef}
            type="file"
            accept=".sf2,.sf3,.zip"
            style={{ display: "none" }}
            onChange={(e) => void handleSfUpload(e.target.files?.[0])}
          />

          {sfError && (
            <div className="remix-error-banner">
              <span>{sfError}</span>
              <button className="btn btn-icon" onClick={() => setSfError("")}>✕</button>
            </div>
          )}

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

          {sfWithDrums.length === 0 ? (
            <div className="remix-sf-empty">
              <div>
                <h4>Load SoundFont (.sf2/.sf3) &amp; SFZ (.zip) Drum Kits</h4>
                <p>
                  Upload a SoundFont or zipped SFZ drum pack (like LinnDrum / LM-1), unzip large packs
                  directly into <code>soundfonts/sfz/</code>, or grab a free starter General MIDI bank below.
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
                  aria-label="Active SoundFont drum bank"
                >
                  {sfWithDrums.map((sf) => (
                    <option key={sf.slug} value={sf.slug}>
                      {sf.format === "sfz" ? "[SFZ] " : ""}{sf.name} ({sf.drum_count} kit{sf.drum_count !== 1 ? "s" : ""} · {sf.size_mb} MB)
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

              <div className="remix-sf-search">
                <Search size={13} />
                <input
                  type="text"
                  placeholder="Search drum kits (e.g. 808, rock, power, jazz, brush)..."
                  value={sfSearch}
                  onChange={(e) => setSfSearch(e.target.value)}
                />
              </div>

              <div className="remix-sf-grid">
                {filteredSfDrums.length === 0 ? (
                  <div className="remix-sf-no-match">
                    No drum kits match this search. Try clearing the search box.
                  </div>
                ) : (
                  filteredSfDrums.map((drum) => {
                    const isActive = activeKitId === drum.id;
                    return (
                      <div
                        key={drum.id}
                        className={`remix-sf-card ${isActive ? "active" : ""}`}
                        style={{ ["--kit-accent" as string]: "#a78bfa" }}
                        title={`${drum.name} · ${drum.soundfont_name} (Bank ${drum.bank}, Program ${drum.program})`}
                        onClick={() => {
                          setPendingKitLabel(drum.name);
                          void onUpdate(stem.id, {
                            kit_id: drum.id,
                            source_mode: "recomposed",
                          });
                        }}
                        role="button"
                        tabIndex={0}
                        onKeyDown={(e) => {
                          if (e.key === "Enter" || e.key === " ") {
                            e.preventDefault();
                            void onUpdate(stem.id, {
                              kit_id: drum.id,
                              source_mode: "recomposed",
                            });
                          }
                        }}
                      >
                        <span className="remix-sf-name">{drum.name}</span>
                        <div className="remix-sf-actions">
                          {isActive && (
                            <span className="remix-sf-active-icon" title="Active drum kit">
                              <CheckCircle2 size={14} />
                            </span>
                          )}
                          <button
                            type="button"
                            className="remix-sf-preview-icon"
                            title="Preview"
                            aria-label={`Preview ${drum.name}`}
                            onClick={(e) => {
                              e.stopPropagation();
                              void onAudition(drum.id, "groove");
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
          {visibleStaticKits.map((kit) => {
            const isActive = activeKitId === kit.id;
            return (
              <div
                key={kit.id}
                className={`remix-kit-card ${isActive ? "active" : ""}`}
                style={{ ["--kit-accent" as string]: kit.accent_color }}
                onClick={() => {
                  setPendingKitLabel(kit.name);
                  void onUpdate(stem.id, {
                    kit_id: kit.id,
                    source_mode: "recomposed",
                  });
                }}
                role="button"
                tabIndex={0}
                onKeyDown={(e) => {
                  if (e.key === "Enter" || e.key === " ") {
                    e.preventDefault();
                    void onUpdate(stem.id, {
                      kit_id: kit.id,
                      source_mode: "recomposed",
                    });
                  }
                }}
              >
                <div className="remix-kit-card-top">
                  <span className="remix-kit-badge">
                    {CATEGORY_LABELS[kit.category] || kit.category}
                  </span>
                  <button
                    className="remix-kit-preview-btn"
                    onClick={(e) => {
                      e.stopPropagation();
                      void onAudition(kit.id, "groove");
                    }}
                    title={`Preview 1-bar groove for ${kit.name}`}
                  >
                    <Play size={11} /> Preview
                  </button>
                </div>
                <div className="remix-kit-name">{kit.name}</div>
                <div className="remix-kit-desc">{kit.description}</div>
                {isActive && (
                  <div className="remix-kit-active-tag">
                    <CheckCircle2 size={12} /> Active Kit
                  </div>
                )}
              </div>
            );
          })}
        </div>
      )}

      {/* Interactive Audition Pads */}
      <div className="remix-section-box">
        <div className="remix-section-label">
          <span>Audition Pads — {activeKit?.name}</span>
          <span className="muted-sm">Click any pad to hear an isolated hit</span>
        </div>
        <div className="remix-pads">
          {AUDITION_PADS.map((pad) => (
            <button
              key={pad.piece}
              className={`remix-pad ${activePad === pad.piece ? "hit" : ""}`}
              style={{ ["--kit-accent" as string]: activeKit?.accent_color || "#38bdf8" }}
              onClick={() => triggerPad(pad.piece)}
            >
              <span className="remix-pad-code">{pad.sub}</span>
              <span className="remix-pad-name">{pad.label}</span>
            </button>
          ))}
        </div>
      </div>

      {/* Timing Feel & Detection Controls */}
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
                onMouseUp={() => {
                  if (quantizeDraft !== null) {
                    const val = quantizeDraft;
                    setQuantizeDraft(null);
                    void onUpdate(stem.id, {
                      quantize_strength: val,
                      source_mode: "recomposed",
                    });
                  }
                }}
                onTouchEnd={() => {
                  if (quantizeDraft !== null) {
                    const val = quantizeDraft;
                    setQuantizeDraft(null);
                    void onUpdate(stem.id, {
                      quantize_strength: val,
                      source_mode: "recomposed",
                    });
                  }
                }}
              />
              <span className="remix-slider-val">{Math.round(currentQuantize * 100)}%</span>
            </div>
          )}
        </div>

        <div className="remix-control-group">
          <label className="remix-control-label">Hit Sensitivity</label>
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

        <div className="remix-control-group">
          <label className="remix-control-label">Kit Scope</label>
          <div className="remix-segmented">
            {(
              [
                ["full", "Full Kit"],
                ["core", "Core 4-Piece"],
              ] as [DrumKitMode, string][]
            ).map(([id, label]) => (
              <button
                key={id}
                className={track.kit_mode === id ? "active" : ""}
                onClick={() =>
                  void onUpdate(stem.id, {
                    kit_mode: id,
                    source_mode: "recomposed",
                  })
                }
              >
                {label}
              </button>
            ))}
          </div>
        </div>
      </div>

      <div className="remix-custom-tip">
        <FolderPlus size={14} />
        <span>
          Want more kits? Drop a subfolder containing <code>kick.wav</code>, <code>snare.wav</code>,{" "}
          <code>hihat.wav</code>, etc. (plus optional <code>kit.json</code>) into <code>kits/</code>{" "}
          (or set <code>DECOMPOST_KITS_DIR</code>) and it will appear automatically.
        </span>
      </div>
    </>
  );
}
