import {
  CheckCircle2,
  Download,
  Drum,
  FolderPlus,
  Loader2,
  Pause,
  Play,
  Sliders,
  Sparkles,
  Square,
  Volume2,
  VolumeX,
} from "lucide-react";
import { useEffect, useState } from "react";
import { useStudioStore } from "../../store/useStudioStore";
import { DrumKitMode, DrumSensitivity } from "../../types";

function fmtSec(sec: number): string {
  const s = Math.max(0, Math.floor(sec));
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
}

const CATEGORY_LABELS: Record<string, string> = {
  chiptune: "Chiptune",
  electronic: "Electronic",
  acoustic: "Acoustic",
  lofi: "Lo-Fi",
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

export function RemixWorkspace() {
  const current = useStudioStore((s) => s.current);
  const uiMode = useStudioStore((s) => s.uiMode);
  const ws = useStudioStore((s) => s.remixWorkspace);
  const selectedStemId = useStudioStore((s) => s.remixSelectedStemId);
  const playing = useStudioStore((s) => s.remixPlaying);
  const playheadSec = useStudioStore((s) => s.remixPlayheadSec);
  const soloStemId = useStudioStore((s) => s.remixSoloStemId);
  const compareOriginal = useStudioStore((s) => s.remixCompareOriginal);
  const renderingStemId = useStudioStore((s) => s.remixRenderingStemId);
  const audioReady = useStudioStore((s) => s.remixAudioReady);

  const setLibraryOpen = useStudioStore((s) => s.setLibraryOpen);
  const loadRemixWorkspace = useStudioStore((s) => s.loadRemixWorkspace);
  const finalizeStems = useStudioStore((s) => s.finalizeStems);
  const selectRemixStem = useStudioStore((s) => s.selectRemixStem);
  const updateRemixTrack = useStudioStore((s) => s.updateRemixTrack);
  const toggleRemixPlay = useStudioStore((s) => s.toggleRemixPlay);
  const stopRemixPlay = useStudioStore((s) => s.stopRemixPlay);
  const seekRemix = useStudioStore((s) => s.seekRemix);
  const toggleRemixSolo = useStudioStore((s) => s.toggleRemixSolo);
  const toggleRemixMute = useStudioStore((s) => s.toggleRemixMute);
  const setRemixStemGain = useStudioStore((s) => s.setRemixStemGain);
  const setRemixStemPan = useStudioStore((s) => s.setRemixStemPan);
  const setRemixCompareOriginal = useStudioStore((s) => s.setRemixCompareOriginal);
  const auditionDrumKit = useStudioStore((s) => s.auditionDrumKit);
  const setActiveModule = useStudioStore((s) => s.setActiveModule);

  const [exportingMix, setExportingMix] = useState(false);
  const [errorMsg, setErrorMsg] = useState("");
  const [activePad, setActivePad] = useState<string | null>(null);
  const [quantizeDraft, setQuantizeDraft] = useState<number | null>(null);

  useEffect(() => {
    if (current && !ws) {
      void loadRemixWorkspace();
    }
  }, [current, ws, loadRemixWorkspace]);

  if (!current) {
    return (
      <div className="empty-state">
        <h2>No Project Loaded</h2>
        <p>Import a track in Module 1 and finalize its stems to re-compose them with electronic or sampled kits.</p>
        <button className="btn btn-primary" onClick={() => setLibraryOpen(true)}>
          Open Project Library / Import Track
        </button>
      </div>
    );
  }

  if (!ws) {
    return (
      <div className="empty-state">
        <Loader2 size={24} className="spin" />
        <h2>Loading Re-Composer Studio...</h2>
      </div>
    );
  }

  if (!ws.is_finalized || !ws.workspace) {
    return (
      <div className="score-finalize-gate">
        <Drum size={36} />
        <h2>Finalize Stems to Unlock Module 3</h2>
        <p>
          Module 3 reads locked, lossless 24-bit FLAC stems directly from{" "}
          <code>finalized/manifest.json</code> so your re-composed mixes stay cleanly decoupled from Module 1 edits.
        </p>
        <div className="score-gate-stems">
          {current.project.active_stems.map((s) => (
            <span key={s.id} className="score-gate-chip">
              <span className="stem-dot" style={{ background: s.color }} />
              {s.label}
            </span>
          ))}
        </div>
        <button className="btn btn-primary" onClick={() => void finalizeStems()}>
          <CheckCircle2 size={15} /> Finalize Stems &amp; Start
        </button>
      </div>
    );
  }

  const duration = ws.duration_sec || current.project.duration_sec || 1;
  const selectedStem =
    ws.stems.find((s) => s.id === selectedStemId) ||
    ws.stems.find((s) => s.capabilities.supported) ||
    ws.stems[0] ||
    null;
  const selectedTrack = selectedStem ? ws.workspace.tracks[selectedStem.id] : null;
  const supportedDrumStems = ws.stems.filter((s) => s.capabilities.supported);
  const activeKitId = selectedTrack?.kit_id || ws.kits[0]?.id || "chiptune_8bit";
  const activeKit = ws.kits.find((k) => k.id === activeKitId) || ws.kits[0];
  const currentQuantize = quantizeDraft ?? selectedTrack?.quantize_strength ?? 0;

  const safeUpdate = async (stemId: string, patch: Parameters<typeof updateRemixTrack>[1]) => {
    setErrorMsg("");
    try {
      await updateRemixTrack(stemId, patch);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    }
  };

  const handleExportMix = async () => {
    if (!ws.workspace) return;
    setExportingMix(true);
    setErrorMsg("");
    try {
      const overrides: Record<string, { muted: boolean; gain: number; pan: number; source_mode: string }> = {};
      for (const s of ws.stems) {
        const tr = ws.workspace.tracks[s.id];
        if (!tr) continue;
        overrides[s.id] = {
          muted: tr.muted,
          gain: tr.gain,
          pan: tr.pan,
          source_mode: compareOriginal ? "original" : tr.source_mode,
        };
      }
      const res = await fetch(
        `/api/projects/${encodeURIComponent(current.project.project_id)}/remix/export/mix.wav`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ tracks: overrides }),
        }
      );
      if (!res.ok) throw new Error(await res.text());
      const blob = await res.blob();
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `${current.project.title.replace(/[^A-Za-z0-9 ._-]+/g, "") || "decompost"}_recomposed_mix.wav`;
      a.click();
      URL.revokeObjectURL(url);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setExportingMix(false);
    }
  };

  const triggerPad = (piece: string) => {
    setActivePad(piece);
    void auditionDrumKit(activeKitId, piece);
    window.setTimeout(() => {
      setActivePad((prev) => (prev === piece ? null : prev));
    }, 150);
  };

  return (
    <div className="remix-shell">
      {/* Transport & Mix Action Bar */}
      <div className="remix-transport">
        <div className="remix-transport-left">
          <button
            className="btn btn-primary remix-play-btn"
            onClick={toggleRemixPlay}
            disabled={!audioReady}
            title={playing ? "Pause (Space)" : "Play (Space)"}
          >
            {playing ? <Pause size={15} /> : <Play size={15} />}
            <span>{playing ? "Pause" : audioReady ? "Play" : "Loading..."}</span>
          </button>
          <button className="btn btn-icon" onClick={stopRemixPlay} title="Stop & return to start">
            <Square size={14} />
          </button>
          <div className="remix-timecode">
            {fmtSec(playheadSec)} <span>/ {fmtSec(duration)}</span>
          </div>
          <div className="remix-song-meta">
            <strong>{current.project.title}</strong>
            <span>
              {ws.bpm ? `${Math.round(ws.bpm)} BPM` : ""} · {ws.time_signature || "4/4"}
            </span>
          </div>
        </div>

        <div className="remix-scrubber">
          <input
            type="range"
            min={0}
            max={duration}
            step={0.05}
            value={Math.min(playheadSec, duration)}
            onChange={(e) => seekRemix(Number(e.target.value))}
            aria-label="Seek position"
          />
        </div>

        <div className="remix-transport-right">
          <button
            className={`btn ${compareOriginal ? "btn-compare-active" : "btn-outline"}`}
            onClick={() => setRemixCompareOriginal(!compareOriginal)}
            title="Temporarily audition all original Module 1 stems without changing your kit selections"
          >
            <Sliders size={14} />
            <span>{compareOriginal ? "Hearing Original" : "Compare Original"}</span>
          </button>

          {selectedStem?.has_rendered && (
            <a
              className="btn btn-ghost"
              href={`/api/projects/${encodeURIComponent(current.project.project_id)}/remix/export/stem/${encodeURIComponent(selectedStem.id)}.wav`}
              download
              title={`Download standalone re-composed ${selectedStem.label} WAV`}
            >
              <Download size={14} />
              <span>Export {selectedStem.label}</span>
            </a>
          )}

          <button
            className="btn btn-primary"
            onClick={() => void handleExportMix()}
            disabled={exportingMix}
            title="Render and download full stereo mix WAV using your current Original / Re-Composed choices"
          >
            {exportingMix ? <Loader2 size={14} className="spin" /> : <Download size={14} />}
            <span>Export Mix (.wav)</span>
          </button>
        </div>
      </div>

      {errorMsg && (
        <div className="remix-error-banner">
          <span>{errorMsg}</span>
          <button className="btn btn-icon" onClick={() => setErrorMsg("")}>✕</button>
        </div>
      )}

      {/* Main Two-Column Studio */}
      <div className="remix-layout">
        {/* Left Column: Finalized Stem Mixer */}
        <section className="remix-mixer">
          <div className="remix-panel-head">
            <div>
              <h3>Stem Mixer</h3>
              <p>Blend original stems with your re-composed instruments in real time.</p>
            </div>
          </div>

          <div className="remix-track-list">
            {ws.stems.map((stem) => {
              const tr = ws.workspace!.tracks[stem.id];
              if (!tr) return null;
              const isSelected = selectedStem?.id === stem.id;
              const isSolo = soloStemId === stem.id;
              const isRendering = renderingStemId === stem.id;
              const isRecomp = tr.source_mode === "recomposed";

              return (
                <div
                  key={stem.id}
                  className={`remix-track-row ${isSelected ? "selected" : ""} ${stem.capabilities.supported ? "supported" : ""}`}
                  onClick={() => selectRemixStem(stem.id)}
                >
                  <div className="remix-track-top">
                    <div className="remix-track-title">
                      <span className="stem-dot" style={{ background: stem.color }} />
                      <span className="remix-track-name">{stem.label}</span>
                      {isRendering && <Loader2 size={13} className="spin remix-inline-spin" />}
                    </div>

                    {stem.capabilities.supported ? (
                      <div
                        className="remix-source-toggle"
                        onClick={(e) => e.stopPropagation()}
                        role="group"
                        aria-label={`${stem.label} audio source`}
                      >
                        <button
                          className={!isRecomp ? "active" : ""}
                          onClick={() => void safeUpdate(stem.id, { source_mode: "original" })}
                        >
                          Original
                        </button>
                        <button
                          className={isRecomp ? "active recomp" : ""}
                          onClick={() => {
                            selectRemixStem(stem.id);
                            void safeUpdate(stem.id, { source_mode: "recomposed" });
                          }}
                        >
                          <Sparkles size={11} /> Re-Composed
                        </button>
                      </div>
                    ) : (
                      <span className="remix-coming-soon">Original · Coming Soon</span>
                    )}
                  </div>

                  <div className="remix-track-controls" onClick={(e) => e.stopPropagation()}>
                    <button
                      className={`mini-btn solo ${isSolo ? "active" : ""}`}
                      onClick={() => toggleRemixSolo(stem.id)}
                      title="Solo stem"
                    >
                      S
                    </button>
                    <button
                      className={`mini-btn mute ${tr.muted ? "active" : ""}`}
                      onClick={() => toggleRemixMute(stem.id)}
                      title="Mute stem"
                    >
                      {tr.muted ? <VolumeX size={12} /> : <Volume2 size={12} />}
                    </button>

                    <label className="remix-slider-wrap" title={`Volume: ${Math.round(tr.gain * 100)}%`}>
                      <span>Vol</span>
                      <input
                        type="range"
                        min={0}
                        max={1.5}
                        step={0.01}
                        value={tr.gain}
                        onChange={(e) => setRemixStemGain(stem.id, Number(e.target.value))}
                      />
                      <span className="remix-slider-val">{Math.round(tr.gain * 100)}%</span>
                    </label>

                    {uiMode === "advanced" && (
                      <label className="remix-slider-wrap remix-pan-wrap" title={`Pan: ${tr.pan.toFixed(2)}`}>
                        <span>Pan</span>
                        <input
                          type="range"
                          min={-1}
                          max={1}
                          step={0.02}
                          value={tr.pan}
                          onChange={(e) => setRemixStemPan(stem.id, Number(e.target.value))}
                        />
                        <span className="remix-slider-val">
                          {Math.abs(tr.pan) < 0.04 ? "C" : tr.pan < 0 ? `L${Math.round(-tr.pan * 100)}` : `R${Math.round(tr.pan * 100)}`}
                        </span>
                      </label>
                    )}
                  </div>

                  {stem.capabilities.supported && tr.rendered_version && (
                    <div className="remix-track-sub">
                      <span>
                        Kit:{" "}
                        <strong>{ws.kits.find((k) => k.id === tr.kit_id)?.name || tr.kit_id}</strong>
                      </span>
                      <span>· {tr.hit_count} hits</span>
                      {compareOriginal && isRecomp && (
                        <span className="remix-bypass-pill">Bypassed (Compare Original)</span>
                      )}
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        </section>

        {/* Right Column: Drum Kit Studio */}
        <section className="remix-studio">
          {supportedDrumStems.length === 0 ? (
            <div className="remix-no-drums">
              <Drum size={36} />
              <h3>No Drums Stem Found</h3>
              <p>
                This finalized track does not include a separated <strong>Drums</strong> stem yet.
                Split the track in Module 1, finalize your stems again, and return here to swap in new percussion kits.
              </p>
              <button className="btn btn-primary" onClick={() => setActiveModule("stems")}>
                Open Module 1: Stem Decompiler
              </button>
            </div>
          ) : selectedStem?.capabilities.supported && selectedTrack ? (
            <>
              <div className="remix-panel-head">
                <div>
                  <h3>
                    <Drum size={18} />
                    <span>{selectedStem.label} Kit Studio</span>
                  </h3>
                  <p>
                    Click any kit to auto-render using your detected drum hits
                    {selectedTrack.hit_count > 0 ? ` (${selectedTrack.hit_count} hits ready)` : " (auto-detects on first render)"}.
                  </p>
                </div>
                {renderingStemId === selectedStem.id && (
                  <div className="remix-rendering-badge">
                    <Loader2 size={14} className="spin" />
                    <span>Rendering {activeKit?.name}...</span>
                  </div>
                )}
              </div>

              {/* Kit Picker Grid */}
              <div className="remix-kit-grid">
                {ws.kits.map((kit) => {
                  const isActive = selectedTrack.kit_id === kit.id;
                  return (
                    <div
                      key={kit.id}
                      className={`remix-kit-card ${isActive ? "active" : ""}`}
                      style={{ ["--kit-accent" as string]: kit.accent_color }}
                      onClick={() =>
                        void safeUpdate(selectedStem.id, {
                          kit_id: kit.id,
                          source_mode: "recomposed",
                        })
                      }
                      role="button"
                      tabIndex={0}
                      onKeyDown={(e) => {
                        if (e.key === "Enter" || e.key === " ") {
                          e.preventDefault();
                          void safeUpdate(selectedStem.id, {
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
                            void auditionDrumKit(kit.id, "groove");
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
                            void safeUpdate(selectedStem.id, {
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
                            void safeUpdate(selectedStem.id, {
                              quantize_strength: val,
                              source_mode: "recomposed",
                            });
                          }
                        }}
                        onTouchEnd={() => {
                          if (quantizeDraft !== null) {
                            const val = quantizeDraft;
                            setQuantizeDraft(null);
                            void safeUpdate(selectedStem.id, {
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
                        className={selectedTrack.sensitivity === id ? "active" : ""}
                        onClick={() =>
                          void safeUpdate(selectedStem.id, {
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
                        className={selectedTrack.kit_mode === id ? "active" : ""}
                        onClick={() =>
                          void safeUpdate(selectedStem.id, {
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
          ) : (
            <div className="remix-no-drums">
              <Sparkles size={32} />
              <h3>{selectedStem?.label || "Instrument"} Re-Composer Coming Soon</h3>
              <p>
                Drum Kit Re-Synthesis is live now! Select your <strong>Drums</strong> stem in the mixer
                to audition and swap percussion kits.
              </p>
              {supportedDrumStems[0] && (
                <button
                  className="btn btn-primary"
                  onClick={() => selectRemixStem(supportedDrumStems[0].id)}
                >
                  <Drum size={15} /> Open {supportedDrumStems[0].label} Kit Studio
                </button>
              )}
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
