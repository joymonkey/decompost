import {
  CheckCircle2,
  Download,
  Drum,
  Loader2,
  Pause,
  Play,
  RotateCcw,
  Sliders,
  Sparkles,
  Square,
  Volume2,
  VolumeX,
} from "lucide-react";
import { useEffect, useState } from "react";
import { useStudioStore } from "../../store/useStudioStore";
import { DrumKitStudio } from "./DrumKitStudio";
import { PitchedInstrumentStudio } from "./PitchedInstrumentStudio";

function fmtSec(sec: number): string {
  const s = Math.max(0, Math.floor(sec));
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
}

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
  const resetRemixWorkspace = useStudioStore((s) => s.resetRemixWorkspace);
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
  const setRemixStemBlend = useStudioStore((s) => s.setRemixStemBlend);
  const setRemixCompareOriginal = useStudioStore((s) => s.setRemixCompareOriginal);
  const auditionDrumKit = useStudioStore((s) => s.auditionDrumKit);
  const auditionInstrument = useStudioStore((s) => s.auditionInstrument);
  const uploadSoundFont = useStudioStore((s) => s.uploadSoundFont);
  const downloadStarterSoundFont = useStudioStore((s) => s.downloadStarterSoundFont);
  const deleteSoundFont = useStudioStore((s) => s.deleteSoundFont);
  const setActiveModule = useStudioStore((s) => s.setActiveModule);

  const [exportingMix, setExportingMix] = useState(false);
  const [resetting, setResetting] = useState(false);
  const [errorMsg, setErrorMsg] = useState("");
  const [blendDrafts, setBlendDrafts] = useState<Record<string, number>>({});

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
        <h2>Loading Song Recomposter Studio...</h2>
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
  const supportedDrumStems = ws.stems.filter((s) => s.capabilities.kind === "drums");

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
      const overrides: Record<string, { muted: boolean; gain: number; pan: number; source_mode: string; blend: number }> = {};
      for (const s of ws.stems) {
        const tr = ws.workspace.tracks[s.id];
        if (!tr) continue;
        const effBlend = compareOriginal ? 0 : (tr.source_mode === "original" ? 0 : (tr.blend > 0.005 ? tr.blend : 1));
        overrides[s.id] = {
          muted: tr.muted,
          gain: tr.gain,
          pan: tr.pan,
          source_mode: effBlend > 0.01 ? "recomposed" : "original",
          blend: effBlend,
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

  const handleResetAll = async () => {
    const ok = window.confirm(
      "Reset all re-composed stems, voices, and mixer levels back to Original?"
    );
    if (!ok) return;
    setResetting(true);
    setErrorMsg("");
    try {
      await resetRemixWorkspace();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setResetting(false);
    }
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

          {selectedStem?.capabilities.kind === "pitched" && selectedStem.has_rendered && (
            <a
              className="btn btn-outline"
              href={`/api/projects/${encodeURIComponent(current.project.project_id)}/remix/export/midi/${encodeURIComponent(selectedStem.id)}.mid`}
              download
              title={`Download ${selectedStem.label} as Standard MIDI (.mid) with your current quantize, octave & play style`}
            >
              <Download size={14} />
              <span>Export MIDI (.mid)</span>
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
            <button
              className="btn btn-outline remix-reset-btn"
              onClick={() => void handleResetAll()}
              disabled={resetting}
              title="Delete all rendered re-composed stems and reset mixer levels back to Original"
            >
              {resetting ? <Loader2 size={13} className="spin" /> : <RotateCcw size={13} />}
              <span>Reset All</span>
            </button>
          </div>

          <div className="remix-track-list">
            {ws.stems.map((stem) => {
              const tr = ws.workspace!.tracks[stem.id];
              if (!tr) return null;
              const isSelected = selectedStem?.id === stem.id;
              const isSolo = soloStemId === stem.id;
              const isDimmed = tr.muted || (soloStemId !== null && !isSolo);
              const isRendering = renderingStemId === stem.id;
              const effBlend =
                blendDrafts[stem.id] !== undefined
                  ? blendDrafts[stem.id]
                  : tr.source_mode === "original"
                  ? 0
                  : tr.blend > 0.005
                  ? tr.blend
                  : 1;
              const isRecomp = effBlend > 0.01;
              const wetPct = Math.round(effBlend * 100);
              const fitTier = tr.fit_tier;
              const roleHint = stem.capabilities.role_fit_hint;

              return (
                <div
                  key={stem.id}
                  className={`remix-track-row ${isSelected ? "selected" : ""} ${isSolo ? "is-solo" : ""} ${isDimmed ? "is-dimmed" : ""} ${stem.capabilities.supported ? "supported" : ""}`}
                  onClick={() => selectRemixStem(stem.id)}
                >
                  <div className="remix-track-top">
                    <div className="remix-track-title">
                      <span className="stem-dot" style={{ background: stem.color }} />
                      <span className="remix-track-name">{stem.label}</span>
                      {isSolo && <span className="remix-solo-pill">SOLO</span>}
                      {fitTier === "great" && (
                        <span className="remix-fit-badge fit-great" title={tr.fit_reason || "Strong fit"}>
                          Great Fit
                        </span>
                      )}
                      {fitTier === "fair" && (
                        <span className="remix-fit-badge fit-fair" title={tr.fit_reason || "Moderate fit"}>
                          Fair Fit
                        </span>
                      )}
                      {fitTier === "original_recommended" && (
                        <span className="remix-fit-badge fit-orig" title={tr.fit_reason || "Best kept Original or lightly blended"}>
                          Best Original
                        </span>
                      )}
                      {!fitTier && roleHint === "original_recommended" && (
                        <span
                          className="remix-fit-badge fit-hint"
                          title="Vocals and FX often sound best Original or lightly blended"
                        >
                          Best Original
                        </span>
                      )}
                      {!fitTier && roleHint === "fair" && (
                        <span
                          className="remix-fit-badge fit-hint"
                          title="Blended/ambient stems often work nicely partially blended with Original"
                        >
                          Try Blend
                        </span>
                      )}
                      {isRendering && <Loader2 size={13} className="spin remix-inline-spin" />}
                    </div>

                    {stem.capabilities.supported ? (
                      <div
                        className="remix-blend-control"
                        onClick={(e) => e.stopPropagation()}
                        role="group"
                        aria-label={`${stem.label} original to re-composed blend`}
                      >
                        <button
                          className={!isRecomp ? "active" : ""}
                          onClick={() => {
                            setBlendDrafts((prev) => {
                              const next = { ...prev };
                              delete next[stem.id];
                              return next;
                            });
                            void safeUpdate(stem.id, { source_mode: "original", blend: 0 });
                          }}
                          title="100% Original stem"
                        >
                          Orig
                        </button>
                        <input
                          type="range"
                          className="remix-blend-slider"
                          min={0}
                          max={1}
                          step={0.05}
                          value={effBlend}
                          aria-label={`${stem.label} blend`}
                          title={`Blend: ${wetPct}% Re-Composed / ${100 - wetPct}% Original`}
                          style={{
                            ["--blend-pct" as string]: `${wetPct}%`,
                          }}
                          onChange={(e) => {
                            const val = Number(e.target.value);
                            if (stem.has_rendered) {
                              setRemixStemBlend(stem.id, val);
                            } else {
                              setBlendDrafts((prev) => ({ ...prev, [stem.id]: val }));
                            }
                          }}
                          onMouseUp={() => {
                            if (blendDrafts[stem.id] !== undefined) {
                              const val = blendDrafts[stem.id];
                              setBlendDrafts((prev) => {
                                const next = { ...prev };
                                delete next[stem.id];
                                return next;
                              });
                              if (val > 0.01) {
                                selectRemixStem(stem.id);
                                void safeUpdate(stem.id, { blend: val, source_mode: "recomposed" });
                              }
                            }
                          }}
                          onTouchEnd={() => {
                            if (blendDrafts[stem.id] !== undefined) {
                              const val = blendDrafts[stem.id];
                              setBlendDrafts((prev) => {
                                const next = { ...prev };
                                delete next[stem.id];
                                return next;
                              });
                              if (val > 0.01) {
                                selectRemixStem(stem.id);
                                void safeUpdate(stem.id, { blend: val, source_mode: "recomposed" });
                              }
                            }
                          }}
                        />
                        <button
                          className={isRecomp ? "active recomp" : ""}
                          onClick={() => {
                            setBlendDrafts((prev) => {
                              const next = { ...prev };
                              delete next[stem.id];
                              return next;
                            });
                            selectRemixStem(stem.id);
                            void safeUpdate(stem.id, { source_mode: "recomposed", blend: 1 });
                          }}
                          title="100% Re-Composed stem"
                        >
                          <Sparkles size={10} />
                          <span>{wetPct > 0 && wetPct < 100 ? `${wetPct}%` : "Re-Comp"}</span>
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
                      title={isSolo ? "Disable solo" : "Solo stem"}
                      aria-pressed={isSolo}
                    >
                      S
                    </button>
                    <button
                      className={`mini-btn mute ${tr.muted ? "active" : ""}`}
                      onClick={() => toggleRemixMute(stem.id)}
                      title={tr.muted ? "Unmute stem" : "Mute stem"}
                      aria-pressed={tr.muted}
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
                      {stem.capabilities.kind === "pitched" ? (
                        <>
                          <span>
                            Voice:{" "}
                            <strong>
                              {ws.instruments.find((v) => v.id === tr.instrument_id)?.name ||
                                ws.soundfonts
                                  .flatMap((sf) => sf.presets)
                                  .find((p) => p.id === tr.instrument_id)?.name ||
                                tr.instrument_id}
                            </strong>
                          </span>
                          <span>· {tr.note_count} notes</span>
                        </>
                      ) : (
                        <>
                          <span>
                            Kit:{" "}
                            <strong>{ws.kits.find((k) => k.id === tr.kit_id)?.name || tr.kit_id}</strong>
                          </span>
                          <span>· {tr.hit_count} hits</span>
                        </>
                      )}
                      {isRecomp && wetPct > 0 && wetPct < 100 && (
                        <span>· {wetPct}% Wet</span>
                      )}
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

        {/* Right Column: Drum Kit Studio / Pitched Instrument Studio */}
        <section className="remix-studio">
          {selectedStem?.capabilities.kind === "pitched" && selectedTrack ? (
            <PitchedInstrumentStudio
              stem={selectedStem}
              track={selectedTrack}
              instruments={ws.instruments}
              soundfonts={ws.soundfonts || []}
              starterSoundFonts={ws.starter_soundfonts || []}
              uiMode={uiMode}
              isRendering={renderingStemId === selectedStem.id}
              onUpdate={safeUpdate}
              onAudition={auditionInstrument}
              onUploadSoundFont={uploadSoundFont}
              onDownloadStarterSoundFont={downloadStarterSoundFont}
              onDeleteSoundFont={deleteSoundFont}
            />
          ) : selectedStem?.capabilities.kind === "drums" && selectedTrack ? (
            <DrumKitStudio
              stem={selectedStem}
              track={selectedTrack}
              kits={ws.kits}
              soundfonts={ws.soundfonts || []}
              starterSoundFonts={ws.starter_soundfonts || []}
              uiMode={uiMode}
              isRendering={renderingStemId === selectedStem.id}
              onUpdate={safeUpdate}
              onAudition={auditionDrumKit}
              onUploadSoundFont={uploadSoundFont}
              onDownloadStarterSoundFont={downloadStarterSoundFont}
              onDeleteSoundFont={deleteSoundFont}
            />
          ) : (
            <div className="remix-no-drums">
              <Sparkles size={32} />
              <h3>Select a Stem to Re-Compose</h3>
              <p>
                Choose any stem in the mixer to open its Drum Kit Studio or Pitched Instrument Studio.
              </p>
              {supportedDrumStems[0] ? (
                <button
                  className="btn btn-primary"
                  onClick={() => selectRemixStem(supportedDrumStems[0].id)}
                >
                  <Drum size={15} /> Open {supportedDrumStems[0].label} Kit Studio
                </button>
              ) : (
                <button className="btn btn-primary" onClick={() => setActiveModule("stems")}>
                  Open Module 1: Song Decomposter
                </button>
              )}
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
