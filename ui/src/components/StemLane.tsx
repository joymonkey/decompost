import { Activity, GitBranch, LifeBuoy, Search, Sliders, Trash2, Waves } from "lucide-react";
import React, { useEffect, useMemo, useRef, useState, useSyncExternalStore } from "react";
import { audioEngine } from "../audio/MultiTrackEngine";
import { useStudioStore } from "../store/useStudioStore";
import { BarGrid, LaneVisual, PassState, RegionPatch, StemTrack } from "../types";
import { formatTime } from "./TransportBar";

interface Props {
  track: StemTrack;
  visual: LaneVisual | undefined;
  passState: PassState | undefined;
  patches: RegionPatch[];
  grid: BarGrid;
  durationSec: number;
  timelineWidth: number;
}

function buildSpectrogramCanvas(visual: LaneVisual | undefined): HTMLCanvasElement | null {
  if (!visual || !visual.spec_b64 || visual.spec_cols <= 0 || visual.spec_rows <= 0) {
    return null;
  }
  const raw = atob(visual.spec_b64);
  const rows = visual.spec_rows;
  const cols = visual.spec_cols;
  if (raw.length < rows * cols) return null;

  const off = document.createElement("canvas");
  off.width = cols;
  off.height = rows;
  const ctx = off.getContext("2d");
  if (!ctx) return null;

  const img = ctx.createImageData(cols, rows);
  // Render low frequencies at bottom, high frequencies at top with a magma-inspired LUT
  for (let r = 0; r < rows; r++) {
    const dstY = rows - 1 - r;
    for (let c = 0; c < cols; c++) {
      const v = raw.charCodeAt(r * cols + c) / 255;
      const idx = (dstY * cols + c) * 4;
      // Rich dark-navy -> purple -> coral -> warm gold colormap
      img.data[idx] = Math.min(255, Math.floor(14 + 255 * Math.pow(v, 1.25)));
      img.data[idx + 1] = Math.min(255, Math.floor(18 + 215 * Math.pow(v, 2.2)));
      img.data[idx + 2] = Math.min(255, Math.floor(35 + 190 * Math.sin(Math.min(1, v * 1.35) * Math.PI * 0.75)));
      img.data[idx + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
  return off;
}

export function StemLane({
  track,
  visual,
  passState,
  patches,
  grid,
  durationSec,
  timelineWidth,
}: Props) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const hoverTipRef = useRef<HTMLDivElement | null>(null);
  const dragStartRef = useRef<number | null>(null);

  const meta = useStudioStore((s) => s.meta);
  const current = useStudioStore((s) => s.current);

  const mixCfg = useStudioStore((s) => s.mix[track.id]) || { muted: false, gain: 1.0, pan: 0.0 };
  const soloStemId = useStudioStore((s) => s.soloStemId);
  const viewMode = useStudioStore((s) => s.laneView[track.id] || "waveform");
  const playheadSec = useStudioStore((s) => s.playheadSec);
  const loopRange = useStudioStore((s) => s.loopRange);
  const selection = useStudioStore((s) => s.selection);
  const snapToGrid = useStudioStore((s) => s.snapToGrid);
  const uiMode = useStudioStore((s) => s.uiMode);
  const fineTunePassId = useStudioStore((s) => s.fineTunePassId);
  const rescueTargetStem = useStudioStore((s) => s.rescueTargetStem);
  const rescueScan = useStudioStore((s) => s.rescueScan);
  const rescueSelectedDonors = useStudioStore((s) => s.rescueSelectedDonors);

  const toggleSolo = useStudioStore((s) => s.toggleSolo);
  const toggleMute = useStudioStore((s) => s.toggleMute);
  const setStemGain = useStudioStore((s) => s.setStemGain);
  const setStemPan = useStudioStore((s) => s.setStemPan);
  const toggleLaneView = useStudioStore((s) => s.toggleLaneView);
  const setSelection = useStudioStore((s) => s.setSelection);
  const seek = useStudioStore((s) => s.seek);
  const setFineTunePassId = useStudioStore((s) => s.setFineTunePassId);
  const openRescueDrawer = useStudioStore((s) => s.openRescueDrawer);
  const openInspectModal = useStudioStore((s) => s.openInspectModal);
  const switchTake = useStudioStore((s) => s.switchTake);
  const hideForcedStem = useStudioStore((s) => s.hideForcedStem);
  const mergeStem = useStudioStore((s) => s.mergeStem);
  const renameStem = useStudioStore((s) => s.renameStem);
  const allActiveStems = useStudioStore((s) => s.current?.project.active_stems || []);

  const [editingLabel, setEditingLabel] = useState(false);
  const [labelDraft, setLabelDraft] = useState(track.label);

  useEffect(() => {
    setLabelDraft(track.label);
  }, [track.label]);

  const commitRename = () => {
    setEditingLabel(false);
    const trimmed = labelDraft.trim();
    if (trimmed && trimmed !== track.label) {
      void renameStem(track.id, trimmed);
    } else {
      setLabelDraft(track.label);
    }
  };

  const isSolo = soloStemId === track.id;
  const isDimmed = mixCfg.muted || (soloStemId !== null && !isSolo);
  const isFineTuning = fineTunePassId === track.source_pass;
  const isRescueTarget = rescueTargetStem === track.id;
  const isRescueDonor = rescueTargetStem !== null && rescueSelectedDonors.includes(track.id);
  const isOtherPassWhileTuning =
    (fineTunePassId !== null && !isFineTuning) ||
    (rescueTargetStem !== null && !isRescueTarget && !isRescueDonor);

  const specBitmap = useMemo(() => buildSpectrogramCanvas(visual), [visual]);

  // Subscribe to decoded WebAudio buffers so zoomed-in waveforms render at full pixel resolution
  const buffersVersion = useSyncExternalStore(
    (cb) => audioEngine.subscribeBuffers(cb),
    () => audioEngine.buffersVersion
  );

  const labelOf = (sid: string): string =>
    current?.project.stem_labels?.[sid] ||
    current?.project.custom_stems?.[sid]?.label ||
    allActiveStems.find((s) => s.id === sid)?.label ||
    current?.project.suppressed_stems?.find((s) => s.id === sid)?.label ||
    meta?.stem_meta[sid]?.label ||
    sid;

  // High-detail min/max waveform envelope computed directly from the decoded 44.1kHz AudioBuffer
  // Recomputed ONLY when zoom (timelineWidth) or decoded audio changes, NOT on playhead frames.
  const hiResWave = useMemo(() => {
    void buffersVersion;
    const buf = audioEngine.getBuffer(track.id);
    if (!buf || timelineWidth <= 0) return null;
    const nSamples = buf.length;
    if (nSamples <= 0) return null;

    const ch0 = buf.getChannelData(0);
    const ch1 = buf.numberOfChannels > 1 ? buf.getChannelData(1) : null;
    // 1 column per CSS pixel (capped at 24000 columns for ultra-fast redraw at 20x zoom)
    const cols = Math.max(1, Math.min(24000, Math.floor(timelineWidth)));
    const mins = new Float32Array(cols);
    const maxs = new Float32Array(cols);
    const samplesPerCol = nSamples / cols;
    // Sample stride keeps peak scan <2ms even on 6-minute tracks while checking EVERY sample when zoomed in
    const stride = Math.max(1, Math.floor(samplesPerCol / 72));
    let globalPeak = 0.001;

    for (let c = 0; c < cols; c++) {
      const start = Math.floor(c * samplesPerCol);
      const end = Math.min(nSamples, Math.max(start + 1, Math.floor((c + 1) * samplesPerCol)));
      let lo = 1.0;
      let hi = -1.0;
      for (let i = start; i < end; i += stride) {
        const s = ch1 ? 0.5 * (ch0[i] + ch1[i]) : ch0[i];
        if (s < lo) lo = s;
        if (s > hi) hi = s;
      }
      if (lo > hi) {
        lo = 0;
        hi = 0;
      }
      mins[c] = lo;
      maxs[c] = hi;
      const absMax = Math.max(Math.abs(lo), Math.abs(hi));
      if (absMax > globalPeak) globalPeak = absMax;
    }
    return { cols, mins, maxs, norm: 1 / Math.max(0.08, globalPeak) };
  }, [track.id, buffersVersion, timelineWidth]);

  const snapTime = (sec: number): number => {
    const clamped = Math.max(0, Math.min(durationSec, sec));
    if (!snapToGrid || grid.beats.length < 2) return clamped;
    let best = clamped;
    let bestDist = 0.18;
    for (const b of grid.beats) {
      const d = Math.abs(b - clamped);
      if (d < bestDist) {
        bestDist = d;
        best = b;
      }
    }
    return best;
  };

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || durationSec <= 0) return;
    const h = 86;
    const dpr = window.devicePixelRatio || 1;
    const effDprX = Math.min(dpr, 30000 / Math.max(1, timelineWidth));
    canvas.width = Math.max(1, Math.floor(timelineWidth * effDprX));
    canvas.height = Math.floor(h * dpr);
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.scale(effDprX, dpr);

    // Background
    ctx.fillStyle = isFineTuning ? "#101b2e" : isDimmed ? "#0a0e16" : "#0d131f";
    ctx.fillRect(0, 0, timelineWidth, h);

    if (viewMode === "spectrogram" && specBitmap) {
      ctx.globalAlpha = isDimmed ? 0.35 : 0.95;
      ctx.imageSmoothingEnabled = true;
      ctx.drawImage(specBitmap, 0, 0, timelineWidth, h);
      ctx.globalAlpha = 1.0;
    } else {
      // Waveform rendering (prefer sample-accurate decoded AudioBuffer; fallback to backend peaks)
      const mid = h * 0.5;
      ctx.strokeStyle = "rgba(148, 163, 184, 0.12)";
      ctx.beginPath();
      ctx.moveTo(0, mid);
      ctx.lineTo(timelineWidth, mid);
      ctx.stroke();

      const maxAmp = h * 0.44;
      if (hiResWave) {
        const { cols, mins, maxs, norm } = hiResWave;
        const step = timelineWidth / cols;
        ctx.fillStyle = track.color;
        ctx.globalAlpha = isDimmed ? 0.25 : 0.88;
        const barW = Math.max(1, step);
        for (let i = 0; i < cols; i++) {
          const yTop = mid - Math.min(1, maxs[i] * norm) * maxAmp;
          const yBot = mid - Math.max(-1, mins[i] * norm) * maxAmp;
          const barH = Math.max(1.1, yBot - yTop);
          ctx.fillRect(i * step, yTop, barW, barH);
        }
        ctx.globalAlpha = 1.0;
      } else {
        const peaks = visual?.peaks || [];
        if (peaks.length > 0) {
          ctx.fillStyle = track.color;
          ctx.globalAlpha = isDimmed ? 0.25 : 0.85;
          const step = timelineWidth / peaks.length;
          for (let i = 0; i < peaks.length; i++) {
            const amp = Math.max(0.8, peaks[i] * maxAmp);
            ctx.fillRect(i * step, mid - amp, Math.max(1, step * 0.82), amp * 2);
          }
          ctx.globalAlpha = 1.0;
        }
      }
    }

    // Bar grid lines
    for (let i = 0; i < grid.bars.length; i++) {
      const x = (grid.bars[i] / durationSec) * timelineWidth;
      ctx.strokeStyle = i % 4 === 0 ? "rgba(226, 232, 240, 0.20)" : "rgba(148, 163, 184, 0.09)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(x, 0);
      ctx.lineTo(x, h);
      ctx.stroke();
    }

    // Applied RegionPatch overlays involving this stem
    for (const p of patches) {
      if (p.from_stem !== track.id && p.to_stem !== track.id) continue;
      const x0 = (p.start_sec / durationSec) * timelineWidth;
      const x1 = (p.end_sec / durationSec) * timelineWidth;
      const isOut = p.from_stem === track.id;
      ctx.fillStyle = isOut ? "rgba(248, 113, 113, 0.15)" : "rgba(52, 211, 153, 0.16)";
      ctx.fillRect(x0, 0, Math.max(2, x1 - x0), h);
      ctx.fillStyle = isOut ? "#fca5a5" : "#6ee7b7";
      ctx.font = "10px monospace";
      ctx.fillText(isOut ? `→ ${labelOf(p.to_stem)}` : `← ${labelOf(p.from_stem)}`, x0 + 4, 12);
    }

    // Detected dropout windows on the Rescue Target stem
    if (isRescueTarget && rescueScan && rescueScan.target_stem === track.id) {
      for (const dr of rescueScan.dropout_ranges) {
        const dx0 = (dr.start_sec / durationSec) * timelineWidth;
        const dx1 = (dr.end_sec / durationSec) * timelineWidth;
        ctx.fillStyle = "rgba(16, 185, 129, 0.14)";
        ctx.fillRect(dx0, 0, Math.max(3, dx1 - dx0), h);
        ctx.save();
        ctx.setLineDash([4, 3]);
        ctx.strokeStyle = "#34d399";
        ctx.lineWidth = 1.2;
        ctx.strokeRect(dx0, 1, Math.max(3, dx1 - dx0), h - 2);
        ctx.restore();
      }
    }

    // Loop highlight
    if (loopRange) {
      const lx0 = (loopRange[0] / durationSec) * timelineWidth;
      const lx1 = (loopRange[1] / durationSec) * timelineWidth;
      ctx.fillStyle = "rgba(56, 189, 248, 0.09)";
      ctx.fillRect(lx0, 0, lx1 - lx0, h);
    }

    // Active drag selection on this lane
    if (selection && selection.stemId === track.id) {
      const sx0 = (selection.startSec / durationSec) * timelineWidth;
      const sx1 = (selection.endSec / durationSec) * timelineWidth;
      ctx.fillStyle = "rgba(250, 204, 21, 0.22)";
      ctx.fillRect(sx0, 0, Math.max(2, sx1 - sx0), h);
      ctx.strokeStyle = "#facc15";
      ctx.lineWidth = 1.5;
      ctx.strokeRect(sx0, 1, Math.max(2, sx1 - sx0), h - 2);
    }

    // Playhead
    const px = (playheadSec / durationSec) * timelineWidth;
    ctx.strokeStyle = "#f43f5e";
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    ctx.moveTo(px, 0);
    ctx.lineTo(px, h);
    ctx.stroke();
  }, [
    visual,
    hiResWave,
    specBitmap,
    viewMode,
    isDimmed,
    track.color,
    track.id,
    grid.bars,
    patches,
    loopRange,
    selection,
    playheadSec,
    durationSec,
    timelineWidth,
    isFineTuning,
    isRescueTarget,
    rescueScan,
    allActiveStems,
    current?.project.stem_labels,
    current?.project.custom_stems,
    current?.project.suppressed_stems,
    meta,
  ]);

  const secFromMouse = (e: React.MouseEvent<HTMLCanvasElement>): number => {
    const rect = e.currentTarget.getBoundingClientRect();
    const x = Math.max(0, Math.min(rect.width, e.clientX - rect.left));
    return (x / Math.max(1, rect.width)) * durationSec;
  };

  const onMouseDown = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const rawSec = secFromMouse(e);
    dragStartRef.current = snapTime(rawSec);
  };

  const onMouseMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const rawSec = secFromMouse(e);
    const displaySec = dragStartRef.current !== null ? snapTime(rawSec) : rawSec;
    if (hoverTipRef.current) {
      const tip = hoverTipRef.current;
      tip.style.display = "block";
      tip.style.left = `${Math.min(window.innerWidth - 110, e.clientX + 10)}px`;
      tip.style.top = `${e.clientY + 18}px`;
      tip.textContent =
        dragStartRef.current !== null
          ? `${formatTime(displaySec)} (${Math.abs(displaySec - dragStartRef.current).toFixed(1)}s)`
          : formatTime(displaySec);
    }
    if (dragStartRef.current === null) return;
    if (Math.abs(displaySec - dragStartRef.current) >= 0.08) {
      setSelection({
        stemId: track.id,
        startSec: Math.min(dragStartRef.current, displaySec),
        endSec: Math.max(dragStartRef.current, displaySec),
      });
    }
  };

  const onMouseLeave = () => {
    if (hoverTipRef.current) {
      hoverTipRef.current.style.display = "none";
    }
  };

  const onMouseUp = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (dragStartRef.current === null) return;
    const endSec = secFromMouse(e);
    if (Math.abs(endSec - dragStartRef.current) < 0.08) {
      setSelection(null);
      seek(endSec);
    }
    dragStartRef.current = null;
  };

  return (
    <div
      className={`stem-row ${isSolo ? "is-solo" : ""} ${isFineTuning ? "is-tuning" : ""} ${
        isRescueTarget ? "is-rescue-target" : ""
      } ${isRescueDonor ? "is-rescue-donor" : ""} ${isOtherPassWhileTuning ? "is-untuned-dim" : ""}`}
    >
      <div className="stem-header" style={{ borderLeftColor: track.color }}>
        <div className="stem-top-line">
          <div className="stem-name-wrap">
            <span className="stem-dot" style={{ backgroundColor: track.color }} />
            {editingLabel ? (
              <input
                type="text"
                autoFocus
                value={labelDraft}
                onChange={(e) => setLabelDraft(e.target.value)}
                onBlur={commitRename}
                onKeyDown={(e) => {
                  if (e.key === "Enter") commitRename();
                  else if (e.key === "Escape") {
                    setLabelDraft(track.label);
                    setEditingLabel(false);
                  }
                }}
                style={{
                  width: 120,
                  background: "#0f172a",
                  color: "#f8fafc",
                  border: "1px solid #38bdf8",
                  borderRadius: 4,
                  padding: "1px 5px",
                  fontSize: 12,
                }}
              />
            ) : (
              <span
                className="stem-title"
                onDoubleClick={() => {
                  setLabelDraft(track.label);
                  setEditingLabel(true);
                }}
                title="Double-click to rename stem"
                style={{ cursor: "text" }}
              >
                {track.label}
              </span>
            )}
            {isFineTuning ? (
              <span className="tuning-pill" title="Affected by Fine-Tune">
                REFINING
              </span>
            ) : isRescueTarget ? (
              <span className="tuning-pill target-pill" title="Receiving recovered notes">
                TARGET
              </span>
            ) : isRescueDonor ? (
              <span className="tuning-pill donor-pill" title="Pulling missing notes out of this donor stem">
                DONOR
              </span>
            ) : (
              <span className="stem-db">{track.rms_db.toFixed(0)} dB</span>
            )}
          </div>

          <div className="stem-sm-btns">
            <button
              className={`sm-btn ${isSolo ? "solo-on" : ""}`}
              onClick={() => toggleSolo(track.id)}
              title="Solo stem"
            >
              S
            </button>
            <button
              className={`sm-btn ${mixCfg.muted ? "mute-on" : ""}`}
              onClick={() => toggleMute(track.id)}
              title="Mute stem"
            >
              M
            </button>
            <button
              className={`sm-btn ${viewMode === "spectrogram" ? "spec-on" : ""}`}
              onClick={() => toggleLaneView(track.id)}
              title="Toggle Waveform / Mel Spectrogram view (spot frequency bleed visually)"
            >
              {viewMode === "spectrogram" ? <Waves size={12} /> : <Activity size={12} />}
            </button>
          </div>
        </div>

        <div className={`stem-sliders ${uiMode === "basic" ? "basic-vol-only" : ""}`}>
          <label title={`Volume: ${Math.round(mixCfg.gain * 100)}%`}>
            <span>Vol</span>
            <input
              type="range"
              min={0}
              max={1.4}
              step={0.02}
              value={mixCfg.gain}
              onChange={(e) => setStemGain(track.id, parseFloat(e.target.value))}
            />
          </label>
          {uiMode === "advanced" && (
            <label title={`Pan: ${mixCfg.pan === 0 ? "C" : mixCfg.pan < 0 ? `L${Math.round(-mixCfg.pan * 100)}` : `R${Math.round(mixCfg.pan * 100)}`}`}>
              <span>Pan</span>
              <input
                type="range"
                min={-1}
                max={1}
                step={0.05}
                value={mixCfg.pan}
                onChange={(e) => setStemPan(track.id, parseFloat(e.target.value))}
              />
            </label>
          )}
        </div>

        <div className="stem-bottom-tools">
          {track.id !== "full_mix" && (
            <>
              {passState !== undefined && (
                <button
                  className={`mini-tool-btn ${isFineTuning ? "active" : ""}`}
                  onClick={() => setFineTunePassId(isFineTuning ? null : track.source_pass)}
                  title="Open De-Bleed, Balance & Alternate AI Model Fine-Tuning"
                >
                  <Sliders size={11} />
                  <span>Fine-Tune</span>
                </button>
              )}

              <button
                className={`mini-tool-btn rescue-btn ${isRescueTarget ? "active-rescue" : ""}`}
                onClick={() => openRescueDrawer(track.id)}
                title={`Recover missing ${track.label} parts that got mixed into other stems`}
              >
                <LifeBuoy size={11} />
                <span>Recover</span>
              </button>
            </>
          )}

          {passState && passState.takes.length > 1 && (
            <div className="take-pills" title="A/B compare AI model takes">
              {passState.takes.map((t, idx) => (
                <button
                  key={t.take_id}
                  className={`take-pill ${passState.active_take === t.take_id ? "active" : ""}`}
                  onClick={() => switchTake(passState.pass_id, t.take_id)}
                  title={t.model_label}
                >
                  {String.fromCharCode(65 + idx)}
                </button>
              ))}
            </div>
          )}

          {track.can_subsplit ? (
            <button
              className="mini-tool-btn subsplit-btn"
              onClick={() => openInspectModal(track.id)}
              title={
                track.id === "full_mix"
                  ? "Analyze the full mix and choose how to split it into stems"
                  : `Analyze what's inside ${track.label} and confirm sub-split or bleed cleanup`
              }
            >
              <GitBranch size={11} />
              <span>{track.id === "full_mix" ? "Inspect & Split" : "Sub-Split"}</span>
            </button>
          ) : (
            <button
              className="mini-tool-btn"
              onClick={() => openInspectModal(track.id)}
              title={`Inspect ${track.label} for mixed-in bleed (like drums or synths) and remove it`}
            >
              <Search size={11} />
              <span>Inspect</span>
            </button>
          )}

          {allActiveStems.length > 1 && (
            <>
              <select
                className="mini-merge-select"
                value=""
                onChange={(e) => {
                  const target = e.target.value;
                  if (target) mergeStem(track.id, target);
                }}
                title={`Move all audio from ${track.label} into another stem`}
              >
                <option value="">Move into…</option>
                {allActiveStems
                  .filter((s) => s.id !== track.id)
                  .map((s) => (
                    <option key={s.id} value={s.id}>
                      → {s.label}
                    </option>
                  ))}
              </select>

              <button
                className="mini-tool-btn mini-remove-btn"
                onClick={() => hideForcedStem(track.id)}
                title={`Remove ${track.label} lane (reversible via Restore bar or Undo)`}
              >
                <Trash2 size={11} />
              </button>
            </>
          )}
        </div>
      </div>

      <div className="stem-canvas-cell">
        <canvas
          ref={canvasRef}
          style={{ width: `${timelineWidth}px`, height: "86px" }}
          onMouseDown={onMouseDown}
          onMouseMove={onMouseMove}
          onMouseUp={onMouseUp}
          onMouseLeave={onMouseLeave}
        />
        <div ref={hoverTipRef} className="cursor-time-tooltip" style={{ display: "none" }} />
      </div>
    </div>
  );
}
