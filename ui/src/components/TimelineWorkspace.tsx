import React, { useEffect, useLayoutEffect, useRef, useState } from "react";
import { useStudioStore } from "../store/useStudioStore";
import { StemLane } from "./StemLane";
import { formatTime } from "./TransportBar";

export function TimelineWorkspace() {
  const current = useStudioStore((s) => s.current);
  const zoom = useStudioStore((s) => s.zoom);
  const playheadSec = useStudioStore((s) => s.playheadSec);
  const loopRange = useStudioStore((s) => s.loopRange);
  const selection = useStudioStore((s) => s.selection);
  const snapToGrid = useStudioStore((s) => s.snapToGrid);
  const seek = useStudioStore((s) => s.seek);
  const setLoopRange = useStudioStore((s) => s.setLoopRange);
  const restoreSuppressedStem = useStudioStore((s) => s.restoreSuppressedStem);

  const scrollWrapRef = useRef<HTMLDivElement | null>(null);
  const rulerRef = useRef<HTMLCanvasElement | null>(null);
  const rulerDragRef = useRef<number | null>(null);
  const [viewportW, setViewportW] = useState(960);

  useEffect(() => {
    const measure = () => {
      if (scrollWrapRef.current) {
        const w = Math.max(480, scrollWrapRef.current.clientWidth - 262);
        setViewportW(w);
      }
    };
    measure();
    window.addEventListener("resize", measure);
    return () => window.removeEventListener("resize", measure);
  }, [current]);

  const timelineWidth = Math.round(viewportW * zoom);
  const prevTimelineWidthRef = useRef<number>(timelineWidth);
  const prevZoomRef = useRef<number>(zoom);

  useLayoutEffect(() => {
    const el = scrollWrapRef.current;
    if (el && current && zoom !== prevZoomRef.current) {
      const dur = Math.max(0.1, current.project.duration_sec);
      const anchorSec = selection
        ? 0.5 * (selection.startSec + selection.endSec)
        : ((el.scrollLeft + viewportW * 0.5) / Math.max(1, prevTimelineWidthRef.current)) * dur;
      const targetScroll = Math.round((anchorSec / dur) * timelineWidth - viewportW * 0.5);
      const maxScroll = Math.max(0, timelineWidth - viewportW);
      el.scrollLeft = Math.max(0, Math.min(maxScroll, targetScroll));
    }
    prevTimelineWidthRef.current = timelineWidth;
    prevZoomRef.current = zoom;
  }, [zoom, timelineWidth, viewportW, current, selection]);

  useEffect(() => {
    const canvas = rulerRef.current;
    if (!canvas || !current) return;
    const { project, grid } = current;
    const dur = Math.max(0.1, project.duration_sec);
    const h = 28;
    const dpr = window.devicePixelRatio || 1;
    const effDprX = Math.min(dpr, 30000 / Math.max(1, timelineWidth));
    canvas.width = Math.max(1, Math.floor(timelineWidth * effDprX));
    canvas.height = Math.floor(h * dpr);
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.scale(effDprX, dpr);

    ctx.fillStyle = "#111826";
    ctx.fillRect(0, 0, timelineWidth, h);

    if (loopRange) {
      const lx0 = (loopRange[0] / dur) * timelineWidth;
      const lx1 = (loopRange[1] / dur) * timelineWidth;
      ctx.fillStyle = "rgba(56, 189, 248, 0.25)";
      ctx.fillRect(lx0, 0, Math.max(2, lx1 - lx0), h);
      ctx.strokeStyle = "#38bdf8";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(lx0, 0);
      ctx.lineTo(lx1, 0);
      ctx.stroke();
    }

    // Bar ticks & numbers
    const pxPerBar = timelineWidth / Math.max(1, grid.bars.length);
    const labelStep = pxPerBar < 14 ? 8 : pxPerBar < 30 ? 4 : pxPerBar < 60 ? 2 : 1;

    ctx.font = "10.5px monospace";
    for (let i = 0; i < grid.bars.length; i++) {
      const x = (grid.bars[i] / dur) * timelineWidth;
      const isMajor = i % labelStep === 0;
      ctx.strokeStyle = isMajor ? "#475569" : "#1e293b";
      ctx.beginPath();
      ctx.moveTo(x, isMajor ? 6 : 16);
      ctx.lineTo(x, h);
      ctx.stroke();

      if (isMajor) {
        ctx.fillStyle = "#94a3b8";
        ctx.fillText(`B${i + 1}`, x + 3, 14);
        if (pxPerBar * labelStep > 72) {
          ctx.fillStyle = "#64748b";
          ctx.fillText(formatTime(grid.bars[i]), x + 3, 24);
        }
      }
    }

    // Playhead marker
    const px = (playheadSec / dur) * timelineWidth;
    ctx.fillStyle = "#f43f5e";
    ctx.beginPath();
    ctx.moveTo(px - 5, 0);
    ctx.lineTo(px + 5, 0);
    ctx.lineTo(px, 8);
    ctx.closePath();
    ctx.fill();
  }, [current, timelineWidth, loopRange, playheadSec]);

  if (!current) return null;
  const { project, grid, visuals } = current;

  const snapRulerTime = (sec: number): number => {
    const clamped = Math.max(0, Math.min(project.duration_sec, sec));
    if (!snapToGrid || grid.bars.length < 2) return clamped;
    let best = clamped;
    let bestDist = 0.3;
    for (const b of grid.bars) {
      const d = Math.abs(b - clamped);
      if (d < bestDist) {
        bestDist = d;
        best = b;
      }
    }
    return best;
  };

  const secFromRuler = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const x = Math.max(0, Math.min(rect.width, e.clientX - rect.left));
    return (x / Math.max(1, rect.width)) * project.duration_sec;
  };

  return (
    <div className="timeline-scroll-wrap" ref={scrollWrapRef}>
      <div className="timeline-ruler-row">
        <div className="ruler-corner">
          <span>TRACKS ({project.active_stems.length})</span>
          <span className="ruler-hint">Drag ruler = Loop · Drag lane = Move slice</span>
        </div>
        <div className="ruler-canvas-cell">
          <canvas
            ref={rulerRef}
            style={{ width: `${timelineWidth}px`, height: "28px" }}
            onMouseDown={(e) => {
              rulerDragRef.current = snapRulerTime(secFromRuler(e));
            }}
            onMouseMove={(e) => {
              if (rulerDragRef.current === null) return;
              const cur = snapRulerTime(secFromRuler(e));
              if (Math.abs(cur - rulerDragRef.current) > 0.15) {
                setLoopRange([
                  Math.min(rulerDragRef.current, cur),
                  Math.max(rulerDragRef.current, cur),
                ]);
              }
            }}
            onMouseUp={(e) => {
              if (rulerDragRef.current === null) return;
              const end = secFromRuler(e);
              if (Math.abs(end - rulerDragRef.current) <= 0.15) {
                seek(end);
              }
              rulerDragRef.current = null;
            }}
          />
        </div>
      </div>

      <div className="lanes-stack">
        {project.active_stems.map((track) => (
          <StemLane
            key={track.id}
            track={track}
            visual={visuals[track.id]}
            passState={project.passes[track.source_pass]}
            patches={project.patches}
            grid={grid}
            durationSec={project.duration_sec}
            timelineWidth={timelineWidth}
          />
        ))}
      </div>

      {project.suppressed_stems && project.suppressed_stems.length > 0 && (
        <div className="suppressed-bar">
          <span className="suppressed-label">Hidden / merged stems (click to restore):</span>
          {project.suppressed_stems.map((s) => {
            const targetLabel = s.merged_into
              ? project.active_stems.find((t) => t.id === s.merged_into)?.label || s.merged_into
              : null;
            const detail =
              s.reason === "merged" && targetLabel
                ? `moved into ${targetLabel}`
                : s.reason === "hidden"
                ? "removed"
                : `${s.rms_db.toFixed(0)} dB, silent`;
            return (
              <button
                key={s.id}
                className={`suppressed-chip ${s.reason === "merged" ? "chip-merged" : ""}`}
                onClick={() => restoreSuppressedStem(s.id)}
                title={`Click to restore ${s.label} as a separate lane`}
              >
                <span className="stem-dot" style={{ backgroundColor: s.color }} />
                <span>
                  {s.label} ({detail}) · Restore
                </span>
              </button>
            );
          })}
        </div>
      )}
    </div>
  );
}
