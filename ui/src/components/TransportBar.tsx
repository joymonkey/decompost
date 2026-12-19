import { Magnet, Pause, Play, Repeat, Square, ZoomIn } from "lucide-react";
import { useStudioStore } from "../store/useStudioStore";
import { MonitorMode } from "../types";

export function formatTime(sec: number): string {
  const m = Math.floor(sec / 60);
  const s = sec - m * 60;
  return `${m}:${s.toFixed(1).padStart(4, "0")}`;
}

export function TransportBar() {
  const current = useStudioStore((s) => s.current);
  const playing = useStudioStore((s) => s.playing);
  const playheadSec = useStudioStore((s) => s.playheadSec);
  const monitorMode = useStudioStore((s) => s.monitorMode);
  const loopRange = useStudioStore((s) => s.loopRange);
  const zoom = useStudioStore((s) => s.zoom);
  const snapToGrid = useStudioStore((s) => s.snapToGrid);

  const togglePlay = useStudioStore((s) => s.togglePlay);
  const stopPlay = useStudioStore((s) => s.stopPlay);
  const setMonitorMode = useStudioStore((s) => s.setMonitorMode);
  const setLoopRange = useStudioStore((s) => s.setLoopRange);
  const setZoom = useStudioStore((s) => s.setZoom);
  const setSnapToGrid = useStudioStore((s) => s.setSnapToGrid);
  const updateRhythm = useStudioStore((s) => s.updateRhythm);

  if (!current) return null;
  const { project, grid, visuals } = current;
  const resDb = visuals.residual?.rms_db;

  // Find current bar number
  let curBar = 1;
  for (let i = 0; i < grid.bars.length; i++) {
    if (playheadSec >= grid.bars[i]) curBar = i + 1;
    else break;
  }

  const modes: { id: MonitorMode; label: string; hint: string }[] = [
    { id: "stems", label: "Stems Mix", hint: "Hear active separated stem lanes" },
    { id: "original", label: "Original", hint: "A/B compare against untouched master audio" },
    {
      id: "residual",
      label: `Residual${resDb !== undefined ? ` (${resDb > -55 ? `${resDb.toFixed(0)}dB` : "null"})` : ""}`,
      hint: "Hear Original minus Sum(Stems) — reveals removed bleed or lost signal",
    },
  ];

  return (
    <div className="transport-bar">
      <div className="transport-group">
        <button className={`btn-transport ${playing ? "playing" : ""}`} onClick={togglePlay} title="Play / Pause (Space)">
          {playing ? <Pause size={16} /> : <Play size={16} />}
          <span>{playing ? "Pause" : "Play"}</span>
        </button>
        <button className="btn btn-icon" onClick={stopPlay} title="Stop & Return">
          <Square size={14} />
        </button>

        <div className="time-readout">
          <span className="time-clock">{formatTime(playheadSec)}</span>
          <span className="time-total">/ {formatTime(project.duration_sec)}</span>
          <span className="time-bar">Bar {curBar}</span>
        </div>
      </div>

      <div className="monitor-switch" role="group" aria-label="Reference Monitor">
        {modes.map((m) => (
          <button
            key={m.id}
            className={`mon-btn ${monitorMode === m.id ? `active mon-${m.id}` : ""}`}
            onClick={() => setMonitorMode(m.id)}
            title={m.hint}
          >
            {m.label}
          </button>
        ))}
      </div>

      <div className="transport-group">
        {loopRange && (
          <button
            className="loop-pill"
            onClick={() => setLoopRange(null)}
            title="Click to clear active loop region"
          >
            <Repeat size={13} />
            <span>
              {formatTime(loopRange[0])} – {formatTime(loopRange[1])} ✕
            </span>
          </button>
        )}

        <button
          className={`btn btn-sm ${snapToGrid ? "btn-active-toggle" : ""}`}
          onClick={() => setSnapToGrid(!snapToGrid)}
          title="Snap region selections & loops to detected beats/bars"
        >
          <Magnet size={13} />
          <span>Snap</span>
        </button>

        <label className="ctrl-inline" title="BPM grid multiplier">
          <span>{grid.effective_bpm.toFixed(1)} BPM</span>
          <select
            value={String(project.rhythm.bpm_multiplier)}
            onChange={(e) => updateRhythm(parseFloat(e.target.value), undefined)}
          >
            <option value="0.5">0.5×</option>
            <option value="1">1.0×</option>
            <option value="2">2.0×</option>
          </select>
        </label>

        <label className="ctrl-inline" title="Shift barline downbeat phase">
          <span>Bar Shift</span>
          <select
            value={String(project.rhythm.beat_shift)}
            onChange={(e) => updateRhythm(undefined, parseInt(e.target.value, 10))}
          >
            <option value="-2">-2 beats</option>
            <option value="-1">-1 beat</option>
            <option value="0">0</option>
            <option value="1">+1 beat</option>
            <option value="2">+2 beats</option>
          </select>
        </label>

        <label className="ctrl-inline zoom-ctrl" title="Timeline horizontal zoom">
          <ZoomIn size={14} />
          <input
            type="range"
            min={1}
            max={10}
            step={0.5}
            value={zoom}
            onChange={(e) => setZoom(parseFloat(e.target.value))}
          />
          <span>{zoom.toFixed(1)}×</span>
        </label>
      </div>
    </div>
  );
}
