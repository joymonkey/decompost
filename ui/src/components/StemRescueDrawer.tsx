import { ArrowDownToLine, LifeBuoy, Repeat, Sparkles, Trash2, X } from "lucide-react";
import { useEffect, useState } from "react";
import { useStudioStore } from "../store/useStudioStore";
import { RescueScope } from "../types";
import { formatTime } from "./TransportBar";

interface RescuePreset {
  id: string;
  label: string;
  desc: string;
  freqFactor: number;
  strength: number;
  harmonics: boolean;
}

const RESCUE_PRESETS: RescuePreset[] = [
  {
    id: "clean",
    label: "Clean & Focused",
    desc: "Core notes only — least bleed from drums or other instruments",
    freqFactor: 0.82,
    strength: 0.85,
    harmonics: false,
  },
  {
    id: "balanced",
    label: "Balanced (Recommended)",
    desc: "Natural tone with subtle harmonics — best all-around recovery",
    freqFactor: 1.0,
    strength: 0.88,
    harmonics: true,
  },
  {
    id: "full",
    label: "Full & Punchy",
    desc: "Pulls extra upper warmth and definition (may include light bleed)",
    freqFactor: 1.28,
    strength: 0.95,
    harmonics: true,
  },
  {
    id: "gentle",
    label: "Gentle Fill",
    desc: "Softly fills quiet gaps without strongly altering donor stems",
    freqFactor: 0.95,
    strength: 0.55,
    harmonics: true,
  },
];

export function StemRescueDrawer() {
  const current = useStudioStore((s) => s.current);
  const uiMode = useStudioStore((s) => s.uiMode);
  const targetId = useStudioStore((s) => s.rescueTargetStem);
  const scan = useStudioStore((s) => s.rescueScan);
  const selectedDonors = useStudioStore((s) => s.rescueSelectedDonors);
  const selection = useStudioStore((s) => s.selection);
  const loopRange = useStudioStore((s) => s.loopRange);

  const closeRescueDrawer = useStudioStore((s) => s.closeRescueDrawer);
  const setRescueSelectedDonors = useStudioStore((s) => s.setRescueSelectedDonors);
  const setLoopRange = useStudioStore((s) => s.setLoopRange);
  const seek = useStudioStore((s) => s.seek);
  const applyRescue = useStudioStore((s) => s.applyRescue);
  const removeRescue = useStudioStore((s) => s.removeRescue);

  const [scope, setScope] = useState<RescueScope>("dropouts");
  const [presetId, setPresetId] = useState<string>("balanced");
  const [baseMaxHz, setBaseMaxHz] = useState(235);
  const [minFreqHz, setMinFreqHz] = useState(25);
  const [maxFreqHz, setMaxFreqHz] = useState(235);
  const [strength, setStrength] = useState(0.88);
  const [includeHarmonics, setIncludeHarmonics] = useState(true);

  useEffect(() => {
    if (!scan) return;
    setBaseMaxHz(scan.suggested_max_freq_hz);
    setMinFreqHz(scan.suggested_min_freq_hz);
    setMaxFreqHz(scan.suggested_max_freq_hz);
    setPresetId("balanced");
    setStrength(0.88);
    setIncludeHarmonics(true);
    setScope(scan.dropout_ranges.length > 0 ? "dropouts" : "whole_song");
  }, [scan?.target_stem, scan?.suggested_max_freq_hz]);

  if (!targetId || !current) return null;

  const targetTrack = current.project.active_stems.find((s) => s.id === targetId);
  if (!targetTrack) return null;

  const activeRange: [number, number] | null = selection
    ? [selection.startSec, selection.endSec]
    : loopRange;

  const selectPreset = (p: RescuePreset) => {
    setPresetId(p.id);
    const hiBound = targetId === "bass" ? 480 : 6000;
    const loBound = targetId === "bass" ? 110 : 200;
    setMaxFreqHz(Math.round(Math.max(loBound, Math.min(hiBound, baseMaxHz * p.freqFactor))));
    setStrength(p.strength);
    setIncludeHarmonics(p.harmonics);
  };

  const toggleDonor = (stemId: string) => {
    if (selectedDonors.includes(stemId)) {
      setRescueSelectedDonors(selectedDonors.filter((d) => d !== stemId));
    } else {
      setRescueSelectedDonors([...selectedDonors, stemId]);
    }
  };

  const handleRunRescue = () => {
    if (selectedDonors.length === 0) return;
    applyRescue({
      donorStems: selectedDonors,
      scope,
      startSec: scope === "range" && activeRange ? activeRange[0] : null,
      endSec: scope === "range" && activeRange ? activeRange[1] : null,
      minFreqHz,
      maxFreqHz,
      strength,
      includeHarmonics,
    });
  };

  const rescuesForTarget = (current.project.rescues || []).filter((r) => r.target_stem === targetId);

  return (
    <section className="finetune-drawer rescue-drawer">
      <div className="drawer-head">
        <div className="drawer-title-stack">
          <div className="drawer-title">
            <LifeBuoy size={16} />
            <span>
              Guided Stem Rescue — Recover Missing{" "}
              <strong style={{ color: targetTrack.color }}>{targetTrack.label}</strong> Parts
            </span>
          </div>

          {scan && scan.dropout_ranges.length > 0 ? (
            <div className="affected-stems-strip">
              <span className="affected-label">
                Detected {scan.dropout_ranges.length} quiet/missing section(s) on {targetTrack.label} (click to loop):
              </span>
              {scan.dropout_ranges.slice(0, 6).map((dr, idx) => (
                <button
                  key={idx}
                  className="dropout-pill"
                  onClick={() => {
                    setLoopRange([dr.start_sec, dr.end_sec]);
                    seek(dr.start_sec);
                  }}
                  title="Loop and jump to this dropout section"
                >
                  <Repeat size={10} />
                  <span>
                    {formatTime(dr.start_sec)} – {formatTime(dr.end_sec)}
                  </span>
                </button>
              ))}
            </div>
          ) : (
            <div className="small-note">
              {scan
                ? "No discrete dropouts found — use Whole Song or Loop/Selection range to pull bleed into this stem."
                : "Scanning stem frequency profile and dropout gaps..."}
            </div>
          )}
        </div>

        <button className="btn btn-icon btn-sm" onClick={closeRescueDrawer}>
          <X size={15} />
        </button>
      </div>

      <div className="drawer-grid">
        {/* LEFT CARD: DONOR STEM PICKER */}
        <div className="drawer-card">
          <div className="card-head">
            <ArrowDownToLine size={14} />
            <strong>1. Pull Missing {targetTrack.label} From (Donor Stems)</strong>
          </div>
          <p className="card-desc">
            Select the stem(s) where the missing {targetTrack.label.toLowerCase()} notes landed. Tip: leave{" "}
            <strong>Drums</strong> unchecked to avoid pulling kick/snare noises into {targetTrack.label}.
          </p>

          <div className="donor-list">
            {(scan?.donors || []).map((d) => {
              const checked = selectedDonors.includes(d.stem_id);
              return (
                <label key={d.stem_id} className={`donor-row ${checked ? "checked" : ""}`}>
                  <input
                    type="checkbox"
                    checked={checked}
                    onChange={() => toggleDonor(d.stem_id)}
                  />
                  <span className="stem-dot" style={{ backgroundColor: d.color }} />
                  <span className="donor-name">{d.label}</span>
                  {d.recommended && <span className="donor-rec-badge">Detected Match</span>}
                  <span className="donor-score">{Math.round(d.match_score * 100)}%</span>
                </label>
              );
            })}
          </div>
        </div>

        {/* RIGHT CARD: WHERE & HOW TO EXTRACT */}
        <div className="drawer-card">
          <div className="card-head">
            <Sparkles size={14} />
            <strong>2. Where &amp; How to Extract</strong>
          </div>

          <div style={{ marginBottom: 10 }}>
            <label className="field-block" style={{ marginBottom: 8 }}>
              <span>Where to Recover</span>
              <select
                className="rescue-select"
                value={scope}
                onChange={(e) => setScope(e.target.value as RescueScope)}
              >
                <option value="dropouts">Auto-Detect Quiet / Missing Sections (Recommended)</option>
                <option value="whole_song">Entire Song (Start to Finish)</option>
                <option value="range" disabled={!activeRange}>
                  {activeRange
                    ? `Active Loop / Selection (${formatTime(activeRange[0])}–${formatTime(activeRange[1])})`
                    : "Active Loop / Selection (drag a range first)"}
                </option>
              </select>
            </label>

            <div className="quick-preset-grid">
              {RESCUE_PRESETS.map((p) => (
                <button
                  key={p.id}
                  type="button"
                  className={`quick-preset-btn ${presetId === p.id ? "active" : ""}`}
                  onClick={() => selectPreset(p)}
                >
                  <strong>{p.label}</strong>
                  <span>{p.desc}</span>
                </button>
              ))}
            </div>
          </div>

          {uiMode === "advanced" && (
            <div className="wiener-sliders" style={{ marginTop: 8 }}>
              <label>
                <span>
                  Upper Frequency Ceiling: <strong>{Math.round(maxFreqHz)} Hz</strong>
                </span>
                <input
                  type="range"
                  min={targetId === "bass" ? 110 : 200}
                  max={targetId === "bass" ? 480 : 6000}
                  step={targetId === "bass" ? 5 : 50}
                  value={maxFreqHz}
                  onChange={(e) => {
                    setPresetId("custom");
                    setMaxFreqHz(parseFloat(e.target.value));
                  }}
                />
              </label>

              <label>
                <span>
                  Extraction Strength: <strong>{Math.round(strength * 100)}%</strong>
                </span>
                <input
                  type="range"
                  min={0.25}
                  max={1.0}
                  step={0.05}
                  value={strength}
                  onChange={(e) => {
                    setPresetId("custom");
                    setStrength(parseFloat(e.target.value));
                  }}
                />
              </label>
            </div>
          )}

          <div className="drawer-actions">
            {uiMode === "advanced" ? (
              <label
                className="checkbox-inline"
                title="Tracks the fundamental pitch f0 and pulls narrow 2f0 & 3f0 harmonics along with it"
              >
                <input
                  type="checkbox"
                  checked={includeHarmonics}
                  onChange={(e) => {
                    setPresetId("custom");
                    setIncludeHarmonics(e.target.checked);
                  }}
                />
                <span>Track 2nd &amp; 3rd Harmonics (2f₀ / 3f₀)</span>
              </label>
            ) : (
              <span className="small-note">Switch to Advanced (top-right) for Hz &amp; strength sliders.</span>
            )}

            <button
              className="btn btn-primary btn-sm"
              disabled={selectedDonors.length === 0}
              onClick={handleRunRescue}
            >
              Recover into {targetTrack.label}
            </button>
          </div>

          {rescuesForTarget.length > 0 && (
            <div className="active-rescues-box">
              <span className="patches-title">Applied Rescues on {targetTrack.label}:</span>
              {rescuesForTarget.map((r) => (
                <span key={r.id} className="patch-chip">
                  <span>{r.label}</span>
                  <button onClick={() => removeRescue(r.id)} title="Remove this rescue">
                    <Trash2 size={11} />
                  </button>
                </span>
              ))}
            </div>
          )}
        </div>
      </div>
    </section>
  );
}
