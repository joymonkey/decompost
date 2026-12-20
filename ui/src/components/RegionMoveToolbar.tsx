import { ArrowRightLeft, Plus, Scissors, Sparkles, Trash2, X } from "lucide-react";
import { useEffect, useState } from "react";
import { useStudioStore } from "../store/useStudioStore";
import { FreqBand } from "../types";
import { formatTime, parseTimeInput } from "./TransportBar";

export function RegionMoveToolbar() {
  const meta = useStudioStore((s) => s.meta);
  const current = useStudioStore((s) => s.current);
  const uiMode = useStudioStore((s) => s.uiMode);
  const selection = useStudioStore((s) => s.selection);
  const setSelection = useStudioStore((s) => s.setSelection);
  const applyRegionMove = useStudioStore((s) => s.applyRegionMove);
  const carveSelectionToNewStem = useStudioStore((s) => s.carveSelectionToNewStem);
  const extractInstrumentByQuery = useStudioStore((s) => s.extractInstrumentByQuery);
  const removePatch = useStudioStore((s) => s.removePatch);
  const removeRescue = useStudioStore((s) => s.removeRescue);
  const removeBleedExtract = useStudioStore((s) => s.removeBleedExtract);
  const removeDereverb = useStudioStore((s) => s.removeDereverb);

  const stems = current?.project.active_stems || [];
  const patches = current?.project.patches || [];
  const rescues = current?.project.rescues || [];
  const bleedExtracts = current?.project.bleed_extracts || [];
  const dereverbs = current?.project.dereverbs || [];
  const presets = meta?.custom_stem_presets || [
    { id: "organ", label: "Organ", role: "keys.organ", color: "#06b6d4" },
    { id: "flute", label: "Flute / Woodwind", role: "winds.flute", color: "#2dd4bf" },
    { id: "brass", label: "Brass / Horns", role: "winds.brass", color: "#f59e0b" },
    { id: "synth_fx", label: "Synth / Sound FX", role: "fx", color: "#ec4899" },
    { id: "custom", label: "Custom Stem", role: "custom", color: "#94a3b8" },
  ];

  const otherStems = stems.filter((s) => s.id !== selection?.stemId);
  const [targetStem, setTargetStem] = useState<string>("");
  const [band, setBand] = useState<FreqBand>("full");
  const [newPresetId, setNewPresetId] = useState<string>("organ");
  const [newLabel, setNewLabel] = useState<string>("Organ");
  const [startDraft, setStartDraft] = useState<string>("");
  const [endDraft, setEndDraft] = useState<string>("");

  useEffect(() => {
    if (selection) {
      setStartDraft(formatTime(selection.startSec));
      setEndDraft(formatTime(selection.endSec));
    }
  }, [selection?.startSec, selection?.endSec, selection?.stemId]);

  const commitTimes = (nextStartStr: string, nextEndStr: string) => {
    if (!selection || !current) return;
    const dur = current.project.duration_sec;
    let s = parseTimeInput(nextStartStr);
    let e = parseTimeInput(nextEndStr);
    if (s === null || e === null) {
      setStartDraft(formatTime(selection.startSec));
      setEndDraft(formatTime(selection.endSec));
      return;
    }
    s = Math.max(0, Math.min(dur, s));
    e = Math.max(0, Math.min(dur, e));
    if (s > e) {
      const tmp = s;
      s = e;
      e = tmp;
    }
    if (e - s < 0.05) {
      e = Math.min(dur, s + 0.05);
    }
    setSelection({ stemId: selection.stemId, startSec: s, endSec: e });
    setStartDraft(formatTime(s));
    setEndDraft(formatTime(e));
  };

  const handleTimeKey = (
    e: React.KeyboardEvent<HTMLInputElement>,
    which: "start" | "end"
  ) => {
    if (!selection || !current) return;
    if (e.key === "Enter") {
      commitTimes(startDraft, endDraft);
      e.currentTarget.blur();
    } else if (e.key === "Escape") {
      setStartDraft(formatTime(selection.startSec));
      setEndDraft(formatTime(selection.endSec));
      e.currentTarget.blur();
    } else if (e.key === "ArrowUp" || e.key === "ArrowDown") {
      e.preventDefault();
      const delta = (e.key === "ArrowUp" ? 1 : -1) * (e.shiftKey ? 0.5 : 0.1);
      const nextS = which === "start" ? Math.max(0, selection.startSec + delta) : selection.startSec;
      const nextE = which === "end" ? Math.max(0, selection.endSec + delta) : selection.endSec;
      commitTimes(formatTime(nextS), formatTime(nextE));
    }
  };

  useEffect(() => {
    if (
      targetStem !== "__new__" &&
      otherStems.length > 0 &&
      !otherStems.some((s) => s.id === targetStem)
    ) {
      setTargetStem(otherStems[0].id);
    }
  }, [selection?.stemId, stems.length]);

  const totalRepairs = patches.length + rescues.length + bleedExtracts.length + dereverbs.length;
  if (!selection && totalRepairs === 0) return null;

  const labelOf = (sid: string) =>
    current?.project.stem_labels?.[sid] ||
    current?.project.custom_stems?.[sid]?.label ||
    stems.find((s) => s.id === sid)?.label ||
    meta?.stem_meta[sid]?.label ||
    sid;

  const fromLabel = selection ? labelOf(selection.stemId) : "";
  const isNewStem = targetStem === "__new__";
  const selectedPreset = presets.find((p) => p.id === newPresetId) || presets[0];

  const handleTransfer = () => {
    const chosenBand = uiMode === "advanced" ? band : "full";
    if (isNewStem) {
      carveSelectionToNewStem({
        label: newLabel.trim() || selectedPreset.label,
        role: selectedPreset.role,
        color: selectedPreset.color,
        band: chosenBand,
      });
    } else if (targetStem) {
      applyRegionMove(targetStem, chosenBand);
    }
  };

  return (
    <div className="region-toolbar">
      {selection && (
        <div className="region-action-row">
          <div className="region-badge">
            <Scissors size={14} />
            <span>Selected</span>
            <input
              type="text"
              className="time-edit-input"
              aria-label="Selection start time"
              title="Start time (M:SS.s or seconds — Arrow keys nudge ±0.1s, Shift+Arrow ±0.5s)"
              value={startDraft}
              onChange={(e) => setStartDraft(e.target.value)}
              onBlur={() => commitTimes(startDraft, endDraft)}
              onKeyDown={(e) => handleTimeKey(e, "start")}
            />
            <span>–</span>
            <input
              type="text"
              className="time-edit-input"
              aria-label="Selection end time"
              title="End time (M:SS.s or seconds — Arrow keys nudge ±0.1s, Shift+Arrow ±0.5s)"
              value={endDraft}
              onChange={(e) => setEndDraft(e.target.value)}
              onBlur={() => commitTimes(startDraft, endDraft)}
              onKeyDown={(e) => handleTimeKey(e, "end")}
            />
            <span>
              on <strong>{fromLabel}</strong>
            </span>
          </div>

          <div className="region-controls">
            <ArrowRightLeft size={14} />
            <span>Move audio slice to:</span>
            <select value={targetStem} onChange={(e) => setTargetStem(e.target.value)}>
              {otherStems.map((s) => (
                <option key={s.id} value={s.id}>
                  {s.label}
                </option>
              ))}
              <option value="__new__">+ New Stem Lane…</option>
            </select>

            {isNewStem && (
              <>
                <select
                  value={newPresetId}
                  onChange={(e) => {
                    const pid = e.target.value;
                    setNewPresetId(pid);
                    const p = presets.find((x) => x.id === pid);
                    if (p) setNewLabel(p.label);
                  }}
                  title="Preset instrument type and color"
                >
                  {presets.map((p) => (
                    <option key={p.id} value={p.id}>
                      {p.label}
                    </option>
                  ))}
                </select>
                <input
                  type="text"
                  value={newLabel}
                  onChange={(e) => setNewLabel(e.target.value)}
                  placeholder="New lane name"
                  style={{
                    width: 140,
                    background: "#0f172a",
                    color: "#e2e8f0",
                    border: "1px solid #334155",
                    borderRadius: 6,
                    padding: "4px 8px",
                    fontSize: 12,
                  }}
                />
              </>
            )}

            {uiMode === "advanced" && (
              <>
                <span>Frequency Band:</span>
                <select value={band} onChange={(e) => setBand(e.target.value as FreqBand)}>
                  <option value="full">Full Range (20 Hz – 22 kHz)</option>
                  <option value="lows">Lows Only (&lt; 250 Hz — bass/kick bleed)</option>
                  <option value="mids">Mids Only (250 Hz – 4 kHz — guitar/keys/vox)</option>
                  <option value="highs">Highs Only (&gt; 4 kHz — cymbals/sibilance)</option>
                </select>
              </>
            )}

            {isNewStem ? (
              <>
                <button
                  className="btn btn-sm"
                  disabled={!newLabel.trim()}
                  onClick={handleTransfer}
                  title="Move only the highlighted time slice into the new lane (instant, no AI)"
                >
                  <Plus size={13} />
                  <span>Carve Slice Only</span>
                </button>
                <button
                  className="btn btn-primary btn-sm"
                  disabled={!newLabel.trim()}
                  onClick={() =>
                    extractInstrumentByQuery({
                      label: newLabel.trim() || selectedPreset.label,
                      role: selectedPreset.role,
                      color: selectedPreset.color,
                    })
                  }
                  title="Use the highlighted slice as an audio example for Banquet AI to extract that instrument across the whole stem"
                >
                  <Sparkles size={13} />
                  <span>Extract Across Song (AI)</span>
                </button>
              </>
            ) : (
              <button
                className="btn btn-primary btn-sm"
                disabled={!targetStem}
                onClick={handleTransfer}
              >
                <span>Transfer Region</span>
              </button>
            )}
            <button className="btn btn-icon btn-sm" onClick={() => setSelection(null)} title="Clear selection">
              <X size={14} />
            </button>
          </div>
        </div>
      )}

      {totalRepairs > 0 && (
        <div className="patches-list">
          <span className="patches-title">Active Stem Repairs ({totalRepairs}):</span>
          {patches.map((p) => (
            <span key={p.id} className="patch-chip">
              <span>
                Slice {formatTime(p.start_sec)}–{formatTime(p.end_sec)}: {labelOf(p.from_stem)} → {labelOf(p.to_stem)}
                {p.band !== "full" ? ` [${p.band}]` : ""}
              </span>
              <button onClick={() => removePatch(p.id)} title="Remove this region patch">
                <Trash2 size={11} />
              </button>
            </span>
          ))}
          {rescues.map((r) => (
            <span key={r.id} className="patch-chip rescue-chip">
              <span>Rescue: {r.label}</span>
              <button onClick={() => removeRescue(r.id)} title="Remove this stem rescue">
                <Trash2 size={11} />
              </button>
            </span>
          ))}
          {bleedExtracts.map((b) => (
            <span key={b.id} className="patch-chip bleed-chip">
              <span>Clean: {b.label}</span>
              <button onClick={() => removeBleedExtract(b.id)} title="Remove this bleed cleanup">
                <Trash2 size={11} />
              </button>
            </span>
          ))}
          {dereverbs.map((d) => (
            <span key={d.id} className="patch-chip">
              <span>{d.label}</span>
              <button onClick={() => removeDereverb(d.id)} title="Remove this de-reverb / de-echo">
                <Trash2 size={11} />
              </button>
            </span>
          ))}
        </div>
      )}
    </div>
  );
}
