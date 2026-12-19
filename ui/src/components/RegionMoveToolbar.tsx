import { ArrowRightLeft, Scissors, Trash2, X } from "lucide-react";
import { useEffect, useState } from "react";
import { useStudioStore } from "../store/useStudioStore";
import { FreqBand } from "../types";
import { formatTime } from "./TransportBar";

export function RegionMoveToolbar() {
  const current = useStudioStore((s) => s.current);
  const uiMode = useStudioStore((s) => s.uiMode);
  const selection = useStudioStore((s) => s.selection);
  const setSelection = useStudioStore((s) => s.setSelection);
  const setLoopRange = useStudioStore((s) => s.setLoopRange);
  const applyRegionMove = useStudioStore((s) => s.applyRegionMove);
  const removePatch = useStudioStore((s) => s.removePatch);
  const removeRescue = useStudioStore((s) => s.removeRescue);
  const removeBleedExtract = useStudioStore((s) => s.removeBleedExtract);

  const stems = current?.project.active_stems || [];
  const patches = current?.project.patches || [];
  const rescues = current?.project.rescues || [];
  const bleedExtracts = current?.project.bleed_extracts || [];

  const otherStems = stems.filter((s) => s.id !== selection?.stemId);
  const [targetStem, setTargetStem] = useState<string>("");
  const [band, setBand] = useState<FreqBand>("full");

  useEffect(() => {
    if (otherStems.length > 0 && !otherStems.some((s) => s.id === targetStem)) {
      setTargetStem(otherStems[0].id);
    }
  }, [selection?.stemId, stems.length]);

  if (!selection && patches.length === 0 && rescues.length === 0 && bleedExtracts.length === 0) return null;

  const fromLabel = stems.find((s) => s.id === selection?.stemId)?.label || selection?.stemId;

  return (
    <div className="region-toolbar">
      {selection && (
        <div className="region-action-row">
          <div className="region-badge">
            <Scissors size={14} />
            <span>
              Selected <strong>{formatTime(selection.startSec)} – {formatTime(selection.endSec)}</strong> on{" "}
              <strong>{fromLabel}</strong>
            </span>
          </div>

          <button
            className="btn btn-sm"
            onClick={() => setLoopRange([selection.startSec, selection.endSec])}
            title="Set practice loop to this selection to audition before moving"
          >
            Loop Selection
          </button>

          <div className="region-controls">
            <ArrowRightLeft size={14} />
            <span>Move audio slice to:</span>
            <select value={targetStem} onChange={(e) => setTargetStem(e.target.value)}>
              {otherStems.map((s) => (
                <option key={s.id} value={s.id}>
                  {s.label}
                </option>
              ))}
            </select>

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

            <button
              className="btn btn-primary btn-sm"
              disabled={!targetStem}
              onClick={() => applyRegionMove(targetStem, uiMode === "advanced" ? band : "full")}
            >
              Transfer Region
            </button>
            <button className="btn btn-icon btn-sm" onClick={() => setSelection(null)} title="Clear selection">
              <X size={14} />
            </button>
          </div>
        </div>
      )}

      {(patches.length > 0 || rescues.length > 0 || bleedExtracts.length > 0) && (
        <div className="patches-list">
          <span className="patches-title">
            Active Stem Repairs ({patches.length + rescues.length + bleedExtracts.length}):
          </span>
          {patches.map((p) => (
            <span key={p.id} className="patch-chip">
              <span>
                Slice {formatTime(p.start_sec)}–{formatTime(p.end_sec)}: {p.from_stem} → {p.to_stem}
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
        </div>
      )}
    </div>
  );
}
