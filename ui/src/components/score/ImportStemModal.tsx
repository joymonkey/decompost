import { Check, Music, X } from "lucide-react";
import { useEffect, useState } from "react";
import { useStudioStore } from "../../store/useStudioStore";
import { ChordDetail, DrumKitMode, DrumSensitivity, ScoreFormat, TabMode } from "../../types";

export function ImportStemModal() {
  const open = useStudioStore((s) => s.scoreImportOpen);
  const setOpen = useStudioStore((s) => s.setScoreImportOpen);
  const ws = useStudioStore((s) => s.scoreWorkspace);
  const createScoreSheet = useStudioStore((s) => s.createScoreSheet);

  const stems = ws?.stem_options || [];
  const [stemId, setStemId] = useState<string>("");
  const [format, setFormat] = useState<ScoreFormat>("chords");
  const [chordDetail, setChordDetail] = useState<ChordDetail>("standard");
  const [tuning, setTuning] = useState<string>("guitar_std");
  const [tabMode, setTabMode] = useState<TabMode>("poly");
  const [drumSensitivity, setDrumSensitivity] = useState<DrumSensitivity>("standard");
  const [drumKitMode, setDrumKitMode] = useState<DrumKitMode>("full");
  const [error, setError] = useState<string>("");
  const [submitting, setSubmitting] = useState(false);

  useEffect(() => {
    if (!open || stems.length === 0) return;
    const preferred = stems.find((s) => s.role === "guitar")
      || stems.find((s) => s.role === "accompaniment.full")
      || stems.find((s) => s.role === "keys")
      || stems.find((s) => s.role === "bass")
      || stems[0];
    setStemId(preferred.id);
    setFormat(preferred.default_format);
    setTuning(preferred.default_tuning);
    setTabMode(preferred.default_tab_mode);
    setChordDetail("standard");
    setDrumSensitivity("standard");
    setDrumKitMode("full");
    setError("");
  }, [open, stems.length]);

  if (!open || !ws) return null;

  const handleSelectStem = (id: string) => {
    setStemId(id);
    const opt = stems.find((s) => s.id === id);
    if (opt) {
      setFormat(opt.default_format);
      setTuning(opt.default_tuning);
      setTabMode(opt.default_tab_mode);
    }
  };

  const handleSubmit = async () => {
    if (!stemId) return;
    setError("");
    setSubmitting(true);
    try {
      await createScoreSheet({
        stem_id: stemId,
        format,
        chord_detail: chordDetail,
        tuning,
        tab_mode: tabMode,
        drum_sensitivity: drumSensitivity,
        drum_kit_mode: drumKitMode,
      });
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setSubmitting(false);
    }
  };

  const selectedStem = stems.find((s) => s.id === stemId);

  return (
    <div className="modal-backdrop" onClick={() => !submitting && setOpen(false)}>
      <div className="modal-card score-import-modal" onClick={(e) => e.stopPropagation()}>
        <div className="modal-head">
          <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
            <Music size={18} />
            <h3>Import Finalized Stem to Score</h3>
          </div>
          <button className="btn btn-icon" onClick={() => setOpen(false)} disabled={submitting}>
            <X size={16} />
          </button>
        </div>

        <div className="modal-body score-import-body">
          <div className="score-step-label">1. Choose a Finalized Stem</div>
          <div className="score-stem-grid">
            {stems.map((s) => {
              const active = s.id === stemId;
              return (
                <button
                  key={s.id}
                  type="button"
                  className={`score-stem-card ${active ? "active" : ""}`}
                  onClick={() => handleSelectStem(s.id)}
                >
                  <div className="score-stem-card-top">
                    <span className="stem-dot" style={{ background: s.color }} />
                    <strong>{s.label}</strong>
                    <span className="score-rms">{s.rms_db.toFixed(1)} dB</span>
                    {active && <Check size={14} className="score-check" />}
                  </div>
                  <div className="score-stem-hint">{s.hint}</div>
                </button>
              );
            })}
          </div>

          <div className="score-step-label" style={{ marginTop: 16 }}>
            2. Choose Notation Format
          </div>
          <div className="score-format-grid">
            {ws.formats.map((f) => {
              const isPlanned = f.status === "planned";
              const isSelected = !isPlanned && f.id === format;
              const isRecommended = selectedStem?.recommended_formats.includes(f.id);
              return (
                <button
                  key={f.id}
                  type="button"
                  disabled={isPlanned}
                  className={`score-format-card ${isSelected ? "active" : ""} ${isPlanned ? "planned" : ""}`}
                  onClick={() => !isPlanned && setFormat(f.id as ScoreFormat)}
                >
                  <div className="score-format-top">
                    <strong>{f.label}</strong>
                    {isPlanned ? (
                      <span className="mod-soon">Coming Soon</span>
                    ) : isRecommended ? (
                      <span className="score-rec-badge">Recommended</span>
                    ) : null}
                  </div>
                  <div className="score-format-desc">{f.description}</div>
                </button>
              );
            })}
          </div>

          <div className="score-options-row">
            {format === "chords" ? (
              <label className="score-field">
                <span>Chord Detail</span>
                <select
                  value={chordDetail}
                  onChange={(e) => setChordDetail(e.target.value as ChordDetail)}
                >
                  {ws.chord_details.map((d) => (
                    <option key={d.id} value={d.id}>{d.label}</option>
                  ))}
                </select>
              </label>
            ) : format === "drums" ? (
              <>
                <label className="score-field">
                  <span>Hit Sensitivity</span>
                  <select
                    value={drumSensitivity}
                    onChange={(e) => setDrumSensitivity(e.target.value as DrumSensitivity)}
                  >
                    {(ws.drum_sensitivities || [
                      { id: "tight", label: "Tight (Core Groove Only)" },
                      { id: "standard", label: "Standard (Balanced Kit)" },
                      { id: "detailed", label: "Detailed (Includes Ghost Notes)" },
                    ]).map((d) => (
                      <option key={d.id} value={d.id}>{d.label}</option>
                    ))}
                  </select>
                </label>
                <label className="score-field">
                  <span>Kit Layout</span>
                  <select
                    value={drumKitMode}
                    onChange={(e) => setDrumKitMode(e.target.value as DrumKitMode)}
                  >
                    {(ws.drum_kit_modes || [
                      { id: "full", label: "Full Kit (Cymbals + Toms)" },
                      { id: "core", label: "Core 4-Piece (Crash/HH/Snare/Kick)" },
                    ]).map((m) => (
                      <option key={m.id} value={m.id}>{m.label}</option>
                    ))}
                  </select>
                </label>
              </>
            ) : (
              <>
                <label className="score-field">
                  <span>Tuning</span>
                  <select value={tuning} onChange={(e) => setTuning(e.target.value)}>
                    {ws.tunings.map((t) => (
                      <option key={t.id} value={t.id}>{t.label}</option>
                    ))}
                  </select>
                </label>
                <label className="score-field">
                  <span>Transcription Mode</span>
                  <select value={tabMode} onChange={(e) => setTabMode(e.target.value as TabMode)}>
                    {ws.tab_modes.map((m) => (
                      <option key={m.id} value={m.id}>{m.label}</option>
                    ))}
                  </select>
                </label>
              </>
            )}
          </div>

          {error && <div className="score-error">{error}</div>}
        </div>

        <div className="modal-foot">
          <button className="btn btn-ghost" onClick={() => setOpen(false)} disabled={submitting}>
            Cancel
          </button>
          <button
            className="btn btn-primary"
            onClick={handleSubmit}
            disabled={submitting || !stemId}
          >
            {submitting ? "Starting..." : "Convert Stem"}
          </button>
        </div>
      </div>
    </div>
  );
}
