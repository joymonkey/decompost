import { Activity, AlertTriangle, ChevronDown, ChevronRight, Gauge, GitBranch, Info, Lightbulb, ShieldAlert, Sparkles, Waves, X } from "lucide-react";
import { useEffect, useState } from "react";
import { useStudioStore } from "../store/useStudioStore";
import { BleedType, SubsplitCandidate } from "../types";

const FAMILY_COLORS: Record<string, string> = {
  brass: "#f59e0b",
  woodwind: "#2dd4bf",
  keys: "#06b6d4",
  synth: "#818cf8",
  guitar: "#fb923c",
  strings: "#c084fc",
  vocals: "#f472b6",
  drums: "#ef4444",
  bass: "#22c55e",
};

function fmtClock(sec: number): string {
  const s = Math.max(0, Math.round(sec));
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
}

const STEM_TO_PASS: Record<string, string> = {
  accompaniment: "accomp_6s",
  vocals: "vocals_kara",
  other: "other_2s",
};

export function StemInspectModal() {
  const result = useStudioStore((s) => s.inspectResult);
  const current = useStudioStore((s) => s.current);
  const meta = useStudioStore((s) => s.meta);
  const uiMode = useStudioStore((s) => s.uiMode);
  const closeInspectModal = useStudioStore((s) => s.closeInspectModal);
  const applyInspectActions = useStudioStore((s) => s.applyInspectActions);
  const applyDereverb = useStudioStore((s) => s.applyDereverb);

  // Regular stem inspect state
  const [doSubsplit, setDoSubsplit] = useState(true);
  const [checkedStems, setCheckedStems] = useState<string[]>([]);
  const [checkedBleeds, setCheckedBleeds] = useState<BleedType[]>([]);
  const [bleedDest, setBleedDest] = useState<Record<string, string>>({});
  const [bleedStrength, setBleedStrength] = useState(0.85);
  const [selectedModelId, setSelectedModelId] = useState<string>("");

  // De-Reverb / De-Echo state
  const [dereverbModelId, setDereverbModelId] = useState<string>("");
  const [dereverbDest, setDereverbDest] = useState<string>("__remove__");
  const [dereverbStrength, setDereverbStrength] = useState<number>(0.85);

  // Full Mix 3-level expandable instrument tree state (always starts cleanly collapsed at 4 core stems)
  const [expandVocals, setExpandVocals] = useState(false);
  const [expandAccomp, setExpandAccomp] = useState(false);
  const [expandOther, setExpandOther] = useState(false);
  const [highPrecision, setHighPrecision] = useState(false);
  const [fullMixVocalsModel, setFullMixVocalsModel] = useState<string>("UVR_MDXNET_KARA_2.onnx");
  const [fullMixAccompModel, setFullMixAccompModel] = useState<string>("htdemucs_6s");
  const [fullMixOtherModel, setFullMixOtherModel] = useState<string>("hpss_lead_pad");
  const [leafChecked, setLeafChecked] = useState<Record<string, boolean>>({});

  useEffect(() => {
    if (!result) return;
    setDoSubsplit(result.can_subsplit);
    const passId = STEM_TO_PASS[result.stem_id];
    const passModels = passId ? meta?.pass_models[passId] || [] : [];
    const defaultModel =
      (result.recommended_model_id && passModels.some((m) => m.id === result.recommended_model_id)
        ? result.recommended_model_id
        : passModels[0]?.id) || "";
    setSelectedModelId(defaultModel);

    if (result.stem_id === "other" && defaultModel === "17_HP-Wind_Inst-UVR.pth") {
      setCheckedStems(["other_winds", "other_pads"]);
    } else {
      setCheckedStems(
        result.subsplit_targets.filter((t) => t.default_checked).map((t) => t.id)
      );
    }
    setCheckedBleeds([]);
    const destMap: Record<string, string> = {};
    for (const b of result.mixed_in_bleed) {
      destMap[b.bleed_type] = b.default_destination || "__remove__";
    }
    setBleedDest(destMap);

    const drModels = meta?.dereverb_models || [];
    setDereverbModelId(drModels[0]?.id || "");
    setDereverbDest("__remove__");
    setDereverbStrength(0.85);

    // Reset Full Mix tree to collapsed 4-stem default with smart recommended models
    setExpandVocals(false);
    setExpandAccomp(false);
    setExpandOther(false);
    setHighPrecision(false);
    const recModels = result.recommended_pass_models || {};
    setFullMixVocalsModel(recModels.vocals_kara || "UVR_MDXNET_KARA_2.onnx");
    setFullMixAccompModel(recModels.accomp_6s || "htdemucs_6s");
    setFullMixOtherModel(
      recModels.other_2s ||
        (result.summary.sustained_pct >= 65 && result.summary.stereo_width_pct < 25
          ? "17_HP-Wind_Inst-UVR.pth"
          : "hpss_lead_pad")
    );
    setLeafChecked({
      vocals: true,
      lead_vocals: true,
      backing_vocals: true,
      drums: true,
      bass: true,
      accompaniment: true,
      guitar: true,
      piano: true,
      other: true,
      other_winds: true,
      other_synths: true,
      other_pads: true,
    });
  }, [result, meta]);

  if (!result || !current) return null;

  const isFullMix = result.stem_id === "full_mix";
  const subPassId = STEM_TO_PASS[result.stem_id];
  const subPassModels = subPassId ? meta?.pass_models[subPassId] || [] : [];
  const dereverbModels = meta?.dereverb_models || [];
  const otherActiveStems = current.project.active_stems.filter((s) => s.id !== result.stem_id);
  const suggested = new Set(result.suggested_expansions || []);
  const treeChildren = result.tree_children || {};

  // Preview targets dynamically reflect neural Wind/Brass extractor vs DSP Synth/Pads split on `other`
  const effectiveSubsplitTargets: SubsplitCandidate[] =
    result.stem_id === "other" && selectedModelId === "17_HP-Wind_Inst-UVR.pth"
      ? [
          {
            id: "other_winds",
            label: "Winds / Brass / Flute",
            color: "#f59e0b",
            score: 0.7,
            confidence: "strong",
            default_checked: true,
            note: "Isolated flute, horns, sax, trumpet & wind instruments",
          },
          {
            id: "other_pads",
            label: "Strings / Pads / FX",
            color: "#818cf8",
            score: 0.7,
            confidence: "strong",
            default_checked: true,
            note: "Remaining synths, strings, pads & atmospheric FX",
          },
        ]
      : result.subsplit_targets;

  const handleModelChange = (nextModelId: string) => {
    setSelectedModelId(nextModelId);
    if (result.stem_id === "other") {
      setCheckedStems(
        nextModelId === "17_HP-Wind_Inst-UVR.pth"
          ? ["other_winds", "other_pads"]
          : result.subsplit_targets.filter((t) => t.default_checked).map((t) => t.id)
      );
    }
  };

  const fullMixOtherChildren =
    fullMixOtherModel === "17_HP-Wind_Inst-UVR.pth"
      ? [
          {
            id: "other_winds",
            label: "Winds / Brass / Flute",
            color: "#f59e0b",
            note: "Isolated flute, horns, sax, trumpet & wind instruments",
          },
          {
            id: "other_pads",
            label: "Strings / Pads / FX",
            color: "#818cf8",
            note: "Remaining synths, strings, pads & atmospheric FX",
          },
        ]
      : treeChildren.other || [];

  // Compute active leaf stems for Full Mix based on current expansion toggles
  const fullMixLeafIds: string[] = [];
  if (isFullMix) {
    fullMixLeafIds.push(...(expandVocals ? ["lead_vocals", "backing_vocals"] : ["vocals"]));
    fullMixLeafIds.push("drums", "bass");
    if (expandAccomp) {
      fullMixLeafIds.push("guitar", "piano");
      fullMixLeafIds.push(...(expandOther ? fullMixOtherChildren.map((g) => g.id) : ["other"]));
    } else {
      fullMixLeafIds.push("accompaniment");
    }
  }
  const selectedFullMixLeaves = fullMixLeafIds.filter((id) => leafChecked[id] !== false);

  const toggleLeaf = (id: string) => {
    const isCurrentlyOn = leafChecked[id] !== false;
    if (isCurrentlyOn && selectedFullMixLeaves.length <= 1) return;
    setLeafChecked({ ...leafChecked, [id]: !isCurrentlyOn });
  };

  const toggleKeep = (id: string) => {
    if (checkedStems.includes(id)) {
      if (checkedStems.length <= 1) return;
      setCheckedStems(checkedStems.filter((x) => x !== id));
    } else {
      setCheckedStems([...checkedStems, id]);
    }
  };

  const toggleBleed = (bt: BleedType) => {
    if (checkedBleeds.includes(bt)) {
      setCheckedBleeds(checkedBleeds.filter((x) => x !== bt));
    } else {
      setCheckedBleeds([...checkedBleeds, bt]);
    }
  };

  const willSubsplit = isFullMix
    ? selectedFullMixLeaves.length > 0
    : result.can_subsplit && doSubsplit && checkedStems.length > 0;
  const hasActions = willSubsplit || checkedBleeds.length > 0;

  const submitLabel = isFullMix
    ? `Split into ${selectedFullMixLeaves.length} Stem${selectedFullMixLeaves.length === 1 ? "" : "s"}`
    : willSubsplit && checkedBleeds.length > 0
    ? `Clean Bleed & Sub-Split ${result.label}`
    : willSubsplit
    ? `Confirm & Sub-Split ${result.label}`
    : `Apply Bleed Cleanup (${checkedBleeds.length})`;

  const handleSubmit = () => {
    if (!hasActions) return;
    if (isFullMix) {
      const expandPasses: string[] = [];
      const passModels: Record<string, string> = {};
      if (expandVocals) {
        expandPasses.push("vocals_kara");
        if (fullMixVocalsModel) passModels["vocals_kara"] = fullMixVocalsModel;
      }
      if (expandAccomp) {
        expandPasses.push("accomp_6s");
        if (fullMixAccompModel) passModels["accomp_6s"] = fullMixAccompModel;
      }
      if (expandAccomp && expandOther) {
        expandPasses.push("other_2s");
        if (fullMixOtherModel) passModels["other_2s"] = fullMixOtherModel;
      }
      applyInspectActions({
        stemId: "full_mix",
        doSubsplit: true,
        keepStems: selectedFullMixLeaves,
        expandPasses,
        highPrecision,
        passModels: Object.keys(passModels).length > 0 ? passModels : undefined,
        bleedExtracts: [],
      });
      return;
    }

    const bleedExtracts = checkedBleeds.map((bt) => {
      const raw = bleedDest[bt] || "__remove__";
      return {
        bleed_type: bt,
        destination_stem: raw === "__remove__" ? null : raw,
        strength: bleedStrength,
      };
    });
    applyInspectActions({
      stemId: result.stem_id,
      doSubsplit: willSubsplit,
      keepStems: willSubsplit ? checkedStems : undefined,
      modelId: willSubsplit && selectedModelId ? selectedModelId : undefined,
      bleedExtracts,
    });
  };

  return (
    <div className="modal-backdrop">
      <div className="modal-box">
        <div className="modal-header">
          <div>
            <h2>
              <span
                className="stem-dot"
                style={{ backgroundColor: result.color, display: "inline-block", marginRight: 8 }}
              />
              {isFullMix
                ? "Inspect & Split Full Mix"
                : `Inspect & ${result.can_subsplit ? "Sub-Split" : "Clean"}: ${result.label}`}
            </h2>
            <p className="modal-sub">
              Acoustic scan — {result.summary.sustained_pct}% sustained tonal ·{" "}
              {result.summary.percussive_pct}% percussive/attacks ·{" "}
              {result.summary.sub_bass_pct}% sub-bass ·{" "}
              {result.summary.stereo_width_pct}% stereo width
            </p>
          </div>
          <button className="btn btn-icon" onClick={closeInspectModal}>
            <X size={18} />
          </button>
        </div>

        {/* DETECTED INSTRUMENTS (OpenMIC-2008 PaSST) */}
        {result.detected_instruments && result.detected_instruments.length > 0 && (
          <div className="inspect-section detected-instruments-box">
            <div className="inspect-section-head">
              <Sparkles size={14} />
              <strong>Detected Instruments</strong>
            </div>
            <div className="detected-instruments-bar">
              {result.detected_instruments.map((inst) => (
                <span
                  key={inst.id}
                  className={`instrument-chip inst-${inst.confidence}`}
                  title={`${inst.label} (${inst.family}) — ${Math.round(inst.score * 100)}% confidence`}
                >
                  <span
                    className="stem-dot"
                    style={{
                      width: 7,
                      height: 7,
                      backgroundColor: FAMILY_COLORS[inst.family] || "#38bdf8",
                    }}
                  />
                  <span>{inst.label}</span>
                  {uiMode === "advanced" && (
                    <span className="inst-pct">{Math.round(inst.score * 100)}%</span>
                  )}
                </span>
              ))}
            </div>
          </div>
        )}

        {/* HONEST DIAGNOSTICS */}
        {result.diagnostics && result.diagnostics.length > 0 && (
          <div className="diagnostic-list">
            {result.diagnostics.map((d) => (
              <div key={d.id} className={`diagnostic-card diag-${d.severity}`}>
                <span className="diag-icon">
                  {d.severity === "warning" ? (
                    <AlertTriangle size={14} />
                  ) : d.severity === "tip" ? (
                    <Lightbulb size={14} />
                  ) : (
                    <Info size={14} />
                  )}
                </span>
                <div className="inspect-item-info">
                  <strong>{d.title}</strong>
                  <span className="small-note">{d.message}</span>
                </div>
              </div>
            ))}
          </div>
        )}

        {/* SECTION ENERGY & RESIDUAL HEALTH CHECK */}
        {result.section_diagnostics &&
          result.section_diagnostics.sections.length > 0 &&
          (uiMode === "advanced" ||
            (result.section_diagnostics.residual_rms_db !== null &&
              result.section_diagnostics.residual_rms_db > -42)) && (
            <div className="inspect-section section-health-box">
              <div className="inspect-section-head">
                <Activity size={14} />
                <strong>Section Levels &amp; Residual Check</strong>
              </div>
              <div className="section-health-grid">
                {result.section_diagnostics.sections.map((sec, idx) => (
                  <div
                    key={idx}
                    className={`section-health-cell ${
                      sec.residual_rms_db !== null && sec.residual_rms_db > -42 ? "hot" : ""
                    }`}
                  >
                    <span className="sec-range">
                      {fmtClock(sec.start_sec)}–{fmtClock(sec.end_sec)}
                    </span>
                    <span className="sec-db">{sec.stem_rms_db.toFixed(1)} dB</span>
                    {sec.residual_rms_db !== null && (
                      <span className="sec-res">res {sec.residual_rms_db.toFixed(1)} dB</span>
                    )}
                  </div>
                ))}
              </div>
            </div>
          )}

        {/* FULL MIX: EXPANDABLE 3-LEVEL INSTRUMENT TREE */}
        {isFullMix ? (
          <>
            <div className="inspect-section">
              <div className="inspect-section-head">
                <GitBranch size={15} />
                <strong>Choose Instruments to Separate</strong>
              </div>
              {result.recommendation_reason && (
                <p className="card-desc" style={{ color: "#cbd5e1" }}>
                  {result.recommendation_reason}
                </p>
              )}

              <div className="tree-list">
                {result.subsplit_targets.map((t) => {
                  const isVoc = t.id === "vocals";
                  const isAcc = t.id === "accompaniment";
                  const isExpanded = (isVoc && expandVocals) || (isAcc && expandAccomp);
                  const isSuggested = suggested.has(t.id);
                  const checked = leafChecked[t.id] !== false;

                  return (
                    <div key={t.id} className="tree-group">
                      <div className={`tree-row ${isExpanded ? "expanded" : checked ? "checked" : ""}`}>
                        {!isExpanded ? (
                          <input
                            type="checkbox"
                            checked={checked}
                            onChange={() => toggleLeaf(t.id)}
                          />
                        ) : (
                          <span className="tree-branch-icon" title="Expanded into child stems">
                            <GitBranch size={13} />
                          </span>
                        )}
                        <span className="stem-dot" style={{ backgroundColor: t.color }} />
                        <div className="inspect-item-info">
                          <div style={{ display: "flex", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
                            <strong>{t.label}</strong>
                            <span className={`conf-badge conf-${t.confidence}`}>
                              {t.confidence === "strong"
                                ? "Likely Present"
                                : t.confidence === "moderate"
                                ? "Possible"
                                : "Faint"}
                            </span>
                          </div>
                          <span className="small-note">{t.note}</span>
                        </div>

                        {(isVoc || isAcc) && (
                          <button
                            type="button"
                            className={`tree-expand-btn ${isExpanded ? "active" : ""} ${
                              isSuggested && !isExpanded ? "suggested" : ""
                            }`}
                            onClick={() => {
                              if (isVoc) setExpandVocals(!expandVocals);
                              if (isAcc) {
                                const next = !expandAccomp;
                                setExpandAccomp(next);
                                if (!next) setExpandOther(false);
                              }
                            }}
                          >
                            {isExpanded ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
                            <span>
                              {isExpanded
                                ? "Collapse"
                                : isVoc
                                ? "+ Split Lead & Backing"
                                : "+ Split Guitar, Keys & Other"}
                            </span>
                            {isSuggested && !isExpanded && (
                              <span className="suggested-pill">Suggested</span>
                            )}
                          </button>
                        )}
                      </div>

                      {/* LEVEL 2 CHILDREN: Vocals -> Lead / Backing */}
                      {isVoc && expandVocals && (
                        <div className="tree-children">
                          {(meta?.pass_models["vocals_kara"] || []).length > 0 && (
                            <label
                              className="ctrl-inline"
                              style={{ width: "100%", justifyContent: "space-between", gap: 8, marginBottom: 4 }}
                            >
                              <span className="small-note" style={{ whiteSpace: "nowrap" }}>
                                AI Model:
                                {result.recommended_pass_models?.vocals_kara === fullMixVocalsModel && (
                                  <span className="suggested-pill" style={{ marginLeft: 5 }}>Recommended</span>
                                )}
                              </span>
                              <select
                                className="rescue-select"
                                style={{ flex: 1, maxWidth: 360 }}
                                value={fullMixVocalsModel}
                                onChange={(e) => setFullMixVocalsModel(e.target.value)}
                              >
                                {(meta?.pass_models["vocals_kara"] || []).map((m) => (
                                  <option key={m.id} value={m.id}>
                                    {m.label}
                                  </option>
                                ))}
                              </select>
                            </label>
                          )}
                          {(treeChildren.vocals || []).map((c) => {
                            const cChecked = leafChecked[c.id] !== false;
                            return (
                              <label key={c.id} className={`tree-row tree-child-row ${cChecked ? "checked" : ""}`}>
                                <input
                                  type="checkbox"
                                  checked={cChecked}
                                  onChange={() => toggleLeaf(c.id)}
                                />
                                <span className="stem-dot" style={{ backgroundColor: c.color }} />
                                <div className="inspect-item-info">
                                  <strong>{c.label}</strong>
                                  <span className="small-note">{c.note}</span>
                                </div>
                              </label>
                            );
                          })}
                        </div>
                      )}

                      {/* LEVEL 2 CHILDREN: Accompaniment -> Guitar / Piano / Other (+ LEVEL 3 Other -> Winds / Synths & Pads) */}
                      {isAcc && expandAccomp && (
                        <div className="tree-children">
                          {(meta?.pass_models["accomp_6s"] || []).length > 0 && (
                            <label
                              className="ctrl-inline"
                              style={{ width: "100%", justifyContent: "space-between", gap: 8, marginBottom: 4 }}
                            >
                              <span className="small-note" style={{ whiteSpace: "nowrap" }}>
                                AI Model:
                                {result.recommended_pass_models?.accomp_6s === fullMixAccompModel && (
                                  <span className="suggested-pill" style={{ marginLeft: 5 }}>Recommended</span>
                                )}
                              </span>
                              <select
                                className="rescue-select"
                                style={{ flex: 1, maxWidth: 360 }}
                                value={fullMixAccompModel}
                                onChange={(e) => setFullMixAccompModel(e.target.value)}
                              >
                                {(meta?.pass_models["accomp_6s"] || []).map((m) => (
                                  <option key={m.id} value={m.id}>
                                    {m.label}
                                  </option>
                                ))}
                              </select>
                            </label>
                          )}
                          {(treeChildren.accompaniment || []).map((c) => {
                            const isOther = c.id === "other";
                            const otherExp = isOther && expandOther;
                            const cChecked = leafChecked[c.id] !== false;
                            const otherSuggested = isOther && suggested.has("other");

                            return (
                              <div key={c.id} className="tree-group">
                                <div className={`tree-row tree-child-row ${otherExp ? "expanded" : cChecked ? "checked" : ""}`}>
                                  {!otherExp ? (
                                    <input
                                      type="checkbox"
                                      checked={cChecked}
                                      onChange={() => toggleLeaf(c.id)}
                                    />
                                  ) : (
                                    <span className="tree-branch-icon">
                                      <GitBranch size={13} />
                                    </span>
                                  )}
                                  <span className="stem-dot" style={{ backgroundColor: c.color }} />
                                  <div className="inspect-item-info">
                                    <strong>{c.label}</strong>
                                    <span className="small-note">{c.note}</span>
                                  </div>

                                  {isOther && (
                                    <button
                                      type="button"
                                      className={`tree-expand-btn ${otherExp ? "active" : ""} ${
                                        otherSuggested && !otherExp ? "suggested" : ""
                                      }`}
                                      onClick={() => setExpandOther(!expandOther)}
                                    >
                                      {otherExp ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
                                      <span>{otherExp ? "Collapse" : "+ Split Winds / Synths & Pads"}</span>
                                      {otherSuggested && !otherExp && (
                                        <span className="suggested-pill">Suggested</span>
                                      )}
                                    </button>
                                  )}
                                </div>

                                {/* LEVEL 3 CHILDREN: Other -> Winds/Brass/Flute or Synth Lead / Strings & Pads */}
                                {otherExp && (
                                  <div className="tree-children tree-children-l3">
                                    {(meta?.pass_models["other_2s"] || []).length > 0 && (
                                      <label
                                        className="ctrl-inline"
                                        style={{ width: "100%", justifyContent: "space-between", gap: 8, marginBottom: 4 }}
                                      >
                                        <span className="small-note" style={{ whiteSpace: "nowrap" }}>
                                          AI Model:
                                          {result.recommended_pass_models?.other_2s === fullMixOtherModel && (
                                            <span className="suggested-pill" style={{ marginLeft: 5 }}>Recommended</span>
                                          )}
                                        </span>
                                        <select
                                          className="rescue-select"
                                          style={{ flex: 1, maxWidth: 340 }}
                                          value={fullMixOtherModel}
                                          onChange={(e) => setFullMixOtherModel(e.target.value)}
                                        >
                                          {(meta?.pass_models["other_2s"] || []).map((m) => (
                                            <option key={m.id} value={m.id}>
                                              {m.label}
                                            </option>
                                          ))}
                                        </select>
                                      </label>
                                    )}
                                    {fullMixOtherChildren.map((g) => {
                                      const gChecked = leafChecked[g.id] !== false;
                                      return (
                                        <label key={g.id} className={`tree-row tree-child-row ${gChecked ? "checked" : ""}`}>
                                          <input
                                            type="checkbox"
                                            checked={gChecked}
                                            onChange={() => toggleLeaf(g.id)}
                                          />
                                          <span className="stem-dot" style={{ backgroundColor: g.color }} />
                                          <div className="inspect-item-info">
                                            <strong>{g.label}</strong>
                                            <span className="small-note">{g.note}</span>
                                          </div>
                                        </label>
                                      );
                                    })}
                                  </div>
                                )}
                              </div>
                            );
                          })}
                        </div>
                      )}
                    </div>
                  );
                })}
              </div>

              <p className="small-note" style={{ marginTop: 8 }}>
                Completely silent stems (e.g., Guitar on a synth-only song) are auto-hidden after splitting and can be restored anytime.
              </p>
            </div>

            {/* SPEED VS PRECISION TOGGLE */}
            <div className="inspect-section precision-row">
              <div style={{ display: "flex", alignItems: "center", gap: 7 }}>
                <Gauge size={15} />
                <div>
                  <strong style={{ fontSize: 12.5 }}>Separation Precision</strong>
                  <div className="small-note">
                    {highPrecision
                      ? "HTDemucs 4× + BS-RoFormer SW + Mel-Band RoFormer Karaoke — sharpest separation"
                      : "Fast & balanced HTDemucs v4 — great for quick exploration"}
                  </div>
                </div>
              </div>
              <div className="mode-toggle">
                <button
                  type="button"
                  className={`mode-btn ${!highPrecision ? "active" : ""}`}
                  onClick={() => {
                    setHighPrecision(false);
                    setFullMixVocalsModel(
                      result.recommended_pass_models?.vocals_kara || "UVR_MDXNET_KARA_2.onnx"
                    );
                    setFullMixAccompModel("htdemucs_6s");
                  }}
                >
                  Standard (Fast)
                </button>
                <button
                  type="button"
                  className={`mode-btn ${highPrecision ? "active" : ""}`}
                  onClick={() => {
                    setHighPrecision(true);
                    setFullMixVocalsModel("mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt");
                    setFullMixAccompModel("BS-Roformer-SW.ckpt");
                  }}
                >
                  High Precision (4×)
                </button>
              </div>
            </div>
          </>
        ) : (
          <>
            {/* SECTION 1: PRE-SPLIT BLEED CLEANUP (RUNS FIRST FOR CLEANEST CHILD STEMS) */}
            {result.mixed_in_bleed.length > 0 && (
              <div className="inspect-section">
                <div className="inspect-section-head">
                  <ShieldAlert size={15} />
                  <strong>
                    {result.can_subsplit
                      ? "1. Remove Mixed-In Bleed First (Optional)"
                      : "Watch For & Remove Mixed-In Bleed"}
                  </strong>
                </div>
                <p className="card-desc">
                  Check any unwanted sounds mixed into <strong>{result.label}</strong> (e.g., drum clicks or sub-bass).
                  {result.can_subsplit && " Checked items are cleaned first so they don't leak into the new sub-stems."}
                </p>

                {uiMode === "advanced" && (
                  <label className="ctrl-inline" style={{ marginBottom: 8 }}>
                    <span>
                      Cleanup Strength: <strong>{Math.round(bleedStrength * 100)}%</strong>
                    </span>
                    <input
                      type="range"
                      min={0.3}
                      max={1.0}
                      step={0.05}
                      value={bleedStrength}
                      onChange={(e) => setBleedStrength(parseFloat(e.target.value))}
                    />
                  </label>
                )}

                <div className="donor-list">
                  {result.mixed_in_bleed.map((b) => {
                    const isChecked = checkedBleeds.includes(b.bleed_type);
                    return (
                      <div
                        key={b.bleed_type}
                        className={`bleed-row ${isChecked ? "checked" : ""}`}
                        onClick={() => toggleBleed(b.bleed_type)}
                        style={{ cursor: "pointer" }}
                      >
                        <input
                          type="checkbox"
                          checked={isChecked}
                          onChange={() => toggleBleed(b.bleed_type)}
                          onClick={(e) => e.stopPropagation()}
                        />
                        <div className="inspect-item-info">
                          <div style={{ display: "flex", alignItems: "center", gap: 7 }}>
                            <strong>{b.label}</strong>
                            <span className={`conf-badge conf-${b.confidence}`}>
                              {b.confidence === "strong"
                                ? "Noticeable"
                                : b.confidence === "moderate"
                                ? "Light Bleed"
                                : "Very Faint"}
                            </span>
                          </div>
                          <span className="small-note">{b.description}</span>
                        </div>

                        <div className="bleed-actions" onClick={(e) => e.stopPropagation()}>
                          <select
                            className="rescue-select"
                            value={bleedDest[b.bleed_type] || "__remove__"}
                            onChange={(e) =>
                              setBleedDest({ ...bleedDest, [b.bleed_type]: e.target.value })
                            }
                            title="Where should the extracted bleed go?"
                          >
                            <option value="__remove__">Remove cleanly</option>
                            {otherActiveStems.map((s) => (
                              <option key={s.id} value={s.id}>
                                Move to {s.label}
                              </option>
                            ))}
                          </select>
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>
            )}

            {/* SECTION 2: SUB-SPLIT INTO CHILD STEMS */}
            {result.can_subsplit && result.subsplit_targets.length > 0 && (
              <div className="inspect-section">
                <label className="inspect-section-head" style={{ cursor: "pointer" }}>
                  <input
                    type="checkbox"
                    checked={doSubsplit}
                    onChange={(e) => setDoSubsplit(e.target.checked)}
                  />
                  <GitBranch size={15} />
                  <strong>2. Sub-Split {result.label} Into Child Stems</strong>
                </label>
                <p className="card-desc">
                  {doSubsplit
                    ? "Uncheck any stem you don't expect in this track (unchecked stems stay hidden and can be restored anytime)."
                    : "Sub-split disabled — only the checked bleed cleanup above will run."}
                </p>
                {doSubsplit && (
                  <>
                    {subPassModels.length > 0 && (
                      <div style={{ marginBottom: 8 }}>
                        <label className="ctrl-inline" style={{ width: "100%", justifyContent: "space-between", gap: 8 }}>
                          <span style={{ whiteSpace: "nowrap" }}>
                            AI Model:
                            {result.recommended_model_id && selectedModelId === result.recommended_model_id && (
                              <span className="suggested-pill" style={{ marginLeft: 6 }}>Recommended</span>
                            )}
                          </span>
                          <select
                            className="rescue-select"
                            style={{ flex: 1, maxWidth: 380 }}
                            value={selectedModelId}
                            onChange={(e) => handleModelChange(e.target.value)}
                          >
                            {subPassModels.map((m) => (
                              <option key={m.id} value={m.id}>
                                {m.label}
                              </option>
                            ))}
                          </select>
                        </label>
                      </div>
                    )}
                    <div className="donor-list">
                      {effectiveSubsplitTargets.map((t) => {
                        const checked = checkedStems.includes(t.id);
                        return (
                          <label key={t.id} className={`donor-row ${checked ? "checked" : ""}`}>
                            <input
                              type="checkbox"
                              checked={checked}
                              onChange={() => toggleKeep(t.id)}
                            />
                            <span className="stem-dot" style={{ backgroundColor: t.color }} />
                            <div className="inspect-item-info">
                              <strong>{t.label}</strong>
                              <span className="small-note">{t.note}</span>
                            </div>
                            <span className={`conf-badge conf-${t.confidence}`}>
                              {t.confidence === "strong"
                                ? "Likely Present"
                                : t.confidence === "moderate"
                                ? "Possible"
                                : "Faint / Unlikely"}
                            </span>
                          </label>
                        );
                      })}
                    </div>
                  </>
                )}
              </div>
            )}

            {/* SECTION 3: NEURAL DE-REVERB / DE-ECHO */}
            {dereverbModels.length > 0 && (
              <div className="inspect-section">
                <div className="inspect-section-head">
                  <Waves size={15} />
                  <strong>De-Reverb / De-Echo (Neural)</strong>
                </div>
                <p className="card-desc">
                  Separate dry performance from dub echo, delay tails, and room reverb on{" "}
                  <strong>{result.label}</strong> (non-destructive &amp; undoable).
                </p>

                <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
                  <label className="ctrl-inline" style={{ width: "100%", justifyContent: "space-between", gap: 8 }}>
                    <span style={{ whiteSpace: "nowrap" }}>Model:</span>
                    <select
                      className="rescue-select"
                      style={{ flex: 1, maxWidth: 380 }}
                      value={dereverbModelId}
                      onChange={(e) => setDereverbModelId(e.target.value)}
                    >
                      {dereverbModels.map((m) => (
                        <option key={m.id} value={m.id}>
                          {m.label}
                        </option>
                      ))}
                    </select>
                  </label>

                  <label className="ctrl-inline" style={{ width: "100%", justifyContent: "space-between", gap: 8 }}>
                    <span style={{ whiteSpace: "nowrap" }}>Echo / Reverb Routing:</span>
                    <select
                      className="rescue-select"
                      style={{ flex: 1, maxWidth: 380 }}
                      value={dereverbDest}
                      onChange={(e) => setDereverbDest(e.target.value)}
                    >
                      <option value="__remove__">Remove cleanly (to Residual)</option>
                      {otherActiveStems.map((s) => (
                        <option key={s.id} value={s.id}>
                          Route echo/reverb to {s.label}
                        </option>
                      ))}
                    </select>
                  </label>

                  {uiMode === "advanced" && (
                    <label className="ctrl-inline">
                      <span>
                        Strength: <strong>{Math.round(dereverbStrength * 100)}%</strong>
                      </span>
                      <input
                        type="range"
                        min={0.2}
                        max={1.0}
                        step={0.05}
                        value={dereverbStrength}
                        onChange={(e) => setDereverbStrength(parseFloat(e.target.value))}
                      />
                    </label>
                  )}

                  <div style={{ display: "flex", justifyContent: "flex-end" }}>
                    <button
                      type="button"
                      className="btn btn-outline btn-sm"
                      disabled={!dereverbModelId}
                      onClick={() =>
                        applyDereverb({
                          sourceStem: result.stem_id,
                          modelId: dereverbModelId,
                          destinationStem: dereverbDest === "__remove__" ? null : dereverbDest,
                          strength: dereverbStrength,
                        })
                      }
                    >
                      <Waves size={13} />
                      <span>Run De-Reverb / De-Echo</span>
                    </button>
                  </div>
                </div>
              </div>
            )}
          </>
        )}

        {/* UNIFIED FOOTER ACTION */}
        <div style={{ display: "flex", justifyContent: "flex-end", gap: 8, marginTop: 12 }}>
          <button className="btn btn-ghost" onClick={closeInspectModal}>
            {isFullMix ? "Keep As-Is (Split Later)" : "Cancel"}
          </button>
          <button className="btn btn-primary" disabled={!hasActions} onClick={handleSubmit}>
            <Sparkles size={14} />
            <span>{submitLabel}</span>
          </button>
        </div>
      </div>
    </div>
  );
}
