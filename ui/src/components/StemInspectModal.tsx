import { ChevronDown, ChevronRight, Gauge, GitBranch, ShieldAlert, Sparkles, X } from "lucide-react";
import { useEffect, useState } from "react";
import { useStudioStore } from "../store/useStudioStore";
import { BleedType } from "../types";

export function StemInspectModal() {
  const result = useStudioStore((s) => s.inspectResult);
  const current = useStudioStore((s) => s.current);
  const uiMode = useStudioStore((s) => s.uiMode);
  const closeInspectModal = useStudioStore((s) => s.closeInspectModal);
  const applyInspectActions = useStudioStore((s) => s.applyInspectActions);

  // Regular stem inspect state
  const [doSubsplit, setDoSubsplit] = useState(true);
  const [checkedStems, setCheckedStems] = useState<string[]>([]);
  const [checkedBleeds, setCheckedBleeds] = useState<BleedType[]>([]);
  const [bleedDest, setBleedDest] = useState<Record<string, string>>({});
  const [bleedStrength, setBleedStrength] = useState(0.85);

  // Full Mix 3-level expandable instrument tree state (always starts cleanly collapsed at 4 core stems)
  const [expandVocals, setExpandVocals] = useState(false);
  const [expandAccomp, setExpandAccomp] = useState(false);
  const [expandOther, setExpandOther] = useState(false);
  const [highPrecision, setHighPrecision] = useState(false);
  const [leafChecked, setLeafChecked] = useState<Record<string, boolean>>({});

  useEffect(() => {
    if (!result) return;
    setDoSubsplit(result.can_subsplit);
    setCheckedStems(
      result.subsplit_targets.filter((t) => t.default_checked).map((t) => t.id)
    );
    setCheckedBleeds([]);
    const destMap: Record<string, string> = {};
    for (const b of result.mixed_in_bleed) {
      destMap[b.bleed_type] = b.default_destination || "__remove__";
    }
    setBleedDest(destMap);

    // Reset Full Mix tree to collapsed 4-stem default with all leaves checked
    setExpandVocals(false);
    setExpandAccomp(false);
    setExpandOther(false);
    setHighPrecision(false);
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
      other_synths: true,
      other_pads: true,
    });
  }, [result]);

  if (!result || !current) return null;

  const isFullMix = result.stem_id === "full_mix";
  const otherActiveStems = current.project.active_stems.filter((s) => s.id !== result.stem_id);
  const suggested = new Set(result.suggested_expansions || []);
  const treeChildren = result.tree_children || {};

  // Compute active leaf stems for Full Mix based on current expansion toggles
  const fullMixLeafIds: string[] = [];
  if (isFullMix) {
    fullMixLeafIds.push(...(expandVocals ? ["lead_vocals", "backing_vocals"] : ["vocals"]));
    fullMixLeafIds.push("drums", "bass");
    if (expandAccomp) {
      fullMixLeafIds.push("guitar", "piano");
      fullMixLeafIds.push(...(expandOther ? ["other_synths", "other_pads"] : ["other"]));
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
      if (expandVocals) expandPasses.push("vocals_kara");
      if (expandAccomp) expandPasses.push("accomp_6s");
      if (expandAccomp && expandOther) expandPasses.push("other_2s");
      applyInspectActions({
        stemId: "full_mix",
        doSubsplit: true,
        keepStems: selectedFullMixLeaves,
        expandPasses,
        highPrecision,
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
              Quick acoustic scan — {result.summary.sustained_pct}% sustained tonal ·{" "}
              {result.summary.percussive_pct}% percussive/attacks · {result.summary.sub_bass_pct}% sub-bass
            </p>
          </div>
          <button className="btn btn-icon" onClick={closeInspectModal}>
            <X size={18} />
          </button>
        </div>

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

                      {/* LEVEL 2 CHILDREN: Accompaniment -> Guitar / Piano / Other (+ LEVEL 3 Other -> Synth / Strings) */}
                      {isAcc && expandAccomp && (
                        <div className="tree-children">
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
                                      <span>{otherExp ? "Collapse" : "+ Split Synth & Strings"}</span>
                                      {otherSuggested && !otherExp && (
                                        <span className="suggested-pill">Suggested</span>
                                      )}
                                    </button>
                                  )}
                                </div>

                                {/* LEVEL 3 CHILDREN: Other -> Synth Lead / Strings & Pads */}
                                {otherExp && (
                                  <div className="tree-children tree-children-l3">
                                    {(treeChildren.other || []).map((g) => {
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
                      ? "4× fine-tuned Demucs ensemble — sharpest separation (~3× slower)"
                      : "Fast & balanced HTDemucs v4 — great for quick exploration"}
                  </div>
                </div>
              </div>
              <div className="mode-toggle">
                <button
                  type="button"
                  className={`mode-btn ${!highPrecision ? "active" : ""}`}
                  onClick={() => setHighPrecision(false)}
                >
                  Standard (Fast)
                </button>
                <button
                  type="button"
                  className={`mode-btn ${highPrecision ? "active" : ""}`}
                  onClick={() => setHighPrecision(true)}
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
                  <div className="donor-list">
                    {result.subsplit_targets.map((t) => {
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
                )}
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
