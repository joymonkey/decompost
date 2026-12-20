import { Cpu, RotateCcw, Sliders, Sparkles, X } from "lucide-react";
import { useEffect, useState } from "react";
import { useStudioStore } from "../store/useStudioStore";

const PASS_TITLES: Record<string, string> = {
  root_4s: "Core 4-Stem Pass (Vocals / Drums / Bass / Accompaniment)",
  accomp_6s: "Accompaniment Sub-Split (Guitar / Piano / Other)",
  vocals_kara: "Vocal Harmony Split (Lead Vocals / Backing Vocals)",
  other_2s: "Other Sub-Split (Winds / Synths & Pads / FX)",
};

const PASS_SHORT_LABELS: Record<string, string> = {
  root_4s: "Core 4-Stem",
  accomp_6s: "Guitar/Keys/Other",
  vocals_kara: "Lead/Backing Vox",
  other_2s: "Other Sub-Split",
};

export function FineTuneDrawer() {
  const meta = useStudioStore((s) => s.meta);
  const current = useStudioStore((s) => s.current);
  const uiMode = useStudioStore((s) => s.uiMode);
  const passId = useStudioStore((s) => s.fineTunePassId);
  const setFineTunePassId = useStudioStore((s) => s.setFineTunePassId);
  const applyRemask = useStudioStore((s) => s.applyRemask);
  const switchTake = useStudioStore((s) => s.switchTake);
  const rerunPassWithModel = useStudioStore((s) => s.rerunPassWithModel);

  const passState = passId && current ? current.project.passes[passId] : undefined;

  const [sharpness, setSharpness] = useState(1.25);
  const [debleedGate, setDebleedGate] = useState(0.0);
  const [conserveMix, setConserveMix] = useState(true);
  const [bias, setBias] = useState<Record<string, number>>({});
  const [altModelId, setAltModelId] = useState("");

  useEffect(() => {
    if (!passState || !passId) return;
    setSharpness(passState.wiener.sharpness);
    setDebleedGate(passState.wiener.debleed_gate);
    setConserveMix(passState.wiener.conserve_mix);
    const nextBias: Record<string, number> = {};
    for (const cid of passState.child_stems) {
      nextBias[cid] = passState.wiener.stem_bias[cid] ?? 1.0;
    }
    setBias(nextBias);

    const models = meta?.pass_models[passId] || [];
    const curTake = passState.takes.find((t) => t.take_id === passState.active_take);
    const other = models.find((m) => m.id !== curTake?.model_id) || models[0];
    if (other) setAltModelId(other.id);
  }, [passId, passState?.active_take, current?.project.updated_at]);

  useEffect(() => {
    if (!passId) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setFineTunePassId(null);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [passId, setFineTunePassId]);

  if (!passId || !passState || !current) return null;

  const models = meta?.pass_models[passId] || [];
  const stemMeta = meta?.stem_meta || {};
  const suppressedSet = new Set((current.project.suppressed_stems || []).map((s) => s.id));
  const affectedActiveStems = current.project.active_stems.filter((s) => s.source_pass === passId);

  const getStemLabel = (cid: string): string =>
    current.project.stem_labels?.[cid] ||
    current.project.custom_stems?.[cid]?.label ||
    current.project.active_stems.find((s) => s.id === cid)?.label ||
    stemMeta[cid]?.label ||
    cid;

  const getStemColor = (cid: string): string =>
    current.project.custom_stems?.[cid]?.color ||
    current.project.active_stems.find((s) => s.id === cid)?.color ||
    stemMeta[cid]?.color ||
    "#38bdf8";

  const handleReset = () => {
    const defSharp = passId === "root_4s" ? 1.0 : 1.25;
    const defBias: Record<string, number> = {};
    for (const cid of passState.child_stems) defBias[cid] = 1.0;
    setSharpness(defSharp);
    setDebleedGate(0.0);
    setConserveMix(true);
    setBias(defBias);
    applyRemask(passId, defSharp, defBias, 0.0, true);
  };

  const getPassTitle = (pid: string): string => {
    if (PASS_TITLES[pid]) return PASS_TITLES[pid];
    if (pid.startsWith("query_")) {
      const targetId = pid.slice("query_".length);
      const lbl =
        current?.project.stem_labels?.[targetId] ||
        current?.project.custom_stems?.[targetId]?.label ||
        targetId;
      return `AI Query Extract (${lbl})`;
    }
    return pid;
  };

  const getPassShortLabel = (pid: string): string => {
    if (PASS_SHORT_LABELS[pid]) return PASS_SHORT_LABELS[pid];
    if (pid.startsWith("query_")) {
      const targetId = pid.slice("query_".length);
      const lbl =
        current?.project.stem_labels?.[targetId] ||
        current?.project.custom_stems?.[targetId]?.label ||
        targetId;
      return `Extract: ${lbl}`;
    }
    return pid;
  };

  return (
    <div className="modal-backdrop" onClick={() => setFineTunePassId(null)}>
      <div
        className="modal-box finetune-modal"
        role="dialog"
        aria-modal="true"
        aria-label={`Stem Refinement — ${getPassTitle(passId)}`}
        onClick={(e) => e.stopPropagation()}
      >
        <div className="drawer-head">
        <div className="drawer-title-stack">
          <div className="drawer-title">
            <Sliders size={15} />
            <span>Stem Refinement — {getPassTitle(passId)}</span>
          </div>
          <div className="affected-stems-strip">
            <span className="affected-label">Affecting highlighted lanes:</span>
            {affectedActiveStems.length > 0 ? (
              affectedActiveStems.map((st) => (
                <span key={st.id} className="affected-chip" style={{ borderColor: st.color }}>
                  <span className="stem-dot" style={{ backgroundColor: st.color }} />
                  {st.label}
                </span>
              ))
            ) : (
              <span className="small-note">(Parent pass feeding downstream sub-splits)</span>
            )}
          </div>
        </div>
        <div className="pass-switcher">
          {Object.keys(current.project.passes).map((pid) => (
            <button
              key={pid}
              className={`btn btn-sm ${pid === passId ? "btn-active-toggle" : ""}`}
              onClick={() => setFineTunePassId(pid as typeof passId)}
            >
              {getPassShortLabel(pid)}
            </button>
          ))}
          <button className="btn btn-icon btn-sm" onClick={() => setFineTunePassId(null)}>
            <X size={15} />
          </button>
        </div>
      </div>

      <div className="drawer-grid">
        {/* TOOL A: INSTANT STFT WIENER RE-MASKING */}
        <div className="drawer-card">
          <div className="card-head">
            <Sparkles size={14} />
            <strong>Instant De-Bleed &amp; Balance (Zero GPU Re-Run)</strong>
          </div>
          <p className="card-desc">
            Recomputes STFT Wiener masks from cached raw neural outputs in ~1s. Use{" "}
            <em>Residual</em> monitor above to hear exactly what the De-Bleed Gate removes.
          </p>

          <div className="wiener-sliders">
            {uiMode === "basic" ? (
              <div className="quick-preset-grid" style={{ gridColumn: "1 / -1" }}>
                {[
                  { id: "natural", label: "Natural Blend", desc: "Smooth, musical balance", s: passId === "root_4s" ? 1.0 : 1.2, g: 0.0 },
                  { id: "tight", label: "Tighter Separation", desc: "Crisper edges, less overlap", s: 1.75, g: 0.2 },
                  { id: "debleed", label: "Strong De-Bleed", desc: "Aggressively cuts quiet bleed", s: 2.3, g: 0.45 },
                ].map((pr) => (
                  <button
                    key={pr.id}
                    type="button"
                    className={`quick-preset-btn ${Math.abs(sharpness - pr.s) < 0.15 && Math.abs(debleedGate - pr.g) < 0.08 ? "active" : ""}`}
                    onClick={() => {
                      setSharpness(pr.s);
                      setDebleedGate(pr.g);
                    }}
                  >
                    <strong>{pr.label}</strong>
                    <span>{pr.desc}</span>
                  </button>
                ))}
              </div>
            ) : (
              <>
                <label>
                  <span>Mask Sharpness (α): <strong>{sharpness.toFixed(2)}</strong></span>
                  <input
                    type="range"
                    min={0.7}
                    max={3.0}
                    step={0.05}
                    value={sharpness}
                    onChange={(e) => setSharpness(parseFloat(e.target.value))}
                  />
                </label>

                <label>
                  <span>De-Bleed Gate: <strong>{Math.round(debleedGate * 100)}%</strong></span>
                  <input
                    type="range"
                    min={0}
                    max={0.95}
                    step={0.05}
                    value={debleedGate}
                    onChange={(e) => setDebleedGate(parseFloat(e.target.value))}
                  />
                </label>
              </>
            )}

            {passState.child_stems.map((cid) => (
              <label key={cid}>
                <span>
                  <span
                    className="stem-dot"
                    style={{
                      backgroundColor: getStemColor(cid),
                      display: "inline-block",
                      marginRight: 5,
                    }}
                  />
                  {getStemLabel(cid)} {uiMode === "basic" ? "Focus" : "Bias"}
                  {suppressedSet.has(cid) ? " (silent/hidden)" : ""}:{" "}
                  <strong>{(bias[cid] ?? 1.0).toFixed(2)}×</strong>
                </span>
                <input
                  type="range"
                  min={0.35}
                  max={2.25}
                  step={0.05}
                  value={bias[cid] ?? 1.0}
                  onChange={(e) => setBias({ ...bias, [cid]: parseFloat(e.target.value) })}
                />
              </label>
            ))}
          </div>

          <div className="drawer-actions">
            {uiMode === "advanced" ? (
              <label className="checkbox-inline" title="When checked, gated bleed routes into the catch-all sibling stem so all stems sum 100% losslessly to the original track">
                <input
                  type="checkbox"
                  checked={conserveMix}
                  onChange={(e) => setConserveMix(e.target.checked)}
                />
                <span>Conserve 100% Mix Sum</span>
              </label>
            ) : (
              <span className="small-note">Adjust focus sliders, then click Apply.</span>
            )}

            <div className="row-btns">
              <button className="btn btn-sm" onClick={handleReset}>
                <RotateCcw size={13} />
                <span>Reset</span>
              </button>
              <button
                className="btn btn-primary btn-sm"
                onClick={() => applyRemask(passId, sharpness, bias, debleedGate, conserveMix)}
              >
                Apply Re-Mask
              </button>
            </div>
          </div>
        </div>

        {/* TOOL B: ALTERNATE AI MODEL TAKES */}
        <div className="drawer-card">
          <div className="card-head">
            <Cpu size={14} />
            <strong>AI Separation Engine &amp; A/B Takes</strong>
          </div>
          <p className="card-desc">
            Try an alternate neural architecture on this pass. Both takes stay cached so you can A/B compare by ear.
          </p>

          <div className="takes-list">
            {passState.takes.map((t, idx) => (
              <button
                key={t.take_id}
                className={`take-row ${passState.active_take === t.take_id ? "active" : ""}`}
                onClick={() => switchTake(passId, t.take_id)}
              >
                <span className="take-badge">Take {String.fromCharCode(65 + idx)}</span>
                <span className="take-model">{t.model_label}</span>
                {passState.active_take === t.take_id && <span className="take-live">Active</span>}
              </button>
            ))}
          </div>

          {models.length > 1 ? (
            <div className="alt-model-box">
              <select value={altModelId} onChange={(e) => setAltModelId(e.target.value)}>
                {models.map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.label}
                  </option>
                ))}
              </select>
              <button
                className="btn btn-outline btn-sm"
                onClick={() => rerunPassWithModel(passId, altModelId)}
              >
                Run into New Take
              </button>
            </div>
          ) : (
            <div className="small-note">
              {passId.startsWith("query_")
                ? "Extracted via Banquet AI Query — adjust Sharpness, De-Bleed Gate & Focus sliders on the left to tune isolation vs. bleed."
                : "This sub-split pass uses Wiener-projected HTDemucs 6-Stem; adjust the Stem Bias & Sharpness sliders on the left to shift Guitar / Keys / Other separation."}
            </div>
          )}
        </div>
      </div>

      <div style={{ display: "flex", justifyContent: "flex-end", marginTop: 14 }}>
        <button className="btn btn-ghost btn-sm" onClick={() => setFineTunePassId(null)}>
          Close
        </button>
      </div>
      </div>
    </div>
  );
}
