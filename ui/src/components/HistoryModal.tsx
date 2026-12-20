import { GitCommitHorizontal, History, Layers, Redo2, Undo2, X } from "lucide-react";
import { useStudioStore } from "../store/useStudioStore";
import { ProjectState } from "../types";
import { formatTime } from "./TransportBar";

interface NodeBox {
  id: string;
  label: string;
  sub?: string;
  color: string;
  x: number;
  y: number;
  w: number;
  h: number;
  kind: "source" | "pass" | "stem" | "suppressed" | "sink";
}

interface EdgeSpec {
  id: string;
  from: string;
  to: string;
  color: string;
  dashed?: boolean;
  label?: string;
  curved?: boolean;
}

function buildPipelineGraph(
  proj: ProjectState,
  stemMeta: Record<string, { label: string; color: string }>
) {
  const nodes: NodeBox[] = [];
  const edges: EdgeSpec[] = [];
  const nodeById = new Map<string, NodeBox>();

  const addNode = (n: NodeBox) => {
    nodes.push(n);
    nodeById.set(n.id, n);
  };

  const labelOf = (sid: string) =>
    proj.stem_labels?.[sid] || proj.custom_stems?.[sid]?.label || stemMeta[sid]?.label || sid;
  const colorOf = (sid: string) =>
    proj.custom_stems?.[sid]?.color || stemMeta[sid]?.color || "#64748b";

  const activeMap = new Map(proj.active_stems.map((s) => [s.id, s]));
  const suppMap = new Map((proj.suppressed_stems || []).map((s) => [s.id, s]));

  const hasRoot = Boolean(proj.passes["root_4s"]?.enabled);
  const hasAccomp = Boolean(proj.passes["accomp_6s"]?.enabled);
  const hasVoc = Boolean(proj.passes["vocals_kara"]?.enabled);
  const hasOther = Boolean(proj.passes["other_2s"]?.enabled);

  // Column X positions
  const X_SRC = 24;
  const X_ROOT = 230;
  const X_SUB1 = 445;
  const X_SUB2 = 665;
  const NODE_W = 166;
  const NODE_H = 44;

  // Determine vertical layout for the leaf stems so the tree looks balanced
  const stemNodeSub = (sid: string): { sub: string; kind: NodeBox["kind"] } => {
    const act = activeMap.get(sid);
    if (act) return { sub: `${act.rms_db.toFixed(0)} dB · Active`, kind: "stem" };
    const sup = suppMap.get(sid);
    if (sup) {
      if (sup.reason === "merged") return { sub: `Moved → ${labelOf(sup.merged_into || "")}`, kind: "suppressed" };
      if (sup.reason === "silent") return { sub: "Auto-pruned (silent)", kind: "suppressed" };
      return { sub: "Removed (hidden)", kind: "suppressed" };
    }
    return { sub: "Split into children", kind: "pass" };
  };

  if (!hasRoot) {
    // Unsplit Full Mix graph
    addNode({
      id: "original",
      label: "Original Audio",
      sub: `${formatTime(proj.duration_sec)} · ${proj.rhythm.raw_bpm.toFixed(0)} BPM`,
      color: "#38bdf8",
      x: X_SRC,
      y: 44,
      w: NODE_W,
      h: NODE_H,
      kind: "source",
    });
    const fm = stemNodeSub("full_mix");
    addNode({
      id: "full_mix",
      label: labelOf("full_mix"),
      sub: fm.sub,
      color: colorOf("full_mix"),
      x: X_ROOT,
      y: 44,
      w: NODE_W,
      h: NODE_H,
      kind: fm.kind,
    });
    edges.push({ id: "e_orig_fm", from: "original", to: "full_mix", color: "#38bdf8", label: "As-Is" });
    return { nodes, edges, width: X_ROOT + NODE_W + 40, height: 132 };
  }

  // Root stems vertical rows
  const rowGap = 62;
  let cursorY = 24;

  // Vocals branch
  const vocChildren = hasVoc ? ["lead_vocals", "backing_vocals"] : [];
  const vocSpan = Math.max(1, vocChildren.length);
  const vocY = cursorY + ((vocSpan - 1) * rowGap) / 2;
  const vocInfo = stemNodeSub("vocals");
  addNode({
    id: "vocals",
    label: labelOf("vocals"),
    sub: hasVoc ? `Split (${proj.passes["vocals_kara"]?.takes[0]?.model_label?.split(" ")[0] || "MDX"})` : vocInfo.sub,
    color: colorOf("vocals"),
    x: X_ROOT,
    y: vocY,
    w: NODE_W,
    h: NODE_H,
    kind: hasVoc ? "pass" : vocInfo.kind,
  });
  if (hasVoc) {
    vocChildren.forEach((cid, idx) => {
      const ci = stemNodeSub(cid);
      addNode({
        id: cid,
        label: labelOf(cid),
        sub: ci.sub,
        color: colorOf(cid),
        x: X_SUB1,
        y: cursorY + idx * rowGap,
        w: NODE_W,
        h: NODE_H,
        kind: ci.kind,
      });
      edges.push({ id: `e_voc_${cid}`, from: "vocals", to: cid, color: "#f472b6" });
    });
  }
  cursorY += vocSpan * rowGap;

  // Drums
  const drmY = cursorY;
  const drmInfo = stemNodeSub("drums");
  addNode({
    id: "drums",
    label: labelOf("drums"),
    sub: drmInfo.sub,
    color: colorOf("drums"),
    x: X_ROOT,
    y: drmY,
    w: NODE_W,
    h: NODE_H,
    kind: drmInfo.kind,
  });
  cursorY += rowGap;

  // Bass
  const basY = cursorY;
  const basInfo = stemNodeSub("bass");
  addNode({
    id: "bass",
    label: labelOf("bass"),
    sub: basInfo.sub,
    color: colorOf("bass"),
    x: X_ROOT,
    y: basY,
    w: NODE_W,
    h: NODE_H,
    kind: basInfo.kind,
  });
  cursorY += rowGap;

  // Accompaniment branch
  const accStartY = cursorY;
  let accEndY = cursorY;
  if (hasAccomp) {
    // Guitar
    const gInfo = stemNodeSub("guitar");
    addNode({
      id: "guitar",
      label: labelOf("guitar"),
      sub: gInfo.sub,
      color: colorOf("guitar"),
      x: X_SUB1,
      y: cursorY,
      w: NODE_W,
      h: NODE_H,
      kind: gInfo.kind,
    });
    cursorY += rowGap;

    // Piano
    const pInfo = stemNodeSub("piano");
    addNode({
      id: "piano",
      label: labelOf("piano"),
      sub: pInfo.sub,
      color: colorOf("piano"),
      x: X_SUB1,
      y: cursorY,
      w: NODE_W,
      h: NODE_H,
      kind: pInfo.kind,
    });
    cursorY += rowGap;

    // Other (+ optional other_2s)
    const otherStartY = cursorY;
    const otherChildren = hasOther
      ? (proj.passes["other_2s"]?.child_stems || ["other_synths", "other_pads"])
      : [];
    const otherSpan = Math.max(1, otherChildren.length);
    const otherY = otherStartY + ((otherSpan - 1) * rowGap) / 2;
    const oInfo = stemNodeSub("other");
    addNode({
      id: "other",
      label: labelOf("other"),
      sub: hasOther ? "Sub-split (2-Stem)" : oInfo.sub,
      color: colorOf("other"),
      x: X_SUB1,
      y: otherY,
      w: NODE_W,
      h: NODE_H,
      kind: hasOther ? "pass" : oInfo.kind,
    });
    if (hasOther) {
      otherChildren.forEach((cid, idx) => {
        const ci = stemNodeSub(cid);
        addNode({
          id: cid,
          label: labelOf(cid),
          sub: ci.sub,
          color: colorOf(cid),
          x: X_SUB2,
          y: otherStartY + idx * rowGap,
          w: NODE_W,
          h: NODE_H,
          kind: ci.kind,
        });
        edges.push({ id: `e_other_${cid}`, from: "other", to: cid, color: "#818cf8" });
      });
    }
    cursorY += otherSpan * rowGap;
    accEndY = cursorY - rowGap;

    const accY = (accStartY + accEndY) / 2;
    addNode({
      id: "accompaniment",
      label: labelOf("accompaniment"),
      sub: "Split (6-Stem)",
      color: colorOf("accompaniment"),
      x: X_ROOT,
      y: accY,
      w: NODE_W,
      h: NODE_H,
      kind: "pass",
    });
    edges.push(
      { id: "e_acc_g", from: "accompaniment", to: "guitar", color: "#38bdf8" },
      { id: "e_acc_p", from: "accompaniment", to: "piano", color: "#38bdf8" },
      { id: "e_acc_o", from: "accompaniment", to: "other", color: "#38bdf8" }
    );
  } else {
    const aInfo = stemNodeSub("accompaniment");
    addNode({
      id: "accompaniment",
      label: labelOf("accompaniment"),
      sub: aInfo.sub,
      color: colorOf("accompaniment"),
      x: X_ROOT,
      y: cursorY,
      w: NODE_W,
      h: NODE_H,
      kind: aInfo.kind,
    });
    cursorY += rowGap;
  }

  // Source node vertically centered
  const totalH = Math.max(240, cursorY + 24);
  const rootPass = proj.passes["root_4s"];
  const rootTake = rootPass?.takes.find((t) => t.take_id === rootPass.active_take);
  addNode({
    id: "original",
    label: "Original Audio",
    sub: `${formatTime(proj.duration_sec)} · ${rootTake?.model_id || "htdemucs"}`,
    color: "#38bdf8",
    x: X_SRC,
    y: totalH / 2 - NODE_H / 2,
    w: NODE_W,
    h: NODE_H,
    kind: "source",
  });
  for (const rid of ["vocals", "drums", "bass", "accompaniment"]) {
    edges.push({ id: `e_orig_${rid}`, from: "original", to: rid, color: "#475569" });
  }

  // Overlay refinement edges: Bleed Extractions, De-Reverbs, Rescues, Merges, Region Patches
  let hasRemovedSink = false;
  const maxColX = hasOther ? X_SUB2 : hasAccomp || hasVoc ? X_SUB1 : X_ROOT;

  let nextSinkY = 24;
  // Add custom stem lane nodes (carved from regions) in their own column
  const customEntries = Object.values(proj.custom_stems || {});
  if (customEntries.length > 0) {
    const customX = maxColX + 190;
    for (const cs of customEntries) {
      if (!nodeById.has(cs.id)) {
        const cInfo = stemNodeSub(cs.id);
        addNode({
          id: cs.id,
          label: labelOf(cs.id),
          sub: cInfo.kind === "stem" ? `${cInfo.sub} · Custom` : cInfo.sub,
          color: cs.color,
          x: customX,
          y: nextSinkY,
          w: NODE_W,
          h: NODE_H,
          kind: cInfo.kind,
        });
        nextSinkY += rowGap;
      }
    }
  }

  for (const ex of proj.bleed_extracts || []) {
    if (!nodeById.has(ex.source_stem)) continue;
    let toId = ex.destination_stem;
    if (!toId || !nodeById.has(toId)) {
      if (!hasRemovedSink) {
        addNode({
          id: "__removed__",
          label: "Removed Bleed",
          sub: "Gated to residual",
          color: "#f59e0b",
          x: maxColX + 190,
          y: nextSinkY,
          w: 138,
          h: 40,
          kind: "sink",
        });
        nextSinkY += rowGap;
        hasRemovedSink = true;
      }
      toId = "__removed__";
    }
    edges.push({
      id: `bleed_${ex.id}`,
      from: ex.source_stem,
      to: toId,
      color: "#f59e0b",
      dashed: true,
      curved: true,
      label: `− ${ex.bleed_type.replace("_", " ")}`,
    });
  }

  for (const dp of proj.dereverbs || []) {
    if (!nodeById.has(dp.source_stem)) continue;
    let toId = dp.destination_stem;
    if (!toId || !nodeById.has(toId)) {
      if (!hasRemovedSink) {
        addNode({
          id: "__removed__",
          label: "Removed Bleed",
          sub: "Gated to residual",
          color: "#f59e0b",
          x: maxColX + 190,
          y: nextSinkY,
          w: 138,
          h: 40,
          kind: "sink",
        });
        nextSinkY += rowGap;
        hasRemovedSink = true;
      }
      toId = "__removed__";
    }
    edges.push({
      id: `dereverb_${dp.id}`,
      from: dp.source_stem,
      to: toId,
      color: "#c084fc",
      dashed: true,
      curved: true,
      label: "De-Reverb",
    });
  }

  for (const r of proj.rescues || []) {
    if (!nodeById.has(r.target_stem)) continue;
    for (const d of r.donor_stems) {
      if (!nodeById.has(d)) continue;
      edges.push({
        id: `rescue_${r.id}_${d}`,
        from: d,
        to: r.target_stem,
        color: "#10b981",
        curved: true,
        label: `+ Rescue`,
      });
    }
  }

  for (const [fromId, toId] of Object.entries(proj.merges || {})) {
    if (!nodeById.has(fromId) || !nodeById.has(toId)) continue;
    edges.push({
      id: `merge_${fromId}_${toId}`,
      from: fromId,
      to: toId,
      color: "#c084fc",
      curved: true,
      label: "Merged",
    });
  }

  for (const p of Object.values(proj.passes)) {
    if (!p.enabled || !p.pass_id.startsWith("query_")) continue;
    const targetId = p.child_stems[0];
    if (!targetId || targetId === p.parent_stem) continue;
    if (!nodeById.has(p.parent_stem) || !nodeById.has(targetId)) continue;
    edges.push({
      id: `query_${p.pass_id}`,
      from: p.parent_stem,
      to: targetId,
      color: "#2dd4bf",
      dashed: true,
      curved: true,
      label: "AI Extract",
    });
  }

  for (const p of proj.patches || []) {
    if (!nodeById.has(p.from_stem) || !nodeById.has(p.to_stem)) continue;
    edges.push({
      id: `patch_${p.id}`,
      from: p.from_stem,
      to: p.to_stem,
      color: "#22d3ee",
      dashed: true,
      curved: true,
      label: `${p.start_sec.toFixed(0)}-${p.end_sec.toFixed(0)}s`,
    });
  }

  const finalH = Math.max(totalH, nextSinkY + 24);
  const totalW =
    hasRemovedSink || customEntries.length > 0 ? maxColX + 190 + NODE_W + 44 : maxColX + NODE_W + 44;
  return { nodes, edges, width: totalW, height: finalH };
}

export function HistoryModal() {
  const open = useStudioStore((s) => s.historyOpen);
  const current = useStudioStore((s) => s.current);
  const meta = useStudioStore((s) => s.meta);
  const setHistoryOpen = useStudioStore((s) => s.setHistoryOpen);
  const undo = useStudioStore((s) => s.undo);
  const redo = useStudioStore((s) => s.redo);

  if (!open || !current) return null;
  const proj = current.project;
  const stemMeta = meta?.stem_meta || {};
  const graph = buildPipelineGraph(proj, stemMeta);
  const nodeMap = new Map(graph.nodes.map((n) => [n.id, n]));
  const historyEntries = proj.history_entries || [];
  const appliedEntries = historyEntries.filter((h) => h.status === "applied");

  return (
    <div className="modal-backdrop">
      <div className="modal-box modal-xl">
        <div className="modal-header">
          <div>
            <h2>
              <History size={18} style={{ verticalAlign: "-3px", marginRight: 8 }} />
              Processing Pipeline &amp; History
            </h2>
            <p className="modal-sub">
              {proj.title} · {proj.active_stems.length} active stem{proj.active_stems.length === 1 ? "" : "s"} ·{" "}
              {appliedEntries.length} recorded edit{appliedEntries.length === 1 ? "" : "s"}
            </p>
          </div>
          <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
            <button
              className="btn btn-ghost"
              disabled={!proj.can_undo}
              onClick={undo}
              title={proj.can_undo ? `Undo: ${proj.undo_label}` : "Nothing to undo"}
            >
              <Undo2 size={14} />
              <span>Undo</span>
            </button>
            <button
              className="btn btn-ghost"
              disabled={!proj.can_redo}
              onClick={redo}
              title={proj.can_redo ? `Redo: ${proj.redo_label}` : "Nothing to redo"}
            >
              <Redo2 size={14} />
              <span>Redo</span>
            </button>
            <button className="btn btn-icon" onClick={() => setHistoryOpen(false)}>
              <X size={18} />
            </button>
          </div>
        </div>

        {/* VISUAL PIPELINE DIAGRAM */}
        <div className="pipeline-diagram-wrap">
          <svg
            width={graph.width}
            height={graph.height}
            viewBox={`0 0 ${graph.width} ${graph.height}`}
            className="pipeline-svg"
          >
            <defs>
              {["#475569", "#38bdf8", "#f472b6", "#818cf8", "#f59e0b", "#10b981", "#c084fc", "#22d3ee"].map(
                (col) => (
                  <marker
                    key={col}
                    id={`arr-${col.slice(1)}`}
                    viewBox="0 0 10 10"
                    refX="8"
                    refY="5"
                    markerWidth="6"
                    markerHeight="6"
                    orient="auto-start-reverse"
                  >
                    <path d="M 0 1 L 10 5 L 0 9 z" fill={col} />
                  </marker>
                )
              )}
            </defs>

            {/* Edges */}
            {graph.edges.map((e) => {
              const src = nodeMap.get(e.from);
              const dst = nodeMap.get(e.to);
              if (!src || !dst) return null;

              let d = "";
              let lx = 0;
              let ly = 0;

              if (e.curved) {
                // Arc along the right side of the columns so refinement arrows never obscure stem boxes
                const x1 = src.x + src.w;
                const y1 = src.y + src.h / 2;
                const x2 = dst.x + dst.w;
                const y2 = dst.y + dst.h / 2;
                const sameCol = Math.abs(src.x - dst.x) < 40;
                if (sameCol) {
                  const bulge = Math.max(x1, x2) + 46;
                  d = `M ${x1} ${y1} C ${bulge} ${y1}, ${bulge} ${y2}, ${x2} ${y2}`;
                  lx = bulge - 6;
                  ly = (y1 + y2) / 2;
                } else {
                  const tx = dst.x > src.x ? dst.x : dst.x + dst.w;
                  const cx = (x1 + tx) / 2;
                  d = `M ${x1} ${y1} C ${cx} ${y1}, ${cx} ${y2}, ${tx} ${y2}`;
                  lx = cx;
                  ly = (y1 + y2) / 2 - 6;
                }
              } else {
                const x1 = src.x + src.w;
                const y1 = src.y + src.h / 2;
                const x2 = dst.x;
                const y2 = dst.y + dst.h / 2;
                const cx = (x1 + x2) / 2;
                d = `M ${x1} ${y1} C ${cx} ${y1}, ${cx} ${y2}, ${x2} ${y2}`;
                lx = cx;
                ly = (y1 + y2) / 2 - 5;
              }

              return (
                <g key={e.id}>
                  <path
                    d={d}
                    fill="none"
                    stroke={e.color}
                    strokeWidth={e.curved ? 1.8 : 1.5}
                    strokeDasharray={e.dashed ? "5 3" : undefined}
                    markerEnd={`url(#arr-${e.color.slice(1)})`}
                    opacity={e.curved ? 0.92 : 0.72}
                  />
                  {e.label && (
                    <text
                      x={lx}
                      y={ly}
                      textAnchor="middle"
                      fill={e.color}
                      fontSize="10"
                      fontWeight="600"
                    >
                      {e.label}
                    </text>
                  )}
                </g>
              );
            })}

            {/* Nodes */}
            {graph.nodes.map((n) => {
              const isSup = n.kind === "suppressed";
              const isPass = n.kind === "pass";
              return (
                <g key={n.id} opacity={isSup ? 0.55 : 1}>
                  <rect
                    x={n.x}
                    y={n.y}
                    width={n.w}
                    height={n.h}
                    rx={8}
                    fill={
                      n.kind === "source"
                        ? "#132238"
                        : n.kind === "sink"
                        ? "#231a0d"
                        : isPass
                        ? "#111927"
                        : "#0f172a"
                    }
                    stroke={isSup ? "#475569" : n.color}
                    strokeWidth={n.kind === "stem" || n.kind === "source" ? 1.6 : 1.1}
                    strokeDasharray={isSup || isPass ? "4 3" : undefined}
                  />
                  <circle cx={n.x + 13} cy={n.y + 16} r={4} fill={n.color} />
                  <text x={n.x + 23} y={n.y + 19} fill="#f1f5f9" fontSize="11.5" fontWeight="600">
                    {n.label.length > 18 ? `${n.label.slice(0, 17)}…` : n.label}
                  </text>
                  {n.sub && (
                    <text x={n.x + 12} y={n.y + 34} fill="#94a3b8" fontSize="9.8">
                      {n.sub.length > 24 ? `${n.sub.slice(0, 23)}…` : n.sub}
                    </text>
                  )}
                </g>
              );
            })}
          </svg>
        </div>

        {/* DIAGRAM LEGEND */}
        <div className="pipeline-legend">
          <span><i style={{ background: "#38bdf8" }} /> Stem Split</span>
          <span><i style={{ background: "#f59e0b" }} /> Bleed Cleanup</span>
          <span><i style={{ background: "#10b981" }} /> Stem Rescue</span>
          <span><i style={{ background: "#c084fc" }} /> Full-Stem Merge</span>
          <span><i style={{ background: "#22d3ee" }} /> Region Move</span>
          <span><i style={{ background: "#64748b" }} /> Removed / Silent</span>
        </div>

        {/* LOWER SPLIT: ACTIVE RULES + CHRONOLOGICAL HISTORY LOG */}
        <div className="history-columns">
          <div className="history-panel">
            <h4>
              <Layers size={14} /> Active Non-Destructive Rules
            </h4>
            <div className="history-rule-list">
              {Object.values(proj.passes)
                .filter((p) => p.enabled)
                .map((p) => {
                  const tk = p.takes.find((t) => t.take_id === p.active_take);
                  return (
                    <div key={p.pass_id} className="history-rule-row">
                      <span className="rule-tag tag-split">Split</span>
                      <span>
                        <strong>{p.pass_id}</strong> ({tk?.model_label || p.active_take})
                        {p.wiener.debleed_gate > 0.01 ? ` · Gate ${Math.round(p.wiener.debleed_gate * 100)}%` : ""}
                      </span>
                    </div>
                  );
                })}
              {(proj.bleed_extracts || []).map((ex) => (
                <div key={ex.id} className="history-rule-row">
                  <span className="rule-tag tag-bleed">Bleed</span>
                  <span>{ex.label || `${ex.bleed_type} from ${ex.source_stem}`}</span>
                </div>
              ))}
              {(proj.dereverbs || []).map((dp) => (
                <div key={dp.id} className="history-rule-row">
                  <span className="rule-tag tag-merge">De-Reverb</span>
                  <span>{dp.label || `De-Reverb ${dp.source_stem}`}</span>
                </div>
              ))}
              {(proj.rescues || []).map((r) => (
                <div key={r.id} className="history-rule-row">
                  <span className="rule-tag tag-rescue">Rescue</span>
                  <span>{r.label || `Recover into ${r.target_stem}`}</span>
                </div>
              ))}
              {Object.entries(proj.merges || {}).map(([fromId, toId]) => (
                <div key={`${fromId}-${toId}`} className="history-rule-row">
                  <span className="rule-tag tag-merge">Merge</span>
                  <span>
                    {stemMeta[fromId]?.label || fromId} → {stemMeta[toId]?.label || toId}
                  </span>
                </div>
              ))}
              {(proj.patches || []).map((p) => (
                <div key={p.id} className="history-rule-row">
                  <span className="rule-tag tag-region">Region</span>
                  <span>
                    {formatTime(p.start_sec)}–{formatTime(p.end_sec)}: {p.from_stem} → {p.to_stem} ({p.band})
                  </span>
                </div>
              ))}
              {Object.values(proj.passes).filter((p) => p.enabled).length === 0 && (
                <div className="small-note">No splits or refinements applied yet — track is currently Full Mix (As-Is).</div>
              )}
            </div>
          </div>

          <div className="history-panel">
            <h4>
              <GitCommitHorizontal size={14} /> Chronological Edit Log
            </h4>
            {historyEntries.length === 0 ? (
              <div className="small-note">
                No edits recorded yet. Every split, bleed cleanup, rescue, merge, or fine-tune will appear here.
              </div>
            ) : (
              <ol className="history-log-list">
                {historyEntries.map((entry) => (
                  <li key={`${entry.step}-${entry.status}`} className={`history-log-item ${entry.status}`}>
                    <span className="history-step-num">{entry.step}</span>
                    <span className="history-step-desc">{entry.description}</span>
                    <span className={`history-step-badge ${entry.status}`}>
                      {entry.status === "applied" ? "Applied" : "Undone"}
                    </span>
                  </li>
                ))}
              </ol>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
