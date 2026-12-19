import { Download } from "lucide-react";
import { useState } from "react";
import { useStudioStore } from "../../store/useStudioStore";
import {
  DrumHitInfo,
  DrumKitMode,
  DrumPieceMeta,
  DrumSensitivity,
  DrumSheetPayload,
  ScoreSheetMeta,
} from "../../types";

interface Props {
  projectId: string;
  meta: ScoreSheetMeta;
  drums: DrumSheetPayload;
}

type DrumViewMode = "both" | "staff" | "tab";

const COUNTS_16 = ["1", "e", "&", "a", "2", "e", "&", "a", "3", "e", "&", "a", "4", "e", "&", "a"];

function XNotehead({ cx, cy, r = 3.2, circled = false }: { cx: number; cy: number; r?: number; circled?: boolean }) {
  return (
    <g>
      <line x1={cx - r} y1={cy - r} x2={cx + r} y2={cy + r} stroke="#0f172a" strokeWidth={1.5} />
      <line x1={cx - r} y1={cy + r} x2={cx + r} y2={cy - r} stroke="#0f172a" strokeWidth={1.5} />
      {circled && <circle cx={cx} cy={cy} r={r + 2.1} fill="none" stroke="#0f172a" strokeWidth={1.1} />}
    </g>
  );
}

export function DrumSheetView({ projectId, meta, drums }: Props) {
  const playheadSec = useStudioStore((s) => s.playheadSec);
  const playing = useStudioStore((s) => s.playing);
  const scoreWorkspace = useStudioStore((s) => s.scoreWorkspace);
  const updateScoreSheet = useStudioStore((s) => s.updateScoreSheet);
  const playScoreFromSec = useStudioStore((s) => s.playScoreFromSec);

  const [viewMode, setViewMode] = useState<DrumViewMode>("both");

  const includeStaff = viewMode === "both" || viewMode === "staff";
  const includeTab = viewMode === "both" || viewMode === "tab";
  const exportBase = `/api/projects/${encodeURIComponent(projectId)}/score/sheets/${encodeURIComponent(meta.id)}/export`;

  const piecesMeta: DrumPieceMeta[] = drums.pieces_meta || [];
  const metaById: Record<string, DrumPieceMeta> = {};
  for (const pm of piecesMeta) metaById[pm.id] = pm;

  const W = 940;
  const padX = 32;
  const barW = (W - padX - 10) / 4;
  const lg = 7.6;
  const staffH = 4 * lg;
  const tabRowGap = 13;
  const tabH = Math.max(0, piecesMeta.length - 1) * tabRowGap;

  const systems: (typeof drums.bars)[] = [];
  for (let i = 0; i < drums.bars.length; i += 4) {
    const chunk = drums.bars.slice(i, i + 4);
    if (chunk.some((b) => b.hits.length > 0)) {
      systems.push(chunk);
    }
  }

  return (
    <div className="score-sheet-content">
      <div className="score-toolbar">
        <div className="score-toolbar-left">
          <div className="mode-toggle" role="group" aria-label="Drum Notation Format">
            <button
              className={`mode-btn ${viewMode === "both" ? "active" : ""}`}
              onClick={() => setViewMode("both")}
            >
              Staff + TAB
            </button>
            <button
              className={`mode-btn ${viewMode === "staff" ? "active" : ""}`}
              onClick={() => setViewMode("staff")}
            >
              5-Line Staff
            </button>
            <button
              className={`mode-btn ${viewMode === "tab" ? "active" : ""}`}
              onClick={() => setViewMode("tab")}
            >
              Drum TAB
            </button>
          </div>

          <label className="score-inline-field">
            <span>Sensitivity</span>
            <select
              value={meta.settings.drum_sensitivity || "standard"}
              onChange={(e) =>
                updateScoreSheet(meta.id, { drum_sensitivity: e.target.value as DrumSensitivity })
              }
            >
              {(scoreWorkspace?.drum_sensitivities || [
                { id: "tight", label: "Tight (Core Groove Only)" },
                { id: "standard", label: "Standard (Balanced Kit)" },
                { id: "detailed", label: "Detailed (Includes Ghost Notes)" },
              ]).map((d) => (
                <option key={d.id} value={d.id}>{d.label}</option>
              ))}
            </select>
          </label>

          <label className="score-inline-field">
            <span>Kit</span>
            <select
              value={meta.settings.drum_kit_mode || "full"}
              onChange={(e) =>
                updateScoreSheet(meta.id, { drum_kit_mode: e.target.value as DrumKitMode })
              }
            >
              {(scoreWorkspace?.drum_kit_modes || [
                { id: "full", label: "Full Kit (Cymbals + Toms)" },
                { id: "core", label: "Core 4-Piece (Crash/HH/Snare/Kick)" },
              ]).map((m) => (
                <option key={m.id} value={m.id}>{m.label}</option>
              ))}
            </select>
          </label>
        </div>

        <div className="score-toolbar-right">
          <a className="btn btn-outline btn-sm" href={`${exportBase}/drums_both.pdf`} download>
            <Download size={13} /> Staff+TAB PDF
          </a>
          <a className="btn btn-ghost btn-sm" href={`${exportBase}/drums_staff.pdf`} download>
            <Download size={13} /> Staff PDF
          </a>
          <a className="btn btn-ghost btn-sm" href={`${exportBase}/drums_tab.pdf`} download>
            <Download size={13} /> TAB PDF
          </a>
          <a className="btn btn-ghost btn-sm" href={`${exportBase}/drums.txt`} download>
            <Download size={13} /> .TXT
          </a>
          <a className="btn btn-ghost btn-sm" href={`${exportBase}/drums.musicxml`} download>
            <Download size={13} /> MusicXML
          </a>
        </div>
      </div>

      {/* Primary 1-Bar Groove & Plain-English Legend */}
      <div className="score-drum-groove-card">
        <div className="score-drum-groove-left">
          <div className="score-strum-title">PRIMARY 1-BAR GROOVE ({drums.stem_label})</div>
          <div className="score-strum-meta">
            Feel: {drums.primary_feel} · {drums.bpm} BPM · {drums.time_sig} · {drums.total_bars} bars ·{" "}
            {drums.hit_count} detected hits
          </div>
          <div className="score-drum-legend">
            <span><strong>X</strong> Crash</span>
            <span><strong>x</strong> Closed HH / Ride</span>
            <span><strong>o</strong> Drum Hit / Open HH</span>
            <span><strong>O</strong> Accented Hit</span>
            <span><strong>g</strong> Ghost Snare</span>
          </div>
        </div>

        <div className="score-drum-mini-grid">
          <div className="score-drum-mini-row score-drum-mini-hdr">
            <span className="score-drum-mini-code" />
            {COUNTS_16.map((c, idx) => (
              <span key={idx} className={idx % 4 === 0 ? "is-beat" : ""}>{c}</span>
            ))}
          </div>
          {piecesMeta.slice(0, 5).map((pm) => {
            const vals = drums.primary_groove[pm.id] || Array(16).fill("-");
            return (
              <div key={pm.id} className="score-drum-mini-row">
                <span className="score-drum-mini-code">{pm.code}</span>
                {vals.map((sym, idx) => (
                  <span
                    key={idx}
                    className={`score-drum-mini-cell ${sym !== "-" ? "has-hit" : ""} ${sym === "X" || sym === "O" ? "is-accent" : ""}`}
                  >
                    {sym}
                  </span>
                ))}
              </div>
            );
          })}
        </div>
      </div>

      <div className="score-hint">
        Click any bar to jump playback · Hands stem up, Kick stems down · <strong>×</strong> = cymbals, solid dot = drums
      </div>

      {systems.length === 0 ? (
        <div className="score-empty-tab">
          No drum hits matched this sensitivity setting. Try switching Sensitivity to{" "}
          <strong>Detailed</strong> or verify the Drums stem is audible.
        </div>
      ) : (
        <div className="score-paper-wrap">
          {systems.map((chunk, sysIdx) => {
            const nyTop = 32;
            const nyBot = nyTop + staffH;
            const tyTop = includeStaff ? nyBot + 30 : 34;
            const tyBot = tyTop + tabH;
            const H = (includeTab ? tyBot + 16 : nyBot + 22);

            return (
              <svg
                key={sysIdx}
                className="score-svg-sys"
                viewBox={`0 0 ${W} ${H}`}
                xmlns="http://www.w3.org/2000/svg"
              >
                {chunk.map((b, ci) => {
                  const bx = padX + ci * barW;
                  const isActive =
                    (playing || playheadSec > 0) && playheadSec >= b.start_sec && playheadSec < b.end_sec;
                  return (
                    <g key={b.bar_idx}>
                      <rect
                        className={`score-svg-bar-hit ${isActive ? "is-playing" : ""}`}
                        x={bx}
                        y={0}
                        width={barW}
                        height={H}
                        onClick={() => playScoreFromSec(b.start_sec, meta.stem_id)}
                      />
                      <text x={bx + 4} y={13} fontSize={9.5} fontWeight={700} fill="#475569" fontFamily="monospace">
                        B{b.bar_idx + 1}
                      </text>
                    </g>
                  );
                })}

                {includeStaff && (
                  <g>
                    {[0, 1, 2, 3, 4].map((i) => (
                      <line
                        key={i}
                        x1={6}
                        y1={nyTop + i * lg}
                        x2={W - 10}
                        y2={nyTop + i * lg}
                        stroke="#64748b"
                        strokeWidth={0.9}
                      />
                    ))}
                    {/* Percussion clef (two vertical bars) */}
                    <rect x={10} y={nyTop + lg} width={3.2} height={2 * lg} fill="#0f172a" />
                    <rect x={16} y={nyTop + lg} width={3.2} height={2 * lg} fill="#0f172a" />

                    {chunk.map((b, ci) => {
                      const bx = padX + ci * barW;
                      const handsByStep: Record<number, DrumHitInfo[]> = {};
                      const feetByStep: Record<number, DrumHitInfo[]> = {};
                      for (const h of b.hits) {
                        const pm = metaById[h.piece];
                        if (!pm) continue;
                        if (pm.voice === "feet") (feetByStep[h.step] ||= []).push(h);
                        else (handsByStep[h.step] ||= []).push(h);
                      }

                      return (
                        <g key={b.bar_idx}>
                          <line x1={bx} y1={nyTop} x2={bx} y2={nyBot} stroke="#0f172a" strokeWidth={1} />
                          {Object.entries(handsByStep).map(([st, hs]) => {
                            const nx = bx + 11 + (Number(st) / 16) * (barW - 18);
                            const ys: number[] = [];
                            const heads = hs.map((h, hi) => {
                              const pm = metaById[h.piece];
                              const py = nyBot - pm.staff_pos * (lg * 0.5);
                              ys.push(py);
                              return (
                                <g key={hi}>
                                  {pm.staff_pos > 8 && (
                                    <line
                                      x1={nx - 6}
                                      y1={nyTop - lg}
                                      x2={nx + 6}
                                      y2={nyTop - lg}
                                      stroke="#64748b"
                                      strokeWidth={0.8}
                                    />
                                  )}
                                  {pm.notehead === "x_circle" ? (
                                    <XNotehead cx={nx} cy={py} circled />
                                  ) : pm.notehead === "x" ? (
                                    <g>
                                      <XNotehead cx={nx} cy={py} />
                                      {h.piece === "hihat" && h.symbol === "o" && (
                                        <circle cx={nx} cy={py - 7.5} r={2.5} fill="none" stroke="#0284c7" strokeWidth={1.1} />
                                      )}
                                    </g>
                                  ) : (
                                    <g>
                                      <ellipse cx={nx} cy={py} rx={3.6} ry={2.7} fill="#0f172a" />
                                      {h.symbol === "g" && (
                                        <g>
                                          <text x={nx - 7.5} y={py + 3} fontSize={9} fill="#475569">(</text>
                                          <text x={nx + 4.5} y={py + 3} fontSize={9} fill="#475569">)</text>
                                        </g>
                                      )}
                                    </g>
                                  )}
                                  {h.symbol === "O" && (
                                    <text x={nx} y={py - 8} textAnchor="middle" fontSize={10} fontWeight={700} fill="#0284c7">
                                      &gt;
                                    </text>
                                  )}
                                </g>
                              );
                            });
                            return (
                              <g key={st}>
                                {heads}
                                {ys.length > 0 && (
                                  <line
                                    x1={nx + 3.4}
                                    y1={Math.max(...ys)}
                                    x2={nx + 3.4}
                                    y2={Math.min(...ys) - 15}
                                    stroke="#0f172a"
                                    strokeWidth={1}
                                  />
                                )}
                              </g>
                            );
                          })}

                          {Object.entries(feetByStep).map(([st, fs]) => {
                            const nx = bx + 11 + (Number(st) / 16) * (barW - 18);
                            return (
                              <g key={`f-${st}`}>
                                {fs.map((h, fi) => {
                                  const pm = metaById[h.piece];
                                  const py = nyBot - pm.staff_pos * (lg * 0.5);
                                  return (
                                    <g key={fi}>
                                      <ellipse cx={nx} cy={py} rx={3.6} ry={2.7} fill="#0f172a" />
                                      <line x1={nx - 3.4} y1={py} x2={nx - 3.4} y2={py + 15} stroke="#0f172a" strokeWidth={1} />
                                    </g>
                                  );
                                })}
                              </g>
                            );
                          })}
                        </g>
                      );
                    })}
                    <line x1={W - 10} y1={nyTop} x2={W - 10} y2={nyBot} stroke="#0f172a" strokeWidth={1.4} />
                  </g>
                )}

                {includeTab && (
                  <g>
                    {piecesMeta.map((pm, ri) => {
                      const sy = tyTop + ri * tabRowGap;
                      return (
                        <g key={pm.id}>
                          <line x1={6} y1={sy} x2={W - 10} y2={sy} stroke="#cbd5e1" strokeWidth={1} />
                          <text x={8} y={sy + 3.5} fontSize={9.5} fontWeight={700} fill="#334155" fontFamily="monospace">
                            {pm.code}
                          </text>
                        </g>
                      );
                    })}

                    {chunk.map((b, ci) => {
                      const bx = padX + ci * barW;
                      return (
                        <g key={b.bar_idx}>
                          <line x1={bx} y1={tyTop} x2={bx} y2={tyBot} stroke="#0f172a" strokeWidth={1} />
                          {COUNTS_16.map((cnt, si) => (
                            <text
                              key={si}
                              x={bx + 11 + (si / 16) * (barW - 18)}
                              y={tyTop - 7}
                              textAnchor="middle"
                              fontSize={7.5}
                              fontWeight={si % 4 === 0 ? 700 : 400}
                              fill={si % 4 === 0 ? "#334155" : "#94a3b8"}
                              fontFamily="monospace"
                            >
                              {cnt}
                            </text>
                          ))}
                          {b.hits.map((h, hi) => {
                            const ri = piecesMeta.findIndex((p) => p.id === h.piece);
                            if (ri < 0) return null;
                            const nx = bx + 11 + (h.step / 16) * (barW - 18);
                            const sy = tyTop + ri * tabRowGap;
                            const isAcc = h.symbol === "X" || h.symbol === "O";
                            return (
                              <g key={hi}>
                                <rect x={nx - 5.5} y={sy - 5} width={11} height={10} fill="#ffffff" />
                                <text
                                  x={nx}
                                  y={sy + 3.5}
                                  textAnchor="middle"
                                  fontSize={10.5}
                                  fontWeight={700}
                                  fill={isAcc ? "#0284c7" : "#0f172a"}
                                  fontFamily="monospace"
                                >
                                  {h.symbol}
                                </text>
                              </g>
                            );
                          })}
                        </g>
                      );
                    })}
                    <line x1={W - 10} y1={tyTop} x2={W - 10} y2={tyBot} stroke="#0f172a" strokeWidth={1.4} />
                  </g>
                )}
              </svg>
            );
          })}
        </div>
      )}
    </div>
  );
}
