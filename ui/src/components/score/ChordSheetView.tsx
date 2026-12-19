import { Download, Lightbulb } from "lucide-react";
import { useState } from "react";
import { useStudioStore } from "../../store/useStudioStore";
import { ChordDetail, ChordSheetPayload, ChordVoicing, ScoreSheetMeta } from "../../types";

interface Props {
  projectId: string;
  meta: ScoreSheetMeta;
  chords: ChordSheetPayload;
}

const BEAT_LABELS = ["1", "&", "2", "&", "3", "&", "4", "&"];

function fmtMmSs(sec: number): string {
  const s = Math.max(0, Math.round(sec));
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
}

function ChordDiagramSvg({ label, v }: { label: string; v: ChordVoicing }) {
  const w = 78;
  const h = 86;
  const gx = 16;
  const gy = 25;
  const gw = 48;
  const gh = 48;
  const dx = gw / 5;
  const dy = gh / 4;

  return (
    <svg width={w} height={h} viewBox={`0 0 ${w} ${h}`} xmlns="http://www.w3.org/2000/svg">
      <text x={gx + gw / 2} y={12} textAnchor="middle" fontSize={12} fontWeight={700} fill="#0f172a">
        {label}
      </text>
      {v.base_fret === 1 ? (
        <line x1={gx - 1} y1={gy} x2={gx + gw + 1} y2={gy} stroke="#0f172a" strokeWidth={3} />
      ) : (
        <>
          <line x1={gx} y1={gy} x2={gx + gw} y2={gy} stroke="#64748b" strokeWidth={1} />
          <text x={gx - 3} y={gy + dy * 0.7} textAnchor="end" fontSize={8.5} fontWeight={700} fill="#0284c7">
            {v.base_fret}fr
          </text>
        </>
      )}
      {[1, 2, 3, 4].map((f) => (
        <line
          key={f}
          x1={gx}
          y1={gy + f * dy}
          x2={gx + gw}
          y2={gy + f * dy}
          stroke="#94a3b8"
          strokeWidth={0.9}
        />
      ))}
      {[0, 1, 2, 3, 4, 5].map((s) => (
        <line
          key={s}
          x1={gx + s * dx}
          y1={gy}
          x2={gx + s * dx}
          y2={gy + gh}
          stroke="#64748b"
          strokeWidth={s < 3 ? 1.1 : 0.8}
        />
      ))}
      {v.barre && (() => {
        const [bf, sf, st] = v.barre;
        const rel = bf - v.base_fret + 1;
        if (rel < 1 || rel > 4) return null;
        const by = gy + (rel - 0.5) * dy;
        return (
          <rect
            x={gx + sf * dx - 4}
            y={by - 3.5}
            width={(st - sf) * dx + 8}
            height={7}
            rx={3.5}
            fill="#0f172a"
          />
        );
      })()}
      {v.frets.map((f, s) => {
        const sx = gx + s * dx;
        if (f === -1) {
          return (
            <text key={s} x={sx} y={gy - 4} textAnchor="middle" fontSize={9} fontWeight={700} fill="#b91c1c">
              x
            </text>
          );
        }
        if (f === 0) {
          return (
            <circle key={s} cx={sx} cy={gy - 6} r={3} fill="none" stroke="#0f172a" strokeWidth={1.2} />
          );
        }
        const rel = f - v.base_fret + 1;
        if (rel < 1 || rel > 4) return null;
        return <circle key={s} cx={sx} cy={gy + (rel - 0.5) * dy} r={3.8} fill="#0f172a" />;
      })}
    </svg>
  );
}

export function ChordSheetView({ projectId, meta, chords }: Props) {
  const playheadSec = useStudioStore((s) => s.playheadSec);
  const playing = useStudioStore((s) => s.playing);
  const scoreWorkspace = useStudioStore((s) => s.scoreWorkspace);
  const updateScoreSheet = useStudioStore((s) => s.updateScoreSheet);
  const playScoreFromSec = useStudioStore((s) => s.playScoreFromSec);

  const [editingBar, setEditingBar] = useState<number | null>(null);
  const [editValue, setEditValue] = useState<string>("");

  const exportBase = `/api/projects/${encodeURIComponent(projectId)}/score/sheets/${encodeURIComponent(meta.id)}/export`;

  const commitBarEdit = async (barIdx: number) => {
    setEditingBar(null);
    const nextOv = { ...(meta.settings.chord_overrides || {}) };
    const trimmed = editValue.trim();
    if (!trimmed) {
      delete nextOv[String(barIdx)];
    } else {
      nextOv[String(barIdx)] = trimmed;
    }
    await updateScoreSheet(meta.id, { chord_overrides: nextOv });
  };

  return (
    <div className="score-sheet-content">
      <div className="score-toolbar">
        <div className="score-toolbar-left">
          <label className="score-inline-field">
            <span>Capo</span>
            <select
              value={meta.settings.capo}
              onChange={(e) => updateScoreSheet(meta.id, { capo: Number(e.target.value) })}
            >
              {[0, 1, 2, 3, 4, 5, 6, 7].map((c) => (
                <option key={c} value={c}>{c === 0 ? "No Capo (0)" : `Fret ${c}`}</option>
              ))}
            </select>
          </label>
          <label className="score-inline-field">
            <span>Detail</span>
            <select
              value={meta.settings.chord_detail}
              onChange={(e) => updateScoreSheet(meta.id, { chord_detail: e.target.value as ChordDetail })}
            >
              {(scoreWorkspace?.chord_details || []).map((d) => (
                <option key={d.id} value={d.id}>{d.label}</option>
              ))}
            </select>
          </label>
        </div>
        <div className="score-toolbar-right">
          <a className="btn btn-outline btn-sm" href={`${exportBase}/chords.pdf`} download>
            <Download size={13} /> Chords PDF
          </a>
          <a className="btn btn-ghost btn-sm" href={`${exportBase}/chords.txt`} download>
            <Download size={13} /> .TXT
          </a>
        </div>
      </div>

      {chords.applied_capo > 0 ? (
        <div className="score-capo-banner applied">
          <span>
            <strong>Capo Fret {chords.applied_capo} Applied</strong> — displaying played shapes (Concert key: {chords.key_name})
          </span>
          <button
            className="btn btn-sm btn-ghost"
            onClick={() => updateScoreSheet(meta.id, { capo: 0 })}
          >
            Reset to Concert Pitch
          </button>
        </div>
      ) : chords.suggested_capo > 0 ? (
        <div className="score-capo-banner">
          <span style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
            <Lightbulb size={14} /> <strong>Capo Tip:</strong> {chords.capo_note}
          </span>
          <button
            className="btn btn-sm btn-outline"
            onClick={() => updateScoreSheet(meta.id, { capo: chords.suggested_capo })}
          >
            Apply Capo {chords.suggested_capo}
          </button>
        </div>
      ) : null}

      <div className="score-strum-box">
        <div>
          <div className="score-strum-title">PRIMARY STRUMMING PATTERN ({chords.stem_label})</div>
          <div className="score-strum-meta">
            Feel: {chords.primary_feel} · Key: {chords.key_name} · {chords.bpm} BPM · {chords.total_bars} bars
          </div>
        </div>
        <div className="score-strum-grid">
          {chords.primary_strum.map((sym, i) => {
            const arrow = sym === "D" ? "↓" : sym === "U" ? "↑" : sym === "x" ? "✕" : "·";
            return (
              <div key={i} className="score-strum-slot">
                <span className="score-strum-beat">{BEAT_LABELS[i]}</span>
                <span className={`score-strum-sym sym-${sym === "-" ? "rest" : sym}`}>
                  {arrow} {sym === "-" ? "" : sym}
                </span>
              </div>
            );
          })}
        </div>
      </div>

      {chords.unique_chords.length > 0 && (
        <div className="score-chord-diagrams">
          {chords.unique_chords.map((item) => (
            <div key={item.label} className="score-chord-card">
              <ChordDiagramSvg label={item.label} v={item.voicing} />
            </div>
          ))}
        </div>
      )}

      <div className="score-hint">
        Click any bar to jump playback · Double-click a bar to override its chord(s) (leave blank to reset)
      </div>

      <div className="score-sections">
        {chords.sections.map((sec) => (
          <div key={`${sec.name}-${sec.start_bar}`} className="score-sec-block">
            <div className="score-sec-head">
              <span>
                <strong>{sec.name}</strong>{" "}
                <span className="muted-sm">
                  (Bars {sec.start_bar + 1}–{sec.end_bar} · {fmtMmSs(sec.start_sec)}–{fmtMmSs(sec.end_sec)})
                </span>
              </span>
              <span className="score-sec-strum">Strum: {sec.strum_pattern.join(" ")}</span>
            </div>
            <div className="score-sec-bars">
              {sec.bars.map((b) => {
                const isActive = (playing || playheadSec > 0) && playheadSec >= b.start_sec && playheadSec < b.end_sec;
                const isOverridden = Boolean(meta.settings.chord_overrides?.[String(b.bar_idx)]);
                const isEditing = editingBar === b.bar_idx;

                return (
                  <div
                    key={b.bar_idx}
                    className={`score-bar-cell ${isActive ? "is-playing" : ""} ${isOverridden ? "is-edited" : ""}`}
                    onClick={() => {
                      if (!isEditing) playScoreFromSec(b.start_sec, meta.stem_id);
                    }}
                    onDoubleClick={(e) => {
                      e.stopPropagation();
                      setEditingBar(b.bar_idx);
                      setEditValue(b.chords.join(" / "));
                    }}
                    title="Click to jump · Double-click to edit chord"
                  >
                    <span className="score-bar-num">B{b.bar_idx + 1}</span>
                    {isEditing ? (
                      <input
                        className="score-bar-input"
                        autoFocus
                        value={editValue}
                        onClick={(e) => e.stopPropagation()}
                        onChange={(e) => setEditValue(e.target.value)}
                        onBlur={() => commitBarEdit(b.bar_idx)}
                        onKeyDown={(e) => {
                          if (e.key === "Enter") {
                            e.preventDefault();
                            void commitBarEdit(b.bar_idx);
                          } else if (e.key === "Escape") {
                            setEditingBar(null);
                          }
                        }}
                      />
                    ) : (
                      <div className="score-bar-chords">
                        {b.chords.map((c, idx) => (
                          <span key={idx} className="score-bar-chord-wrap">
                            {idx > 0 && <span className="score-bar-div">/</span>}
                            <span className={`score-bar-chord ${c === "N.C." ? "nc" : ""}`}>{c}</span>
                          </span>
                        ))}
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}
