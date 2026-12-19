import { Download } from "lucide-react";
import { useState } from "react";
import { useStudioStore } from "../../store/useStudioStore";
import { ScoreSheetMeta, TabEventInfo, TabMode, TabPayload } from "../../types";

interface Props {
  projectId: string;
  meta: ScoreSheetMeta;
  tab: TabPayload;
}

const NOTE_STEPS: Record<string, number> = { C: 0, D: 1, E: 2, F: 3, G: 4, A: 5, B: 6 };
const PITCH_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];

export function TabSheetView({ projectId, meta, tab }: Props) {
  const playheadSec = useStudioStore((s) => s.playheadSec);
  const playing = useStudioStore((s) => s.playing);
  const scoreWorkspace = useStudioStore((s) => s.scoreWorkspace);
  const updateScoreSheet = useStudioStore((s) => s.updateScoreSheet);
  const playScoreFromSec = useStudioStore((s) => s.playScoreFromSec);

  const [showStaff, setShowStaff] = useState(false);

  const exportBase = `/api/projects/${encodeURIComponent(projectId)}/score/sheets/${encodeURIComponent(meta.id)}/export`;
  const isBass = tab.instrument === "Bass";

  const nStr = tab.string_names.length;
  const W = 940;
  const padX = 28;
  const barW = (W - padX - 10) / 4;
  const strGap = 12;
  const tabH = (nStr - 1) * strGap;
  const notH = showStaff ? 68 : 0;

  const systems: (typeof tab.bars)[] = [];
  for (let i = 0; i < tab.bars.length; i += 4) {
    const chunk = tab.bars.slice(i, i + 4);
    if (chunk.some((b) => b.events.length > 0)) {
      systems.push(chunk);
    }
  }

  return (
    <div className="score-sheet-content">
      <div className="score-toolbar">
        <div className="score-toolbar-left">
          <label className="score-inline-field">
            <span>Tuning</span>
            <select
              value={meta.settings.tuning}
              onChange={(e) => updateScoreSheet(meta.id, { tuning: e.target.value })}
            >
              {(scoreWorkspace?.tunings || []).map((t) => (
                <option key={t.id} value={t.id}>{t.label}</option>
              ))}
            </select>
          </label>
          {!isBass && (
            <label className="score-inline-field">
              <span>Capo</span>
              <select
                value={meta.settings.capo}
                onChange={(e) => updateScoreSheet(meta.id, { capo: Number(e.target.value) })}
              >
                {[0, 1, 2, 3, 4, 5, 6, 7].map((c) => (
                  <option key={c} value={c}>{c === 0 ? "No Capo" : `Fret ${c}`}</option>
                ))}
              </select>
            </label>
          )}
          <label className="score-inline-field">
            <span>Mode</span>
            <select
              value={meta.settings.tab_mode}
              onChange={(e) => updateScoreSheet(meta.id, { tab_mode: e.target.value as TabMode })}
            >
              {(scoreWorkspace?.tab_modes || []).map((m) => (
                <option key={m.id} value={m.id}>{m.label}</option>
              ))}
            </select>
          </label>
          <label className="score-check-field">
            <input
              type="checkbox"
              checked={showStaff}
              onChange={(e) => setShowStaff(e.target.checked)}
            />
            <span>Show Staff Above TAB</span>
          </label>
        </div>

        <div className="score-toolbar-right">
          <a className="btn btn-outline btn-sm" href={`${exportBase}/tab.pdf`} download>
            <Download size={13} /> TAB PDF
          </a>
          <a className="btn btn-ghost btn-sm" href={`${exportBase}/notation_tab.pdf`} download>
            <Download size={13} /> Notation+TAB
          </a>
          <a className="btn btn-ghost btn-sm" href={`${exportBase}/tab.txt`} download>
            <Download size={13} /> .TXT
          </a>
          <a className="btn btn-ghost btn-sm" href={`${exportBase}/score.musicxml`} download>
            <Download size={13} /> MusicXML
          </a>
        </div>
      </div>

      <div className="score-hint">
        {tab.tuning_label} · {tab.capo > 0 ? `Capo Fret ${tab.capo} · ` : ""}
        {tab.key_name} · {tab.bpm} BPM · {tab.note_count} transcribed notes · Click any bar to jump playback
      </div>

      {systems.length === 0 ? (
        <div className="score-empty-tab">
          No notes were detected in this stem. Try switching Transcription Mode or check that the stem has audible notes.
        </div>
      ) : (
        <div className="score-paper-wrap">
          {systems.map((chunk, sysIdx) => {
            const H = 22 + notH + tabH + 16;
            const nyTop = 30;
            const lg = 7.5;
            const nyBot = nyTop + 4 * lg;
            const octShift = tab.instrument === "Guitar" ? 12 : 0;
            const refDia = tab.clef === "bass" ? 18 : 30;
            const tyTop = 22 + notH;
            const tyBot = tyTop + tabH;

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
                      <text x={bx + 4} y={12} fontSize={9.5} fill="#64748b" fontFamily="monospace">
                        B{b.bar_idx + 1}
                      </text>
                      {b.chords.length > 0 && b.chords[0] !== "N.C." && (
                        <text x={bx + 28} y={13} fontSize={11.5} fontWeight={700} fill="#0284c7">
                          {b.chords[0]}
                        </text>
                      )}
                      {b.chords.length > 1 && b.chords[1] !== "N.C." && (
                        <text x={bx + barW * 0.5 + 4} y={13} fontSize={11} fontWeight={700} fill="#0284c7">
                          {b.chords[1]}
                        </text>
                      )}
                    </g>
                  );
                })}

                {showStaff && (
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
                    <text x={8} y={nyTop + 22} fontSize={16} fontWeight={700} fill="#0f172a">
                      {tab.clef === "bass" ? "𝄢" : "𝄞"}
                    </text>
                    {chunk.map((b, ci) => {
                      const bx = padX + ci * barW;
                      const byStep: Record<number, TabEventInfo[]> = {};
                      for (const ev of b.events) {
                        (byStep[ev.step] ||= []).push(ev);
                      }
                      return (
                        <g key={b.bar_idx}>
                          <line x1={bx} y1={nyTop} x2={bx} y2={nyBot} stroke="#0f172a" strokeWidth={1} />
                          {Object.entries(byStep).map(([st, evs]) => {
                            const nx = bx + 12 + (Number(st) / 16) * (barW - 20);
                            const ys: number[] = [];
                            const heads = evs.map((ev, ei) => {
                              const m = ev.midi + octShift;
                              const nm = PITCH_NAMES[m % 12];
                              const oct = Math.floor(m / 12) - 1;
                              const dia = oct * 7 + (NOTE_STEPS[nm[0]] ?? 0);
                              const pos = Math.max(-4, Math.min(12, dia - refDia));
                              const py = nyBot - pos * (lg * 0.5);
                              ys.push(py);
                              const hollow = ev.length >= 8;
                              return (
                                <g key={ei}>
                                  {nm.length > 1 && (
                                    <text x={nx - 9} y={py + 3} fontSize={9} fontWeight={700} fill="#0f172a">
                                      #
                                    </text>
                                  )}
                                  <ellipse
                                    cx={nx}
                                    cy={py}
                                    rx={3.8}
                                    ry={2.8}
                                    fill={hollow ? "#fff" : "#0f172a"}
                                    stroke="#0f172a"
                                    strokeWidth={1.2}
                                  />
                                </g>
                              );
                            });
                            const avg = ys.reduce((a, c) => a + c, 0) / Math.max(1, ys.length);
                            const stemUp = avg > nyTop + 2 * lg;
                            return (
                              <g key={st}>
                                {heads}
                                {ys.length > 0 && (
                                  <line
                                    x1={stemUp ? nx + 3.5 : nx - 3.5}
                                    y1={stemUp ? Math.max(...ys) : Math.min(...ys)}
                                    x2={stemUp ? nx + 3.5 : nx - 3.5}
                                    y2={stemUp ? Math.min(...ys) - 18 : Math.max(...ys) + 18}
                                    stroke="#0f172a"
                                    strokeWidth={1}
                                  />
                                )}
                              </g>
                            );
                          })}
                        </g>
                      );
                    })}
                    <line x1={W - 10} y1={nyTop} x2={W - 10} y2={nyBot} stroke="#0f172a" strokeWidth={1.4} />
                  </g>
                )}

                <g>
                  {tab.string_names.map((sn, s) => {
                    const sy = tyTop + s * strGap;
                    return (
                      <g key={s}>
                        <line x1={6} y1={sy} x2={W - 10} y2={sy} stroke="#94a3b8" strokeWidth={1} />
                        <text x={8} y={sy + 3.5} fontSize={10} fontWeight={700} fill="#334155" fontFamily="monospace">
                          {sn}
                        </text>
                      </g>
                    );
                  })}
                  {chunk.map((b, ci) => {
                    const bx = padX + ci * barW;
                    return (
                      <g key={b.bar_idx}>
                        <line x1={bx} y1={tyTop} x2={bx} y2={tyBot} stroke="#0f172a" strokeWidth={1} />
                        {b.events.map((ev, ei) => {
                          const nx = bx + 12 + (ev.step / 16) * (barW - 20);
                          const sy = tyTop + ev.string * strGap;
                          const tok = `${ev.tech || ""}${ev.fret}`;
                          const bw = Math.max(10, tok.length * 6.5 + 4);
                          return (
                            <g key={ei}>
                              <rect x={nx - bw / 2} y={sy - 5} width={bw} height={10} fill="#ffffff" />
                              <text
                                x={nx}
                                y={sy + 3.5}
                                textAnchor="middle"
                                fontSize={10.5}
                                fontWeight={700}
                                fill="#0f172a"
                                fontFamily="monospace"
                              >
                                {tok}
                              </text>
                            </g>
                          );
                        })}
                      </g>
                    );
                  })}
                  <line x1={W - 10} y1={tyTop} x2={W - 10} y2={tyBot} stroke="#0f172a" strokeWidth={1.4} />
                </g>
              </svg>
            );
          })}
        </div>
      )}
    </div>
  );
}
