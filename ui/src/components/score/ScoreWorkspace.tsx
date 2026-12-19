import { AlertTriangle, CheckCircle2, Music, Pause, Play, Plus, Square, Trash2 } from "lucide-react";
import { useEffect } from "react";
import { useStudioStore } from "../../store/useStudioStore";
import { KeyMode } from "../../types";
import { ChordSheetView } from "./ChordSheetView";
import { DrumSheetView } from "./DrumSheetView";
import { ImportStemModal } from "./ImportStemModal";
import { TabSheetView } from "./TabSheetView";

function fmtSec(sec: number): string {
  const s = Math.max(0, Math.floor(sec));
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
}

export function ScoreWorkspace() {
  const current = useStudioStore((s) => s.current);
  const ws = useStudioStore((s) => s.scoreWorkspace);
  const activeSheetId = useStudioStore((s) => s.activeSheetId);
  const activeSheet = useStudioStore((s) => s.activeSheet);
  const playing = useStudioStore((s) => s.playing);
  const playheadSec = useStudioStore((s) => s.playheadSec);
  const scoreAuditionMode = useStudioStore((s) => s.scoreAuditionMode);

  const setLibraryOpen = useStudioStore((s) => s.setLibraryOpen);
  const loadScoreWorkspace = useStudioStore((s) => s.loadScoreWorkspace);
  const finalizeStems = useStudioStore((s) => s.finalizeStems);
  const setScoreImportOpen = useStudioStore((s) => s.setScoreImportOpen);
  const selectScoreSheet = useStudioStore((s) => s.selectScoreSheet);
  const deleteScoreSheet = useStudioStore((s) => s.deleteScoreSheet);
  const updateScoreKey = useStudioStore((s) => s.updateScoreKey);
  const setScoreAuditionMode = useStudioStore((s) => s.setScoreAuditionMode);
  const toggleScorePlay = useStudioStore((s) => s.toggleScorePlay);
  const stopPlay = useStudioStore((s) => s.stopPlay);

  useEffect(() => {
    if (current && !ws) {
      void loadScoreWorkspace();
    }
  }, [current, ws, loadScoreWorkspace]);

  if (!current) {
    return (
      <div className="empty-state">
        <h2>No Project Loaded</h2>
        <p>Import a track in Module 1 and finalize its stems to convert them into Chords or TAB.</p>
        <button className="btn btn-primary" onClick={() => setLibraryOpen(true)}>
          Open Project Library / Import Track
        </button>
      </div>
    );
  }

  if (!ws) {
    return (
      <div className="empty-state">
        <h2>Loading Score Workspace...</h2>
      </div>
    );
  }

  if (!ws.is_finalized) {
    return (
      <div className="score-finalize-gate">
        <Music size={34} />
        <h2>Finalize Stems to Unlock Module 2</h2>
        <p>
          Module 2 reads locked, lossless 24-bit FLAC stems directly from{" "}
          <code>finalized/manifest.json</code> so your Chords &amp; TAB stay decoupled from Module 1 edits.
        </p>
        <div className="score-gate-stems">
          {current.project.active_stems.map((s) => (
            <span key={s.id} className="score-gate-chip">
              <span className="stem-dot" style={{ background: s.color }} />
              {s.label}
            </span>
          ))}
        </div>
        <button className="btn btn-primary" onClick={() => finalizeStems()}>
          <CheckCircle2 size={15} /> Finalize Stems &amp; Start
        </button>
      </div>
    );
  }

  const sheets = ws.workspace.sheets;
  const noteNames = ws.note_names || ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];
  const stemColorMap: Record<string, string> = {};
  for (const s of ws.stem_options) stemColorMap[s.id] = s.color;

  return (
    <div className="score-layout">
      <aside className="score-sidebar">
        <div className="score-side-meta">
          <div className="score-side-title" title={`Original file: ${current.project.original_filename}`}>
            {current.project.title}
          </div>
          {current.project.original_filename && current.project.original_filename !== current.project.title && (
            <div className="proj-orig-file">Source: {current.project.original_filename}</div>
          )}
          <div className="score-side-sub">
            {ws.manifest?.rhythm?.bpm ? `${Math.round(ws.manifest.rhythm.bpm)} BPM` : ""} ·{" "}
            {ws.manifest?.rhythm?.time_signature || "4/4"} · {fmtSec(ws.manifest?.duration_sec || 0)}
          </div>
          <div className="score-key-row">
            <span className="muted-sm">Key</span>
            <select
              value={ws.workspace.key_root}
              onChange={(e) => updateScoreKey(Number(e.target.value), ws.workspace.key_mode)}
            >
              {noteNames.map((nm, i) => (
                <option key={nm} value={i}>{nm}</option>
              ))}
            </select>
            <select
              value={ws.workspace.key_mode}
              onChange={(e) => updateScoreKey(ws.workspace.key_root, e.target.value as KeyMode)}
            >
              <option value="major">Major</option>
              <option value="minor">Minor</option>
            </select>
          </div>
        </div>

        <button className="btn btn-primary score-import-btn" onClick={() => setScoreImportOpen(true)}>
          <Plus size={15} /> Import Stem
        </button>

        <div className="score-sheets-heading">Score Sheets ({sheets.length})</div>
        <div className="score-sheets-list">
          {sheets.length === 0 ? (
            <div className="score-sheets-empty">
              No sheets yet. Click <strong>Import Stem</strong> to generate Chords or TAB.
            </div>
          ) : (
            sheets.map((sh) => {
              const isSelected = sh.id === activeSheetId;
              return (
                <div
                  key={sh.id}
                  className={`score-sheet-item ${isSelected ? "active" : ""}`}
                  onClick={() => selectScoreSheet(sh.id)}
                >
                  <span className="stem-dot" style={{ background: stemColorMap[sh.stem_id] || "#38bdf8" }} />
                  <div className="score-sheet-item-info">
                    <div className="score-sheet-item-title">{sh.title}</div>
                    <div className="score-sheet-item-meta">
                      <span className="score-fmt-pill">
                        {sh.format === "chords" ? "Chords" : sh.format === "drums" ? "Drums" : "TAB"}
                      </span>
                      <span>{sh.stem_label}</span>
                    </div>
                  </div>
                  <button
                    className="btn btn-icon score-del-btn"
                    title="Delete sheet"
                    onClick={(e) => {
                      e.stopPropagation();
                      void deleteScoreSheet(sh.id);
                    }}
                  >
                    <Trash2 size={13} />
                  </button>
                </div>
              );
            })
          )}
        </div>
      </aside>

      <section className="score-main">
        {ws.has_unfinalized_edits && (
          <div className="score-stale-banner">
            <span style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
              <AlertTriangle size={14} /> Module 1 has unfinalized stem changes. Re-finalize to update Module 2 stems.
            </span>
            <button className="btn btn-sm btn-outline" onClick={() => finalizeStems()}>
              Re-Finalize Stems
            </button>
          </div>
        )}

        {!activeSheet ? (
          <div className="score-empty-main">
            <Music size={34} />
            <h3>Ready to Transcribe</h3>
            <p>
              Import a finalized stem to generate <strong>Chords &amp; Strumming</strong> or{" "}
              <strong>Guitar / Bass TAB</strong>.
            </p>
            <button className="btn btn-primary" onClick={() => setScoreImportOpen(true)}>
              <Plus size={15} /> Import Stem
            </button>
          </div>
        ) : (
          <>
            <div className="score-transport">
              <div className="score-transport-left">
                <button
                  className="btn btn-primary btn-sm"
                  onClick={() => toggleScorePlay(activeSheet.meta.stem_id)}
                >
                  {playing ? <Pause size={14} /> : <Play size={14} />}
                  <span>{playing ? "Pause" : "Play"}</span>
                </button>
                <button className="btn btn-ghost btn-sm" onClick={stopPlay}>
                  <Square size={13} /> Stop
                </button>
                <span className="score-time-readout">
                  {fmtSec(playheadSec)} / {fmtSec(current.project.duration_sec)}
                </span>
              </div>

              <div className="score-transport-center">
                <span className="stem-dot" style={{ background: stemColorMap[activeSheet.meta.stem_id] || "#38bdf8" }} />
                <strong>{activeSheet.meta.title}</strong>
              </div>

              <div className="mode-toggle" role="group" aria-label="Audition Source">
                <button
                  className={`mode-btn ${scoreAuditionMode === "stem" ? "active" : ""}`}
                  onClick={() => setScoreAuditionMode("stem")}
                >
                  This Stem
                </button>
                <button
                  className={`mode-btn ${scoreAuditionMode === "mix" ? "active" : ""}`}
                  onClick={() => setScoreAuditionMode("mix")}
                >
                  Full Mix
                </button>
              </div>
            </div>

            {activeSheet.meta.format === "chords" && activeSheet.chords ? (
              <ChordSheetView
                projectId={current.project.project_id}
                meta={activeSheet.meta}
                chords={activeSheet.chords}
              />
            ) : activeSheet.meta.format === "tab" && activeSheet.tab ? (
              <TabSheetView
                projectId={current.project.project_id}
                meta={activeSheet.meta}
                tab={activeSheet.tab}
              />
            ) : activeSheet.meta.format === "drums" && activeSheet.drums ? (
              <DrumSheetView
                projectId={current.project.project_id}
                meta={activeSheet.meta}
                drums={activeSheet.drums}
              />
            ) : (
              <div className="score-empty-main">
                <p>Sheet data unavailable. Try re-importing this stem.</p>
              </div>
            )}
          </>
        )}
      </section>

      <ImportStemModal />
    </div>
  );
}
