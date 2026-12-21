import { CheckCircle2, Download, FolderOpen, History, Layers, Pencil, Redo2, Undo2 } from "lucide-react";
import { useState } from "react";
import { useStudioStore } from "../store/useStudioStore";

export function TopShell() {
  const meta = useStudioStore((s) => s.meta);
  const current = useStudioStore((s) => s.current);
  const uiMode = useStudioStore((s) => s.uiMode);
  const setUiMode = useStudioStore((s) => s.setUiMode);
  const activeModule = useStudioStore((s) => s.activeModule);
  const setActiveModule = useStudioStore((s) => s.setActiveModule);
  const setLibraryOpen = useStudioStore((s) => s.setLibraryOpen);
  const setExportOpen = useStudioStore((s) => s.setExportOpen);
  const setHistoryOpen = useStudioStore((s) => s.setHistoryOpen);
  const undo = useStudioStore((s) => s.undo);
  const redo = useStudioStore((s) => s.redo);
  const finalizeStems = useStudioStore((s) => s.finalizeStems);
  const renameProject = useStudioStore((s) => s.renameProject);

  const [editingTitle, setEditingTitle] = useState(false);
  const [titleDraft, setTitleDraft] = useState("");

  const proj = current?.project;
  const appliedHistoryCount = (proj?.history_entries || []).filter((h) => h.status === "applied").length;

  const commitTitle = async () => {
    setEditingTitle(false);
    const trimmed = titleDraft.trim();
    if (proj && trimmed && trimmed !== proj.title) {
      await renameProject(trimmed);
    }
  };

  return (
    <header className="topshell">
      <div className="brand-group">
        <div className="brand-logo">
          <Layers size={18} />
        </div>
        <div>
          <div className="brand-title">DECOMPOST</div>
          <div className="brand-sub">Audio Decompilation Playground</div>
        </div>
      </div>

      <nav className="module-tabs" aria-label="Studio Modules">
        {(meta?.modules || []).map((m) => (
          <button
            key={m.id}
            className={`mod-tab ${activeModule === m.id ? "active" : ""} ${m.status === "planned" ? "planned" : ""}`}
            onClick={() => setActiveModule(m.id)}
            title={m.description}
          >
            <span className="mod-num">{m.number}</span>
            <span>{m.label}</span>
            {m.status === "planned" && <span className="mod-soon">Soon</span>}
          </button>
        ))}
      </nav>

      <div className="top-actions">
        <div className="top-project-group">
          {proj && editingTitle ? (
            <input
              className="top-title-input"
              autoFocus
              value={titleDraft}
              onChange={(e) => setTitleDraft(e.target.value)}
              onBlur={() => void commitTitle()}
              onKeyDown={(e) => {
                if (e.key === "Enter") {
                  e.preventDefault();
                  void commitTitle();
                } else if (e.key === "Escape") {
                  setEditingTitle(false);
                }
              }}
              aria-label="Edit song title"
            />
          ) : (
            <button
              className="btn btn-ghost"
              onClick={() => setLibraryOpen(true)}
              title={proj ? `Original file: ${proj.original_filename}` : "Open Project Library / Import Track"}
            >
              <FolderOpen size={15} />
              <span>{proj ? proj.title : "Projects / Import"}</span>
            </button>
          )}
          {proj && !editingTitle && (
            <button
              className="btn btn-icon top-rename-btn"
              title={`Rename song (original file: ${proj.original_filename})`}
              onClick={() => {
                setTitleDraft(proj.title);
                setEditingTitle(true);
              }}
            >
              <Pencil size={13} />
            </button>
          )}
        </div>

        {proj && (
          <>
            <div className="undo-group">
              <button
                className="btn btn-icon"
                disabled={!proj.can_undo}
                onClick={undo}
                title={proj.can_undo ? `Undo: ${proj.undo_label}` : "Nothing to undo"}
              >
                <Undo2 size={15} />
              </button>
              <button
                className="btn btn-icon"
                disabled={!proj.can_redo}
                onClick={redo}
                title={proj.can_redo ? `Redo: ${proj.redo_label}` : "Nothing to redo"}
              >
                <Redo2 size={15} />
              </button>
            </div>

            <button
              className="btn btn-ghost"
              onClick={() => setHistoryOpen(true)}
              title="View processing pipeline diagram & chronological edit history"
            >
              <History size={15} />
              <span>History{appliedHistoryCount > 0 ? ` (${appliedHistoryCount})` : ""}</span>
            </button>

            <button
              className={`btn ${proj.finalized_at ? "btn-finalized" : "btn-outline"}`}
              onClick={finalizeStems}
              title="Lock finalized stems & write finalized/manifest.json for downstream modules (Stem Notatifier, Song Recomposter & Karaoke)"
            >
              <CheckCircle2 size={15} />
              <span>{proj.finalized_at ? "Stems Finalized" : "Finalize Stems"}</span>
            </button>

            <button className="btn btn-primary" onClick={() => setExportOpen(true)}>
              <Download size={15} />
              <span>Export</span>
            </button>
          </>
        )}

        <div
          className="mode-toggle"
          role="group"
          aria-label="Interface Complexity"
          title="Basic shows plain-English presets; Advanced reveals detailed audio engineering sliders (Hz, sharpness, gate, frequency bands)"
        >
          <button
            className={`mode-btn ${uiMode === "basic" ? "active" : ""}`}
            onClick={() => setUiMode("basic")}
          >
            Basic
          </button>
          <button
            className={`mode-btn ${uiMode === "advanced" ? "active" : ""}`}
            onClick={() => setUiMode("advanced")}
          >
            Advanced
          </button>
        </div>
      </div>
    </header>
  );
}
