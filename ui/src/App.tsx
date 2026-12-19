import { Loader2, Lock } from "lucide-react";
import { useEffect } from "react";
import { ExportModal } from "./components/ExportModal";
import { FineTuneDrawer } from "./components/FineTuneDrawer";
import { HistoryModal } from "./components/HistoryModal";
import { LibraryModal } from "./components/LibraryModal";
import { RegionMoveToolbar } from "./components/RegionMoveToolbar";
import { ScoreWorkspace } from "./components/score/ScoreWorkspace";
import { StemInspectModal } from "./components/StemInspectModal";
import { StemRescueDrawer } from "./components/StemRescueDrawer";
import { TimelineWorkspace } from "./components/TimelineWorkspace";
import { TopShell } from "./components/TopShell";
import { TransportBar } from "./components/TransportBar";
import { useStudioStore } from "./store/useStudioStore";

export function App() {
  const init = useStudioStore((s) => s.init);
  const current = useStudioStore((s) => s.current);
  const activeJob = useStudioStore((s) => s.activeJob);
  const busyMessage = useStudioStore((s) => s.busyMessage);
  const activeModule = useStudioStore((s) => s.activeModule);
  const activeSheet = useStudioStore((s) => s.activeSheet);
  const setActiveModule = useStudioStore((s) => s.setActiveModule);
  const setLibraryOpen = useStudioStore((s) => s.setLibraryOpen);
  const togglePlay = useStudioStore((s) => s.togglePlay);
  const toggleScorePlay = useStudioStore((s) => s.toggleScorePlay);

  useEffect(() => {
    init();
  }, [init]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (
        e.code === "Space" &&
        !(
          e.target instanceof HTMLInputElement ||
          e.target instanceof HTMLSelectElement ||
          e.target instanceof HTMLTextAreaElement
        )
      ) {
        e.preventDefault();
        if (activeModule === "score" && activeSheet) {
          toggleScorePlay(activeSheet.meta.stem_id);
        } else {
          togglePlay();
        }
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [togglePlay, toggleScorePlay, activeModule, activeSheet]);

  return (
    <div className="app-shell">
      <TopShell />

      {(activeJob || busyMessage) && (
        <div className="job-overlay" role="dialog" aria-modal="true" aria-label="Processing stems">
          <div className="job-card">
            <div className="job-head">
              <Loader2 size={18} className="spin" />
              <strong>{activeJob ? activeJob.stage : "Processing Stems..."}</strong>
              {activeJob && <span className="job-pct">{activeJob.percent}%</span>}
            </div>
            <div className="job-bar">
              {activeJob ? (
                <div className="job-bar-fill" style={{ width: `${activeJob.percent}%` }} />
              ) : (
                <div className="job-bar-fill job-bar-indeterminate" />
              )}
            </div>
            <div className="job-detail">
              {activeJob ? activeJob.detail : busyMessage}
            </div>
          </div>
        </div>
      )}

      <main className="main-area">
        {activeModule === "score" ? (
          <ScoreWorkspace />
        ) : activeModule !== "stems" ? (
          <div className="planned-module-placeholder">
            <Lock size={32} />
            <h2>Module 3: Electronic &amp; Chiptune Re-Composer</h2>
            <p>
              This module is planned for a future phase and will read{" "}
              <code>finalized/manifest.json</code> directly from Module 1 once you finalize your stems.
            </p>
            {current?.project.finalized_at && (
              <div className="fin-ready-note">
                Current project <strong>{current.project.title}</strong> already has finalized stems locked and ready!
              </div>
            )}
            <button className="btn btn-primary" onClick={() => setActiveModule("stems")}>
              Return to Module 1: Stem Decompiler
            </button>
          </div>
        ) : current ? (
          <>
            <TransportBar />
            <RegionMoveToolbar />
            <TimelineWorkspace />
            <FineTuneDrawer />
            <StemRescueDrawer />
          </>
        ) : (
          <div className="empty-state">
            <h2>No Project Loaded</h2>
            <p>Import a music track with a Separation Preset to decompile and fine-tune its stems.</p>
            <button className="btn btn-primary" onClick={() => setLibraryOpen(true)}>
              Open Project Library / Import Track
            </button>
          </div>
        )}
      </main>

      <LibraryModal />
      <ExportModal />
      <StemInspectModal />
      <HistoryModal />
    </div>
  );
}
