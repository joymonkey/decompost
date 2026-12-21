import { AlertCircle, Loader2, X } from "lucide-react";
import { useEffect } from "react";
import { ExportModal } from "./components/ExportModal";
import { FineTuneDrawer } from "./components/FineTuneDrawer";
import { HistoryModal } from "./components/HistoryModal";
import { LibraryModal } from "./components/LibraryModal";
import { RegionMoveToolbar } from "./components/RegionMoveToolbar";
import { EssentialWavImportModal } from "./components/remix/EssentialWavImportModal";
import { RemixWorkspace } from "./components/remix/RemixWorkspace";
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
  const errorMessage = useStudioStore((s) => s.errorMessage);
  const clearError = useStudioStore((s) => s.clearError);
  const activeModule = useStudioStore((s) => s.activeModule);
  const activeSheet = useStudioStore((s) => s.activeSheet);
  const setLibraryOpen = useStudioStore((s) => s.setLibraryOpen);
  const setActiveModule = useStudioStore((s) => s.setActiveModule);
  const togglePlay = useStudioStore((s) => s.togglePlay);
  const toggleScorePlay = useStudioStore((s) => s.toggleScorePlay);
  const toggleRemixPlay = useStudioStore((s) => s.toggleRemixPlay);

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
        if (activeModule === "remix") {
          toggleRemixPlay();
        } else if (activeModule === "score" && activeSheet) {
          toggleScorePlay(activeSheet.meta.stem_id);
        } else {
          togglePlay();
        }
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [togglePlay, toggleScorePlay, toggleRemixPlay, activeModule, activeSheet]);

  return (
    <div className="app-shell">
      <TopShell />

      {errorMessage && (
        <div
          role="alert"
          style={{
            display: "flex",
            alignItems: "center",
            justifyContent: "space-between",
            gap: 12,
            padding: "8px 16px",
            background: "#450a0a",
            borderBottom: "1px solid #ef4444",
            color: "#fecaca",
            fontSize: 13,
          }}
        >
          <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
            <AlertCircle size={15} style={{ color: "#f87171", flexShrink: 0 }} />
            <span>{errorMessage}</span>
          </div>
          <button
            type="button"
            className="btn btn-icon btn-sm"
            onClick={clearError}
            title="Dismiss error"
            style={{ color: "#fca5a5" }}
          >
            <X size={14} />
          </button>
        </div>
      )}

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
        ) : activeModule === "remix" ? (
          <RemixWorkspace />
        ) : activeModule === "karaoke" ? (
          <div className="empty-state">
            <h2>Module 4 — Karaoke (Coming Soon)</h2>
            <p>
              Build and play custom karaoke tracks from your finalized stems, with synchronized
              on-screen vocal callouts and live audio visualizers during playback.
            </p>
            <button className="btn btn-primary" onClick={() => setActiveModule("stems")}>
              Back to Song Decomposter
            </button>
          </div>
        ) : current ? (
          <>
            <TransportBar />
            <RegionMoveToolbar />
            <TimelineWorkspace />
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
      <FineTuneDrawer />
      <HistoryModal />
      <EssentialWavImportModal />
    </div>
  );
}
