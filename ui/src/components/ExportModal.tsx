import { Archive, CheckCircle2, Disc3, X } from "lucide-react";
import { useState } from "react";
import { useStudioStore } from "../store/useStudioStore";

export function ExportModal() {
  const open = useStudioStore((s) => s.exportOpen);
  const current = useStudioStore((s) => s.current);
  const mix = useStudioStore((s) => s.mix);
  const soloStemId = useStudioStore((s) => s.soloStemId);
  const setExportOpen = useStudioStore((s) => s.setExportOpen);
  const finalizeStems = useStudioStore((s) => s.finalizeStems);

  const [busy, setBusy] = useState(false);

  if (!open || !current) return null;
  const { project } = current;

  const downloadZip = (fmt: "wav" | "flac") => {
    window.location.href = `/api/projects/${encodeURIComponent(project.project_id)}/export/stems.zip?fmt=${fmt}`;
  };

  const downloadSubmix = async () => {
    setBusy(true);
    try {
      const gains: Record<string, number> = {};
      const pans: Record<string, number> = {};
      for (const s of project.active_stems) {
        const cfg = mix[s.id] || { muted: false, gain: 1.0, pan: 0.0 };
        const active = !cfg.muted && (!soloStemId || soloStemId === s.id);
        gains[s.id] = active ? cfg.gain : 0.0;
        pans[s.id] = cfg.pan;
      }
      const res = await fetch(`/api/projects/${encodeURIComponent(project.project_id)}/export/submix.wav`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ gains, pans }),
      });
      if (!res.ok) throw new Error(await res.text());
      const blob = await res.blob();
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `${project.title}_submix.wav`;
      a.click();
      setTimeout(() => URL.revokeObjectURL(url), 5000);
    } catch (err) {
      alert(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="modal-backdrop">
      <div className="modal-box">
        <div className="modal-header">
          <div>
            <h2>Export &amp; Module Handoff — {project.title}</h2>
            <p className="modal-sub">
              Export aligned 24-bit DAW stem packs, render a custom backing sub-mix, or lock finalized stems.
            </p>
          </div>
          <button className="btn btn-icon" onClick={() => setExportOpen(false)}>
            <X size={18} />
          </button>
        </div>

        <div className="export-cards">
          <div className="export-card">
            <Archive size={20} />
            <div>
              <strong>DAW Stem Pack (.zip)</strong>
              <p>
                All {project.active_stems.length} sample-aligned stems including your Wiener De-Bleed &amp; Region
                Reassignment edits, named with track order and BPM.
              </p>
              <div className="row-btns">
                <button className="btn btn-primary" onClick={() => downloadZip("wav")}>
                  Download 24-bit WAV (.zip)
                </button>
                <button className="btn btn-outline" onClick={() => downloadZip("flac")}>
                  Download Lossless FLAC (.zip)
                </button>
              </div>
            </div>
          </div>

          <div className="export-card">
            <Disc3 size={20} />
            <div>
              <strong>Current Mixer Sub-Mix (.wav)</strong>
              <p>
                Renders a stereo 24-bit WAV using your current Solo, Mute, Volume, and Pan settings (ideal for
                guitar-less or vocal-less play-along backing tracks).
              </p>
              <button className="btn btn-outline" disabled={busy} onClick={downloadSubmix}>
                {busy ? "Rendering Sub-Mix..." : "Export Current Sub-Mix (.wav)"}
              </button>
            </div>
          </div>

          <div className="export-card">
            <CheckCircle2 size={20} />
            <div>
              <strong>Finalize Stems Contract (Module 2 &amp; 3 Handoff)</strong>
              <p>
                Locks lossless FLAC stems + rhythm bar grid into <code>finalized/manifest.json</code> so downstream
                Score/TAB/Lyrics and Electronic Re-Composer modules consume your verified stems.
              </p>
              <button className="btn btn-outline" onClick={finalizeStems}>
                {project.finalized_at ? `Re-Finalize (Locked ${project.finalized_at})` : "Finalize Stems Now"}
              </button>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
