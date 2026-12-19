import { CheckCircle2, Trash2, UploadCloud, X } from "lucide-react";
import React, { useState } from "react";
import { useStudioStore } from "../store/useStudioStore";
import { formatTime } from "./TransportBar";

export function LibraryModal() {
  const open = useStudioStore((s) => s.libraryOpen);
  const meta = useStudioStore((s) => s.meta);
  const projectsList = useStudioStore((s) => s.projectsList);
  const current = useStudioStore((s) => s.current);
  const setLibraryOpen = useStudioStore((s) => s.setLibraryOpen);
  const openProject = useStudioStore((s) => s.openProject);
  const importTrack = useStudioStore((s) => s.importTrack);
  const deleteProject = useStudioStore((s) => s.deleteProject);

  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [customTitle, setCustomTitle] = useState("");
  const [error, setError] = useState("");

  if (!open) return null;

  const onFilePick = (file: File | undefined) => {
    if (!file) return;
    setSelectedFile(file);
    setCustomTitle(file.name.replace(/\.[^.]+$/, ""));
    setError("");
  };

  const handleStartImport = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!selectedFile) {
      setError("Choose an audio file (.wav, .flac, .mp3, .ogg, .m4a) first.");
      return;
    }
    setError("");
    try {
      await importTrack(selectedFile, "as_is", customTitle);
      setSelectedFile(null);
      setCustomTitle("");
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  return (
    <div className="modal-backdrop">
      <div className="modal-box modal-wide">
        <div className="modal-header">
          <div>
            <h2>DECOMPOST Project Library &amp; Track Import</h2>
            <p className="modal-sub">
              Upload an audio track to analyze it first (and choose how to split it or keep it as-is), or open an existing project.
            </p>
          </div>
          {current && (
            <button className="btn btn-icon" onClick={() => setLibraryOpen(false)}>
              <X size={18} />
            </button>
          )}
        </div>

        <div className="library-split">
          {/* LEFT: UPLOAD-FIRST IMPORT */}
          <form className="import-pane" onSubmit={handleStartImport}>
            <h3>Import New Audio Track</h3>
            <p className="card-desc" style={{ marginTop: 0 }}>
              Upload your song first — DECOMPOST will load it in a couple seconds, run a quick acoustic scan, and recommend the best stems to split it into (or let you keep it as-is and split later).
            </p>

            <label className="dropzone dropzone-tall">
              <UploadCloud size={30} />
              <span>
                {selectedFile
                  ? `${selectedFile.name} (${(selectedFile.size / (1024 * 1024)).toFixed(1)} MB)`
                  : "Click to choose WAV, FLAC, MP3, OGG, or M4A"}
              </span>
              <input
                type="file"
                accept=".wav,.flac,.mp3,.ogg,.m4a"
                hidden
                onChange={(e) => onFilePick(e.target.files?.[0])}
              />
            </label>

            {selectedFile && (
              <label className="field-block">
                <span>Project Title</span>
                <input
                  type="text"
                  value={customTitle}
                  onChange={(e) => setCustomTitle(e.target.value)}
                  placeholder="Song title"
                />
              </label>
            )}

            {error && <div className="error-box">{error}</div>}

            <button type="submit" className="btn btn-primary btn-block" disabled={!selectedFile}>
              Upload &amp; Analyze Track
            </button>
          </form>

          {/* RIGHT: EXPLICIT PROJECT LIBRARY */}
          <div className="projects-pane">
            <h3>Your Projects ({projectsList.length})</h3>
            {projectsList.length === 0 ? (
              <div className="empty-library">
                No projects yet. Pick a Separation Preset on the left and upload a music track to begin.
              </div>
            ) : (
              <div className="project-list">
                {projectsList.map((p) => (
                  <div
                    key={p.project_id}
                    className={`project-card ${current?.project.project_id === p.project_id ? "current" : ""}`}
                  >
                    <div className="proj-main" onClick={() => openProject(p.project_id)}>
                      <div className="proj-title-row">
                        <strong>{p.title}</strong>
                        {p.finalized_at && (
                          <span className="fin-tag">
                            <CheckCircle2 size={12} /> Finalized
                          </span>
                        )}
                      </div>
                      <div className="proj-meta">
                        {formatTime(p.duration_sec)} · {p.bpm.toFixed(1)} BPM · {p.stem_count} stems
                      </div>
                      {p.original_filename && p.original_filename !== p.title && (
                        <div className="proj-orig-file">Source: {p.original_filename}</div>
                      )}
                      <div className="proj-stem-pills">
                        {p.stems.map((s) => (
                          <span key={s.id} className="mini-stem-pill" style={{ borderColor: s.color }}>
                            {s.label}
                          </span>
                        ))}
                      </div>
                    </div>
                    <button
                      className="btn btn-icon btn-danger-hover"
                      onClick={() => deleteProject(p.project_id)}
                      title="Delete project"
                    >
                      <Trash2 size={15} />
                    </button>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
