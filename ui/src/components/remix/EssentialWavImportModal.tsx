import { CheckCircle2, Disc3, Drum, Loader2, Music2, Sparkles, X } from "lucide-react";
import { useEffect, useState } from "react";
import { useStudioStore } from "../../store/useStudioStore";

export function EssentialWavImportModal() {
  const open = useStudioStore((s) => s.sfzImportModalOpen);
  const pending = useStudioStore((s) => s.pendingSfzImports);
  const activeModule = useStudioStore((s) => s.activeModule);
  const setActiveModule = useStudioStore((s) => s.setActiveModule);
  const dismiss = useStudioStore((s) => s.dismissSfzImportModal);
  const importPack = useStudioStore((s) => s.importEssentialWavPack);

  const [includeDrums, setIncludeDrums] = useState(true);
  const [includeSynths, setIncludeSynths] = useState(true);
  const [includePercussion, setIncludePercussion] = useState(false);
  const [importing, setImporting] = useState(false);
  const [errorMsg, setErrorMsg] = useState("");
  const [result, setResult] = useState<{ name: string; preset_count: number; drum_count: number } | null>(null);

  const pack = pending[0] || null;

  useEffect(() => {
    if (!open) {
      setErrorMsg("");
      setResult(null);
      setImporting(false);
    }
  }, [open]);

  if (!open || (!pack && !result)) {
    return null;
  }

  const noneSelected = !includeDrums && !includeSynths && !includePercussion;

  const handleImport = async () => {
    if (!pack || noneSelected) return;
    setImporting(true);
    setErrorMsg("");
    try {
      const imported = await importPack({
        folder_name: pack.folder_name,
        include_drums: includeDrums,
        include_percussion: includePercussion,
        include_synths: includeSynths,
      });
      setResult(imported);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setImporting(false);
    }
  };

  const handleClose = () => {
    setResult(null);
    dismiss();
  };

  return (
    <div className="modal-backdrop" role="dialog" aria-modal="true" aria-label="Essential WAV From Mars Detected">
      <div className="modal-box sfm-import-modal">
        <div className="modal-header">
          <div>
            <h2>
              <span className="sfm-modal-title">
                <Disc3 size={19} />
                <span>
                  {result ? "Essential WAV From Mars Imported" : "Essential WAV From Mars Detected"}
                </span>
                {pack && <span className="remix-kit-badge">{pack.bit_depth}</span>}
              </span>
            </h2>
            <p className="modal-sub">
              {result
                ? `Your library is ready inside Module 3 → SoundFonts / SFZ.`
                : `Found in soundfonts/sfz/${pack?.folder_name}`}
            </p>
          </div>
          <button type="button" className="btn btn-icon" onClick={handleClose} disabled={importing} title="Close">
            <X size={16} />
          </button>
        </div>

        {result ? (
          <div className="sfm-success-box">
            <CheckCircle2 size={28} />
            <div>
              <strong>
                Imported {result.drum_count} drum kit{result.drum_count !== 1 ? "s" : ""} and{" "}
                {result.preset_count} synth voice{result.preset_count !== 1 ? "s" : ""}!
              </strong>
              <p>
                Find them anytime under <strong>SoundFonts / SFZ</strong> in Module 3’s Drum Kit Studio and
                Pitched Instrument Studio.
              </p>
            </div>
          </div>
        ) : pack ? (
          <>
            <p className="sfm-intro">
              DECOMPOST found an unpacked <strong>Essential WAV From Mars</strong> library and can build
              ready-to-play SFZ drum kits and synth instruments in-place (no WAV files are duplicated — takes
              about a second).
            </p>

            {errorMsg && (
              <div className="remix-error-banner sfm-error">
                <span>{errorMsg}</span>
                <button type="button" className="btn btn-icon" onClick={() => setErrorMsg("")}>
                  ✕
                </button>
              </div>
            )}

            <div className="sfm-option-list">
              <label className={`sfm-option-card ${includeDrums ? "checked" : ""}`}>
                <input
                  type="checkbox"
                  checked={includeDrums}
                  disabled={importing || pack.core_drum_kits_count === 0}
                  onChange={(e) => setIncludeDrums(e.target.checked)}
                />
                <div className="sfm-option-body">
                  <div className="sfm-option-head">
                    <span className="sfm-option-label">
                      <Drum size={14} /> Core Drum Kits
                    </span>
                    <span className="sfm-option-count">
                      {pack.core_drum_kits_count} kit{pack.core_drum_kits_count !== 1 ? "s" : ""}
                    </span>
                  </div>
                  <p>
                    Across {pack.drum_machines_count} classic drum machines (808, 909, DMX, Lindrum, MPC,
                    SP1200 &amp; more), auto-mapped to GM MIDI with hi-hat choke groups.
                  </p>
                </div>
              </label>

              <label className={`sfm-option-card ${includeSynths ? "checked" : ""}`}>
                <input
                  type="checkbox"
                  checked={includeSynths}
                  disabled={importing || pack.synth_patches_count === 0}
                  onChange={(e) => setIncludeSynths(e.target.checked)}
                />
                <div className="sfm-option-body">
                  <div className="sfm-option-head">
                    <span className="sfm-option-label">
                      <Music2 size={14} /> Multi-Sampled Synth Instruments
                    </span>
                    <span className="sfm-option-count">
                      {pack.synth_patches_count} voice{pack.synth_patches_count !== 1 ? "s" : ""}
                    </span>
                  </div>
                  <p>
                    Across {pack.synth_machines_count} vintage synths (SH-101, 2600, SID, DX100, Mini, MS-10,
                    Wasp &amp; more). Automatically skips loops &amp; chord hits.
                  </p>
                </div>
              </label>

              <label className={`sfm-option-card ${includePercussion ? "checked" : ""}`}>
                <input
                  type="checkbox"
                  checked={includePercussion}
                  disabled={importing || pack.percussion_kits_count === 0}
                  onChange={(e) => setIncludePercussion(e.target.checked)}
                />
                <div className="sfm-option-body">
                  <div className="sfm-option-head">
                    <span className="sfm-option-label">
                      <Sparkles size={14} /> Specialty &amp; Percussion-Only Kits
                    </span>
                    <span className="sfm-option-count">
                      {pack.percussion_kits_count} kit{pack.percussion_kits_count !== 1 ? "s" : ""}
                    </span>
                  </div>
                  <p>
                    Congas, bongos, agogo, and synth-perc kits (e.g., TR-727, 626 Percussion, 2600 Synth Perc).
                  </p>
                </div>
              </label>
            </div>
          </>
        ) : null}

        <div className="sfm-footer">
          {result ? (
            <>
              <button type="button" className="btn btn-outline" onClick={handleClose}>
                Done
              </button>
              {activeModule !== "remix" && (
                <button
                  type="button"
                  className="btn btn-primary"
                  onClick={() => {
                    setResult(null);
                    dismiss();
                    setActiveModule("remix");
                  }}
                >
                  Open Module 3: Re-Composer
                </button>
              )}
            </>
          ) : (
            <>
              <button type="button" className="btn btn-outline" onClick={handleClose} disabled={importing}>
                Not Now
              </button>
              <button
                type="button"
                className="btn btn-primary"
                onClick={() => void handleImport()}
                disabled={importing || noneSelected}
              >
                {importing ? <Loader2 size={14} className="spin" /> : <CheckCircle2 size={14} />}
                <span>{importing ? "Building SFZ library..." : "Import into DECOMPOST"}</span>
              </button>
            </>
          )}
        </div>
      </div>
    </div>
  );
}
