# DECOMPOST

**Modular Audio Decompilation & Non-Destructive Stem Refinement Studio**

DECOMPOST is a local, browser-based DAW workbench for breaking finished music tracks into clean, studio-usable stems — with interactive visual tools to inspect, de-bleed, rescue missing parts, merge/collapse stems, and verify mix accuracy before exporting or passing stems into downstream music tools.

---

## Modular Architecture

DECOMPOST is built in phases around a clean handoff manifest (`finalized/manifest.json`):

1. **Module 1 — Stem Decompiler & Refinement Studio *(Active)***  
   Upload any track, split it into an exact instrument tree, and refine every stem non-destructively while monitoring **Stems Mix**, **Original**, and **Residual (`Original − Σ Stems`)** in real time.
2. **Module 2 — Score, TAB & Vocal Script *(Active)***  
   Generate playable guitar chords, TABs, sheet music, and vocal lyric timing from finalized stems.
3. **Module 3 — Electronic & Chiptune Re-Composer *(Active)***  
   Re-compose finalized stems with chiptune, electronic, acoustic, and custom sample kits.
4. **Module 4 — Karaoke *(Planned)***  
   Create and play karaoke tracks from finalized stems with synchronized on-screen vocal callouts and real-time audio visualizers during playback.

---

## Key Features (Module 1)

### Upload-First Import & Expandable 3-Level Instrument Tree
- **Instant Upload & Acoustic Scan**: Drop a `.wav`, `.flac`, `.mp3`, `.ogg`, or `.m4a` file to load it in seconds without being forced into a preset upfront.
- **3-Level Expandable Split Tree**: Start cleanly at the 4 core stems (**Vocals**, **Drums**, **Bass**, **Accompaniment**) with acoustic **`Suggested`** hints, and expand up to 3 levels right in the modal:
  - **Vocals** → *Lead Vocals* + *Backing Vocals*
  - **Accompaniment** → *Guitar* + *Piano / Keys* + *Other (Synth/Strings)*
  - **Other (Synth/Strings)** → *Synth Lead / Plucks* + *Strings / Sustained Pads*
- **Keep As-Is or Split Immediately**: Choose **Standard (Fast)** (`htdemucs`) or **High Precision (4×)** (`htdemucs_ft`), or click **Keep As-Is (Split Later)** to inspect and split anytime from the track lane.

### Sample-Accurate Multi-Track DAW Workspace
- **High-Detail Waveform Zoom & Mel Spectrograms**: Zoomed-in waveforms render directly from the decoded 44.1 kHz WebAudio buffers at 1-pixel min/max envelope resolution; toggle any lane to Mel Spectrogram view to spot frequency bleed visually.
- **Zero-Latency A/B/C Monitor**: Crossfade instantaneously between **Stems Mix**, **Original**, and **Residual (`Original − Σ Stems`)**, with per-stem Solo, Mute, Volume, and Pan.
- **Musical Bar Grid & Loop Ruler**: Automatic BPM & downbeat detection with `0.5× / 1× / 2×` tempo multipliers, bar-shift alignment, snap-to-grid, and drag-to-loop ruler.

### Non-Destructive Stem Refinement Toolkit
- **Unified Inspect & Sub-Split**: Check mixed-in bleed (*Percussive / Drum Bleed*, *Sub-Bass Bleed*, *Faint Synth / Mid-High Bleed*) and optionally sub-split in one click. Parent bleed is cleaned **before** child masks are computed, all in a single atomic Undo step.
- **Guided Stem Rescue (`Recover`)**: Automatically detects silent dropout windows (e.g., bass notes that dropped into Strings/Accompaniment), ranks likely donor stems, and pulls the missing harmonics back losslessly.
- **Wiener Re-Masking & Alternate AI Model A/B Takes (`Fine-Tune`)**: Adjust Mask Sharpness, De-Bleed Gate, and Per-Stem Bias in real time without re-running the GPU, or run alternate models (`htdemucs_ft`, `Kim_Vocal_2`, Mid/Side) into Take B for instant A/B comparison.
- **Time-Region Reassignment**: Drag across any stem lane to move a time slice (`Full`, `Lows`, `Mids`, or `Highs`) into another stem with smooth crossfades.
- **Full-Stem Merge, Auto-Collapse & Auto-Pruning**:
  - Use **Move into…** to combine one stem into another. When all children of a sub-split pass are reunited (e.g., *Backing Vocals → Lead Vocals*), DECOMPOST automatically collapses the pass back to the clean parent stem.
  - Completely silent stems (such as *Guitar* on a synth-only track) are automatically hidden and folded losslessly into the mix, and can be restored with one click.
- **Processing History & Visual Pipeline Diagram**: Click **History** in the top bar to view an interactive SVG signal-flow diagram of every split, bleed cleanup, rescue, merge, and region move alongside a chronological edit log with full multi-step Undo/Redo.
- **Basic / Advanced Mode**: Plain-English presets by default, with full audio-engineering sliders (Hz ranges, Wiener sharpness, stereo pan, cleanup strength) available via the top-right toggle.
- **Export & Finalize**: Download individual stems or a ZIP bundle in 24-bit FLAC or 16-bit WAV, and lock `finalized/manifest.json` for downstream modules.

---

## Tech Stack & Credits

DECOMPOST builds on the incredible work of the open-source audio ML, DSP, and web communities:

### AI Separation, Tagging & Transcription Models
- **[Demucs v4 (Meta Research)](https://github.com/facebookresearch/demucs)** — Hybrid Transformer Demucs (`htdemucs`, `htdemucs_ft` 4× ensemble, `htdemucs_6s`) for core 4-stem and 6-stem separation.
- **[python-audio-separator (Nomad Karaoke)](https://github.com/nomadkaraoke/python-audio-separator)** & **[Ultimate Vocal Remover (UVR5)](https://github.com/Anjok07/ultimatevocalremovergui)** ([TRvlvr model repo](https://github.com/TRvlvr/model_repo)) — model inference runtime and pretrained weights including:
  - **BS-RoFormer SW** (`BS-Roformer-SW.ckpt`, built on [BS-RoFormer](https://github.com/lucidrains/BS-RoFormer) / [Music Source Separation Training](https://github.com/ZFTurbo/Music-Source-Separation-Training)) for 6-stem guitar, keys/organ, and other separation.
  - **Mel-Band RoFormer Karaoke** (`mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt`, by aufr33 & ViperX) for lead vs. backing vocal separation in stereo and narrow/mono mixes.
  - **Mel-Band RoFormer De-Reverb & De-Echo V2** (`dereverb-echo_mel_band_roformer_sdr_13.4843_v2.ckpt`) & **UVR De-Echo / De-Reverb** (`UVR-DeEcho-DeReverb.pth`) for non-destructive de-reverb and de-echo cleanup.
  - **UVR Wind & Brass Extractor** (`17_HP-Wind_Inst-UVR.pth`) for neural flute, horn, and wind separation.
  - **MDX-Net Karaoke & Vocal Models** (`UVR_MDXNET_KARA_2.onnx`, `Kim_Vocal_2.onnx`) for fast ONNX lead/backing vocal takes.
- **[Banquet (Query-Based Bandit)](https://github.com/kwatcharasupat/query-bandit)** ([`ev-pre-aug` checkpoint on Zenodo](https://zenodo.org/records/13694558)) — query-by-example neural instrument separation (**Extract Across Song (AI)**), paired with a custom STFT/Mel spectral-prototype matcher and reference-slice anchor.
- **[PaSST (`hear21passt`)](https://github.com/kkoutini/PaSST)** trained on **[OpenMIC-2008](https://github.com/cosmir/openmic-2008)** — 20-class polyphonic audio instrument tagger powering pre-split Inspect detections, diagnostics, and Banquet query embeddings.
- **[Basic Pitch (Spotify)](https://github.com/spotify/basic-pitch)** — lightweight polyphonic audio-to-MIDI transcription (run via ONNX Runtime) for Module 2 chords, notation, and TABs.
- **[TorchCrepe](https://github.com/maxrmorrison/torchcrepe)** — neural pitch tracking for monophonic vocal and melody transcription in Module 2.

### ML Runtime & Audio DSP
- **[PyTorch](https://pytorch.org/)** & **[TorchAudio](https://pytorch.org/audio/)** (CUDA 12.4 GPU acceleration), **[ONNX Runtime](https://onnxruntime.ai/)**, **[timm](https://github.com/huggingface/pytorch-image-models)**
- **[Librosa](https://librosa.org/)**, **[SciPy](https://scipy.org/)**, **[NumPy](https://numpy.org/)**, **[SoundFile](https://github.com/bastibe/python-soundfile)** — STFT Wiener re-masking, HPSS/Mid-Side separation, beat/downbeat detection, Mel spectrograms, and 24-bit FLAC / 16-bit WAV I/O.

### Backend & Tooling
- **[FastAPI](https://fastapi.tiangolo.com/)**, **[Uvicorn](https://www.uvicorn.org/)**, **[Pydantic v2](https://docs.pydantic.dev/)**, **[uv](https://docs.astral.sh/uv/)**, **[pytest](https://docs.pytest.org/)**

### Frontend DAW Workbench
- **[React 18](https://react.dev/)**, **[TypeScript](https://www.typescriptlang.org/)**, **[Vite](https://vite.dev/)**, **[Zustand](https://zustand-demo.pmnd.rs/)**, **[Lucide Icons](https://lucide.dev/)**, and the browser **[Web Audio API](https://developer.mozilla.org/en-US/docs/Web/API/Web_Audio_API)** (compiled into `src/decompost/static_dist` and served by FastAPI as a single process).

---

## Prerequisites

- **Python 3.11**
- **Node.js 18+** & **npm** (to build the frontend UI)
- **[uv](https://docs.astral.sh/uv/)** (recommended for fast, reproducible Python installs)
- **Optional GPU**: NVIDIA CUDA 12.4 GPU recommended for fast separation (runs on CPU as well, just slower)

---

## Quick Start

### 1. Clone & install Python dependencies

```bash
git clone <your-github-repo-url>
cd decompost
uv sync
```

### 2. Build the web UI

```bash
npm --prefix ui install
npm --prefix ui run build
```

### 3. Launch DECOMPOST Studio

```bash
# Windows
.\.venv\Scripts\decompost.exe --host 127.0.0.1 --port 7870

# macOS / Linux
./.venv/bin/decompost --host 127.0.0.1 --port 7870
```

Open **http://127.0.0.1:7870** in your browser.

### Development Mode (Frontend Hot-Reload)

```bash
# Terminal 1 — FastAPI backend
.\.venv\Scripts\decompost.exe --host 127.0.0.1 --port 7870 --no-browser

# Terminal 2 — Vite dev server (proxies /api to 127.0.0.1:7870)
npm --prefix ui run dev
```

### Running Tests

```bash
.\.venv\Scripts\pytest.exe -v
```

---

## Configuration & CLI Options

| Option / Env Var | Default | Description |
| --- | --- | --- |
| `--host` | `127.0.0.1` | Host interface to bind |
| `--port` | `7870` | Port to serve the web UI and API |
| `--no-browser` | `false` | Do not auto-open the system browser on startup |
| `DECOMPOST_PROJECTS_DIR` | `./projects` | Directory where project folders, cached passes, and rendered stems are stored |
| `DECOMPOST_MODELS_DIR` | `./models` | Directory for downloaded ONNX / UVR vocal separation models |

---

## Project Layout

```text
decompost/
├── src/decompost/
│   ├── api/            # FastAPI routers (projects, refine, audio streaming, export)
│   ├── engine/         # Neural separation, Wiener remask, rescue, bleed inspector, rhythm, visuals
│   ├── models/         # Pydantic project state, undo snapshots & job manager
│   ├── static_dist/    # Built React UI (generated by `npm --prefix ui run build`)
│   ├── cli.py          # Single-process CLI entry point
│   └── config.py       # Stem metadata, model registry & presets
├── ui/                 # React + TypeScript + Vite DAW frontend
├── tests/              # Pytest unit & end-to-end API test suite
├── pyproject.toml      # Python dependencies & package metadata
└── PLAN.md             # Architecture & milestone roadmap
```
