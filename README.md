# DECOMPOST

**Modular Audio Decompilation, Notation & Re-Composition Studio**

DECOMPOST is a local, browser-based DAW workbench with three active modules built around a single clean handoff (`finalized/manifest.json`): **decompile** songs into clean stems, **notate** them into playable charts and TABs, and **re-compose** them with synths, drum kits, SoundFonts, and SFZ libraries.

---

## Modular Architecture

1. **Module 1 — Song Decomposter & Refinement Studio**  
   Break any finished track into clean, mix-accurate stems with non-destructive inspection, de-bleeding, rescue, and real-time residual verification.
2. **Module 2 — Stem Notatifier**  
   Turn finalized stems into playable chord sheets, guitar/bass TABs, and drum notation you can audition in sync and export.
3. **Module 3 — Song Recomposter**  
   Re-imagine finalized stems with built-in synths, drum kits, SoundFonts, and SFZ packs while keeping the original song's groove and timing.
4. **Module 4 — Karaoke *(Planned)***  
   Create and play karaoke tracks from finalized stems with synchronized on-screen vocal callouts and live audio visualizers.

---

## Modules

### Module 1 — Song Decomposter & Refinement Studio
*Separate a finished song into clean, studio-usable stems you can trust before learning, exporting, or re-composing.*

- **Upload-First Import & 3-Level Split Tree**: Drop `.wav`, `.flac`, `.mp3`, `.ogg`, or `.m4a` to scan immediately, keep as-is, or expand a 3-level tree (**Vocals** → Lead/Backing, **Accompaniment** → Guitar/Piano/Other, **Other** → Synth Lead/Plucks & Pads/Strings) with acoustic suggestions (`htdemucs`, `htdemucs_ft`, `BS-RoFormer SW`, `Mel-Band RoFormer`).
- **Sample-Accurate DAW Workspace**: Zoomable 44.1 kHz WebAudio waveforms, Mel spectrograms, automatic BPM/bar grid with loop ruler, and zero-latency **Stems Mix / Original / Residual (`Original − Σ Stems`)** monitoring.
- **Non-Destructive Refinement Toolkit**: Unified **Inspect** bleed cleanup + sub-split, neural **De-Reverb & De-Echo**, **Guided Stem Rescue** for dropped-out notes, **Wiener Re-Masking** & alternate AI model A/B takes, **Extract Across Song (AI)** via Banquet query separation, time/frequency region reassignment, and full-stem merge with automatic pass collapse.
- **Visual History & Basic/Advanced Mode**: Interactive SVG signal-flow pipeline diagram with multi-step Undo/Redo, plain-English defaults with engineering sliders toggled in **Advanced** mode, silent-stem auto-pruning, and lossless 24-bit FLAC / 16-bit WAV export plus `finalized/manifest.json` handoff.

### Module 2 — Stem Notatifier
*Transform finalized stems into accurate, playable charts and TABs for learning, practicing, and printing.*

- **Chord & Strum Sheets**: Automatic key detection, bar-aligned chord progressions, strum patterns, capo suggestions, chord diagrams, and manual chord/section label overrides.
- **Guitar & Bass TABs**: Polyphonic (Basic Pitch) and monophonic/lead (TorchCrepe) note transcription with selectable guitar/bass tunings and capo transposition.
- **Drum Notation**: Multi-piece hit detection (kick, snare, closed/open hi-hat, toms, crash, ride) with **Tight / Standard / Detailed** sensitivity and **Full Kit** vs. **Core 4-Piece** views.
- **Synced Audition & Export**: Play the isolated stem or full mix in sync with the sheet, and export printable **PDF**, **MusicXML**, or **text (`.txt`)** charts.

### Module 3 — Song Recomposter
*Swap or blend finalized stems with new drum kits, synthesizers, SoundFonts, and SFZ sample libraries while preserving the song's performance.*

- **Drum Kit Studio**: Replace or blend detected drum hits with **6 built-in kits** (*8-Bit Chiptune, Analog 808, Electronic 909, Synthwave 80s, Acoustic Rock, Lo-Fi*), SoundFont/SFZ drum kits, or custom `kits/` folders — with audition pads, timing feel/quantize, hit sensitivity, kit scope, and real-time dry/wet blend.
- **Pitched Instrument Studio**: Re-synthesize bass, guitar, keys, pads, or leads with **18 built-in voices**, SoundFonts (`.sf2`/`.sf3`), SFZ libraries, or `kits/instruments/` folders — featuring an interactive audition keyboard & chord pads, octave shift, play styles (*Natural, Staccato, Smooth, 8-Bit Arp*), tone shaping (*brightness, sustain, chorus*), acoustic fit scoring, and real-time dry/wet blend.
- **SoundFonts (SF2/SF3/SFZ)**: 1-click free starter SoundFonts (*GeneralUser GS*, *MuseScore General*), `.sf2`/`.sf3`/`.zip` upload.
- **Export**: Download standalone re-composed stems (24-bit WAV), full blended mixes (24-bit WAV), or **Standard MIDI (`.mid`)** files for any pitched stem.

---

## Optional Sample Library: Essential WAV From Mars (Module 3)

Module 3 (**Song Recomposter**) supports built-in procedural kits/instruments, SoundFonts (`.sf2` / `.sf3`), SFZ packs (`.sfz` / `.zip`), and automatic in-place importing for **[Essential WAV From Mars](https://samplesfrommars.com/products/essential-wav-from-mars)** by Samples From Mars (an amazingly thorough and high quality sample collection of classic drum machines and vintage synthesizers).

1. Purchase and download either the **16-bit** or **24-bit** version from [samplesfrommars.com/products/essential-wav-from-mars](https://samplesfrommars.com/products/essential-wav-from-mars). *(Both contain the exact same 9,788 44.1 kHz WAV files — 16-bit is ~35% smaller and audibly indistinguishable in DECOMPOST.)*
2. Unzip the folder directly into `soundfonts/sfz/` inside your DECOMPOST directory.
3. Launch or refresh DECOMPOST — a popup will detect the folder automatically and let you import:
   - **Core Drum Kits** (228 kits across 47 classic drum machines, auto-mapped to GM MIDI with hi-hat choke groups)
   - **Multi-Sampled Synth Instruments** (171 voices across 24 vintage synths, skipping loops and chord hits)
   - **Specialty & Percussion-Only Kits** (42 optional kits like TR-727 congas/bongos and 626 percussion)

Now you've got a ridiculous amount of quality instruments at your fingertips!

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
- **[tinysoundfont](https://github.com/schellingb/TinySoundFont)** & **[pysfizz / sfizz](https://github.com/sfztools/sfizz)** — C++ offline SoundFont (`.sf2` / `.sf3`) and SFZ sample-instrument rendering for Module 3.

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
| `DECOMPOST_KITS_DIR` | `./kits` | Directory for custom drop-in WAV/FLAC drum kits and sample instruments |
| `DECOMPOST_SOUNDFONTS_DIR` | `./soundfonts` | Directory for `.sf2`/`.sf3` SoundFonts (`sf2/`) and `.sfz` libraries (`sfz/`) |

---

## Project Layout

```text
decompost/
├── src/decompost/
│   ├── api/            # FastAPI routers (projects, refine, export, score, remix)
│   ├── engine/         # Separation, Wiener remask, rescue, inspect, score/ & remix/ engines
│   ├── models/         # Pydantic project state, undo snapshots & job manager
│   ├── static_dist/    # Built React UI (generated by `npm --prefix ui run build`)
│   ├── cli.py          # Single-process CLI entry point
│   └── config.py       # Stem metadata, model registry & presets
├── ui/                 # React + TypeScript + Vite DAW frontend
├── tests/              # Pytest unit & end-to-end API test suite
├── pyproject.toml      # Python dependencies & package metadata
└── PLAN.md             # Architecture & milestone roadmap
```
