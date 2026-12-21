"""Configuration, paths, separation presets, stem colors, and AI model registry."""
from __future__ import annotations

import os
from pathlib import Path

SR = 44100

PROJECTS_DIR = Path(os.environ.get("DECOMPOST_PROJECTS_DIR", os.path.join(os.getcwd(), "projects"))).resolve()
MODELS_DIR = Path(os.environ.get("DECOMPOST_MODELS_DIR", os.path.join(os.getcwd(), "models"))).resolve()
KITS_DIR = Path(os.environ.get("DECOMPOST_KITS_DIR", os.path.join(os.getcwd(), "kits"))).resolve()
SOUNDFONTS_DIR = Path(
    os.environ.get("DECOMPOST_SOUNDFONTS_DIR", os.path.join(os.getcwd(), "soundfonts"))
).resolve()

AUDIO_EXTENSIONS = {".wav", ".flac", ".mp3", ".ogg", ".m4a"}

# Canonical stem metadata (color, label, role for finalized manifest, display order)
STEM_META: dict[str, dict] = {
    "full_mix": {"label": "Full Mix (Unsplit)", "role": "mix.full", "color": "#38bdf8", "order": 0},
    "vocals": {"label": "Vocals", "role": "vocals.full", "color": "#f472b6", "order": 10},
    "lead_vocals": {"label": "Lead Vocals", "role": "vocals.lead", "color": "#f472b6", "order": 11},
    "backing_vocals": {"label": "Backing Vocals", "role": "vocals.backing", "color": "#c084fc", "order": 12},
    "drums": {"label": "Drums", "role": "drums.full", "color": "#fb923c", "order": 20},
    "bass": {"label": "Bass", "role": "bass", "color": "#facc15", "order": 30},
    "accompaniment": {"label": "Accompaniment", "role": "accompaniment.full", "color": "#38bdf8", "order": 40},
    "guitar": {"label": "Guitar", "role": "guitar", "color": "#34d399", "order": 41},
    "piano": {"label": "Piano / Keys", "role": "keys", "color": "#38bdf8", "order": 42},
    "other": {"label": "Other (Synth/Strings)", "role": "synth_other", "color": "#818cf8", "order": 43},
    "other_winds": {"label": "Winds / Brass / Flute", "role": "winds_brass", "color": "#f59e0b", "order": 44},
    "other_synths": {"label": "Synth Lead / Plucks", "role": "synth.lead_plucks", "color": "#2dd4bf", "order": 45},
    "other_pads": {"label": "Strings / Pads / FX", "role": "synth.pads_strings", "color": "#818cf8", "order": 46},
}

# Preset templates for user-created custom stems ("Carve Selection to New Stem Lane")
CUSTOM_STEM_PRESETS: list[dict] = [
    {"id": "organ", "label": "Organ", "role": "keys.organ", "color": "#06b6d4"},
    {"id": "flute", "label": "Flute / Woodwind", "role": "winds.flute", "color": "#2dd4bf"},
    {"id": "brass", "label": "Brass / Horns", "role": "winds.brass", "color": "#f59e0b"},
    {"id": "strings", "label": "Strings", "role": "strings", "color": "#a78bfa"},
    {"id": "synth_fx", "label": "Synth / Sound FX", "role": "fx", "color": "#ec4899"},
    {"id": "percussion", "label": "Percussion", "role": "drums.percussion", "color": "#fb7185"},
    {"id": "custom", "label": "Custom Stem", "role": "custom", "color": "#94a3b8"},
]

# Thresholds for auto-pruning empty/absent stems (e.g. silent Guitar stem on a synth-only song)
SILENT_STEM_ABS_RMS_DB = -50.0
SILENT_STEM_REL_RMS_DB = 36.0  # >36 dB quieter than loudest stem in the song

# Catch-all stem per pass where gated residual energy goes when `conserve_mix=True`
PASS_RESIDUAL_SINK: dict[str, str] = {
    "root_4s": "accompaniment",
    "accomp_6s": "other",
    "vocals_kara": "backing_vocals",
    "other_2s": "other_pads",
}

# Available De-Reverb / De-Echo models (non-destructive per-stem cleanup)
DEREVERB_MODELS: list[dict] = [
    {
        "id": "dereverb-echo_mel_band_roformer_sdr_13.4843_v2.ckpt",
        "label": "Mel-Band RoFormer De-Reverb & De-Echo V2 (Best Quality)",
        "description": "Removes dub echo, room reverb & delay tails cleanly from vocals or instruments.",
    },
    {
        "id": "UVR-DeEcho-DeReverb.pth",
        "label": "UVR De-Echo & De-Reverb (Fast)",
        "description": "Fast VR neural de-echo/de-reverb for quick cleanup.",
    },
]

# Required download filenames per model ID inside MODELS_DIR
MODEL_DOWNLOAD_FILES: dict[str, list[str]] = {
    "BS-Roformer-SW.ckpt": ["BS-Roformer-SW.ckpt", "BS-Roformer-SW.yaml"],
    "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt": [
        "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt",
        "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956_config.yaml",
    ],
    "dereverb-echo_mel_band_roformer_sdr_13.4843_v2.ckpt": [
        "dereverb-echo_mel_band_roformer_sdr_13.4843_v2.ckpt",
        "config_dereverb-echo_mel_band_roformer_sdr_13.4843_v2.yaml",
    ],
    "UVR-DeEcho-DeReverb.pth": ["UVR-DeEcho-DeReverb.pth"],
    "17_HP-Wind_Inst-UVR.pth": ["17_HP-Wind_Inst-UVR.pth"],
}

# Available AI models per separation pass
PASS_MODELS: dict[str, list[dict]] = {
    "root_4s": [
        {
            "id": "htdemucs",
            "label": "HTDemucs v4 (Fast & Balanced)",
            "description": "Hybrid Transformer Demucs — fast 4-stem separation with clean phase.",
        },
        {
            "id": "htdemucs_ft",
            "label": "HTDemucs v4 Fine-Tuned (4x Ensemble)",
            "description": "4-bag fine-tuned ensemble — sharper transient & guitar/vocal separation (~3x slower).",
        },
        {
            "id": "BS-Roformer-SW.ckpt",
            "label": "BS-RoFormer SW (6-Stem Transformer Backbone)",
            "description": "Band-Split RoFormer transformer — high-accuracy 4-stem core (vocals, drums, bass, accompaniment).",
        },
    ],
    "accomp_6s": [
        {
            "id": "htdemucs_6s",
            "label": "HTDemucs 6-Stem (Wiener Projected)",
            "description": "Sub-splits Accompaniment into Guitar, Piano/Keys, and Other with zero vocal/drum bleed.",
        },
        {
            "id": "BS-Roformer-SW.ckpt",
            "label": "BS-RoFormer SW 6-Stem (Best Guitar / Organ & Keys / Other)",
            "description": "Band-Split RoFormer 6-stem model — routes organs & keys cleanly and separates guitar more accurately than HTDemucs 6s.",
        },
    ],
    "vocals_kara": [
        {
            "id": "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt",
            "label": "Mel-Band RoFormer Karaoke (Best for Harmonies & Mono Mixes)",
            "description": "State-of-the-art RoFormer lead/backing vocal separation — handles tight harmonies even in narrow/vintage mixes.",
        },
        {
            "id": "UVR_MDXNET_KARA_2.onnx",
            "label": "UVR MDX-Net Karaoke 2",
            "description": "Clean lead vs. harmony/backing vocal separation.",
        },
        {
            "id": "Kim_Vocal_2.onnx",
            "label": "Kim Vocal 2 (MDX-Net Lead Focus)",
            "description": "Tighter center-panned dry lead vocal isolation; pushes room/doubles to Backing.",
        },
    ],
    "other_2s": [
        {
            "id": "hpss_lead_pad",
            "label": "Plucks / Arps / Leads vs. Sustained Pads & Strings",
            "description": "Separates rhythmic synth plucks, bells, arps & melodic attacks from smooth sustained strings and pads.",
        },
        {
            "id": "stereo_mid_side",
            "label": "Center Foreground Synth vs. Wide Stereo Pads",
            "description": "Separates center-focused lead synth lines from wide stereo-chorused pads and ambient beds.",
        },
        {
            "id": "17_HP-Wind_Inst-UVR.pth",
            "label": "UVR Wind & Brass Extractor (Neural — Flute / Horns vs. Synths & FX)",
            "description": "Neural VR model separating wind, flute, and brass instruments from synths, pads, and FX.",
        },
    ],
}

# The 4 user-selectable Separation Presets before upload
SEPARATION_PRESETS: list[dict] = [
    {
        "id": "quick_4s",
        "label": "Quick 4-Stem",
        "badge": "Fastest",
        "description": "Vocals, Drums, Bass & Accompaniment. Great starting point; expand stems anytime.",
        "passes": {"root_4s": "htdemucs"},
    },
    {
        "id": "band_6s",
        "label": "Band 6-Stem",
        "badge": "Instrumentalists",
        "description": "Vocals, Drums, Bass, Guitar, Piano/Keys & Other (Synths/Strings).",
        "passes": {"root_4s": "htdemucs", "accomp_6s": "htdemucs_6s"},
    },
    {
        "id": "vocalist",
        "label": "Vocalist (Lead + Backing)",
        "badge": "Vocals",
        "description": "Splits Lead Vocals from Backing Harmonies, plus Drums, Bass & Accompaniment.",
        "passes": {"root_4s": "htdemucs", "vocals_kara": "UVR_MDXNET_KARA_2.onnx"},
    },
    {
        "id": "full_deep",
        "label": "Full Deep Split (7 Stems)",
        "badge": "Max Detail",
        "description": "Fine-Tuned 4x Demucs + Lead/Backing Vocals + Guitar, Piano/Keys & Other.",
        "passes": {
            "root_4s": "htdemucs_ft",
            "accomp_6s": "BS-Roformer-SW.ckpt",
            "vocals_kara": "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt",
        },
    },
]

PRESET_BY_ID = {p["id"]: p for p in SEPARATION_PRESETS}
PRESET_BY_ID["as_is"] = {
    "id": "as_is",
    "label": "Import As-Is (Full Mix)",
    "badge": "No Split",
    "description": "Load the full audio track immediately without splitting. Inspect & split anytime from the track lane.",
    "passes": {},
}
