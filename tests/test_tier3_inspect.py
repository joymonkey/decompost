"""Tests for Tier 3: OpenMIC-2008 PaSST instrument tagging, honest diagnostics & display labels."""
from __future__ import annotations

import numpy as np
from fastapi.testclient import TestClient

import decompost.engine.inspect_stem as inspect_mod
import decompost.engine.separator as sep_mod
import decompost.engine.tagger as tagger_mod
from decompost.api.app import create_app
from decompost.config import SR
from decompost.engine.tagger import extract_active_windows_32k
from tests.test_api_workflow import _fake_model_runner, _make_wav_bytes, _wait_job


def test_extract_active_windows_skips_silence_and_spans_full_track():
    dur = 90
    audio = np.zeros((2, SR * dur), dtype=np.float32)
    t10 = np.arange(SR * 10, dtype=np.float32) / float(SR)
    tone = (0.15 * np.sin(2 * np.pi * 440.0 * t10)).astype(np.float32)
    # Active intro (0-10s) and active outro (80-90s); silent middle (10-80s)
    audio[:, : SR * 10] = tone
    audio[:, SR * 80 :] = tone

    windows = extract_active_windows_32k(audio, sr=SR, n_windows=8, win_sec=10.0, min_rms=0.008)
    assert windows.ndim == 2
    assert windows.shape[1] == 32000 * 10
    assert windows.shape[0] == 2


def test_full_mix_inspect_with_brass_and_narrow_stereo_recommends_tier1_models(monkeypatch):
    t = np.arange(SR * 12, dtype=np.float32) / float(SR)
    mono = (0.18 * np.sin(2 * np.pi * 330.0 * t) + 0.12 * np.sin(2 * np.pi * 660.0 * t)).astype(np.float32)
    narrow_mix = np.stack([mono, mono * 0.98], axis=0)

    monkeypatch.setattr(
        tagger_mod,
        "TAGGER_OVERRIDE",
        lambda audio, sr: {
            "trumpet": 0.68,
            "saxophone": 0.55,
            "voice": 0.65,
            "synthesizer": 0.54,
            "organ": 0.35,
        },
    )

    res = inspect_mod.analyze_stem_contents(
        narrow_mix, "full_mix", ["full_mix"], can_subsplit=True
    )

    labels = [d["label"] for d in res["detected_instruments"]]
    assert {"Trumpet", "Vocals", "Saxophone", "Synthesizer", "Organ"}.issubset(set(labels))

    rec = res["recommended_pass_models"]
    assert rec["vocals_kara"] == "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt"
    assert rec["accomp_6s"] == "BS-Roformer-SW.ckpt"
    assert rec["other_2s"] == "17_HP-Wind_Inst-UVR.pth"

    assert "accompaniment" in res["suggested_expansions"]
    assert "other" in res["suggested_expansions"]

    diag_ids = {d["id"] for d in res["diagnostics"]}
    assert "narrow_stereo" in diag_ids
    assert "winds_detected" in diag_ids


def test_separated_stem_inspect_flags_congestion_residual_and_clipping(monkeypatch):
    t = np.arange(SR * 12, dtype=np.float32) / float(SR)
    sig = (0.15 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)
    stem_audio = np.stack([sig, sig], axis=0)
    # Introduce peak clipping samples
    stem_audio[:, 100:108] = 1.0
    # Loud ~ -35 dB residual audio
    res_sig = (0.025 * np.sin(2 * np.pi * 220.0 * t)).astype(np.float32)
    residual_audio = np.stack([res_sig, res_sig], axis=0)

    monkeypatch.setattr(
        tagger_mod,
        "TAGGER_OVERRIDE",
        lambda audio, sr: {"synthesizer": 0.83, "flute": 0.52},
    )

    res = inspect_mod.analyze_stem_contents(
        stem_audio,
        "other_pads",
        ["drums", "bass", "other_winds", "other_pads"],
        can_subsplit=False,
        residual_audio=residual_audio,
    )

    diag_ids = {d["id"] for d in res["diagnostics"]}
    assert "multi_instrument_congestion" in diag_ids
    assert "winds_detected" in diag_ids
    assert "mix_residual" in diag_ids
    assert "peak_clipping" in diag_ids

    sd = res["section_diagnostics"]
    assert sd["clip_count"] > 0
    assert sd["residual_rms_db"] is not None and sd["residual_rms_db"] > -40.0
    assert len(sd["sections"]) >= 2


def test_inspect_api_custom_stem_label_residual_and_patch_names(tmp_path, monkeypatch):
    monkeypatch.setenv("DECOMPOST_PROJECTS_DIR", str(tmp_path / "projects"))
    monkeypatch.setattr(sep_mod, "MODEL_RUNNER_OVERRIDE", _fake_model_runner)
    client = TestClient(create_app())

    imp = client.post(
        "/api/projects/import",
        data={"preset_id": "band_6s", "title": "Tier3 Inspect Test"},
        files={"file": ("track.wav", _make_wav_bytes(3.0), "audio/wav")},
    )
    assert imp.status_code == 200
    pid = imp.json()["project_id"]
    _wait_job(client, imp.json()["job"]["job_id"])

    carve = client.post(
        f"/api/projects/{pid}/custom-stems/from-region",
        json={
            "start_sec": 0.1,
            "end_sec": 0.7,
            "from_stem": "other",
            "label": "HowlingWind",
            "role": "synth_fx",
            "color": "#38bdf8",
            "band": "full",
        },
    )
    assert carve.status_code == 200
    st1 = carve.json()["project"]
    custom_id = next(cid for cid in st1["custom_stems"] if "howlingwind" in cid)

    mv = client.post(
        f"/api/projects/{pid}/patches",
        json={
            "start_sec": 1.2,
            "end_sec": 1.9,
            "from_stem": "other",
            "to_stem": custom_id,
            "band": "full",
        },
    )
    assert mv.status_code == 200
    st2 = mv.json()["project"]
    assert "HowlingWind" in st2["undo_label"]
    assert custom_id not in st2["undo_label"]
    assert "HowlingWind" in st2["patches"][-1]["label"]
    assert custom_id not in st2["patches"][-1]["label"]

    ins = client.get(f"/api/projects/{pid}/inspect-stem/{custom_id}")
    assert ins.status_code == 200
    payload = ins.json()
    assert payload["label"] == "HowlingWind"
    assert payload["section_diagnostics"]["residual_rms_db"] is not None
    assert len(payload["section_diagnostics"]["sections"]) >= 1
