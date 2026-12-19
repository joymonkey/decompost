"""Tests for Module 3 (Electronic & Chiptune Re-Composer — Drums v1)."""
from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

from decompost.api.app import create_app
from decompost.config import SR
from decompost.engine import separator as sep_mod
from decompost.engine.remix.drum_kits import BUILTIN_KITS, get_drum_kit, list_drum_kits
from decompost.engine.remix.drum_synth import render_drum_track, render_kit_preview_wav
from decompost.engine.score import drums as drums_mod
from decompost.engine.score.drums import DRUM_KIT_ORDER
from decompost.engine.score.grid import ScoreGrid
from decompost.models.score import DrumHitEvent
from tests.test_api_workflow import _fake_model_runner, _make_wav_bytes, _wait_job


def _fake_drum_hits(_audio_path: Path, _stem_role: str) -> list[DrumHitEvent]:
    return [
        DrumHitEvent(time_sec=0.02, piece="kick", velocity=0.95, symbol="o"),
        DrumHitEvent(time_sec=0.02, piece="crash", velocity=0.80, symbol="X"),
        DrumHitEvent(time_sec=0.25, piece="hihat", velocity=0.72, symbol="o"),
        DrumHitEvent(time_sec=0.52, piece="snare", velocity=0.90, symbol="O"),
        DrumHitEvent(time_sec=0.52, piece="hihat", velocity=0.68, symbol="x"),
        DrumHitEvent(time_sec=0.75, piece="tom_high", velocity=0.76, symbol="o"),
        DrumHitEvent(time_sec=1.01, piece="kick", velocity=0.92, symbol="o"),
        DrumHitEvent(time_sec=1.25, piece="ride", velocity=0.66, symbol="x"),
        DrumHitEvent(time_sec=1.50, piece="snare", velocity=0.88, symbol="o"),
        DrumHitEvent(time_sec=1.75, piece="tom_floor", velocity=0.84, symbol="o"),
    ]


def test_builtin_kits_render_all_pieces_and_previews():
    assert len(BUILTIN_KITS) == 6
    rng = np.random.default_rng(7)
    for kit in BUILTIN_KITS:
        assert kit.info.gm_midi_map["kick"] == 36
        assert kit.info.gm_midi_map["snare"] == 38
        assert kit.info.gm_midi_map["hihat_open"] == 46

        for piece in DRUM_KIT_ORDER:
            sym = "X" if piece == "crash" else ("x" if piece in ("hihat", "ride") else "o")
            hit = kit.render_hit(piece, sym, velocity=0.85, sr=SR, rng=rng)
            assert hit.ndim == 2 and hit.shape[1] == 2
            assert np.all(np.isfinite(hit))
            rms = float(np.sqrt(np.mean(hit ** 2)))
            assert rms > 0.01, f"{kit.info.id} {piece} produced near-silent hit"

        # Open hi-hat should ring longer / carry more energy than closed hi-hat
        hh_closed = kit.render_hit("hihat", "x", velocity=0.85, sr=SR, rng=np.random.default_rng(11))
        hh_open = kit.render_hit("hihat", "o", velocity=0.85, sr=SR, rng=np.random.default_rng(11))
        assert len(hh_open) > len(hh_closed)

        # Snare accent louder than ghost note
        sn_acc = kit.render_hit("snare", "O", velocity=0.85, sr=SR, rng=np.random.default_rng(13))
        sn_ghost = kit.render_hit("snare", "g", velocity=0.85, sr=SR, rng=np.random.default_rng(13))
        assert float(np.max(np.abs(sn_acc))) > float(np.max(np.abs(sn_ghost)))

        # Preview WAV bytes decode cleanly for groove & isolated hit
        groove_bytes = render_kit_preview_wav(kit, piece="groove", bpm=120.0)
        wav_data, wav_sr = sf.read(io.BytesIO(groove_bytes), dtype="float32")
        assert wav_sr == SR and wav_data.ndim == 2 and wav_data.shape[1] == 2
        assert float(np.max(np.abs(wav_data))) > 0.1

        oh_bytes = render_kit_preview_wav(kit, piece="hihat_open")
        oh_data, _ = sf.read(io.BytesIO(oh_bytes), dtype="float32")
        assert len(oh_data) > int(0.15 * SR)


def test_custom_sample_folder_discovery_and_partial_fallback(tmp_path: Path, monkeypatch):
    kits_dir = tmp_path / "kits"
    custom = kits_dir / "my_arcade_kit"
    custom.mkdir(parents=True)
    # Create a distinctive kick sample (short loud sine) and leave snare missing to verify fallback
    t = np.arange(int(0.12 * SR), dtype=np.float32) / SR
    kick_sig = (np.sin(2.0 * np.pi * 80.0 * t) * np.exp(-t / 0.04)).astype(np.float32)
    sf.write(str(custom / "kick.wav"), kick_sig, SR, format="WAV")
    (custom / "kit.json").write_text(
        json.dumps({"name": "My Arcade Kit", "description": "Custom test samples"}),
        encoding="utf-8",
    )

    monkeypatch.setenv("DECOMPOST_KITS_DIR", str(kits_dir))
    kits = list_drum_kits()
    ids = [k.info.id for k in kits]
    assert "custom_my_arcade_kit" in ids

    kit = get_drum_kit("custom_my_arcade_kit")
    assert kit.info.name == "My Arcade Kit"
    assert kit.info.category == "custom"
    assert kit.info.backend == "sample_folder"

    k_hit = kit.render_hit("kick", "o", velocity=1.0, sr=SR)
    assert k_hit.shape == (len(kick_sig), 2)
    assert float(np.max(np.abs(k_hit))) > 0.5

    # Missing piece falls back gracefully to procedural acoustic kit
    s_hit = kit.render_hit("snare", "o", velocity=0.9, sr=SR)
    assert s_hit.ndim == 2 and s_hit.shape[1] == 2 and float(np.max(np.abs(s_hit))) > 0.1


def test_drum_quantize_and_hihat_choke():
    kit = get_drum_kit("acoustic_rock")
    step_sec = 0.125  # 120 BPM 16th notes
    grid = ScoreGrid(np.arange(0, 20, dtype=np.float64) * step_sec, bpm=120.0, duration_sec=2.0)

    # Slightly late kick at 0.54s (nearest grid row 4 is 0.50s)
    hit = [DrumHitEvent(time_sec=0.54, piece="kick", velocity=0.95, symbol="o")]
    unq, count_unq = render_drum_track(hit, grid, 2.0, kit, quantize_strength=0.0, sr=SR)
    q100, count_q = render_drum_track(hit, grid, 2.0, kit, quantize_strength=1.0, sr=SR)
    assert count_unq == 1 and count_q == 1

    peak_unq_sec = int(np.argmax(np.abs(unq[:, 0]))) / float(SR)
    peak_q_sec = int(np.argmax(np.abs(q100[:, 0]))) / float(SR)
    assert abs(peak_unq_sec - 0.54) < 0.03
    assert abs(peak_q_sec - 0.50) < 0.03
    assert peak_q_sec < peak_unq_sec - 0.02

    # Open hi-hat at 0.10s choked by closed hi-hat at 0.20s should decay much faster than unchoked
    open_only, _ = render_drum_track(
        [DrumHitEvent(time_sec=0.10, piece="hihat", velocity=0.9, symbol="o")],
        grid, 1.0, kit, quantize_strength=0.0, sr=SR,
    )
    choked, _ = render_drum_track(
        [
            DrumHitEvent(time_sec=0.10, piece="hihat", velocity=0.9, symbol="o"),
            DrumHitEvent(time_sec=0.20, piece="hihat", velocity=0.6, symbol="x"),
        ],
        grid, 1.0, kit, quantize_strength=0.0, sr=SR,
    )
    s0, s1 = int(0.32 * SR), int(0.45 * SR)
    rms_open = float(np.sqrt(np.mean(open_only[s0:s1] ** 2)))
    rms_choked = float(np.sqrt(np.mean(choked[s0:s1] ** 2)))
    assert rms_choked < rms_open * 0.2


def test_remix_api_end_to_end_workflow(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("DECOMPOST_PROJECTS_DIR", str(tmp_path / "projects"))
    monkeypatch.setenv("DECOMPOST_KITS_DIR", str(tmp_path / "empty_kits"))
    monkeypatch.setattr(sep_mod, "MODEL_RUNNER_OVERRIDE", _fake_model_runner)
    monkeypatch.setattr(drums_mod, "DRUM_TRANSCRIBER_OVERRIDE", _fake_drum_hits)

    client = TestClient(create_app())

    # Meta marks Module 3 active
    meta = client.get("/api/meta").json()
    remix_mod = next(m for m in meta["modules"] if m["id"] == "remix")
    assert remix_mod["status"] == "active"

    # Import a quick 4-stem track
    wav_bytes = _make_wav_bytes(duration_sec=2.0)
    imp = client.post(
        "/api/projects/import",
        files={"file": ("Drum_Remix_Test.wav", wav_bytes, "audio/wav")},
        data={"preset_id": "quick_4s", "title": "Café Beat"},
    )
    assert imp.status_code == 200
    pid = imp.json()["project_id"]
    job = _wait_job(client, imp.json()["job"]["job_id"])
    assert job["status"] == "completed"

    # Unfinalized gate
    ws_unfin = client.get(f"/api/projects/{pid}/remix/workspace")
    assert ws_unfin.status_code == 200
    assert ws_unfin.json()["is_finalized"] is False
    assert len(ws_unfin.json()["kits"]) == 6

    # Finalize stems in Module 1
    fin = client.post(f"/api/projects/{pid}/finalize")
    assert fin.status_code == 200

    # Workspace now unlocked
    ws = client.get(f"/api/projects/{pid}/remix/workspace").json()
    assert ws["is_finalized"] is True
    assert any(s["id"] == "drums" and s["capabilities"]["supported"] for s in ws["stems"])

    # Switch drums to Re-Composed with 8-Bit Chiptune
    upd1 = client.put(
        f"/api/projects/{pid}/remix/tracks/drums",
        json={"source_mode": "recomposed", "kit_id": "chiptune_8bit"},
    )
    assert upd1.status_code == 200
    p1 = upd1.json()
    tr1 = p1["workspace"]["tracks"]["drums"]
    assert tr1["source_mode"] == "recomposed"
    assert tr1["kit_id"] == "chiptune_8bit"
    assert tr1["hit_count"] == len(_fake_drum_hits(Path("x"), "drums.full"))
    v1 = tr1["rendered_version"]
    assert v1

    # Stream finalized & rendered audio
    fin_audio = client.get(f"/api/projects/{pid}/remix/audio/finalized/drums")
    assert fin_audio.status_code == 200 and fin_audio.headers["content-type"].startswith("audio/flac")
    ren_audio = client.get(f"/api/projects/{pid}/remix/audio/rendered/drums")
    assert ren_audio.status_code == 200 and ren_audio.headers["content-type"].startswith("audio/wav")
    ren_data, ren_sr = sf.read(io.BytesIO(ren_audio.content), dtype="float32")
    assert ren_sr == SR and ren_data.ndim == 2 and float(np.max(np.abs(ren_data))) > 0.05

    # Switch kit to acoustic_rock & grid-locked quantize -> new rendered version
    upd2 = client.put(
        f"/api/projects/{pid}/remix/tracks/drums",
        json={"kit_id": "acoustic_rock", "quantize_strength": 1.0},
    )
    assert upd2.status_code == 200
    tr2 = upd2.json()["workspace"]["tracks"]["drums"]
    assert tr2["kit_id"] == "acoustic_rock"
    assert tr2["quantize_strength"] == 1.0
    assert tr2["rendered_version"] != v1

    # Kit preview endpoint
    prev = client.get(f"/api/projects/{pid}/remix/kits/chiptune_8bit/preview?piece=groove")
    assert prev.status_code == 200 and prev.headers["content-type"].startswith("audio/wav")

    # Export standalone drum stem WAV (ASCII-safe filename for "Café Beat")
    exp_stem = client.get(f"/api/projects/{pid}/remix/export/stem/drums.wav")
    assert exp_stem.status_code == 200
    assert "attachment;" in exp_stem.headers.get("content-disposition", "")
    assert "Caf" in exp_stem.headers["content-disposition"]

    # Export full re-composed mix WAV
    exp_mix = client.post(
        f"/api/projects/{pid}/remix/export/mix.wav",
        json={"tracks": {"drums": {"source_mode": "recomposed", "gain": 1.0, "muted": False}}},
    )
    assert exp_mix.status_code == 200
    mix_data, mix_sr = sf.read(io.BytesIO(exp_mix.content), dtype="float32")
    assert mix_sr == SR and mix_data.ndim == 2 and mix_data.shape[1] == 2
    assert float(np.max(np.abs(mix_data))) > 0.05
