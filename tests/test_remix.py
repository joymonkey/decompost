"""Tests for Module 3 (Song Recomposter — Drums v1)."""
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
from decompost.engine.remix.instruments import (
    BUILTIN_INSTRUMENTS,
    get_instrument,
    list_instruments,
)
from decompost.engine.remix.pitched_synth import (
    condition_pitched_notes,
    encode_notes_to_midi_bytes,
    render_instrument_preview_wav,
    render_pitched_track,
)
from decompost.engine.score import drums as drums_mod
from decompost.engine.score import transcribe as transcribe_mod
from decompost.engine.score.drums import DRUM_KIT_ORDER
from decompost.engine.score.grid import ScoreGrid
from decompost.models.score import DrumHitEvent, NoteEvent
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
    monkeypatch.setenv("DECOMPOST_SOUNDFONTS_DIR", str(tmp_path / "empty_soundfonts"))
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
    monkeypatch.setenv("DECOMPOST_SOUNDFONTS_DIR", str(tmp_path / "empty_soundfonts"))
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


def _fake_pitched_notes(_audio_path: Path, stem_role: str, mode: str) -> list[NoteEvent]:
    if stem_role == "bass" or mode == "lead":
        return [
            NoteEvent(start=0.02, end=0.45, pitch=36, amp=0.92),
            NoteEvent(start=0.52, end=0.95, pitch=41, amp=0.84),
            NoteEvent(start=1.02, end=1.45, pitch=43, amp=0.88),
            NoteEvent(start=1.50, end=1.90, pitch=36, amp=0.90),
        ]
    # Polyphonic chord cluster at t=0.5s for arp_8bit & poly tests
    return [
        NoteEvent(start=0.00, end=0.48, pitch=60, amp=0.85),
        NoteEvent(start=0.50, end=1.25, pitch=60, amp=0.82),
        NoteEvent(start=0.50, end=1.25, pitch=64, amp=0.78),
        NoteEvent(start=0.50, end=1.25, pitch=67, amp=0.80),
        NoteEvent(start=1.30, end=1.90, pitch=62, amp=0.76),
    ]


def test_builtin_pitched_instruments_and_previews():
    assert len(BUILTIN_INSTRUMENTS) == 18
    families = {v.info.family for v in BUILTIN_INSTRUMENTS}
    assert families == {"bass", "pads", "keys", "guitar", "leads"}

    for voice in BUILTIN_INSTRUMENTS:
        base_midi = (voice.info.default_octave + 1) * 12
        note = voice.render_note(
            midi_pitch=base_midi,
            duration_sec=0.35,
            velocity=0.85,
            sr=SR,
            rng=np.random.default_rng(7),
        )
        assert note.ndim == 2 and note.shape[1] == 2
        assert np.all(np.isfinite(note))
        rms = float(np.sqrt(np.mean(note ** 2)))
        assert rms > 0.015, f"{voice.info.id} produced near-silent note"

        phrase_bytes = render_instrument_preview_wav(voice, mode="phrase", bpm=120.0)
        wav_data, wav_sr = sf.read(io.BytesIO(phrase_bytes), dtype="float32")
        assert wav_sr == SR and wav_data.ndim == 2 and wav_data.shape[1] == 2
        assert float(np.max(np.abs(wav_data))) > 0.08

        note_bytes = render_instrument_preview_wav(voice, mode="note", midi=base_midi + 4)
        n_data, _ = sf.read(io.BytesIO(note_bytes), dtype="float32")
        assert len(n_data) > int(0.35 * SR)

        chord_bytes = render_instrument_preview_wav(voice, mode="chord", chord="Cmaj")
        c_data, _ = sf.read(io.BytesIO(chord_bytes), dtype="float32")
        assert float(np.max(np.abs(c_data))) > 0.08


def test_custom_instrument_sample_folder_discovery(tmp_path: Path, monkeypatch):
    inst_dir = tmp_path / "kits" / "instruments" / "my_bell"
    inst_dir.mkdir(parents=True)
    t = np.arange(int(0.45 * SR), dtype=np.float32) / SR
    bell_sig = (np.sin(2.0 * np.pi * 130.81 * t) * np.exp(-t / 0.25)).astype(np.float32)
    sf.write(str(inst_dir / "C3.wav"), bell_sig, SR, format="WAV")
    (inst_dir / "instrument.json").write_text(
        json.dumps({"name": "My Bell", "family": "keys", "description": "Custom bell test"}),
        encoding="utf-8",
    )

    monkeypatch.setenv("DECOMPOST_KITS_DIR", str(tmp_path / "kits"))
    monkeypatch.setenv("DECOMPOST_SOUNDFONTS_DIR", str(tmp_path / "empty_soundfonts"))
    voices = list_instruments()
    ids = [v.info.id for v in voices]
    assert "custom_inst_my_bell" in ids

    voice = get_instrument("custom_inst_my_bell")
    assert voice.info.name == "My Bell"
    assert voice.info.category == "custom"
    assert voice.info.backend == "sample_folder"

    for midi in (52, 60):  # E3 and C4 pitch-shifted from C3 (48)
        rendered = voice.render_note(midi_pitch=midi, duration_sec=0.35, velocity=0.9, sr=SR)
        assert rendered.ndim == 2 and rendered.shape[1] == 2
        assert np.all(np.isfinite(rendered))
        assert float(np.max(np.abs(rendered))) > 0.2


def test_pitched_conditioning_quantize_octave_mono_and_arp():
    step_sec = 0.125  # 120 BPM 16th notes
    grid = ScoreGrid(np.arange(0, 20, dtype=np.float64) * step_sec, bpm=120.0, duration_sec=2.0)

    # Quantize & octave shift
    late = [NoteEvent(start=0.54, end=0.80, pitch=48, amp=0.85)]
    q_notes = condition_pitched_notes(
        late, grid, duration_sec=2.0, quantize_strength=1.0, octave_shift=1
    )
    assert len(q_notes) == 1
    assert abs(q_notes[0].start - 0.50) < 1e-3
    assert q_notes[0].pitch == 60

    # Monophonic overlap trimming
    overlap = [
        NoteEvent(start=0.0, end=0.80, pitch=40, amp=0.85),
        NoteEvent(start=0.30, end=0.90, pitch=45, amp=0.90),
    ]
    mono = condition_pitched_notes(overlap, grid, duration_sec=2.0, is_mono=True)
    assert len(mono) == 2
    assert mono[0].end <= mono[1].start + 1e-4

    # Sensitivity filtering drops tiny ghost note in tight mode
    noisy = [
        NoteEvent(start=0.1, end=0.13, pitch=60, amp=0.18),
        NoteEvent(start=0.2, end=0.60, pitch=64, amp=0.85),
    ]
    tight = condition_pitched_notes(noisy, grid, duration_sec=2.0, sensitivity="tight")
    assert len(tight) == 1 and tight[0].pitch == 64

    # 8-bit arpeggiator turns simultaneous triad into sequential single-note steps
    triad = [
        NoteEvent(start=0.0, end=1.0, pitch=60, amp=0.8),
        NoteEvent(start=0.0, end=1.0, pitch=64, amp=0.8),
        NoteEvent(start=0.0, end=1.0, pitch=67, amp=0.8),
    ]
    arp = condition_pitched_notes(triad, grid, duration_sec=1.5, play_style="arp_8bit")
    assert len(arp) >= 6
    assert {n.pitch for n in arp[:3]} == {60, 64, 67}
    assert arp[0].start < arp[1].start < arp[2].start

    # Render track returns finite stereo audio matching duration
    voice = get_instrument("chiptune_pluck")
    audio, count = render_pitched_track(triad, grid, 1.5, voice, play_style="arp_8bit", sr=SR)
    assert count == len(arp)
    assert audio.shape == (int(1.5 * SR), 2)
    assert np.all(np.isfinite(audio))
    assert float(np.max(np.abs(audio))) > 0.1


def test_midi_encoder_produces_valid_smf():
    notes = [
        NoteEvent(start=0.0, end=0.5, pitch=60, amp=0.85),
        NoteEvent(start=0.5, end=1.0, pitch=64, amp=0.75),
        NoteEvent(start=1.0, end=1.5, pitch=67, amp=0.90),
    ]
    mid = encode_notes_to_midi_bytes(notes, bpm=120.0, gm_program=4, track_name="Test Rhodes")
    assert mid[:4] == b"MThd"
    assert b"MTrk" in mid
    assert b"\xC0\x04" in mid  # GM program change 4
    assert mid.endswith(b"\x00\xFF\x2F\x00")


def test_remix_pitched_api_end_to_end_workflow(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("DECOMPOST_PROJECTS_DIR", str(tmp_path / "projects"))
    monkeypatch.setenv("DECOMPOST_KITS_DIR", str(tmp_path / "empty_kits"))
    monkeypatch.setenv("DECOMPOST_SOUNDFONTS_DIR", str(tmp_path / "empty_soundfonts"))
    monkeypatch.setattr(sep_mod, "MODEL_RUNNER_OVERRIDE", _fake_model_runner)
    monkeypatch.setattr(drums_mod, "DRUM_TRANSCRIBER_OVERRIDE", _fake_drum_hits)
    monkeypatch.setattr(transcribe_mod, "TRANSCRIBER_OVERRIDE", _fake_pitched_notes)

    client = TestClient(create_app())

    wav_bytes = _make_wav_bytes(duration_sec=2.0)
    imp = client.post(
        "/api/projects/import",
        files={"file": ("Pitched_Remix_Test.wav", wav_bytes, "audio/wav")},
        data={"preset_id": "quick_4s", "title": "Café Synth"},
    )
    assert imp.status_code == 200
    pid = imp.json()["project_id"]
    job = _wait_job(client, imp.json()["job"]["job_id"])
    assert job["status"] == "completed"

    fin = client.post(f"/api/projects/{pid}/finalize")
    assert fin.status_code == 200

    ws = client.get(f"/api/projects/{pid}/remix/workspace").json()
    assert ws["is_finalized"] is True
    assert len(ws["instruments"]) == 18

    stems_by_id = {s["id"]: s for s in ws["stems"]}
    assert stems_by_id["drums"]["capabilities"]["kind"] == "drums"
    assert stems_by_id["bass"]["capabilities"]["kind"] == "pitched"
    assert stems_by_id["bass"]["capabilities"]["default_family"] == "bass"
    assert stems_by_id["bass"]["capabilities"]["default_tracking"] == "mono"
    assert stems_by_id["accompaniment"]["capabilities"]["kind"] == "pitched"
    assert stems_by_id["vocals"]["capabilities"]["kind"] == "pitched"

    # Switch bass to Re-Composed with 8-Bit NES Triangle Bass
    u1 = client.put(
        f"/api/projects/{pid}/remix/tracks/bass",
        json={"source_mode": "recomposed", "instrument_id": "nes_triangle_bass"},
    )
    assert u1.status_code == 200
    tr_bass_1 = u1.json()["workspace"]["tracks"]["bass"]
    assert tr_bass_1["source_mode"] == "recomposed"
    assert tr_bass_1["instrument_id"] == "nes_triangle_bass"
    assert tr_bass_1["note_count"] == 4
    v1 = tr_bass_1["rendered_version"]
    assert v1

    # Switch to Acid 303 with octave shift, staccato & brightness
    u2 = client.put(
        f"/api/projects/{pid}/remix/tracks/bass",
        json={
            "instrument_id": "acid_303_bass",
            "octave_shift": 1,
            "play_style": "staccato",
            "brightness": 0.5,
        },
    )
    assert u2.status_code == 200
    tr_bass_2 = u2.json()["workspace"]["tracks"]["bass"]
    assert tr_bass_2["instrument_id"] == "acid_303_bass"
    assert tr_bass_2["rendered_version"] != v1

    # Also recomposing drums so mix export combines drums + bass + original vocals
    u_drums = client.put(
        f"/api/projects/{pid}/remix/tracks/drums",
        json={"source_mode": "recomposed", "kit_id": "chiptune_8bit"},
    )
    assert u_drums.status_code == 200

    # Stream rendered bass WAV
    ren_bass = client.get(f"/api/projects/{pid}/remix/audio/rendered/bass")
    assert ren_bass.status_code == 200 and ren_bass.headers["content-type"].startswith("audio/wav")
    rb_data, rb_sr = sf.read(io.BytesIO(ren_bass.content), dtype="float32")
    assert rb_sr == SR and rb_data.ndim == 2 and float(np.max(np.abs(rb_data))) > 0.05

    # Instrument preview endpoints (phrase & chord)
    prev_p = client.get(f"/api/projects/{pid}/remix/instruments/juno_warm_pad/preview?mode=phrase")
    assert prev_p.status_code == 200 and prev_p.headers["content-type"].startswith("audio/wav")
    prev_c = client.get(f"/api/projects/{pid}/remix/instruments/rhodes_ep/preview?mode=chord&chord=Cmaj")
    assert prev_c.status_code == 200 and prev_c.headers["content-type"].startswith("audio/wav")

    # Standalone WAV & MIDI export (ASCII-safe filename for "Café Synth")
    exp_wav = client.get(f"/api/projects/{pid}/remix/export/stem/bass.wav")
    assert exp_wav.status_code == 200
    assert "acid_303_bass" in exp_wav.headers.get("content-disposition", "")

    exp_mid = client.get(f"/api/projects/{pid}/remix/export/midi/bass.mid")
    assert exp_mid.status_code == 200
    assert exp_mid.headers["content-type"].startswith("audio/midi")
    assert exp_mid.content[:4] == b"MThd"
    assert "Caf" in exp_mid.headers.get("content-disposition", "")

    # Combined mix WAV (recomposed drums + recomposed bass + original vocals)
    exp_mix = client.post(
        f"/api/projects/{pid}/remix/export/mix.wav",
        json={
            "tracks": {
                "drums": {"source_mode": "recomposed", "gain": 1.0, "muted": False},
                "bass": {"source_mode": "recomposed", "gain": 1.0, "muted": False},
                "vocals": {"source_mode": "original", "gain": 1.0, "muted": False},
            }
        },
    )
    assert exp_mix.status_code == 200
    mix_data, mix_sr = sf.read(io.BytesIO(exp_mix.content), dtype="float32")
    assert mix_sr == SR and mix_data.ndim == 2 and mix_data.shape[1] == 2
    assert float(np.max(np.abs(mix_data))) > 0.05

    # Reset workspace clears rendered WAVs and resets all tracks back to Original defaults
    pdir = tmp_path / "projects" / pid
    rendered_dir = pdir / "remix" / "rendered"
    assert (rendered_dir / "bass.wav").exists()
    assert (rendered_dir / "drums.wav").exists()

    rst = client.post(f"/api/projects/{pid}/remix/reset")
    assert rst.status_code == 200
    rst_data = rst.json()
    assert rst_data["is_finalized"] is True
    for s in rst_data["stems"]:
        assert s["has_rendered"] is False
        tr = rst_data["workspace"]["tracks"][s["id"]]
        assert tr["source_mode"] == "original"
        assert tr["rendered_version"] == ""
        assert tr["gain"] == 1.0
        assert tr["pan"] == 0.0
        assert tr["muted"] is False
        assert tr["hit_count"] == 0
        assert tr["note_count"] == 0
    assert not (rendered_dir / "bass.wav").exists()
    assert not (rendered_dir / "drums.wav").exists()


def test_lead_note_cache_version_invalidates_stale_bass_cache(tmp_path: Path, monkeypatch):
    from decompost.engine.remix.service import reconcile_workspace
    from decompost.models.project import FinalizedManifest, FinalizedStemEntry
    from decompost.models.remix import RemixTrackState, RemixWorkspace

    pdir = tmp_path / "proj"
    notes_dir = pdir / "score" / "notes"
    rendered_dir = pdir / "remix" / "rendered"
    notes_dir.mkdir(parents=True)
    rendered_dir.mkdir(parents=True)

    manifest = FinalizedManifest(
        project_id="p1",
        title="Ghost Town Test",
        finalized_at="2026-12-20T00:00:00Z",
        sample_rate=SR,
        duration_sec=10.0,
        rhythm={"bpm": 120.0, "time_signature": "4/4"},
        stems=[
            FinalizedStemEntry(id="bass", label="Bass", role="bass", path="bass.flac", rms_db=-18.0),
            FinalizedStemEntry(id="guitar", label="Guitar", role="guitar", path="guitar.flac", rms_db=-18.0),
        ],
    )

    # Legacy lead cache (no cache_version) should be rejected
    (notes_dir / "bass__lead.json").write_text(
        json.dumps(
            {
                "finalized_at": manifest.finalized_at,
                "stem_id": "bass",
                "mode": "lead",
                "notes": [{"start": 1.0, "end": 1.5, "pitch": 28, "amp": 0.9}],
            }
        ),
        encoding="utf-8",
    )
    # Legacy poly cache (no cache_version) should now ALSO be invalidated (POLY_NOTE_CACHE_VERSION=2)
    (notes_dir / "guitar__poly.json").write_text(
        json.dumps(
            {
                "finalized_at": manifest.finalized_at,
                "stem_id": "guitar",
                "mode": "poly",
                "notes": [{"start": 0.5, "end": 1.0, "pitch": 60, "amp": 0.8}],
            }
        ),
        encoding="utf-8",
    )

    # Bass now uses poly cache (Basic Pitch), so check bass__poly with v2 valid vs legacy invalid
    assert transcribe_mod.has_cached_notes(pdir, manifest, "bass", "lead") is False
    assert transcribe_mod.load_cached_notes_if_present(pdir, manifest, "bass", "lead") is None
    assert transcribe_mod.has_cached_notes(pdir, manifest, "guitar", "poly") is False
    assert transcribe_mod.load_cached_notes_if_present(pdir, manifest, "guitar", "poly") is None

    # reconcile_workspace must clear stale rendered_version on both stale bass & guitar
    (rendered_dir / "bass.wav").write_bytes(b"stale")
    (rendered_dir / "guitar.wav").write_bytes(b"stale")
    ws = RemixWorkspace(
        finalized_at_snapshot=manifest.finalized_at,
        tracks={
            "bass": RemixTrackState(
                stem_id="bass",
                source_mode="recomposed",
                instrument_id="nes_triangle_bass",
                rendered_version="old-v1",
                note_count=6,
            ),
            "guitar": RemixTrackState(
                stem_id="guitar",
                source_mode="recomposed",
                instrument_id="acoustic_pluck_guitar",
                rendered_version="old-g1",
                note_count=1,
            ),
        },
    )
    ws.save(pdir)

    reconciled = reconcile_workspace(pdir, manifest)
    assert reconciled.tracks["bass"].rendered_version == ""
    assert reconciled.tracks["bass"].source_mode == "original"
    assert reconciled.tracks["bass"].note_count == 0
    assert reconciled.tracks["guitar"].rendered_version == ""
    assert reconciled.tracks["guitar"].source_mode == "original"
    assert reconciled.tracks["guitar"].note_count == 0

    # Re-transcribing via get_or_transcribe_notes writes cache_version=2 for both lead and poly
    monkeypatch.setattr(transcribe_mod, "TRANSCRIBER_OVERRIDE", _fake_pitched_notes)
    bass_flac = pdir / "finalized" / "bass.flac"
    bass_flac.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(bass_flac), np.zeros((SR, 2), dtype=np.float32), SR, format="FLAC")
    guitar_flac = pdir / "finalized" / "guitar.flac"
    sf.write(str(guitar_flac), np.zeros((SR, 2), dtype=np.float32), SR, format="FLAC")

    notes = transcribe_mod.get_or_transcribe_notes(pdir, manifest, manifest.stems[0], "lead")
    assert len(notes) == 4
    saved_lead = json.loads((notes_dir / "bass__lead.json").read_text(encoding="utf-8"))
    assert saved_lead["cache_version"] == transcribe_mod.LEAD_NOTE_CACHE_VERSION
    assert transcribe_mod.has_cached_notes(pdir, manifest, "bass", "lead") is True

    g_notes = transcribe_mod.get_or_transcribe_notes(pdir, manifest, manifest.stems[1], "poly")
    assert len(g_notes) == 5
    saved_poly = json.loads((notes_dir / "guitar__poly.json").read_text(encoding="utf-8"))
    assert saved_poly["cache_version"] == transcribe_mod.POLY_NOTE_CACHE_VERSION
    assert transcribe_mod.has_cached_notes(pdir, manifest, "guitar", "poly") is True


def test_bass_fundamental_pad_cleanup_and_active_rms():
    from decompost.engine.remix.instruments import is_monophonic_output, resolve_tracking_mode
    from decompost.engine.remix.pitched_synth import compute_active_rms

    # Bass always uses Basic Pitch ('poly' cache) with monophonic output discipline
    assert resolve_tracking_mode("auto", "bass", "bass") == "poly"
    assert resolve_tracking_mode("mono", "bass", "bass") == "poly"
    assert is_monophonic_output("auto", "bass", "bass") is True
    assert is_monophonic_output("poly", "bass", "bass") is False

    grid = ScoreGrid(np.arange(0, 32, dtype=np.float64) * 0.125, bpm=120.0, duration_sec=4.0)

    # Bass monophonic fundamental preference: keeps C2 (36) over louder simultaneous C3 (48) overtone
    bass_raw = [
        NoteEvent(start=0.50, end=1.00, pitch=36, amp=0.62),  # fundamental C2
        NoteEvent(start=0.51, end=1.00, pitch=48, amp=0.88),  # octave ghost C3
        NoteEvent(start=0.51, end=1.00, pitch=72, amp=0.90),  # out-of-range >D4
    ]
    bass_clean = condition_pitched_notes(
        bass_raw, grid, duration_sec=4.0, is_mono=True, stem_role="bass", voice_family="bass"
    )
    assert len(bass_clean) == 1
    assert bass_clean[0].pitch == 36

    # Pad cleanup: drops >A5, drops ultra-short chatter, merges same-pitch <120ms gaps, caps polyphony
    pad_raw = [
        NoteEvent(start=0.10, end=0.50, pitch=96, amp=0.80),  # >A5 screaming ghost
        NoteEvent(start=0.10, end=0.18, pitch=60, amp=0.70),  # <140ms chatter
        NoteEvent(start=0.20, end=0.60, pitch=60, amp=0.70),
        NoteEvent(start=0.66, end=1.10, pitch=60, amp=0.75),  # gap 60ms -> merge
        NoteEvent(start=0.20, end=1.00, pitch=64, amp=0.65),
        NoteEvent(start=0.20, end=1.00, pitch=67, amp=0.60),
        NoteEvent(start=0.20, end=1.00, pitch=71, amp=0.35),  # 4th note -> capped to 3
        NoteEvent(start=0.20, end=1.00, pitch=72, amp=0.40),  # octave overtone of 60 -> pruned
    ]
    pad_clean = condition_pitched_notes(
        pad_raw,
        grid,
        duration_sec=4.0,
        sensitivity="standard",
        is_mono=False,
        stem_role="synth.pads_strings",
        voice_family="pads",
    )
    pitches = [n.pitch for n in pad_clean]
    assert all(p <= 81 for p in pitches)
    assert 72 not in pitches
    assert len(pad_clean) <= 3
    c4 = next(n for n in pad_clean if n.pitch == 60)
    assert c4.end >= 1.05  # merged across the 60ms gap

    # compute_active_rms ignores long silence instead of diluting RMS downward
    sig = np.zeros((4 * SR, 2), dtype=np.float32)
    t = np.arange(SR, dtype=np.float32) / SR
    sig[:SR, 0] = 0.5 * np.sin(2.0 * np.pi * 220.0 * t)
    sig[:SR, 1] = sig[:SR, 0]
    overall_rms = float(np.sqrt(np.mean(sig ** 2)))
    active_rms = compute_active_rms(sig, sr=SR)
    assert active_rms > overall_rms * 1.6
    assert abs(active_rms - (0.5 / np.sqrt(2.0))) < 0.03


def test_recompose_fit_scoring_and_equal_power_blend(tmp_path: Path, monkeypatch):
    from decompost.engine.remix.service import evaluate_recompose_fit

    # 1. Identical pitched harmonic bursts score as "great"
    t = np.arange(SR * 2, dtype=np.float32) / SR
    burst = np.zeros_like(t)
    for st in (0.0, 0.5, 1.0, 1.5):
        s0, s1 = int(st * SR), int((st + 0.35) * SR)
        seg_t = t[: s1 - s0]
        burst[s0:s1] = np.sin(2.0 * np.pi * 220.0 * seg_t) * np.exp(-seg_t / 0.15)
    sig_stereo = np.stack([burst, burst], axis=-1)
    tier_ok, score_ok, reason_ok = evaluate_recompose_fit(sig_stereo, sig_stereo, SR, "pitched", 4)
    assert tier_ok == "great" and score_ok >= 0.7 and "pitch" in reason_ok.lower()

    # 2. Zero events / silent render recommends keeping Original
    tier_bad, score_bad, _ = evaluate_recompose_fit(sig_stereo, np.zeros_like(sig_stereo), SR, "pitched", 0)
    assert tier_bad == "original_recommended" and score_bad == 0.0

    # 3. API: blend persistence without re-rendering + blended mix WAV differs from pure dry/wet
    monkeypatch.setenv("DECOMPOST_PROJECTS_DIR", str(tmp_path / "projects"))
    monkeypatch.setenv("DECOMPOST_KITS_DIR", str(tmp_path / "empty_kits"))
    monkeypatch.setenv("DECOMPOST_SOUNDFONTS_DIR", str(tmp_path / "empty_soundfonts"))
    monkeypatch.setattr(sep_mod, "MODEL_RUNNER_OVERRIDE", _fake_model_runner)
    monkeypatch.setattr(drums_mod, "DRUM_TRANSCRIBER_OVERRIDE", _fake_drum_hits)
    monkeypatch.setattr(transcribe_mod, "TRANSCRIBER_OVERRIDE", _fake_pitched_notes)

    client = TestClient(create_app())
    imp = client.post(
        "/api/projects/import",
        files={"file": ("Blend_Test.wav", _make_wav_bytes(duration_sec=2.0), "audio/wav")},
        data={"preset_id": "quick_4s", "title": "Blend Test"},
    )
    assert imp.status_code == 200
    pid = imp.json()["project_id"]
    assert _wait_job(client, imp.json()["job"]["job_id"])["status"] == "completed"
    assert client.post(f"/api/projects/{pid}/finalize").status_code == 200

    # Pre-render role fit hints exist
    ws0 = client.get(f"/api/projects/{pid}/remix/workspace").json()
    by_id = {s["id"]: s for s in ws0["stems"]}
    assert by_id["bass"]["capabilities"]["role_fit_hint"] == "great"
    assert by_id["vocals"]["capabilities"]["role_fit_hint"] == "original_recommended"

    # Switching bass to recomposed renders, sets blend=1.0, and computes fit_tier/score/reason
    r1 = client.put(
        f"/api/projects/{pid}/remix/tracks/bass",
        json={"source_mode": "recomposed", "instrument_id": "nes_triangle_bass"},
    )
    assert r1.status_code == 200
    tr1 = r1.json()["workspace"]["tracks"]["bass"]
    assert tr1["blend"] == 1.0
    assert tr1["fit_tier"] in ("great", "fair", "original_recommended")
    assert tr1["fit_reason"]
    v1 = tr1["rendered_version"]

    # Setting blend=0.5 persists blend without forcing a re-render
    r2 = client.put(
        f"/api/projects/{pid}/remix/tracks/bass",
        json={"blend": 0.5},
    )
    assert r2.status_code == 200
    tr2 = r2.json()["workspace"]["tracks"]["bass"]
    assert tr2["blend"] == 0.5
    assert tr2["source_mode"] == "recomposed"
    assert tr2["rendered_version"] == v1

    # Equal-power mix export at blend=0.5 differs from both 0.0 and 1.0
    def _export(blend_val: float) -> np.ndarray:
        resp = client.post(
            f"/api/projects/{pid}/remix/export/mix.wav",
            json={
                "tracks": {
                    "drums": {"muted": True},
                    "vocals": {"muted": True},
                    "accompaniment": {"muted": True},
                    "bass": {"source_mode": "recomposed" if blend_val > 0 else "original", "blend": blend_val, "muted": False, "gain": 1.0},
                }
            },
        )
        assert resp.status_code == 200
        d, _ = sf.read(io.BytesIO(resp.content), dtype="float32")
        return d

    dry = _export(0.0)
    mid = _export(0.5)
    wet = _export(1.0)
    assert float(np.max(np.abs(mid - dry))) > 0.01
    assert float(np.max(np.abs(mid - wet))) > 0.01


def _make_minimal_sf2_bytes() -> bytes:
    """Build a valid minimal SF2 RIFF binary with 1 melodic preset (0:27) and 1 drum kit (128:0)."""
    import struct

    def _chunk(cid: bytes, data: bytes) -> bytes:
        pad = b"\x00" if (len(data) % 2 == 1) else b""
        return cid + struct.pack("<I", len(data)) + data + pad

    def _list(ltype: bytes, body: bytes) -> bytes:
        return _chunk(b"LIST", ltype + body)

    def _str20(s: str) -> bytes:
        return s.encode("ascii")[:20].ljust(20, b"\x00")

    sr = 22050
    n_loop = 200
    t = np.arange(n_loop, dtype=np.float64) / sr
    # Exact single-cycle-ish 440 Hz tone padded with zeros as required by SF2 spec
    wave = (0.75 * np.sin(2.0 * np.pi * 220.0 * t) * 32767.0).astype("<i2")
    smpl_data = wave.tobytes() + b"\x00" * (46 * 2)

    # INFO list
    info = _list(
        b"INFO",
        _chunk(b"ifil", struct.pack("<HH", 2, 1))
        + _chunk(b"isng", b"EMU8000\x00")
        + _chunk(b"INAM", b"TestSF2\x00"),
    )
    # sdta list
    sdta = _list(b"sdta", _chunk(b"smpl", smpl_data))

    # pdta list: 2 presets (Clean Guitar 0:27, SF2 Rock Kit 128:0) sharing 1 instrument & 1 sample
    phdr = (
        struct.pack("<20sHHHIII", _str20("Clean Guitar"), 27, 0, 0, 0, 0, 0)
        + struct.pack("<20sHHHIII", _str20("SF2 Rock Kit"), 0, 128, 1, 0, 0, 0)
        + struct.pack("<20sHHHIII", _str20("EOP"), 0, 0, 2, 0, 0, 0)
    )
    pbag = struct.pack("<HH", 0, 0) + struct.pack("<HH", 1, 0) + struct.pack("<HH", 2, 0)
    pmod = struct.pack("<HHhHH", 0, 0, 0, 0, 0)
    pgen = (
        struct.pack("<HH", 41, 0)  # instrument 0
        + struct.pack("<HH", 41, 0)  # instrument 0
        + struct.pack("<HH", 0, 0)
    )
    inst = struct.pack("<20sH", _str20("SineInst"), 0) + struct.pack("<20sH", _str20("EOI"), 1)
    ibag = struct.pack("<HH", 0, 0) + struct.pack("<HH", 4, 0)
    imod = struct.pack("<HHhHH", 0, 0, 0, 0, 0)
    igen = (
        struct.pack("<HBB", 43, 0, 127)  # keyRange 0..127
        + struct.pack("<HH", 54, 1)      # sampleModes = continuous loop
        + struct.pack("<HH", 58, 57)     # overridingRootKey = A3 (220 Hz)
        + struct.pack("<HH", 53, 0)      # sampleID = 0 (must be last)
        + struct.pack("<HH", 0, 0)
    )
    shdr = (
        struct.pack(
            "<20sIIIIIBbHH",
            _str20("Sine220"),
            0,          # dwStart
            n_loop,     # dwEnd
            0,          # dwStartLoop
            n_loop,     # dwEndLoop
            sr,         # dwSampleRate
            57,         # byOriginalKey (A3=220Hz)
            0,          # chCorrection
            0,          # wSampleLink
            1,          # sfSampleType = monoSample
        )
        + struct.pack("<20sIIIIIBbHH", _str20("EOS"), 0, 0, 0, 0, 0, 0, 0, 0, 0)
    )
    pdta = _list(
        b"pdta",
        _chunk(b"phdr", phdr)
        + _chunk(b"pbag", pbag)
        + _chunk(b"pmod", pmod)
        + _chunk(b"pgen", pgen)
        + _chunk(b"inst", inst)
        + _chunk(b"ibag", ibag)
        + _chunk(b"imod", imod)
        + _chunk(b"igen", igen)
        + _chunk(b"shdr", shdr),
    )
    return _chunk(b"RIFF", b"sfbk" + info + sdta + pdta)


def test_soundfont_upload_render_drum_and_delete_fallback(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("DECOMPOST_PROJECTS_DIR", str(tmp_path / "projects"))
    monkeypatch.setenv("DECOMPOST_KITS_DIR", str(tmp_path / "kits"))
    monkeypatch.setenv("DECOMPOST_SOUNDFONTS_DIR", str(tmp_path / "soundfonts"))
    monkeypatch.setattr(sep_mod, "MODEL_RUNNER_OVERRIDE", _fake_model_runner)
    monkeypatch.setattr(drums_mod, "DRUM_TRANSCRIBER_OVERRIDE", _fake_drum_hits)
    monkeypatch.setattr(transcribe_mod, "TRANSCRIBER_OVERRIDE", _fake_pitched_notes)

    client = TestClient(create_app())
    imp = client.post(
        "/api/projects/import",
        files={"file": ("SF2_Test.wav", _make_wav_bytes(duration_sec=2.0), "audio/wav")},
        data={"preset_id": "quick_4s", "title": "SF2 Test"},
    )
    assert imp.status_code == 200
    pid = imp.json()["project_id"]
    assert _wait_job(client, imp.json()["job"]["job_id"])["status"] == "completed"
    assert client.post(f"/api/projects/{pid}/finalize").status_code == 200

    # 1. Upload minimal SF2 file
    sf2_bytes = _make_minimal_sf2_bytes()
    up = client.post(
        f"/api/projects/{pid}/remix/soundfonts/upload",
        files={"file": ("Mini_Studio.sf2", sf2_bytes, "application/octet-stream")},
    )
    assert up.status_code == 200, up.text
    assert (tmp_path / "soundfonts" / "sf2" / "Mini_Studio.sf2").is_file()
    ws = up.json()
    assert len(ws["soundfonts"]) == 1
    sf_info = ws["soundfonts"][0]
    assert sf_info["preset_count"] == 1
    assert sf_info["drum_count"] == 1
    preset_id = sf_info["presets"][0]["id"]
    assert preset_id.startswith("sf2__")
    assert sf_info["presets"][0]["family"] == "guitar"
    drum_kit_id = sf_info["drums"][0]["id"]
    assert drum_kit_id.startswith("sf2drum__")
    assert any(k["id"] == drum_kit_id and k["category"] == "soundfont" for k in ws["kits"])

    # 2. Render pitched stem using SF2 preset (single-pass C++ streaming render)
    u_bass = client.put(
        f"/api/projects/{pid}/remix/tracks/bass",
        json={"source_mode": "recomposed", "instrument_id": preset_id},
    )
    assert u_bass.status_code == 200, u_bass.text
    tr_b = u_bass.json()["workspace"]["tracks"]["bass"]
    assert tr_b["instrument_id"] == preset_id
    assert tr_b["rendered_version"]
    ren_b = client.get(f"/api/projects/{pid}/remix/audio/rendered/bass")
    assert ren_b.status_code == 200
    b_data, b_sr = sf.read(io.BytesIO(ren_b.content), dtype="float32")
    assert b_sr == SR and b_data.ndim == 2 and float(np.max(np.abs(b_data))) > 0.05

    # 3. Preview SF2 preset (phrase, note, chord)
    for qs in ("mode=phrase", "mode=note&midi=60", "mode=chord&chord=Cmaj"):
        pv = client.get(f"/api/projects/{pid}/remix/instruments/{preset_id}/preview?{qs}")
        assert pv.status_code == 200, f"preview failed for {qs}: {pv.text}"
        p_data, _ = sf.read(io.BytesIO(pv.content), dtype="float32")
        assert float(np.max(np.abs(p_data))) > 0.05

    # 4. Render drums using SF2 bank-128 drum kit
    u_drums = client.put(
        f"/api/projects/{pid}/remix/tracks/drums",
        json={"source_mode": "recomposed", "kit_id": drum_kit_id},
    )
    assert u_drums.status_code == 200, u_drums.text
    ren_d = client.get(f"/api/projects/{pid}/remix/audio/rendered/drums")
    assert ren_d.status_code == 200
    d_data, _ = sf.read(io.BytesIO(ren_d.content), dtype="float32")
    assert float(np.max(np.abs(d_data))) > 0.05

    # 5. Delete SoundFont -> workspace safely falls back to built-in defaults
    rm = client.delete(f"/api/projects/{pid}/remix/soundfonts/{sf_info['slug']}")
    assert rm.status_code == 200
    ws_after = rm.json()
    assert len(ws_after["soundfonts"]) == 0
    assert ws_after["workspace"]["tracks"]["bass"]["instrument_id"] == "moog_sub_bass"
    assert ws_after["workspace"]["tracks"]["bass"]["source_mode"] == "original"
    assert ws_after["workspace"]["tracks"]["drums"]["kit_id"] == "chiptune_8bit"
    assert ws_after["workspace"]["tracks"]["drums"]["source_mode"] == "original"


def _make_minimal_sfz_zip_bytes() -> bytes:
    """Build an in-memory SFZ ZIP pack with #include fragment, pitched pad, and LinnDrum kit."""
    import zipfile

    def _wav_bytes(freq: float, dur: float, decay: float) -> bytes:
        sr = 22050
        t = np.arange(int(sr * dur), dtype=np.float32) / sr
        sig = (0.75 * np.sin(2.0 * np.pi * freq * t) * np.exp(-t / decay)).astype(np.float32)
        buf = io.BytesIO()
        sf.write(buf, sig, sr, format="WAV", subtype="PCM_16")
        return buf.getvalue()

    tone_wav = _wav_bytes(261.63, 0.8, 1.5)
    kick_wav = _wav_bytes(80.0, 0.25, 0.08)

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("MiniLinnPack/Samples/tone.wav", tone_wav)
        zf.writestr("MiniLinnPack/Samples/kick.wav", kick_wav)
        zf.writestr(
            "MiniLinnPack/Includes/common.sfz",
            "<global>\nampeg_release=0.25\n",
        )
        zf.writestr(
            "MiniLinnPack/WarmPad.sfz",
            '#include "Includes/common.sfz"\n<region>\nsample=Samples/tone.wav\nlokey=0 hikey=127 pitch_keycenter=60\n',
        )
        zf.writestr(
            "MiniLinnPack/LinnDrum.sfz",
            (
                "<global>\nloop_mode=one_shot\n"
                "<region>\nkey=36 sample=Samples/kick.wav\n"
                "<region>\nkey=38 sample=Samples/kick.wav\n"
                "<region>\nkey=42 sample=Samples/kick.wav\n"
            ),
        )
    return buf.getvalue()


def test_sfz_zip_upload_include_filter_render_and_delete_fallback(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("DECOMPOST_PROJECTS_DIR", str(tmp_path / "projects"))
    monkeypatch.setenv("DECOMPOST_KITS_DIR", str(tmp_path / "kits"))
    monkeypatch.setenv("DECOMPOST_SOUNDFONTS_DIR", str(tmp_path / "soundfonts"))
    monkeypatch.setattr(sep_mod, "MODEL_RUNNER_OVERRIDE", _fake_model_runner)
    monkeypatch.setattr(drums_mod, "DRUM_TRANSCRIBER_OVERRIDE", _fake_drum_hits)
    monkeypatch.setattr(transcribe_mod, "TRANSCRIBER_OVERRIDE", _fake_pitched_notes)

    client = TestClient(create_app())
    imp = client.post(
        "/api/projects/import",
        files={"file": ("SFZ_Test.wav", _make_wav_bytes(duration_sec=2.0), "audio/wav")},
        data={"preset_id": "quick_4s", "title": "SFZ Test"},
    )
    assert imp.status_code == 200
    pid = imp.json()["project_id"]
    assert _wait_job(client, imp.json()["job"]["job_id"])["status"] == "completed"
    assert client.post(f"/api/projects/{pid}/finalize").status_code == 200

    # 1. Upload zipped SFZ pack (verifies wrapper unwrapping + #include filtering)
    zip_bytes = _make_minimal_sfz_zip_bytes()
    up = client.post(
        f"/api/projects/{pid}/remix/soundfonts/upload",
        files={"file": ("MiniLinnPack.zip", zip_bytes, "application/zip")},
    )
    assert up.status_code == 200, up.text
    assert (tmp_path / "soundfonts" / "sfz" / "MiniLinnPack").is_dir()
    ws = up.json()
    assert len(ws["soundfonts"]) == 1
    pack = ws["soundfonts"][0]
    assert pack["format"] == "sfz"
    assert pack["preset_count"] == 1  # Includes/common.sfz MUST be filtered out!
    assert pack["drum_count"] == 1
    pad_id = pack["presets"][0]["id"]
    assert pad_id.startswith("sfz__")
    assert pack["presets"][0]["family"] == "pads"
    linn_id = pack["drums"][0]["id"]
    assert linn_id.startswith("sfzdrum__")
    assert any(k["id"] == linn_id and k["category"] == "soundfont" for k in ws["kits"])

    # 2. Render pitched stem using SFZ WarmPad (single-pass C++ pysfizz stream)
    u_acc = client.put(
        f"/api/projects/{pid}/remix/tracks/accompaniment",
        json={"source_mode": "recomposed", "instrument_id": pad_id},
    )
    assert u_acc.status_code == 200, u_acc.text
    ren_a = client.get(f"/api/projects/{pid}/remix/audio/rendered/accompaniment")
    assert ren_a.status_code == 200
    a_data, a_sr = sf.read(io.BytesIO(ren_a.content), dtype="float32")
    assert a_sr == SR and a_data.ndim == 2 and float(np.max(np.abs(a_data))) > 0.05

    # 3. Preview SFZ WarmPad (phrase, note, chord)
    for qs in ("mode=phrase", "mode=note&midi=60", "mode=chord&chord=Cmaj"):
        pv = client.get(f"/api/projects/{pid}/remix/instruments/{pad_id}/preview?{qs}")
        assert pv.status_code == 200, f"SFZ preview failed for {qs}: {pv.text}"
        p_data, _ = sf.read(io.BytesIO(pv.content), dtype="float32")
        assert float(np.max(np.abs(p_data))) > 0.05

    # 4. Render drums using SFZ LinnDrum kit + groove preview
    u_d = client.put(
        f"/api/projects/{pid}/remix/tracks/drums",
        json={"source_mode": "recomposed", "kit_id": linn_id},
    )
    assert u_d.status_code == 200, u_d.text
    ren_d = client.get(f"/api/projects/{pid}/remix/audio/rendered/drums")
    assert ren_d.status_code == 200
    d_data, _ = sf.read(io.BytesIO(ren_d.content), dtype="float32")
    assert float(np.max(np.abs(d_data))) > 0.05

    pv_d = client.get(f"/api/projects/{pid}/remix/kits/{linn_id}/preview?piece=groove")
    assert pv_d.status_code == 200
    pd_data, _ = sf.read(io.BytesIO(pv_d.content), dtype="float32")
    assert float(np.max(np.abs(pd_data))) > 0.05

    # 5. Delete SFZ pack -> removes folder & reverts tracks safely to built-in defaults
    rm = client.delete(f"/api/projects/{pid}/remix/soundfonts/{pack['slug']}")
    assert rm.status_code == 200
    ws_after = rm.json()
    assert len(ws_after["soundfonts"]) == 0
    assert ws_after["workspace"]["tracks"]["accompaniment"]["instrument_id"] == "rhodes_ep"
    assert ws_after["workspace"]["tracks"]["accompaniment"]["source_mode"] == "original"
    assert ws_after["workspace"]["tracks"]["drums"]["kit_id"] == "chiptune_8bit"
    assert ws_after["workspace"]["tracks"]["drums"]["source_mode"] == "original"


def _write_test_wav(path: Path, freq: float = 220.0, dur: float = 0.25, decay: float = 0.12) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sr = 22050
    t = np.arange(int(sr * dur), dtype=np.float32) / sr
    sig = (0.75 * np.sin(2.0 * np.pi * freq * t) * np.exp(-t / decay)).astype(np.float32)
    sf.write(str(path), sig, sr, format="WAV", subtype="PCM_16")


def test_essential_wav_from_mars_detect_import_index_and_render(tmp_path: Path, monkeypatch):
    from decompost.engine.remix import sfz as sfz_mod

    sf_root = tmp_path / "soundfonts"
    sfz_root = sf_root / "sfz"
    pack_dir = sfz_root / "Essential WAV From Mars - 16bit"

    # 1. Core drum kit (808)
    kit_dir = pack_dir / "Drums" / "02. Kits" / "808 From Mars" / "01. Clean Kit 01"
    for fname, freq, dec in (
        ("BD A 808 Decay C 04.wav", 65.0, 0.14),
        ("SD C 808 Tone A 05.wav", 210.0, 0.10),
        ("CH Combo 808.wav", 4200.0, 0.04),
        ("OH 808 Decay 05.wav", 3800.0, 0.18),
        ("Tom Hi B 808 08.wav", 180.0, 0.12),
        ("Tom Low B 808 11.wav", 110.0, 0.14),
        ("Cym A 808 Decay C 01.wav", 2400.0, 0.20),
        ("Clap A 808 Tape.wav", 950.0, 0.08),
    ):
        _write_test_wav(kit_dir / fname, freq=freq, dur=0.25, decay=dec)

    # 2. Specialty percussion-only kit (727 Congas)
    perc_dir = pack_dir / "Drums" / "02. Kits" / "727 From Mars" / "04. Congas 1"
    _write_test_wav(perc_dir / "Conga Hi Mute 727 18.wav", freq=320.0, dur=0.22, decay=0.10)
    _write_test_wav(perc_dir / "Conga Lo Mute 727 18.wav", freq=190.0, dur=0.22, decay=0.12)

    # 3. Cohesive multi-sampled synth (SH101 Sub Bass, with apostrophe in filename too)
    synth_dir = pack_dir / "Synths" / "SH101 From Mars" / "Sub Bass"
    _write_test_wav(synth_dir / "Sub's Bass SH101 C1.wav", freq=65.41, dur=0.5, decay=0.8)
    _write_test_wav(synth_dir / "Sub's Bass SH101 C2 01.wav", freq=130.81, dur=0.5, decay=0.8)
    _write_test_wav(synth_dir / "Sub's Bass SH101 C2 02.wav", freq=130.81, dur=0.5, decay=0.7)
    _write_test_wav(synth_dir / "Sub's Bass SH101 C3.wav", freq=261.63, dur=0.5, decay=0.8)

    # 4. Loop folder that MUST be skipped
    loop_dir = pack_dir / "Synths" / "SYS100 From Mars" / "SYS100 Loops"
    _write_test_wav(loop_dir / "Loop SYS100 01 124.wav", freq=220.0, dur=0.5, decay=1.0)

    monkeypatch.setenv("DECOMPOST_PROJECTS_DIR", str(tmp_path / "projects"))
    monkeypatch.setenv("DECOMPOST_KITS_DIR", str(tmp_path / "kits"))
    monkeypatch.setenv("DECOMPOST_SOUNDFONTS_DIR", str(sf_root))
    monkeypatch.setattr(sep_mod, "MODEL_RUNNER_OVERRIDE", _fake_model_runner)
    monkeypatch.setattr(drums_mod, "DRUM_TRANSCRIBER_OVERRIDE", _fake_drum_hits)
    monkeypatch.setattr(transcribe_mod, "TRANSCRIBER_OVERRIDE", _fake_pitched_notes)

    client = TestClient(create_app())

    # Before import: list_sfz_packs_payload is empty, pending endpoint detects folder with exact counts
    assert sfz_mod.list_sfz_packs_payload() == []
    pend_res = client.get("/api/remix/sfz-imports/pending")
    assert pend_res.status_code == 200
    pending = pend_res.json()["pending"]
    assert len(pending) == 1
    p_info = pending[0]
    assert p_info["folder_name"] == "Essential WAV From Mars - 16bit"
    assert p_info["bit_depth"] == "16-bit"
    assert p_info["core_drum_kits_count"] == 1
    assert p_info["percussion_kits_count"] == 1
    assert p_info["synth_patches_count"] == 1

    # Import core drums + synths (exclude percussion)
    imp_sfm = client.post(
        "/api/remix/sfz-imports/essential-wav",
        json={
            "folder_name": "Essential WAV From Mars - 16bit",
            "include_drums": True,
            "include_percussion": False,
            "include_synths": True,
        },
    )
    assert imp_sfm.status_code == 200, imp_sfm.text
    imp_data = imp_sfm.json()
    assert imp_data["pending"] == []
    pack = imp_data["imported"]
    assert pack["drum_count"] == 1
    assert pack["preset_count"] == 1
    assert (pack_dir / ".decompost_sfz_index.json").is_file()
    assert (pack_dir / "sfz_drums").is_dir()
    assert (pack_dir / "sfz_synths").is_dir()

    kit_id = pack["drums"][0]["id"]
    synth_id = pack["presets"][0]["id"]
    assert pack["presets"][0]["family"] == "bass"

    # Import a project & finalize to verify end-to-end workspace + pysfizz audio rendering
    imp = client.post(
        "/api/projects/import",
        files={"file": ("SFM_Test.wav", _make_wav_bytes(duration_sec=2.0), "audio/wav")},
        data={"preset_id": "quick_4s", "title": "SFM Test"},
    )
    assert imp.status_code == 200
    pid = imp.json()["project_id"]
    assert _wait_job(client, imp.json()["job"]["job_id"])["status"] == "completed"
    assert client.post(f"/api/projects/{pid}/finalize").status_code == 200

    ws = client.get(f"/api/projects/{pid}/remix/workspace").json()
    assert ws["pending_sfz_imports"] == []
    assert any(k["id"] == kit_id for k in ws["kits"])
    assert any(p["id"] == synth_id for sf_p in ws["soundfonts"] for p in sf_p["presets"])

    # Render & preview drum kit
    u_d = client.put(
        f"/api/projects/{pid}/remix/tracks/drums",
        json={"source_mode": "recomposed", "kit_id": kit_id},
    )
    assert u_d.status_code == 200, u_d.text
    ren_d = client.get(f"/api/projects/{pid}/remix/audio/rendered/drums")
    assert ren_d.status_code == 200
    d_audio, _ = sf.read(io.BytesIO(ren_d.content), dtype="float32")
    assert d_audio.ndim == 2 and np.all(np.isfinite(d_audio)) and float(np.max(np.abs(d_audio))) > 0.05

    pv_d = client.get(f"/api/projects/{pid}/remix/kits/{kit_id}/preview?piece=groove")
    assert pv_d.status_code == 200
    pvd_audio, _ = sf.read(io.BytesIO(pv_d.content), dtype="float32")
    assert np.all(np.isfinite(pvd_audio)) and float(np.max(np.abs(pvd_audio))) > 0.05

    # Render & preview synth
    u_b = client.put(
        f"/api/projects/{pid}/remix/tracks/bass",
        json={"source_mode": "recomposed", "instrument_id": synth_id},
    )
    assert u_b.status_code == 200, u_b.text
    ren_b = client.get(f"/api/projects/{pid}/remix/audio/rendered/bass")
    assert ren_b.status_code == 200
    b_audio, _ = sf.read(io.BytesIO(ren_b.content), dtype="float32")
    assert b_audio.ndim == 2 and np.all(np.isfinite(b_audio)) and float(np.max(np.abs(b_audio))) > 0.05

    pv_b = client.get(f"/api/projects/{pid}/remix/instruments/{synth_id}/preview?mode=phrase")
    assert pv_b.status_code == 200
    pvb_audio, _ = sf.read(io.BytesIO(pv_b.content), dtype="float32")
    assert np.all(np.isfinite(pvb_audio)) and float(np.max(np.abs(pvb_audio))) > 0.05

    # Fast indexed reload: clearing cache & inspecting must NOT call _create_sfz_synth
    sfz_mod._clear_cache_for_dir(pack_dir)

    def _boom(*_args, **_kwargs):
        raise AssertionError("_create_sfz_synth should not be called when index exists")

    monkeypatch.setattr(sfz_mod, "_create_sfz_synth", _boom)
    reloaded = sfz_mod.inspect_sfz_pack(pack_dir)
    assert reloaded["drum_count"] == 1 and reloaded["preset_count"] == 1

    # Re-import with percussion enabled -> drum_count == 2
    monkeypatch.undo()
    monkeypatch.setenv("DECOMPOST_SOUNDFONTS_DIR", str(sf_root))
    imp_sfm2 = client.post(
        "/api/remix/sfz-imports/essential-wav",
        json={
            "folder_name": "Essential WAV From Mars - 16bit",
            "include_drums": True,
            "include_percussion": True,
            "include_synths": True,
        },
    )
    assert imp_sfm2.status_code == 200, imp_sfm2.text
    assert imp_sfm2.json()["imported"]["drum_count"] == 2

    # Verify 1-level double-nested extraction is also detected cleanly
    nested_dir = sfz_root / "Essential WAV Nested" / "Essential WAV From Mars - 24bit" / "Drums" / "02. Kits" / "909 From Mars" / "01. Clean Kit"
    _write_test_wav(nested_dir / "BD 909 Clean.wav", freq=70.0)
    _write_test_wav(nested_dir / "SD 909 Clean.wav", freq=200.0)
    pend2 = client.get("/api/remix/sfz-imports/pending").json()["pending"]
    assert len(pend2) == 1
    assert pend2[0]["folder_name"] == "Essential WAV Nested"
    assert pend2[0]["core_drum_kits_count"] == 1
