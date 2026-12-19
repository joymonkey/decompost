"""Unit and API tests for Guided Stem Rescue ("Recover Missing Parts")."""
from __future__ import annotations

import librosa
import numpy as np
from fastapi.testclient import TestClient

import decompost.engine.separator as sep_mod
from decompost.api.app import create_app
from decompost.config import SR
from decompost.engine.rescue import apply_rescue_patches, scan_rescue_candidates
from decompost.models.project import RescuePatch
from tests.test_api_workflow import _fake_model_runner, _make_wav_bytes, _wait_job


def _band_power(stereo: np.ndarray, t0: float, t1: float, f_lo: float, f_hi: float) -> float:
    mono = stereo.mean(axis=0)[int(t0 * SR):int(t1 * SR)]
    S = np.abs(librosa.stft(mono, n_fft=4096, hop_length=512))
    freqs = librosa.fft_frequencies(sr=SR, n_fft=4096)
    m = (freqs >= f_lo) & (freqs <= f_hi)
    return float(np.sum(S[m] ** 2))


def test_stem_rescue_recovers_missing_bass_without_pulling_midrange_strings():
    dur = 4.4
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float32) / float(SR)

    # Bass note E2 (82.4 Hz) + 2nd harmonic (164.8 Hz) + 3rd harmonic (247.2 Hz)
    bass_full = (
        0.34 * np.sin(2 * np.pi * 82.41 * t)
        + 0.17 * np.sin(2 * np.pi * 164.81 * t)
        + 0.08 * np.sin(2 * np.pi * 247.22 * t)
    ).astype(np.float32)

    # Midrange strings chord (A4=440 Hz, C#5=554.37 Hz, E5=659.25 Hz) playing continuously
    strings_chords = (
        0.24 * np.sin(2 * np.pi * 440.0 * t)
        + 0.20 * np.sin(2 * np.pi * 554.37 * t)
        + 0.18 * np.sin(2 * np.pi * 659.25 * t)
    ).astype(np.float32)

    split_idx = int(2.2 * SR)
    bass_stem = np.zeros((2, n), dtype=np.float32)
    pads_stem = np.stack([strings_chords, strings_chords])

    # 0.0 - 2.2s: Bass is properly in `bass` stem
    bass_stem[:, :split_idx] = bass_full[:split_idx]
    # 2.2 - 4.4s: Bass dropped out of `bass` and landed inside `other_pads` with the strings!
    pads_stem[:, split_idx:] += bass_full[split_idx:]

    drums_stem = np.zeros((2, n), dtype=np.float32)
    stems = {"bass": bass_stem, "other_pads": pads_stem, "drums": drums_stem}

    # 1. Diagnostic scan should detect the ~2.2-4.4s dropout and recommend `other_pads`
    scan = scan_rescue_candidates(stems, "bass")
    assert len(scan["dropout_ranges"]) >= 1
    dr = scan["dropout_ranges"][0]
    assert 1.8 <= dr["start_sec"] <= 2.6 and dr["end_sec"] >= 4.0
    top_donor = scan["donors"][0]
    assert top_donor["stem_id"] == "other_pads" and top_donor["recommended"] is True

    # 2. Apply RescuePatch with strength=0.95 & harmonic tracking
    orig_sum = stems["bass"] + stems["other_pads"]
    orig_strings_hi = _band_power(stems["other_pads"], 2.4, 4.1, 400.0, 1200.0)
    expected_bass_lo = _band_power(np.stack([bass_full, bass_full]), 2.4, 4.1, 40.0, 210.0)

    patch = RescuePatch(
        id="r1",
        target_stem="bass",
        donor_stems=["other_pads"],
        scope="dropouts",
        min_freq_hz=25.0,
        max_freq_hz=scan["suggested_max_freq_hz"],
        strength=0.95,
        include_harmonics=True,
    )
    rescued = apply_rescue_patches(stems, [patch])

    # Exact lossless mix sum conservation
    new_sum = rescued["bass"] + rescued["other_pads"]
    assert float(np.max(np.abs(new_sum - orig_sum))) < 1e-4

    # Recovered >80% of missing bass power in the dropout section
    recovered_bass_lo = _band_power(rescued["bass"], 2.4, 4.1, 40.0, 210.0)
    assert recovered_bass_lo >= 0.80 * expected_bass_lo

    # Midrange string chords (>94%) remain intact in `other_pads` (almost zero string bleed into `bass`)
    remaining_strings_hi = _band_power(rescued["other_pads"], 2.4, 4.1, 400.0, 1200.0)
    bleed_strings_in_bass = _band_power(rescued["bass"], 2.4, 4.1, 400.0, 1200.0)
    assert remaining_strings_hi >= 0.94 * orig_strings_hi
    assert bleed_strings_in_bass < 0.02 * orig_strings_hi


def test_rescue_api_and_undo_redo(tmp_path, monkeypatch):
    monkeypatch.setenv("DECOMPOST_PROJECTS_DIR", str(tmp_path / "projects"))
    monkeypatch.setattr(sep_mod, "MODEL_RUNNER_OVERRIDE", _fake_model_runner)
    client = TestClient(create_app())

    imp = client.post(
        "/api/projects/import",
        data={"preset_id": "quick_4s", "title": "Rescue API Song"},
        files={"file": ("song.wav", _make_wav_bytes(2.2), "audio/wav")},
    )
    pid = imp.json()["project_id"]
    _wait_job(client, imp.json()["job"]["job_id"])

    scan = client.get(f"/api/projects/{pid}/rescue-scan/bass")
    assert scan.status_code == 200
    assert scan.json()["target_stem"] == "bass"

    add = client.post(
        f"/api/projects/{pid}/rescues",
        json={
            "target_stem": "bass",
            "donor_stems": ["accompaniment"],
            "scope": "whole_song",
            "min_freq_hz": 25.0,
            "max_freq_hz": 230.0,
            "strength": 0.85,
            "include_harmonics": True,
        },
    )
    assert add.status_code == 200
    rescues = add.json()["project"]["rescues"]
    assert len(rescues) == 1
    rid = rescues[0]["id"]

    # Undo & Redo
    un = client.post(f"/api/projects/{pid}/undo")
    assert un.status_code == 200 and len(un.json()["project"]["rescues"]) == 0
    rd = client.post(f"/api/projects/{pid}/redo")
    assert rd.status_code == 200 and len(rd.json()["project"]["rescues"]) == 1

    # Delete rescue
    dl = client.delete(f"/api/projects/{pid}/rescues/{rid}")
    assert dl.status_code == 200 and len(dl.json()["project"]["rescues"]) == 0

    # Inspect Bass for mixed-in drum/synth bleed + Extract Drum bleed to Drums + Undo/Redo
    ins = client.get(f"/api/projects/{pid}/inspect-stem/bass")
    assert ins.status_code == 200
    ins_data = ins.json()
    bleed_types = [b["bleed_type"] for b in ins_data["mixed_in_bleed"]]
    assert "drums" in bleed_types and "high_synth" in bleed_types

    ex = client.post(
        f"/api/projects/{pid}/extract-bleed",
        json={"source_stem": "bass", "bleed_type": "drums", "destination_stem": "drums", "strength": 0.85},
    )
    assert ex.status_code == 200
    assert len(ex.json()["project"]["bleed_extracts"]) == 1
    eid = ex.json()["project"]["bleed_extracts"][0]["id"]

    un2 = client.post(f"/api/projects/{pid}/undo")
    assert un2.status_code == 200 and len(un2.json()["project"]["bleed_extracts"]) == 0
    rd2 = client.post(f"/api/projects/{pid}/redo")
    assert rd2.status_code == 200 and len(rd2.json()["project"]["bleed_extracts"]) == 1
    de2 = client.delete(f"/api/projects/{pid}/extract-bleed/{eid}")
    assert de2.status_code == 200 and len(de2.json()["project"]["bleed_extracts"]) == 0

    # Inspect Accompaniment & sub-split keeping only "other" (hiding guitar & piano)
    ins_acc = client.get(f"/api/projects/{pid}/inspect-stem/accompaniment")
    assert ins_acc.status_code == 200 and ins_acc.json()["can_subsplit"] is True
    sub = client.post(f"/api/projects/{pid}/subsplit/accompaniment", json={"keep_stems": ["other"]})
    assert sub.status_code == 200
    _wait_job(client, sub.json()["job"]["job_id"])
    st_after = client.get(f"/api/projects/{pid}").json()["project"]
    active_after = [s["id"] for s in st_after["active_stems"]]
    assert "other" in active_after and "guitar" not in active_after and "piano" not in active_after


def test_apply_inspect_unified_bleed_and_subsplit(tmp_path, monkeypatch):
    monkeypatch.setenv("DECOMPOST_PROJECTS_DIR", str(tmp_path / "projects"))
    monkeypatch.setattr(sep_mod, "MODEL_RUNNER_OVERRIDE", _fake_model_runner)
    client = TestClient(create_app())

    imp = client.post(
        "/api/projects/import",
        data={"preset_id": "quick_4s", "title": "Unified Inspect Song"},
        files={"file": ("song.wav", _make_wav_bytes(2.2), "audio/wav")},
    )
    pid = imp.json()["project_id"]
    _wait_job(client, imp.json()["job"]["job_id"])

    # 1. Bleed-only multi-select (do_subsplit=False) -> synchronous, atomic Undo
    res1 = client.post(
        f"/api/projects/{pid}/apply-inspect/bass",
        json={
            "do_subsplit": False,
            "bleed_extracts": [
                {"bleed_type": "drums", "destination_stem": "drums", "strength": 0.85},
                {"bleed_type": "high_synth", "destination_stem": None, "strength": 0.85},
            ],
        },
    )
    assert res1.status_code == 200
    d1 = res1.json()
    assert d1["mode"] == "sync"
    assert len(d1["payload"]["project"]["bleed_extracts"]) == 2

    un1 = client.post(f"/api/projects/{pid}/undo")
    assert un1.status_code == 200
    assert len(un1.json()["project"]["bleed_extracts"]) == 0

    # 2. Combined pre-split bleed cleanup + sub-split (do_subsplit=True) -> job + atomic Undo
    res2 = client.post(
        f"/api/projects/{pid}/apply-inspect/accompaniment",
        json={
            "do_subsplit": True,
            "keep_stems": ["other"],
            "bleed_extracts": [
                {"bleed_type": "drums", "destination_stem": "drums", "strength": 0.85},
            ],
        },
    )
    assert res2.status_code == 200
    d2 = res2.json()
    assert d2["mode"] == "job"
    _wait_job(client, d2["job"]["job_id"])

    proj_after = client.get(f"/api/projects/{pid}").json()["project"]
    active_after = [s["id"] for s in proj_after["active_stems"]]
    assert "other" in active_after
    assert "guitar" not in active_after and "piano" not in active_after
    assert len(proj_after["bleed_extracts"]) == 1
    assert proj_after["bleed_extracts"][0]["source_stem"] == "accompaniment"

    # Single Undo reverts both the sub-split hidden stems/take AND the pre-split bleed extract
    un2 = client.post(f"/api/projects/{pid}/undo")
    assert un2.status_code == 200
    proj_undone = un2.json()["project"]
    assert len(proj_undone["bleed_extracts"]) == 0
    assert "guitar" not in proj_undone["hidden_stems"]
    assert "piano" not in proj_undone["hidden_stems"]



def test_as_is_upload_inspect_full_mix_split_and_history(tmp_path, monkeypatch):
    monkeypatch.setenv("DECOMPOST_PROJECTS_DIR", str(tmp_path / "projects"))
    monkeypatch.setattr(sep_mod, "MODEL_RUNNER_OVERRIDE", _fake_model_runner)
    client = TestClient(create_app())

    # 1. Fast upload-first As-Is import (no separation yet)
    imp = client.post(
        "/api/projects/import",
        data={"preset_id": "as_is", "title": "Upload First Song"},
        files={"file": ("song.wav", _make_wav_bytes(2.2), "audio/wav")},
    )
    assert imp.status_code == 200
    pid = imp.json()["project_id"]
    _wait_job(client, imp.json()["job"]["job_id"])

    proj0 = client.get(f"/api/projects/{pid}").json()["project"]
    assert [s["id"] for s in proj0["active_stems"]] == ["full_mix"]
    assert proj0["active_stems"][0]["can_subsplit"] is True
    assert proj0["history_entries"] == []

    # 2. Quick acoustic inspection of Full Mix recommends a preset & 4 stem targets
    ins = client.get(f"/api/projects/{pid}/inspect-stem/full_mix")
    assert ins.status_code == 200
    ins_data = ins.json()
    assert ins_data["can_subsplit"] is True
    assert ins_data["recommended_preset"] in ("quick_4s", "band_6s", "vocalist", "full_deep")
    assert len(ins_data["subsplit_targets"]) == 4

    # 3. Split Full Mix from the Inspect modal
    sp = client.post(
        f"/api/projects/{pid}/apply-inspect/full_mix",
        json={
            "do_subsplit": True,
            "split_preset_id": "quick_4s",
            "keep_stems": ["vocals", "drums", "bass", "accompaniment"],
            "bleed_extracts": [],
        },
    )
    assert sp.status_code == 200 and sp.json()["mode"] == "job"
    _wait_job(client, sp.json()["job"]["job_id"])

    proj1 = client.get(f"/api/projects/{pid}").json()["project"]
    active1 = {s["id"] for s in proj1["active_stems"]}
    assert "full_mix" not in active1
    assert {"vocals", "drums", "bass", "accompaniment"}.issubset(active1)
    assert len(proj1["history_entries"]) == 1
    assert proj1["history_entries"][0]["status"] == "applied"

    # 4. Single Undo reverts cleanly back to Full Mix and marks entry as undone in history
    un = client.post(f"/api/projects/{pid}/undo")
    assert un.status_code == 200
    proj_u = un.json()["project"]
    assert [s["id"] for s in proj_u["active_stems"]] == ["full_mix"]
    assert len(proj_u["history_entries"]) == 1
    assert proj_u["history_entries"][0]["status"] == "undone"


def test_full_mix_3_level_tree_split_and_precision(tmp_path, monkeypatch):
    monkeypatch.setenv("DECOMPOST_PROJECTS_DIR", str(tmp_path / "projects"))
    monkeypatch.setattr(sep_mod, "MODEL_RUNNER_OVERRIDE", _fake_model_runner)
    client = TestClient(create_app())

    imp = client.post(
        "/api/projects/import",
        data={"preset_id": "as_is", "title": "3-Level Tree Song"},
        files={"file": ("song.wav", _make_wav_bytes(2.2), "audio/wav")},
    )
    assert imp.status_code == 200
    pid = imp.json()["project_id"]
    _wait_job(client, imp.json()["job"]["job_id"])

    ins = client.get(f"/api/projects/{pid}/inspect-stem/full_mix")
    assert ins.status_code == 200
    ins_data = ins.json()
    assert "vocals" in ins_data["tree_children"]
    assert "accompaniment" in ins_data["tree_children"]
    assert "other" in ins_data["tree_children"]

    # Expand Accompaniment AND Other (3 levels) in one pass, with high_precision=True and Piano unchecked
    sp = client.post(
        f"/api/projects/{pid}/apply-inspect/full_mix",
        json={
            "do_subsplit": True,
            "expand_passes": ["accomp_6s", "other_2s"],
            "high_precision": True,
            "keep_stems": ["vocals", "drums", "bass", "guitar", "other_synths", "other_pads"],
            "bleed_extracts": [],
        },
    )
    assert sp.status_code == 200 and sp.json()["mode"] == "job"
    _wait_job(client, sp.json()["job"]["job_id"])

    proj = client.get(f"/api/projects/{pid}").json()["project"]
    active = {s["id"] for s in proj["active_stems"]}
    assert "other_synths" in active and "other_pads" in active
    assert "piano" not in active
    assert proj["passes"]["root_4s"]["takes"][0]["model_id"] == "htdemucs_ft"
    assert "High Precision" in proj["history_entries"][0]["description"]

    # Single Undo returns cleanly to Full Mix
    un = client.post(f"/api/projects/{pid}/undo")
    assert un.status_code == 200
    assert [s["id"] for s in un.json()["project"]["active_stems"]] == ["full_mix"]


def test_merge_sibling_stems_auto_collapses_subsplit(tmp_path, monkeypatch):
    monkeypatch.setenv("DECOMPOST_PROJECTS_DIR", str(tmp_path / "projects"))
    monkeypatch.setattr(sep_mod, "MODEL_RUNNER_OVERRIDE", _fake_model_runner)
    client = TestClient(create_app())

    imp = client.post(
        "/api/projects/import",
        data={"preset_id": "vocalist", "title": "Sibling Collapse Song"},
        files={"file": ("song.wav", _make_wav_bytes(2.2), "audio/wav")},
    )
    assert imp.status_code == 200
    pid = imp.json()["project_id"]
    _wait_job(client, imp.json()["job"]["job_id"])

    proj0 = client.get(f"/api/projects/{pid}").json()["project"]
    active0 = {s["id"] for s in proj0["active_stems"]}
    assert "lead_vocals" in active0 and "backing_vocals" in active0 and "vocals" not in active0

    # Merge Backing Vocals back into Lead Vocals -> should auto-collapse vocals_kara back to Vocals!
    mg = client.post(
        f"/api/projects/{pid}/merge-stem",
        json={"from_stem": "backing_vocals", "to_stem": "lead_vocals"},
    )
    assert mg.status_code == 200
    proj1 = mg.json()["project"]
    active1 = {s["id"] for s in proj1["active_stems"]}
    assert "vocals" in active1
    assert "lead_vocals" not in active1 and "backing_vocals" not in active1
    assert proj1["passes"]["vocals_kara"]["enabled"] is False
    assert proj1["merges"] == {}

    # Undo cleanly restores Lead Vocals + Backing Vocals
    un = client.post(f"/api/projects/{pid}/undo")
    assert un.status_code == 200
    active_u = {s["id"] for s in un.json()["project"]["active_stems"]}
    assert "lead_vocals" in active_u and "backing_vocals" in active_u
