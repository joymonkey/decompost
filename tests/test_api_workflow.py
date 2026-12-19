"""End-to-end FastAPI workflow tests: Preset Import, Remask, RegionPatch, Undo/Redo, Sub-Split, Takes, ZIP & Manifest."""
from __future__ import annotations

import io
import json
import time
import zipfile

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

import decompost.engine.separator as sep_mod
from decompost.api.app import create_app
from decompost.config import SR


def _fake_model_runner(pass_id: str, model_id: str, parent_audio: np.ndarray) -> dict[str, np.ndarray]:
    n = parent_audio.shape[1]
    t = np.arange(n, dtype=np.float32) / float(SR)
    scale = 1.05 if "ft" in model_id or "Kim" in model_id else 1.0

    def wave(freq: float, amp: float) -> np.ndarray:
        sig = (amp * scale * np.sin(2 * np.pi * freq * t)).astype(np.float32)
        return np.stack([sig, sig])

    if pass_id == "root_4s":
        v = wave(440.0, 0.22)
        d = wave(90.0, 0.25)
        b = wave(55.0, 0.25)
        a = parent_audio - (v + d + b)
        return {"vocals": v, "drums": d, "bass": b, "accompaniment": a.astype(np.float32)}
    if pass_id == "accomp_6s":
        g = wave(330.0, 0.20)
        p = wave(660.0, 0.15)
        o = wave(990.0, 0.12)
        return {"guitar": g, "piano": p, "other": o}
    if pass_id == "vocals_kara":
        lv = parent_audio * 0.75
        bv = parent_audio * 0.25
        return {"lead_vocals": lv.astype(np.float32), "backing_vocals": bv.astype(np.float32)}
    if pass_id == "other_2s":
        return {"other_synths": (parent_audio * 0.6).astype(np.float32), "other_pads": (parent_audio * 0.4).astype(np.float32)}
    raise ValueError(pass_id)


def _make_wav_bytes(duration_sec: float = 2.4) -> bytes:
    t = np.arange(int(duration_sec * SR), dtype=np.float32) / float(SR)
    # Periodic 120 BPM kick-like pulse + harmonic tones across guitar/piano/other bands
    pulse = (np.sin(2 * np.pi * 2.0 * t) > 0.8).astype(np.float32) * np.sin(2 * np.pi * 80.0 * t) * 0.3
    harm = (
        0.22 * np.sin(2 * np.pi * 330.0 * t)
        + 0.18 * np.sin(2 * np.pi * 660.0 * t)
        + 0.16 * np.sin(2 * np.pi * 990.0 * t)
    )
    stereo = np.stack([pulse + harm, pulse + harm], axis=1).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, stereo, SR, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def _wait_job(client: TestClient, job_id: str) -> dict:
    for _ in range(450):
        r = client.get(f"/api/jobs/{job_id}")
        assert r.status_code == 200
        j = r.json()
        if j["status"] in ("completed", "failed"):
            assert j["status"] == "completed", j.get("error")
            return j
        time.sleep(0.1)
    raise TimeoutError("Background job did not complete in time")


def test_full_studio_lifecycle(tmp_path, monkeypatch):
    monkeypatch.setenv("DECOMPOST_PROJECTS_DIR", str(tmp_path / "projects"))
    monkeypatch.setattr(sep_mod, "MODEL_RUNNER_OVERRIDE", _fake_model_runner)

    client = TestClient(create_app())

    # 1. Meta & empty explicit library
    meta = client.get("/api/meta").json()
    assert len(meta["presets"]) == 4
    assert client.get("/api/projects").json()["projects"] == []

    # 2. Import with Quick 4-Stem preset
    wav_bytes = _make_wav_bytes(2.4)
    imp = client.post(
        "/api/projects/import",
        data={"preset_id": "quick_4s", "title": "Test Rock Song"},
        files={"file": ("rock.wav", wav_bytes, "audio/wav")},
    )
    assert imp.status_code == 200
    imp_data = imp.json()
    pid = imp_data["project_id"]
    _wait_job(client, imp_data["job"]["job_id"])

    # 3. Verify 4 stems + spectrogram visuals + audio streaming
    proj = client.get(f"/api/projects/{pid}").json()
    stem_ids = [s["id"] for s in proj["project"]["active_stems"]]
    assert stem_ids == ["vocals", "drums", "bass", "accompaniment"]
    assert len(proj["visuals"]["vocals"]["peaks"]) > 50
    assert len(proj["visuals"]["vocals"]["spec_b64"]) > 100

    for tid in ("original", "residual", "vocals"):
        ar = client.get(f"/api/projects/{pid}/audio/{tid}")
        assert ar.status_code == 200 and len(ar.content) > 1000

    # 4. On-demand sub-split of Accompaniment -> Guitar / Piano / Other
    sub = client.post(f"/api/projects/{pid}/subsplit/accompaniment")
    assert sub.status_code == 200
    _wait_job(client, sub.json()["job"]["job_id"])

    proj = client.get(f"/api/projects/{pid}").json()
    stem_ids = [s["id"] for s in proj["project"]["active_stems"]]
    assert "guitar" in stem_ids and "piano" in stem_ids and "other" in stem_ids
    assert "accompaniment" not in stem_ids

    # 5. Instant Wiener Re-Masking
    rm = client.post(
        f"/api/projects/{pid}/remask",
        json={
            "pass_id": "accomp_6s",
            "sharpness": 2.0,
            "stem_bias": {"guitar": 1.6, "piano": 0.8, "other": 1.0},
            "debleed_gate": 0.4,
            "conserve_mix": True,
        },
    )
    assert rm.status_code == 200
    assert rm.json()["project"]["passes"]["accomp_6s"]["wiener"]["sharpness"] == 2.0

    # 6. Alternate AI Model Take B + Switch back to Take A
    rr = client.post(
        f"/api/projects/{pid}/rerun-pass",
        json={"pass_id": "root_4s", "model_id": "htdemucs_ft"},
    )
    assert rr.status_code == 200
    _wait_job(client, rr.json()["job"]["job_id"])

    proj = client.get(f"/api/projects/{pid}").json()
    assert proj["project"]["passes"]["root_4s"]["active_take"] == "takeB"
    assert len(proj["project"]["passes"]["root_4s"]["takes"]) == 2

    sw = client.post(
        f"/api/projects/{pid}/switch-take",
        json={"pass_id": "root_4s", "take_id": "takeA"},
    )
    assert sw.status_code == 200
    assert sw.json()["project"]["passes"]["root_4s"]["active_take"] == "takeA"

    # 7. Region Reassignment Patch + Undo / Redo
    pt = client.post(
        f"/api/projects/{pid}/patches",
        json={
            "start_sec": 0.4,
            "end_sec": 1.2,
            "from_stem": "guitar",
            "to_stem": "other",
            "band": "mids",
            "crossfade_ms": 15.0,
        },
    )
    assert pt.status_code == 200
    assert len(pt.json()["project"]["patches"]) == 1

    un = client.post(f"/api/projects/{pid}/undo")
    assert un.status_code == 200 and len(un.json()["project"]["patches"]) == 0

    rd = client.post(f"/api/projects/{pid}/redo")
    assert rd.status_code == 200 and len(rd.json()["project"]["patches"]) == 1

    # 8. Export DAW Stem Pack ZIP, Custom Sub-Mix WAV, and Finalize Stems Manifest
    zp = client.get(f"/api/projects/{pid}/export/stems.zip?fmt=flac")
    assert zp.status_code == 200
    with zipfile.ZipFile(io.BytesIO(zp.content)) as zf:
        names = zf.namelist()
        assert len(names) == 6
        assert all(n.endswith(".flac") for n in names)

    sm = client.post(
        f"/api/projects/{pid}/export/submix.wav",
        json={"gains": {"vocals": 0.0, "drums": 1.0, "bass": 1.0, "guitar": 1.0}},
    )
    assert sm.status_code == 200 and sm.content[:4] == b"RIFF"

    fin = client.post(f"/api/projects/{pid}/finalize")
    assert fin.status_code == 200
    manifest = fin.json()["manifest"]
    assert manifest["schema_version"] == 1
    assert len(manifest["stems"]) == 6
    manifest_disk = json.loads((tmp_path / "projects" / pid / "finalized" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest_disk["project_id"] == pid


def test_silent_guitar_autoprune_and_other_subsplit(tmp_path, monkeypatch):
    """Verify silent stems (like Guitar on an electronic track) are auto-pruned and Other sub-splits into 2 stems."""
    monkeypatch.setenv("DECOMPOST_PROJECTS_DIR", str(tmp_path / "projects"))

    def synth_only_runner(pass_id: str, model_id: str, parent_audio: np.ndarray):
        if pass_id == "accomp_6s":
            # Guitar has near-zero energy (-96 dB), while Piano and Other carry the accompaniment
            silent_g = np.full_like(parent_audio, 1e-5)
            return {
                "guitar": silent_g,
                "piano": (parent_audio * 0.35).astype(np.float32),
                "other": (parent_audio * 0.65).astype(np.float32),
            }
        if pass_id == "other_2s":
            # Exercise the real DSP other_2s separator!
            return sep_mod._run_other_2s_raw(parent_audio, model_id)
        return _fake_model_runner(pass_id, model_id, parent_audio)

    monkeypatch.setattr(sep_mod, "MODEL_RUNNER_OVERRIDE", synth_only_runner)
    client = TestClient(create_app())

    imp = client.post(
        "/api/projects/import",
        data={"preset_id": "band_6s", "title": "Synth Only Song"},
        files={"file": ("synth.wav", _make_wav_bytes(2.0), "audio/wav")},
    )
    assert imp.status_code == 200
    pid = imp.json()["project_id"]
    _wait_job(client, imp.json()["job"]["job_id"])

    # 1. Guitar should be automatically removed from active_stems and listed in suppressed_stems
    proj = client.get(f"/api/projects/{pid}").json()["project"]
    active_ids = [s["id"] for s in proj["active_stems"]]
    suppressed_ids = [s["id"] for s in proj["suppressed_stems"]]
    assert "guitar" not in active_ids
    assert "guitar" in suppressed_ids

    # 2. User can restore Guitar with /restore-stem/guitar and re-hide with /hide-stem/guitar
    rest = client.post(f"/api/projects/{pid}/restore-stem/guitar").json()["project"]
    assert "guitar" in [s["id"] for s in rest["active_stems"]]
    rehid = client.post(f"/api/projects/{pid}/hide-stem/guitar").json()["project"]
    assert "guitar" not in [s["id"] for s in rehid["active_stems"]]

    # 3. Sub-split "other" into "other_synths" + "other_pads"
    sub = client.post(f"/api/projects/{pid}/subsplit/other")
    assert sub.status_code == 200
    _wait_job(client, sub.json()["job"]["job_id"])

    proj2 = client.get(f"/api/projects/{pid}").json()["project"]
    active_ids2 = [s["id"] for s in proj2["active_stems"]]
    assert "other" not in active_ids2
    assert "other_synths" in active_ids2 and "other_pads" in active_ids2

    # 4. Merge entire Piano stem into Bass (lossless) + Undo / Redo + Restore
    m = client.post(f"/api/projects/{pid}/merge-stem", json={"from_stem": "piano", "to_stem": "bass"})
    assert m.status_code == 200
    mp = m.json()["project"]
    assert "piano" not in [s["id"] for s in mp["active_stems"]]
    merged_entry = next(s for s in mp["suppressed_stems"] if s["id"] == "piano")
    assert merged_entry["reason"] == "merged" and merged_entry["merged_into"] == "bass"

    # Undo merge -> piano returns
    un = client.post(f"/api/projects/{pid}/undo").json()["project"]
    assert "piano" in [s["id"] for s in un["active_stems"]]

    # Redo merge -> piano merged again, then manual Restore brings it back
    rd = client.post(f"/api/projects/{pid}/redo").json()["project"]
    assert "piano" not in [s["id"] for s in rd["active_stems"]]
    res = client.post(f"/api/projects/{pid}/restore-stem/piano").json()["project"]
    assert "piano" in [s["id"] for s in res["active_stems"]]

    # 5. Manually hide/remove Piano lane
    hd = client.post(f"/api/projects/{pid}/hide-stem/piano").json()["project"]
    assert "piano" not in [s["id"] for s in hd["active_stems"]]
    hidden_entry = next(s for s in hd["suppressed_stems"] if s["id"] == "piano")
    assert hidden_entry["reason"] == "hidden"
