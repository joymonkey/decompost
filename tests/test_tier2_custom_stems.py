"""Tests for Tier 2 (Part 1): open stem graph, custom stems carved from regions, renaming, and export."""
from __future__ import annotations

import io
import json
import zipfile

import numpy as np
from fastapi.testclient import TestClient

import decompost.engine.separator as sep_mod
from decompost.api.app import create_app
from tests.test_api_workflow import _fake_model_runner, _make_wav_bytes, _wait_job


def test_meta_exposes_custom_stem_presets(tmp_path, monkeypatch):
    monkeypatch.setenv("DECOMPOST_PROJECTS_DIR", str(tmp_path / "projects"))
    client = TestClient(create_app())
    meta = client.get("/api/meta").json()
    presets = meta.get("custom_stem_presets", [])
    ids = {p["id"] for p in presets}
    assert {"organ", "flute", "brass", "strings", "synth_fx", "percussion", "custom"}.issubset(ids)


def test_carve_selection_to_new_stem_rename_undo_and_export(tmp_path, monkeypatch):
    monkeypatch.setenv("DECOMPOST_PROJECTS_DIR", str(tmp_path / "projects"))
    monkeypatch.setattr(sep_mod, "MODEL_RUNNER_OVERRIDE", _fake_model_runner)
    client = TestClient(create_app())

    imp = client.post(
        "/api/projects/import",
        data={"preset_id": "band_6s", "title": "Ghost Town Custom Stems"},
        files={"file": ("ghost.wav", _make_wav_bytes(3.0), "audio/wav")},
    )
    assert imp.status_code == 200
    pid = imp.json()["project_id"]
    _wait_job(client, imp.json()["job"]["job_id"])

    pdir = tmp_path / "projects" / pid
    other_before = sep_mod.load_stereo_44k(pdir / "rendered_stems" / "other.wav")

    # 1. Carve a short 0.35s slice from `other` into a new custom Flute lane
    carve = client.post(
        f"/api/projects/{pid}/custom-stems/from-region",
        json={
            "start_sec": 0.2,
            "end_sec": 0.55,
            "from_stem": "other",
            "label": "Flute",
            "role": "winds.flute",
            "color": "#2dd4bf",
            "band": "full",
            "crossfade_ms": 15.0,
        },
    )
    assert carve.status_code == 200
    p1 = carve.json()["project"]
    custom_ids = list(p1["custom_stems"].keys())
    assert len(custom_ids) == 1
    cid = custom_ids[0]
    assert cid.startswith("custom_flute_")

    # Must NOT be auto-pruned even though only 0.35s of 3.0s is populated
    active_ids = [s["id"] for s in p1["active_stems"]]
    assert cid in active_ids

    # Verify exact sum invariance: other_after + custom_after == other_before
    other_after = sep_mod.load_stereo_44k(pdir / "rendered_stems" / "other.wav")
    flute_after = sep_mod.load_stereo_44k(pdir / "rendered_stems" / f"{cid}.wav")
    assert float(np.max(np.abs((other_after + flute_after) - other_before))) < 1e-4

    # 2. Transfer a second slice into the same custom lane
    pt2 = client.post(
        f"/api/projects/{pid}/patches",
        json={
            "start_sec": 1.2,
            "end_sec": 1.7,
            "from_stem": "other",
            "to_stem": cid,
            "band": "mids",
            "crossfade_ms": 15.0,
        },
    )
    assert pt2.status_code == 200
    assert len(pt2.json()["project"]["patches"]) == 2
    other_after2 = sep_mod.load_stereo_44k(pdir / "rendered_stems" / "other.wav")
    flute_after2 = sep_mod.load_stereo_44k(pdir / "rendered_stems" / f"{cid}.wav")
    assert float(np.max(np.abs((other_after2 + flute_after2) - other_before))) < 1e-4

    # Undo second patch, then undo carve (removes both patch & custom stem atomically)
    un_pt = client.post(f"/api/projects/{pid}/undo").json()["project"]
    assert len(un_pt["patches"]) == 1 and cid in un_pt["custom_stems"]
    un_carve = client.post(f"/api/projects/{pid}/undo").json()["project"]
    assert len(un_carve["patches"]) == 0 and cid not in un_carve["custom_stems"]
    assert cid not in [s["id"] for s in un_carve["active_stems"]]

    # Redo carve restores custom stem and patch
    rd = client.post(f"/api/projects/{pid}/redo").json()["project"]
    assert cid in rd["custom_stems"] and len(rd["patches"]) == 1

    # 3. Rename both a built-in stem and the custom stem, with Undo/Redo
    rn_bi = client.patch(f"/api/projects/{pid}/stems/other", json={"label": "Organ & FX"})
    assert rn_bi.status_code == 200
    assert next(s for s in rn_bi.json()["project"]["active_stems"] if s["id"] == "other")["label"] == "Organ & FX"

    rn_cu = client.patch(f"/api/projects/{pid}/stems/{cid}", json={"label": "Solo Flute"})
    assert rn_cu.status_code == 200
    assert next(s for s in rn_cu.json()["project"]["active_stems"] if s["id"] == cid)["label"] == "Solo Flute"

    un_rn = client.post(f"/api/projects/{pid}/undo").json()["project"]
    assert next(s for s in un_rn["active_stems"] if s["id"] == cid)["label"] == "Flute"
    rd_rn = client.post(f"/api/projects/{pid}/redo").json()["project"]
    assert next(s for s in rd_rn["active_stems"] if s["id"] == cid)["label"] == "Solo Flute"

    # 4. Finalize & ZIP export include the custom stem with custom label & role
    fin = client.post(f"/api/projects/{pid}/finalize")
    assert fin.status_code == 200
    manifest = json.loads((pdir / "finalized" / "manifest.json").read_text(encoding="utf-8"))
    entry = next(s for s in manifest["stems"] if s["id"] == cid)
    assert entry["label"] == "Solo Flute"
    assert entry["role"] == "winds.flute"
    assert (pdir / "finalized" / f"{cid}.flac").exists()

    zp = client.get(f"/api/projects/{pid}/export/stems.zip?fmt=flac")
    assert zp.status_code == 200
    with zipfile.ZipFile(io.BytesIO(zp.content)) as zf:
        assert any("Solo_Flute" in name for name in zf.namelist())
