"""Tests for Tier 1 Song Decomposter upgrades: Mel-Band RoFormer Karaoke, BS-RoFormer SW, Wind extractor & De-Reverb."""
from __future__ import annotations

import numpy as np
import torch
from fastapi.testclient import TestClient

import decompost.engine.separator as sep_mod
from decompost.api.app import create_app
from decompost.config import SR
from tests.test_api_workflow import _make_wav_bytes, _wait_job


def _tier1_model_runner(pass_id: str, model_id: str, parent_audio: np.ndarray) -> dict[str, np.ndarray]:
    n = parent_audio.shape[1]
    t = np.arange(n, dtype=np.float32) / float(SR)

    def tone(freq: float, amp: float) -> np.ndarray:
        sig = (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)
        return np.stack([sig, sig])

    if pass_id == "root_4s":
        v = tone(440.0, 0.22)
        d = tone(90.0, 0.25)
        b = tone(55.0, 0.25)
        a = parent_audio - (v + d + b)
        return {"vocals": v, "drums": d, "bass": b, "accompaniment": a.astype(np.float32)}
    if pass_id == "accomp_6s":
        scale = 1.1 if "Roformer" in model_id else 1.0
        return {
            "guitar": tone(330.0, 0.18 * scale),
            "piano": tone(660.0, 0.14 * scale),
            "other": tone(990.0, 0.16 * scale),
        }
    if pass_id == "vocals_kara":
        ratio = 0.65 if "roformer" in model_id.lower() else 0.75
        return {
            "lead_vocals": (parent_audio * ratio).astype(np.float32),
            "backing_vocals": (parent_audio * (1.0 - ratio)).astype(np.float32),
        }
    if pass_id == "other_2s":
        if model_id == "17_HP-Wind_Inst-UVR.pth":
            return {
                "other_winds": (parent_audio * 0.55).astype(np.float32),
                "other_pads": (parent_audio * 0.45).astype(np.float32),
            }
        return {
            "other_synths": (parent_audio * 0.6).astype(np.float32),
            "other_pads": (parent_audio * 0.4).astype(np.float32),
        }
    if pass_id == "dereverb":
        return {
            "dry": (parent_audio * 0.7).astype(np.float32),
            "reverb": (parent_audio * 0.3).astype(np.float32),
        }
    raise ValueError(f"Unexpected pass_id={pass_id} model_id={model_id}")


def test_meta_exposes_tier1_models(tmp_path, monkeypatch):
    monkeypatch.setenv("DECOMPOST_PROJECTS_DIR", str(tmp_path / "projects"))
    client = TestClient(create_app())
    meta = client.get("/api/meta").json()

    assert "dereverb_models" in meta
    dr_ids = [m["id"] for m in meta["dereverb_models"]]
    assert "dereverb-echo_mel_band_roformer_sdr_13.4843_v2.ckpt" in dr_ids
    assert "UVR-DeEcho-DeReverb.pth" in dr_ids

    root_ids = [m["id"] for m in meta["pass_models"]["root_4s"]]
    assert "BS-Roformer-SW.ckpt" in root_ids

    acc_ids = [m["id"] for m in meta["pass_models"]["accomp_6s"]]
    assert "BS-Roformer-SW.ckpt" in acc_ids

    voc_ids = [m["id"] for m in meta["pass_models"]["vocals_kara"]]
    assert voc_ids[0] == "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt"

    other_ids = [m["id"] for m in meta["pass_models"]["other_2s"]]
    assert "17_HP-Wind_Inst-UVR.pth" in other_ids

    full_deep = next(p for p in meta["presets"] if p["id"] == "full_deep")
    assert full_deep["passes"]["root_4s"] == "htdemucs_ft"
    assert full_deep["passes"]["accomp_6s"] == "BS-Roformer-SW.ckpt"
    assert full_deep["passes"]["vocals_kara"] == "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt"


def test_wind_extractor_subsplit_ab_takes_and_collapse(tmp_path, monkeypatch):
    monkeypatch.setenv("DECOMPOST_PROJECTS_DIR", str(tmp_path / "projects"))
    monkeypatch.setattr(sep_mod, "MODEL_RUNNER_OVERRIDE", _tier1_model_runner)
    client = TestClient(create_app())

    imp = client.post(
        "/api/projects/import",
        data={"preset_id": "band_6s", "title": "Ghost Town Test"},
        files={"file": ("ghost.wav", _make_wav_bytes(2.2), "audio/wav")},
    )
    assert imp.status_code == 200
    pid = imp.json()["project_id"]
    _wait_job(client, imp.json()["job"]["job_id"])

    # Sub-split `other` using neural wind extractor -> creates other_winds + other_pads
    sub = client.post(
        f"/api/projects/{pid}/apply-inspect/other",
        json={
            "do_subsplit": True,
            "keep_stems": ["other_winds", "other_pads"],
            "model_id": "17_HP-Wind_Inst-UVR.pth",
            "bleed_extracts": [],
        },
    )
    assert sub.status_code == 200 and sub.json()["mode"] == "job"
    _wait_job(client, sub.json()["job"]["job_id"])

    p1 = client.get(f"/api/projects/{pid}").json()["project"]
    active1 = {s["id"] for s in p1["active_stems"]}
    assert "other_winds" in active1 and "other_pads" in active1 and "other" not in active1
    assert p1["passes"]["other_2s"]["child_stems"] == ["other_winds", "other_pads"]

    # Alternate take on other_2s with hpss_lead_pad preserves matching child filenames and switches A/B
    rr = client.post(
        f"/api/projects/{pid}/rerun-pass",
        json={"pass_id": "other_2s", "model_id": "hpss_lead_pad"},
    )
    assert rr.status_code == 200
    _wait_job(client, rr.json()["job"]["job_id"])

    p2 = client.get(f"/api/projects/{pid}").json()["project"]
    assert p2["passes"]["other_2s"]["active_take"] == "takeB"
    assert len(p2["passes"]["other_2s"]["takes"]) == 2

    sw = client.post(
        f"/api/projects/{pid}/switch-take",
        json={"pass_id": "other_2s", "take_id": "takeA"},
    )
    assert sw.status_code == 200
    assert sw.json()["project"]["passes"]["other_2s"]["active_take"] == "takeA"

    # Merge other_winds into other_pads -> auto-collapses back into `other`
    mg = client.post(
        f"/api/projects/{pid}/merge-stem",
        json={"from_stem": "other_winds", "to_stem": "other_pads"},
    )
    assert mg.status_code == 200
    p3 = mg.json()["project"]
    active3 = {s["id"] for s in p3["active_stems"]}
    assert "other" in active3 and "other_winds" not in active3 and "other_pads" not in active3
    assert p3["passes"]["other_2s"]["enabled"] is False

    # Undo restores other_winds + other_pads
    un = client.post(f"/api/projects/{pid}/undo").json()["project"]
    active_u = {s["id"] for s in un["active_stems"]}
    assert "other_winds" in active_u and "other_pads" in active_u


def test_roformer_ab_takes_and_dereverb_workflow(tmp_path, monkeypatch):
    monkeypatch.setenv("DECOMPOST_PROJECTS_DIR", str(tmp_path / "projects"))
    monkeypatch.setattr(sep_mod, "MODEL_RUNNER_OVERRIDE", _tier1_model_runner)
    client = TestClient(create_app())

    imp = client.post(
        "/api/projects/import",
        data={"preset_id": "full_deep", "title": "RoFormer Deep Test"},
        files={"file": ("deep.wav", _make_wav_bytes(2.2), "audio/wav")},
    )
    assert imp.status_code == 200
    pid = imp.json()["project_id"]
    _wait_job(client, imp.json()["job"]["job_id"])

    p0 = client.get(f"/api/projects/{pid}").json()["project"]
    assert p0["passes"]["accomp_6s"]["takes"][0]["model_id"] == "BS-Roformer-SW.ckpt"
    assert p0["passes"]["vocals_kara"]["takes"][0]["model_id"] == "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt"

    # A/B take on accomp_6s -> htdemucs_6s and switch back to Take A
    rr_a = client.post(
        f"/api/projects/{pid}/rerun-pass",
        json={"pass_id": "accomp_6s", "model_id": "htdemucs_6s"},
    )
    assert rr_a.status_code == 200
    _wait_job(client, rr_a.json()["job"]["job_id"])
    assert client.get(f"/api/projects/{pid}").json()["project"]["passes"]["accomp_6s"]["active_take"] == "takeB"
    client.post(f"/api/projects/{pid}/switch-take", json={"pass_id": "accomp_6s", "take_id": "takeA"})

    # A/B take on vocals_kara -> UVR_MDXNET_KARA_2.onnx and switch back to Take A
    rr_v = client.post(
        f"/api/projects/{pid}/rerun-pass",
        json={"pass_id": "vocals_kara", "model_id": "UVR_MDXNET_KARA_2.onnx"},
    )
    assert rr_v.status_code == 200
    _wait_job(client, rr_v.json()["job"]["job_id"])
    assert client.get(f"/api/projects/{pid}").json()["project"]["passes"]["vocals_kara"]["active_take"] == "takeB"
    client.post(f"/api/projects/{pid}/switch-take", json={"pass_id": "vocals_kara", "take_id": "takeA"})

    # Measure original lead_vocals + backing_vocals sum before routed de-reverb
    pdir = tmp_path / "projects" / pid
    lv_before = sep_mod.load_stereo_44k(pdir / "rendered_stems" / "lead_vocals.wav")
    bv_before = sep_mod.load_stereo_44k(pdir / "rendered_stems" / "backing_vocals.wav")
    sum_before = lv_before + bv_before

    # Route lead_vocals reverb/echo into backing_vocals -> exact sum conservation
    dr1 = client.post(
        f"/api/projects/{pid}/dereverb",
        json={
            "source_stem": "lead_vocals",
            "model_id": "dereverb-echo_mel_band_roformer_sdr_13.4843_v2.ckpt",
            "destination_stem": "backing_vocals",
            "strength": 0.9,
        },
    )
    assert dr1.status_code == 200
    _wait_job(client, dr1.json()["job"]["job_id"])

    p_dr = client.get(f"/api/projects/{pid}").json()["project"]
    assert len(p_dr["dereverbs"]) == 1
    did = p_dr["dereverbs"][0]["id"]

    lv_after = sep_mod.load_stereo_44k(pdir / "rendered_stems" / "lead_vocals.wav")
    bv_after = sep_mod.load_stereo_44k(pdir / "rendered_stems" / "backing_vocals.wav")
    sum_after = lv_after + bv_after
    assert float(np.max(np.abs(sum_after - sum_before))) < 1e-3
    assert float(np.sqrt(np.mean(lv_after ** 2))) < float(np.sqrt(np.mean(lv_before ** 2)))

    # Undo & Redo dereverb
    un = client.post(f"/api/projects/{pid}/undo").json()["project"]
    assert len(un["dereverbs"]) == 0
    rd = client.post(f"/api/projects/{pid}/redo").json()["project"]
    assert len(rd["dereverbs"]) == 1

    # Delete dereverb
    dl = client.delete(f"/api/projects/{pid}/dereverbs/{did}")
    assert dl.status_code == 200 and len(dl.json()["project"]["dereverbs"]) == 0

    # Dereverb removing to residual (destination_stem=None)
    dr2 = client.post(
        f"/api/projects/{pid}/dereverb",
        json={
            "source_stem": "lead_vocals",
            "model_id": "UVR-DeEcho-DeReverb.pth",
            "destination_stem": None,
            "strength": 0.85,
        },
    )
    assert dr2.status_code == 200
    _wait_job(client, dr2.json()["job"]["job_id"])
    assert len(client.get(f"/api/projects/{pid}").json()["project"]["dereverbs"]) == 1


def test_infer_roformer_chunked_unity_gain_and_exact_length():
    class _Identity6StemModel(torch.nn.Module):
        num_stems = 6

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # Return 6 equal stems that sum exactly to input x (slightly trimmed like STFT edges)
            b, c, t = x.shape
            each = x / 6.0
            out = each.unsqueeze(1).repeat(1, 6, 1, 1)
            return out[:, :, :, : t - 64]

    n_samples = 234567  # arbitrary non-multiple of 512
    rng = np.random.default_rng(42)
    audio = rng.uniform(-0.5, 0.5, size=(2, n_samples)).astype(np.float32)

    out = sep_mod._infer_roformer_chunked(
        _Identity6StemModel(), audio, chunk_size=32768, num_overlap=2, device="cpu"
    )
    assert out.shape == (6, 2, n_samples)
    # Interior region away from the final 64-sample stub should reconstruct with near-unity gain
    recon = out.sum(axis=0)
    assert float(np.max(np.abs(recon[:, : n_samples - 128] - audio[:, : n_samples - 128]))) < 1e-4


def test_full_mix_tree_split_with_wind_extractor_and_pass_models(tmp_path, monkeypatch):
    monkeypatch.setenv("DECOMPOST_PROJECTS_DIR", str(tmp_path / "projects"))
    monkeypatch.setattr(sep_mod, "MODEL_RUNNER_OVERRIDE", _tier1_model_runner)
    client = TestClient(create_app())

    imp = client.post(
        "/api/projects/import",
        data={"preset_id": "as_is", "title": "Full Mix Winds Tree"},
        files={"file": ("ghost.wav", _make_wav_bytes(2.2), "audio/wav")},
    )
    assert imp.status_code == 200
    pid = imp.json()["project_id"]
    _wait_job(client, imp.json()["job"]["job_id"])

    sp = client.post(
        f"/api/projects/{pid}/apply-inspect/full_mix",
        json={
            "do_subsplit": True,
            "expand_passes": ["accomp_6s", "other_2s", "vocals_kara"],
            "high_precision": False,
            "pass_models": {
                "accomp_6s": "BS-Roformer-SW.ckpt",
                "vocals_kara": "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt",
                "other_2s": "17_HP-Wind_Inst-UVR.pth",
            },
            "keep_stems": [
                "lead_vocals",
                "backing_vocals",
                "drums",
                "bass",
                "guitar",
                "piano",
                "other_winds",
                "other_pads",
            ],
            "bleed_extracts": [],
        },
    )
    assert sp.status_code == 200 and sp.json()["mode"] == "job"
    _wait_job(client, sp.json()["job"]["job_id"])

    proj = client.get(f"/api/projects/{pid}").json()["project"]
    active = {s["id"] for s in proj["active_stems"]}
    assert "other_winds" in active and "other_pads" in active
    assert "other_synths" not in active
    assert proj["passes"]["accomp_6s"]["takes"][0]["model_id"] == "BS-Roformer-SW.ckpt"
    assert proj["passes"]["vocals_kara"]["takes"][0]["model_id"] == "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt"
    assert proj["passes"]["other_2s"]["takes"][0]["model_id"] == "17_HP-Wind_Inst-UVR.pth"
    assert proj["passes"]["other_2s"]["child_stems"] == ["other_winds", "other_pads"]

    # Single Undo returns cleanly to Full Mix
    un = client.post(f"/api/projects/{pid}/undo").json()["project"]
    assert [s["id"] for s in un["active_stems"]] == ["full_mix"]

