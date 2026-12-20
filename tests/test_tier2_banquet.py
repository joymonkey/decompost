"""Tests for Tier 2 (Part 2): Banquet query-based neural separation, chunked inference, and chained API workflow."""
from __future__ import annotations

import numpy as np
import torch
from fastapi.testclient import TestClient

import decompost.engine.banquet.passt as passt_mod
import decompost.engine.separator as sep_mod
from decompost.api.app import create_app
from decompost.config import SR
from decompost.engine.banquet import (
    build_banquet_model,
    infer_banquet_chunked,
    normalize_query_loudness,
    prepare_query_audio,
    spectral_prototype_extract,
)
from tests.test_api_workflow import _make_wav_bytes, _wait_job


def _query_runner(pass_id: str, model_id: str, parent_audio: np.ndarray) -> dict[str, np.ndarray]:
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
        return {
            "guitar": tone(330.0, 0.16),
            "piano": tone(660.0, 0.12),
            "other": tone(880.0, 0.18),
        }
    if pass_id == "other_2s":
        return {
            "other_winds": (parent_audio * 0.4).astype(np.float32),
            "other_pads": (parent_audio * 0.6).astype(np.float32),
        }
    if pass_id == "query_extract":
        ext = (parent_audio * 0.45).astype(np.float32)
        rem = (parent_audio - ext).astype(np.float32)
        return {"extracted": ext, "remainder": rem}
    raise ValueError(f"Unexpected pass_id={pass_id} model_id={model_id}")


def test_prepare_query_audio_tiling_and_truncation():
    rng = np.random.default_rng(7)
    short_clip = rng.uniform(-0.3, 0.3, size=(2, SR * 2)).astype(np.float32)
    q_tiled = prepare_query_audio(short_clip, target_samples=SR * 10)
    assert q_tiled.shape == (2, SR * 10)
    assert np.allclose(q_tiled[:, : SR * 2], short_clip)
    assert np.allclose(q_tiled[:, SR * 2 : SR * 4], short_clip)

    long_clip = rng.uniform(-0.3, 0.3, size=(2, SR * 15)).astype(np.float32)
    q_trunc = prepare_query_audio(long_clip, target_samples=SR * 10)
    assert q_trunc.shape == (2, SR * 10)
    assert np.allclose(q_trunc, long_clip[:, : SR * 10])


def test_infer_banquet_chunked_unity_gain_and_single_query_embed():
    class _MockBanquet(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_calls = 0

        def query_encoder(self, q: torch.Tensor) -> torch.Tensor:
            self.embed_calls += 1
            return torch.ones((q.shape[0], 768), dtype=q.dtype, device=q.device)

        def separate_with_embedding(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            return x * 0.5

    n_samples = 175321  # arbitrary non-multiple of 512
    rng = np.random.default_rng(123)
    mix = rng.uniform(-0.4, 0.4, size=(2, n_samples)).astype(np.float32)
    query = rng.uniform(-0.4, 0.4, size=(2, SR * 3)).astype(np.float32)

    mock = _MockBanquet()
    out = infer_banquet_chunked(
        mock, mix, query, chunk_size=32768, hop_size=16384, device="cpu"
    )
    assert mock.embed_calls == 1
    assert out.shape == (2, n_samples)
    assert float(np.max(np.abs(out - mix * 0.5))) < 1e-4


def test_banquet_architecture_forward_smoke(monkeypatch):
    class _StubPaSSTNet(torch.nn.Module):
        def forward(self, specs: torch.Tensor):
            b = specs.shape[0]
            return None, torch.zeros((b, 768), dtype=specs.dtype, device=specs.device)

    class _StubPaSST(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.net = _StubPaSSTNet()

        def mel(self, x: torch.Tensor) -> torch.Tensor:
            return torch.zeros((x.shape[0], 128, 1000), dtype=x.dtype, device=x.device)

    monkeypatch.setattr(passt_mod, "get_basic_model", lambda **kwargs: _StubPaSST())

    model = build_banquet_model()
    model.eval()
    mix = torch.randn(1, 2, 22050)
    q_audio = torch.randn(1, 2, 44100 * 2)
    with torch.no_grad():
        w = model.query_encoder(q_audio)
        est = model.separate_with_embedding(mix, w)
    assert w.shape == (1, 768)
    assert est.shape == mix.shape


def test_query_extract_chained_pipeline_remask_collapse_and_undo(tmp_path, monkeypatch):
    monkeypatch.setenv("DECOMPOST_PROJECTS_DIR", str(tmp_path / "projects"))
    monkeypatch.setattr(sep_mod, "MODEL_RUNNER_OVERRIDE", _query_runner)
    client = TestClient(create_app())

    imp = client.post(
        "/api/projects/import",
        data={"preset_id": "band_6s", "title": "Banquet Ghost Town"},
        files={"file": ("ghost.wav", _make_wav_bytes(2.6), "audio/wav")},
    )
    assert imp.status_code == 200
    pid = imp.json()["project_id"]
    _wait_job(client, imp.json()["job"]["job_id"])

    # Sub-split `other` into other_winds + other_pads
    sub = client.post(
        f"/api/projects/{pid}/apply-inspect/other",
        json={
            "do_subsplit": True,
            "keep_stems": ["other_winds", "other_pads"],
            "model_id": "17_HP-Wind_Inst-UVR.pth",
            "bleed_extracts": [],
        },
    )
    assert sub.status_code == 200
    _wait_job(client, sub.json()["job"]["job_id"])

    pdir = tmp_path / "projects" / pid
    pads_before = sep_mod.load_stereo_44k(pdir / "rendered_stems" / "other_pads.wav")

    # 1. Extract Flute from other_pads
    ex1 = client.post(
        f"/api/projects/{pid}/custom-stems/query-extract",
        json={
            "source_stem": "other_pads",
            "query_stem": "other_pads",
            "start_sec": 0.2,
            "end_sec": 1.0,
            "label": "Flute",
            "role": "winds.flute",
            "color": "#2dd4bf",
        },
    )
    assert ex1.status_code == 200
    _wait_job(client, ex1.json()["job"]["job_id"])

    st1 = client.get(f"/api/projects/{pid}").json()["project"]
    flute_id = next(cid for cid in st1["custom_stems"] if cid.startswith("custom_flute_"))
    flute_pass_id = f"query_{flute_id}"
    assert flute_pass_id in st1["passes"]

    # 2. Extract Organ sequentially from the remaining other_pads
    ex2 = client.post(
        f"/api/projects/{pid}/custom-stems/query-extract",
        json={
            "source_stem": "other_pads",
            "query_stem": "other_pads",
            "start_sec": 1.1,
            "end_sec": 1.9,
            "label": "Organ",
            "role": "keys.organ",
            "color": "#06b6d4",
        },
    )
    assert ex2.status_code == 200
    _wait_job(client, ex2.json()["job"]["job_id"])

    st2 = client.get(f"/api/projects/{pid}").json()["project"]
    organ_id = next(cid for cid in st2["custom_stems"] if cid.startswith("custom_organ_"))
    organ_pass_id = f"query_{organ_id}"
    assert organ_pass_id in st2["passes"]

    # Exact lossless mix sum across chained extractions
    flute_wav = sep_mod.load_stereo_44k(pdir / "rendered_stems" / f"{flute_id}.wav")
    organ_wav = sep_mod.load_stereo_44k(pdir / "rendered_stems" / f"{organ_id}.wav")
    pads_after = sep_mod.load_stereo_44k(pdir / "rendered_stems" / "other_pads.wav")
    assert float(np.max(np.abs((flute_wav + organ_wav + pads_after) - pads_before))) < 1e-3

    # 3. Fine-Tune / remask works on query_* pass
    rm = client.post(
        f"/api/projects/{pid}/remask",
        json={
            "pass_id": flute_pass_id,
            "sharpness": 1.8,
            "stem_bias": {flute_id: 1.4, "other_pads": 0.9},
            "debleed_gate": 0.2,
            "conserve_mix": True,
        },
    )
    assert rm.status_code == 200
    assert rm.json()["project"]["passes"][flute_pass_id]["wiener"]["sharpness"] == 1.8

    # 4. Merge Organ back into other_pads -> auto-collapses query_custom_organ_* and removes custom stem
    mg = client.post(
        f"/api/projects/{pid}/merge-stem",
        json={"from_stem": organ_id, "to_stem": "other_pads"},
    )
    assert mg.status_code == 200
    st3 = mg.json()["project"]
    assert st3["passes"][organ_pass_id]["enabled"] is False
    assert organ_id not in st3["custom_stems"]
    assert organ_id not in [s["id"] for s in st3["active_stems"]]

    # 5. Undo merge restores Organ + its query pass; undo remask; undo Organ extraction
    st_u1 = client.post(f"/api/projects/{pid}/undo").json()["project"]
    assert organ_id in st_u1["custom_stems"] and st_u1["passes"][organ_pass_id]["enabled"] is True
    client.post(f"/api/projects/{pid}/undo")  # undo remask
    st_u3 = client.post(f"/api/projects/{pid}/undo").json()["project"]
    assert organ_id not in st_u3["custom_stems"]
    assert flute_id in st_u3["custom_stems"]


def test_normalize_query_loudness_boosts_quiet_clips_without_clipping():
    t = np.arange(SR, dtype=np.float32) / float(SR)
    quiet = np.stack([0.01 * np.sin(2 * np.pi * 440.0 * t)] * 2).astype(np.float32)
    boosted = normalize_query_loudness(quiet, target_rms=0.12, max_gain=25.0)
    boosted_rms = float(np.sqrt(np.mean(np.square(boosted))))
    assert 0.11 <= boosted_rms <= 0.13
    assert float(np.max(np.abs(boosted))) <= 0.95

    loud = np.stack([0.28 * np.sin(2 * np.pi * 440.0 * t)] * 2).astype(np.float32)
    unchanged = normalize_query_loudness(loud, target_rms=0.12, max_gain=25.0)
    assert np.allclose(unchanged, loud)


def test_spectral_prototype_extract_isolates_matching_timbre_and_rejects_unrelated():
    n = SR * 3
    t = np.arange(SR, dtype=np.float32) / float(SR)

    def _stereo(sig: np.ndarray) -> np.ndarray:
        return np.stack([sig, sig]).astype(np.float32)

    flute1 = 0.20 * (np.sin(2 * np.pi * 780.0 * t) + 0.35 * np.sin(2 * np.pi * 1560.0 * t))
    chord = 0.20 * (
        np.sin(2 * np.pi * 110.0 * t)
        + np.sin(2 * np.pi * 165.0 * t)
        + np.sin(2 * np.pi * 220.0 * t)
    )
    flute2 = 0.12 * (np.sin(2 * np.pi * 820.0 * t) + 0.35 * np.sin(2 * np.pi * 1640.0 * t))

    mix = np.concatenate([_stereo(flute1), _stereo(chord), _stereo(flute2)], axis=1)
    query = mix[:, int(0.1 * SR) : int(0.9 * SR)]

    est = spectral_prototype_extract(mix, query, sr=SR)
    assert est.shape == mix.shape

    def _rms(arr: np.ndarray) -> float:
        return float(np.sqrt(np.mean(np.square(arr))))

    f2_slice = slice(int(2.1 * SR), int(2.9 * SR))
    ch_slice = slice(int(1.15 * SR), int(1.85 * SR))
    f2_ratio = _rms(est[:, f2_slice]) / _rms(mix[:, f2_slice])
    ch_ratio = _rms(est[:, ch_slice]) / _rms(mix[:, ch_slice])
    assert f2_ratio > 0.70, f"Expected >70% recurring flute RMS, got {f2_ratio:.3f}"
    assert ch_ratio < 0.08, f"Expected <8% unrelated chord bleed, got {ch_ratio:.3f}"


def test_query_extract_anchors_selected_slice_even_when_model_is_timid(tmp_path, monkeypatch):
    def _timid_runner(pass_id: str, model_id: str, parent_audio: np.ndarray) -> dict[str, np.ndarray]:
        if pass_id == "query_extract":
            ext = (parent_audio * 0.02).astype(np.float32)
            rem = (parent_audio - ext).astype(np.float32)
            return {"extracted": ext, "remainder": rem}
        return _query_runner(pass_id, model_id, parent_audio)

    monkeypatch.setenv("DECOMPOST_PROJECTS_DIR", str(tmp_path / "projects"))
    monkeypatch.setattr(sep_mod, "MODEL_RUNNER_OVERRIDE", _timid_runner)
    client = TestClient(create_app())

    imp = client.post(
        "/api/projects/import",
        data={"preset_id": "band_6s", "title": "Timid Banquet Test"},
        files={"file": ("wind.wav", _make_wav_bytes(2.4), "audio/wav")},
    )
    assert imp.status_code == 200
    pid = imp.json()["project_id"]
    _wait_job(client, imp.json()["job"]["job_id"])

    sub = client.post(
        f"/api/projects/{pid}/apply-inspect/other",
        json={
            "do_subsplit": True,
            "keep_stems": ["other_winds", "other_pads"],
            "model_id": "17_HP-Wind_Inst-UVR.pth",
            "bleed_extracts": [],
        },
    )
    assert sub.status_code == 200
    _wait_job(client, sub.json()["job"]["job_id"])

    pdir = tmp_path / "projects" / pid
    pads_before = sep_mod.load_stereo_44k(pdir / "rendered_stems" / "other_pads.wav")

    ex = client.post(
        f"/api/projects/{pid}/custom-stems/query-extract",
        json={
            "source_stem": "other_pads",
            "query_stem": "other_pads",
            "start_sec": 0.0,
            "end_sec": 0.8,
            "label": "howlingWind",
            "role": "synth_fx",
            "color": "#38bdf8",
        },
    )
    assert ex.status_code == 200
    _wait_job(client, ex.json()["job"]["job_id"])

    st = client.get(f"/api/projects/{pid}").json()["project"]
    custom_id = next(cid for cid in st["custom_stems"] if "howlingwind" in cid)
    custom_wav = sep_mod.load_stereo_44k(pdir / "rendered_stems" / f"{custom_id}.wav")
    pads_after = sep_mod.load_stereo_44k(pdir / "rendered_stems" / "other_pads.wav")

    # Exact mix-sum conservation
    assert float(np.max(np.abs((custom_wav + pads_after) - pads_before))) < 1e-3

    # Interior [0.0, 0.72s] (including sample 0) transfers ~100% into custom stem
    sl = slice(0, int(0.72 * SR))
    rms_before = float(np.sqrt(np.mean(np.square(pads_before[:, sl]))))
    rms_left = float(np.sqrt(np.mean(np.square(pads_after[:, sl]))))
    rms_diff = float(np.sqrt(np.mean(np.square(custom_wav[:, sl] - pads_before[:, sl]))))
    drop_db = 20.0 * np.log10(max(rms_left, 1e-12) / max(rms_before, 1e-12))
    resid_db = 20.0 * np.log10(max(rms_diff, 1e-12) / max(rms_before, 1e-12))
    assert drop_db < -28.0, f"Expected >28 dB drop in source_stem interior, got {drop_db:.2f} dB"
    assert resid_db < -28.0, f"Expected <-28 dB residual in custom stem interior, got {resid_db:.2f} dB"
