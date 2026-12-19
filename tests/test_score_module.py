"""End-to-end tests for DECOMPOST Module 2 (Score, Tab & Lyrics):
- Active module registration in /api/meta
- Strict finalized/manifest.json contract enforcement
- Chords & Strumming generation, capo/detail/override edits, TXT & PDF exports
- Guitar/Bass TAB generation, note cache reuse, mode switching re-transcription
- TAB TXT, TAB PDF, Notation+TAB PDF, and MusicXML 4.0 exports
- Workspace key updates, sheet deletion, and ASCII filename sanitization
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

from fastapi.testclient import TestClient

import decompost.engine.score.transcribe as tr_mod
import decompost.engine.separator as sep_mod
from decompost.api.app import create_app
from decompost.models.score import NoteEvent
from tests.test_api_workflow import _fake_model_runner, _make_wav_bytes, _wait_job


def _setup_finalized_project(client: TestClient, title: str = "Café — Étude 🎸") -> str:
    wav_bytes = _make_wav_bytes(duration_sec=3.0)
    r = client.post(
        "/api/projects/import",
        files={"file": ("demo.wav", wav_bytes, "audio/wav")},
        data={"preset_id": "band_6s", "title": title},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    _wait_job(client, body["job"]["job_id"])
    return body["project_id"]


def test_score_module_full_workflow(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("DECOMPOST_PROJECTS_DIR", str(tmp_path / "projects"))
    monkeypatch.setattr(sep_mod, "MODEL_RUNNER_OVERRIDE", _fake_model_runner)

    calls: list[tuple[str, str]] = []

    def _fake_transcriber(audio_path: Path, stem_role: str, mode: str) -> list[NoteEvent]:
        calls.append((stem_role, mode))
        if stem_role == "bass":
            return [
                NoteEvent(start=0.0, end=0.45, pitch=40, amp=0.9),
                NoteEvent(start=0.5, end=0.95, pitch=43, amp=0.85),
                NoteEvent(start=1.0, end=1.45, pitch=45, amp=0.9),
            ]
        if mode == "lead":
            return [
                NoteEvent(start=0.0, end=0.35, pitch=64, amp=0.9),
                NoteEvent(start=0.4, end=0.75, pitch=67, amp=0.85),
                NoteEvent(start=0.8, end=1.20, pitch=69, amp=0.9),
            ]
        return [
            NoteEvent(start=0.0, end=0.8, pitch=52, amp=0.9),
            NoteEvent(start=0.0, end=0.8, pitch=59, amp=0.85),
            NoteEvent(start=0.0, end=0.8, pitch=64, amp=0.88),
            NoteEvent(start=1.0, end=1.8, pitch=57, amp=0.9),
            NoteEvent(start=1.0, end=1.8, pitch=60, amp=0.85),
        ]

    monkeypatch.setattr(tr_mod, "TRANSCRIBER_OVERRIDE", _fake_transcriber)

    client = TestClient(create_app())

    # 1. Module 2 is active in /api/meta
    meta = client.get("/api/meta").json()
    score_mod = next(m for m in meta["modules"] if m["id"] == "score")
    assert score_mod["status"] == "active"

    # 2. Strict finalized/manifest.json enforcement before finalize
    pid = _setup_finalized_project(client)
    ws_before = client.get(f"/api/projects/{pid}/score").json()
    assert ws_before["is_finalized"] is False
    assert ws_before["manifest"] is None

    r_blocked = client.post(
        f"/api/projects/{pid}/score/sheets",
        json={"stem_id": "guitar", "format": "chords"},
    )
    assert r_blocked.status_code == 400
    assert "Finalize" in r_blocked.json()["detail"]

    # 3. Finalize and verify enriched stem recommendations
    r_fin = client.post(f"/api/projects/{pid}/finalize")
    assert r_fin.status_code == 200, r_fin.text

    ws = client.get(f"/api/projects/{pid}/score").json()
    assert ws["is_finalized"] is True
    assert ws["has_unfinalized_edits"] is False
    opts = {s["id"]: s for s in ws["stem_options"]}
    assert opts["guitar"]["default_format"] == "chords"
    assert opts["guitar"]["default_tuning"] == "guitar_std"
    assert opts["bass"]["default_format"] == "tab"
    assert opts["bass"]["default_tuning"] == "bass_std"

    fmt_status = {f["id"]: f["status"] for f in ws["formats"]}
    assert fmt_status["chords"] == "active"
    assert fmt_status["tab"] == "active"
    assert fmt_status["sheet_music"] == "planned"
    assert fmt_status["vocal_lyrics"] == "planned"
    assert fmt_status["midi"] == "planned"

    # 4. Create Chords & Strumming sheet
    r_ch = client.post(
        f"/api/projects/{pid}/score/sheets",
        json={"stem_id": "guitar", "format": "chords", "chord_detail": "standard"},
    )
    assert r_ch.status_code == 200, r_ch.text
    ch_id = r_ch.json()["sheet_id"]
    _wait_job(client, r_ch.json()["job_id"])

    ch_detail = client.get(f"/api/projects/{pid}/score/sheets/{ch_id}").json()
    assert ch_detail["chords"] is not None
    assert ch_detail["chords"]["total_bars"] >= 1
    assert len(ch_detail["chords"]["primary_strum"]) == 8
    assert len(ch_detail["chords"]["sections"]) >= 1

    # 5. Patch capo, detail, and chord override synchronously + verify TXT & PDF exports
    r_ch_upd = client.patch(
        f"/api/projects/{pid}/score/sheets/{ch_id}",
        json={"capo": 2, "chord_detail": "detailed", "chord_overrides": {"0": "Am / G"}},
    )
    assert r_ch_upd.status_code == 200, r_ch_upd.text
    upd_body = r_ch_upd.json()
    assert upd_body["chords"]["applied_capo"] == 2
    assert upd_body["chords"]["sections"][0]["bars"][0]["chords"] == ["Am", "G"]

    r_ch_txt = client.get(f"/api/projects/{pid}/score/sheets/{ch_id}/export/chords.txt")
    assert r_ch_txt.status_code == 200
    assert r_ch_txt.text.startswith("Café — Étude 🎸")
    assert "Am / G" in r_ch_txt.text
    assert r_ch_txt.headers["content-disposition"].encode("ascii")

    r_ch_pdf = client.get(f"/api/projects/{pid}/score/sheets/{ch_id}/export/chords.pdf")
    assert r_ch_pdf.status_code == 200
    assert r_ch_pdf.content.startswith(b"%PDF-1.4")

    # 6. Create Guitar TAB sheet (poly) -> cache check -> mode switch to lead
    assert len(calls) == 0
    r_tab = client.post(
        f"/api/projects/{pid}/score/sheets",
        json={"stem_id": "guitar", "format": "tab", "tuning": "guitar_std", "tab_mode": "poly"},
    )
    assert r_tab.status_code == 200, r_tab.text
    tab_id = r_tab.json()["sheet_id"]
    _wait_job(client, r_tab.json()["job_id"])
    assert len(calls) == 1
    assert calls[0] == ("guitar", "poly")

    tab_detail = client.get(f"/api/projects/{pid}/score/sheets/{tab_id}").json()
    assert tab_detail["tab"]["note_count"] > 0
    assert len(tab_detail["tab"]["string_names"]) == 6

    # Changing tuning & capo MUST reuse cached notes (no new transcriber call)
    r_tab_tune = client.patch(
        f"/api/projects/{pid}/score/sheets/{tab_id}",
        json={"tuning": "guitar_drop_d", "capo": 1},
    )
    assert r_tab_tune.status_code == 200
    assert "job_id" not in r_tab_tune.json()
    assert r_tab_tune.json()["tab"]["tuning_id"] == "guitar_drop_d"
    assert r_tab_tune.json()["tab"]["capo"] == 1
    assert len(calls) == 1

    # Switching tab_mode poly -> lead MUST trigger async job and re-transcribe
    r_tab_lead = client.patch(
        f"/api/projects/{pid}/score/sheets/{tab_id}",
        json={"tab_mode": "lead"},
    )
    assert r_tab_lead.status_code == 200
    assert "job_id" in r_tab_lead.json()
    _wait_job(client, r_tab_lead.json()["job_id"])
    assert len(calls) == 2
    assert calls[1] == ("guitar", "lead")

    # 7. Verify TAB exports (.txt, .pdf, notation_tab.pdf, score.musicxml)
    r_tab_txt = client.get(f"/api/projects/{pid}/score/sheets/{tab_id}/export/tab.txt")
    assert r_tab_txt.status_code == 200
    assert r_tab_txt.text.startswith("Café — Étude 🎸")
    assert "Drop D" in r_tab_txt.text

    r_tab_pdf = client.get(f"/api/projects/{pid}/score/sheets/{tab_id}/export/tab.pdf")
    assert r_tab_pdf.status_code == 200
    assert r_tab_pdf.content.startswith(b"%PDF-1.4")

    r_not_pdf = client.get(f"/api/projects/{pid}/score/sheets/{tab_id}/export/notation_tab.pdf")
    assert r_not_pdf.status_code == 200
    assert r_not_pdf.content.startswith(b"%PDF-1.4")

    r_xml = client.get(f"/api/projects/{pid}/score/sheets/{tab_id}/export/score.musicxml")
    assert r_xml.status_code == 200
    root = ET.fromstring(r_xml.text)
    assert root.tag == "score-partwise"
    assert root.attrib.get("version") == "4.0"
    work_title = root.find("./work/work-title")
    assert work_title is not None and work_title.text == "Café — Étude 🎸"
    software = root.find("./identification/encoding/software")
    assert software is not None and software.text == "DECOMPOST Studio"

    # 7b. Rename project across modules while preserving original_filename and finalized status
    r_ren = client.patch(f"/api/projects/{pid}", json={"title": "My Custom Song Name"})
    assert r_ren.status_code == 200, r_ren.text
    ren_proj = r_ren.json()["project"]
    assert ren_proj["title"] == "My Custom Song Name"
    assert ren_proj["original_filename"] == "demo.wav"

    ws_after_ren = client.get(f"/api/projects/{pid}/score").json()
    assert ws_after_ren["manifest"]["title"] == "My Custom Song Name"
    assert ws_after_ren["has_unfinalized_edits"] is False

    # Cached sheet payload reflects new song title immediately
    cached_tab = client.get(f"/api/projects/{pid}/score/sheets/{tab_id}").json()
    assert cached_tab["tab"]["title"] == "My Custom Song Name"

    r_tab_txt2 = client.get(f"/api/projects/{pid}/score/sheets/{tab_id}/export/tab.txt")
    assert r_tab_txt2.status_code == 200
    assert r_tab_txt2.text.startswith("My Custom Song Name")
    assert 'filename="My Custom Song Name' in r_tab_txt2.headers["content-disposition"]

    r_xml2 = client.get(f"/api/projects/{pid}/score/sheets/{tab_id}/export/score.musicxml")
    assert r_xml2.status_code == 200
    root2 = ET.fromstring(r_xml2.text)
    wt2 = root2.find("./work/work-title")
    assert wt2 is not None and wt2.text == "My Custom Song Name"
    assert 'filename="My Custom Song Name' in r_xml2.headers["content-disposition"]

    # 8. Update workspace key & delete a sheet
    r_key = client.patch(
        f"/api/projects/{pid}/score/key",
        json={"key_root": 9, "key_mode": "minor"},
    )
    assert r_key.status_code == 200
    assert r_key.json()["workspace"]["key_root"] == 9
    assert r_key.json()["workspace"]["key_mode"] == "minor"

    r_del = client.delete(f"/api/projects/{pid}/score/sheets/{ch_id}")
    assert r_del.status_code == 200
    remaining_ids = [s["id"] for s in r_del.json()["workspace"]["sheets"]]
    assert remaining_ids == [tab_id]

    # Non-ASCII project title export filename sanity check (already exercised above, double-check bass)
    r_bass = client.post(
        f"/api/projects/{pid}/score/sheets",
        json={"stem_id": "bass", "format": "tab", "title": "Bass — Groove ♫"},
    )
    assert r_bass.status_code == 200
    bass_id = r_bass.json()["sheet_id"]
    _wait_job(client, r_bass.json()["job_id"])
    r_bass_pdf = client.get(f"/api/projects/{pid}/score/sheets/{bass_id}/export/tab.pdf")
    assert r_bass_pdf.status_code == 200
    assert r_bass_pdf.content.startswith(b"%PDF-1.4")
    cd = r_bass_pdf.headers["content-disposition"]
    cd.encode("ascii")  # must be pure ASCII


def test_drum_notation_workflow(tmp_path: Path, monkeypatch):
    import decompost.engine.score.drums as drum_mod
    from decompost.models.score import DrumHitEvent

    monkeypatch.setenv("DECOMPOST_PROJECTS_DIR", str(tmp_path / "projects"))
    monkeypatch.setattr(sep_mod, "MODEL_RUNNER_OVERRIDE", _fake_model_runner)

    drum_calls: list[str] = []

    def _fake_drum_detector(audio_path: Path, stem_role: str) -> list[DrumHitEvent]:
        drum_calls.append(stem_role)
        return [
            DrumHitEvent(time_sec=0.0, piece="crash", velocity=0.92, symbol="X"),
            DrumHitEvent(time_sec=0.0, piece="kick", velocity=0.90, symbol="o"),
            DrumHitEvent(time_sec=0.25, piece="hihat", velocity=0.65, symbol="x"),
            DrumHitEvent(time_sec=0.50, piece="snare", velocity=0.88, symbol="O"),
            DrumHitEvent(time_sec=0.625, piece="snare", velocity=0.22, symbol="g"),  # ghost note
            DrumHitEvent(time_sec=0.75, piece="hihat", velocity=0.60, symbol="o"),  # open hh
            DrumHitEvent(time_sec=1.00, piece="kick", velocity=0.85, symbol="o"),
            DrumHitEvent(time_sec=1.25, piece="tom_high", velocity=0.70, symbol="o"),
            DrumHitEvent(time_sec=1.50, piece="ride", velocity=0.55, symbol="x"),
        ]

    monkeypatch.setattr(drum_mod, "DRUM_TRANSCRIBER_OVERRIDE", _fake_drum_detector)

    client = TestClient(create_app())
    pid = _setup_finalized_project(client, title="Drum Test Track")
    assert client.post(f"/api/projects/{pid}/finalize").status_code == 200

    ws = client.get(f"/api/projects/{pid}/score").json()
    fmt_status = {f["id"]: f["status"] for f in ws["formats"]}
    assert fmt_status["drums"] == "active"

    opts = {s["id"]: s for s in ws["stem_options"]}
    assert opts["drums"]["default_format"] == "drums"
    assert "drums" in opts["drums"]["recommended_formats"]

    # Create drum sheet
    r_cr = client.post(
        f"/api/projects/{pid}/score/sheets",
        json={"stem_id": "drums", "format": "drums", "drum_sensitivity": "detailed", "drum_kit_mode": "full"},
    )
    assert r_cr.status_code == 200, r_cr.text
    sh_id = r_cr.json()["sheet_id"]
    _wait_job(client, r_cr.json()["job_id"])
    assert drum_calls == ["drums.full"]

    detail = client.get(f"/api/projects/{pid}/score/sheets/{sh_id}").json()
    assert detail["drums"] is not None
    full_hits = detail["drums"]["hit_count"]
    assert full_hits == 9
    assert "tom_high" in detail["drums"]["active_pieces"]
    assert "ride" in detail["drums"]["active_pieces"]

    # Change sensitivity & kit mode synchronously — MUST reuse cached hits
    r_upd = client.patch(
        f"/api/projects/{pid}/score/sheets/{sh_id}",
        json={"drum_sensitivity": "tight", "drum_kit_mode": "core"},
    )
    assert r_upd.status_code == 200, r_upd.text
    assert "job_id" not in r_upd.json()
    assert drum_calls == ["drums.full"]  # cache hit!
    upd_drums = r_upd.json()["drums"]
    assert upd_drums["hit_count"] < full_hits  # ghost note & tom filtered out
    assert set(upd_drums["active_pieces"]).issubset({"crash", "hihat", "snare", "kick"})

    # Verify all 5 drum exports
    r_txt = client.get(f"/api/projects/{pid}/score/sheets/{sh_id}/export/drums.txt")
    assert r_txt.status_code == 200
    assert r_txt.text.startswith("Drum Test Track")
    assert "BD|" in r_txt.text and "SD|" in r_txt.text and "HH|" in r_txt.text

    for pdf_fmt in ("drums_tab.pdf", "drums_staff.pdf", "drums_both.pdf"):
        r_pdf = client.get(f"/api/projects/{pid}/score/sheets/{sh_id}/export/{pdf_fmt}")
        assert r_pdf.status_code == 200, pdf_fmt
        assert r_pdf.content.startswith(b"%PDF-1.4"), pdf_fmt

    r_xml = client.get(f"/api/projects/{pid}/score/sheets/{sh_id}/export/drums.musicxml")
    assert r_xml.status_code == 200
    root = ET.fromstring(r_xml.text)
    assert root.tag == "score-partwise"
    assert root.attrib.get("version") == "4.0"
    assert root.find("./work/work-title").text == "Drum Test Track"
    assert root.find(".//clef/sign").text == "percussion"
    assert root.find(".//unpitched") is not None


def test_real_drum_hit_detector_on_synthetic_kit(tmp_path: Path):
    import numpy as np
    import soundfile as sf
    from decompost.config import SR
    from decompost.engine.score.drums import detect_drum_hits

    dur = 2.0
    n = int(dur * SR)
    rng = np.random.default_rng(42)
    y = np.zeros(n, dtype=np.float32)

    def add_kick(t0: float):
        i0 = int(t0 * SR)
        m = int(0.18 * SR)
        tt = np.arange(m, dtype=np.float32) / SR
        sig = np.sin(2 * np.pi * (55 + 90 * np.exp(-tt * 28)) * tt) * np.exp(-tt * 14)
        y[i0:i0 + m] += 0.9 * sig[:max(0, n - i0)]

    def add_snare(t0: float):
        i0 = int(t0 * SR)
        m = int(0.14 * SR)
        tt = np.arange(m, dtype=np.float32) / SR
        body = np.sin(2 * np.pi * 200 * tt) * np.exp(-tt * 24)
        noise = rng.standard_normal(m).astype(np.float32) * np.exp(-tt * 20)
        y[i0:i0 + m] += 0.65 * (0.5 * body + 0.5 * noise)[:max(0, n - i0)]

    def add_hihat(t0: float):
        i0 = int(t0 * SR)
        m = int(0.05 * SR)
        tt = np.arange(m, dtype=np.float32) / SR
        raw = rng.standard_normal(m).astype(np.float32)
        # simple high-pass via first difference
        hp = np.diff(raw, prepend=0.0)
        y[i0:i0 + m] += 0.4 * hp * np.exp(-tt * 65)[:max(0, n - i0)]

    add_kick(0.1)
    add_hihat(0.35)
    add_snare(0.6)
    add_hihat(0.85)
    add_kick(1.1)
    add_snare(1.6)

    p = tmp_path / "drums.flac"
    sf.write(str(p), np.stack([y, y], axis=1), SR, format="FLAC")
    hits = detect_drum_hits(p)
    pieces = {h.piece for h in hits}
    assert "kick" in pieces
    assert "snare" in pieces
    assert "hihat" in pieces
