"""SoundFont (.sf2 / .sf3) backend powered by tinysoundfont (zero external system DLLs).

Supports:
- Fast cached preset scanning (melodic banks + bank-128 percussion kits) via RIFF `phdr` parsing
  and `tinysoundfont` load validation.
- Single-pass C++ offline streaming render for pitched tracks (`render_notes_stream`) and
  cached per-hit drum rendering for bank-128 drum kits.
- Safe in-app `.sf2`/`.sf3` upload, 1-click starter SoundFont download, and deletion.
"""
from __future__ import annotations

import os
import re
import struct
import threading
import urllib.request
from pathlib import Path

import numpy as np

from ...config import SOUNDFONTS_DIR, SR
from ...models.remix import InstrumentFamily
from ...models.score import DrumPiece, NoteEvent
from .drum_kits import DEFAULT_GM_MIDI_MAP, DrumKitBackend, DrumKitInfo
from .instruments import (
    InstrumentVoiceBackend,
    InstrumentVoiceInfo,
    _finish_note,
    _lp_filter,
    _sustain_scale,
)

SOUNDFONT_EXTS = (".sf2", ".sf3")
MAX_SOUNDFONT_BYTES = 512 * 1024 * 1024  # 512 MB safety cap

STARTER_SOUNDFONTS: list[dict] = [
    {
        "id": "generaluser_gs",
        "name": "GeneralUser GS",
        "filename": "GeneralUser-GS.sf2",
        "size_mb": 32,
        "license": "Free / Unrestricted",
        "description": (
            "Classic Roland GS / GM studio bank — clean, chorus, overdrive & acoustic guitars, "
            "basses, pianos, organs, strings, brass & drum kits."
        ),
        "url": "https://raw.githubusercontent.com/mrbumpy409/GeneralUser-GS/main/GeneralUser-GS.sf2",
    },
    {
        "id": "musescore_general",
        "name": "MuseScore General",
        "filename": "MuseScore_General.sf3",
        "size_mb": 40,
        "license": "MIT",
        "description": (
            "Compact Ogg-compressed GM orchestral & band SoundFont — rich strings, woodwinds, "
            "brass, guitars, pianos & drums."
        ),
        "url": "https://ftp.osuosl.org/pub/musescore/soundfont/MuseScore_General/MuseScore_General.sf3",
    },
]
_STARTER_BY_ID: dict[str, dict] = {item["id"]: item for item in STARTER_SOUNDFONTS}

_FAMILY_ACCENT: dict[InstrumentFamily, str] = {
    "bass": "#facc15",
    "guitar": "#34d399",
    "keys": "#38bdf8",
    "pads": "#c084fc",
    "leads": "#fb923c",
}

_INSPECT_CACHE: dict[tuple[str, int, int], dict] = {}
_SF_DRUM_KIT_CACHE: dict[tuple[str, int, int, int], "SoundFontDrumKit"] = {}
_CACHE_LOCK = threading.Lock()


def get_soundfonts_root() -> Path:
    env_dir = os.environ.get("DECOMPOST_SOUNDFONTS_DIR")
    return Path(env_dir).resolve() if env_dir else SOUNDFONTS_DIR


def get_soundfonts_dir() -> Path:
    return get_soundfonts_root() / "sf2"


def _sf_slug(filename_stem: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", filename_stem.lower()).strip("-") or "soundfont"


def _display_name(filename_stem: str) -> str:
    clean = re.sub(r"[_-]+", " ", filename_stem).strip()
    return clean or filename_stem


def _gm_program_to_family(program: int, name: str) -> InstrumentFamily:
    low = name.lower()
    if 32 <= program <= 39 or "bass" in low:
        return "bass"
    if 24 <= program <= 31 or any(k in low for k in ("guitar", "banjo", "sitar", "mandolin", "ukulele")):
        return "guitar"
    if 0 <= program <= 15 or any(k in low for k in ("piano", "rhodes", "wurlitzer", "clav", "harpsi", "celesta")):
        return "keys"
    if (40 <= program <= 55) or (88 <= program <= 103) or any(
        k in low for k in ("string", "pad", "choir", "voice", "warm", "bowed", "ensemble", "cello", "violin")
    ):
        return "pads"
    return "leads"


def _gm_group(program: int) -> str:
    if 0 <= program <= 15:
        return "piano"
    if 16 <= program <= 23:
        return "organ"
    if 24 <= program <= 31:
        return "guitar"
    if 32 <= program <= 39:
        return "bass"
    if 40 <= program <= 55:
        return "strings"
    if 56 <= program <= 79:
        return "brass_winds"
    if 80 <= program <= 111:
        return "synth"
    return "other"


def _default_octave_for_gm(family: InstrumentFamily, program: int) -> int:
    if family == "bass":
        return 2
    if family == "guitar" or (88 <= program <= 95):
        return 3
    return 4


def _read_sf_phdr_presets(sf_path: Path) -> list[tuple[int, int, str]]:
    """Fast RIFF parser extracting (bank, program, name) tuples from `LIST/pdta -> phdr`."""
    with sf_path.open("rb") as f:
        header = f.read(12)
        if len(header) < 12 or header[:4] != b"RIFF" or header[8:12] != b"sfbk":
            raise ValueError("File is not a valid SF2/SF3 RIFF SoundFont.")

        # Walk top-level chunks until LIST('pdta')
        file_size = sf_path.stat().st_size
        pos = 12
        while pos + 8 <= file_size:
            f.seek(pos)
            ch = f.read(8)
            if len(ch) < 8:
                break
            cid = ch[:4]
            csz = struct.unpack("<I", ch[4:8])[0]
            if cid == b"LIST":
                ltype = f.read(4)
                if ltype == b"pdta":
                    sub_pos = pos + 12
                    sub_end = min(file_size, pos + 8 + csz)
                    while sub_pos + 8 <= sub_end:
                        f.seek(sub_pos)
                        sh = f.read(8)
                        if len(sh) < 8:
                            break
                        sid = sh[:4]
                        ssz = struct.unpack("<I", sh[4:8])[0]
                        if sid == b"phdr":
                            raw = f.read(ssz)
                            rec_size = 38
                            n_rec = len(raw) // rec_size
                            out: list[tuple[int, int, str]] = []
                            # Last record is the EOP sentinel
                            for i in range(max(0, n_rec - 1)):
                                rec = raw[i * rec_size : (i + 1) * rec_size]
                                raw_name = rec[:20].split(b"\x00", 1)[0]
                                pname = raw_name.decode("latin-1", errors="ignore").strip()
                                preset, bank = struct.unpack("<HH", rec[20:24])
                                if pname and pname.upper() != "EOP":
                                    out.append((int(bank), int(preset), pname))
                            return out
                        sub_pos += 8 + ssz + (ssz & 1)
                    break
            pos += 8 + csz + (csz & 1)
    return []


def _parse_sf_path_and_validate(sf_path: Path) -> dict:
    """Validate via tinysoundfont load and return structured metadata dict."""
    import tinysoundfont

    # Verify tinysoundfont can actually load the file
    synth = tinysoundfont.Synth(samplerate=SR)
    sfid = synth.sfload(str(sf_path))
    sf_obj = synth._get_soundfont(sfid)

    raw_presets = _read_sf_phdr_presets(sf_path)
    # Fallback: probe bank 0 & 128 via tinysoundfont if phdr parser returned nothing
    if not raw_presets:
        for bank in (0, 128):
            for prog in range(128):
                idx = sf_obj.get_preset_index(bank, prog)
                if idx >= 0:
                    nm = sf_obj.get_preset_name(idx)
                    if nm and nm != "<None>":
                        raw_presets.append((bank, prog, nm))

    # Deduplicate by (bank, program) and verify tinysoundfont recognizes each preset
    slug = _sf_slug(sf_path.stem)
    sf_name = _display_name(sf_path.stem)
    presets_out: list[dict] = []
    drums_out: list[dict] = []
    seen: set[tuple[int, int]] = set()

    for bank, program, pname in raw_presets:
        if (bank, program) in seen:
            continue
        idx = sf_obj.get_preset_index(bank, program)
        if idx < 0:
            continue
        seen.add((bank, program))
        if bank == 128:
            drums_out.append(
                {
                    "id": f"sf2drum__{slug}__b{bank}__p{program}",
                    "name": pname,
                    "soundfont_slug": slug,
                    "soundfont_name": sf_name,
                    "bank": bank,
                    "program": program,
                }
            )
        else:
            family = _gm_program_to_family(program, pname)
            presets_out.append(
                {
                    "id": f"sf2__{slug}__b{bank}__p{program}",
                    "name": pname,
                    "soundfont_slug": slug,
                    "soundfont_name": sf_name,
                    "bank": bank,
                    "program": program,
                    "family": family,
                    "gm_group": _gm_group(program),
                    "default_octave": _default_octave_for_gm(family, program),
                    "accent_color": _FAMILY_ACCENT[family],
                }
            )

    presets_out.sort(key=lambda p: (p["bank"], p["program"]))
    drums_out.sort(key=lambda d: (d["bank"], d["program"]))
    st = sf_path.stat()
    return {
        "slug": slug,
        "name": sf_name,
        "filename": sf_path.name,
        "format": sf_path.suffix.lower().lstrip("."),
        "size_mb": round(st.st_size / (1024.0 * 1024.0), 1),
        "preset_count": len(presets_out),
        "drum_count": len(drums_out),
        "presets": presets_out,
        "drums": drums_out,
        "_path": str(sf_path),
    }


def inspect_soundfont(sf_path: Path) -> dict:
    """Cached SoundFont inspection keyed by path, mtime_ns, and file size."""
    st = sf_path.stat()
    key = (str(sf_path.resolve()), int(st.st_mtime_ns), int(st.st_size))
    with _CACHE_LOCK:
        cached = _INSPECT_CACHE.get(key)
        if cached is not None:
            return cached
    info = _parse_sf_path_and_validate(sf_path)
    with _CACHE_LOCK:
        _INSPECT_CACHE[key] = info
    return info


def _clear_cache_for_path(sf_path: Path) -> None:
    target = str(sf_path.resolve())
    with _CACHE_LOCK:
        stale = [k for k in _INSPECT_CACHE if k[0] == target]
        for k in stale:
            del _INSPECT_CACHE[k]
        stale_kits = [k for k in _SF_DRUM_KIT_CACHE if k[0] == target]
        for k in stale_kits:
            del _SF_DRUM_KIT_CACHE[k]


def _iter_soundfont_files() -> list[Path]:
    sf_dir = get_soundfonts_dir()
    if not sf_dir.is_dir():
        return []
    return [
        fp
        for fp in sorted(sf_dir.iterdir())
        if fp.is_file() and fp.suffix.lower() in SOUNDFONT_EXTS
    ]


def list_soundfonts_payload() -> list[dict]:
    out: list[dict] = []
    for fp in _iter_soundfont_files():
        try:
            info = inspect_soundfont(fp)
            public = {k: v for k, v in info.items() if not k.startswith("_")}
            out.append(public)
        except Exception:
            continue
    return out


def list_starter_soundfonts() -> list[dict]:
    sf_dir = get_soundfonts_dir()
    out: list[dict] = []
    for item in STARTER_SOUNDFONTS:
        out.append(
            {
                "id": item["id"],
                "name": item["name"],
                "filename": item["filename"],
                "size_mb": item["size_mb"],
                "license": item["license"],
                "description": item["description"],
                "installed": bool((sf_dir / item["filename"]).is_file()),
            }
        )
    return out


# --------------------------------------------------------------------------- Offline Rendering Helpers

def _render_sf_chunk(sf_obj, n_samples: int, out: np.ndarray, offset: int, chunk_size: int = 4096) -> None:
    """Render `n_samples` stereo float32 frames into `out[offset:offset+n_samples]`."""
    remaining = int(max(0, n_samples))
    pos = int(offset)
    while remaining > 0:
        step = min(chunk_size, remaining)
        seg = out[pos : pos + step]
        sf_obj.render(memoryview(seg), False)
        pos += step
        remaining -= step


def _apply_brightness_tilt(stereo: np.ndarray, brightness: float, sr: int) -> np.ndarray:
    b = float(np.clip(brightness, -1.0, 1.0))
    if abs(b) <= 0.04 or len(stereo) < 32:
        return stereo
    if b < 0:
        # Warm roll-off: 900 Hz (at -1.0) up to 9 kHz (near 0.0)
        cutoff = float(900.0 * ((10.0) ** (1.0 + b)))
        left = _lp_filter(stereo[:, 0], cutoff, sr, order=2)
        right = _lp_filter(stereo[:, 1], cutoff, sr, order=2)
        return np.stack([left, right], axis=-1).astype(np.float32)
    # Gentle presence shelf via high-band mix-in
    low_l = _lp_filter(stereo[:, 0], 2200.0, sr, order=2)
    low_r = _lp_filter(stereo[:, 1], 2200.0, sr, order=2)
    boost = b * 0.55
    out_l = stereo[:, 0] + (stereo[:, 0] - low_l) * boost
    out_r = stereo[:, 1] + (stereo[:, 1] - low_r) * boost
    return np.stack([out_l, out_r], axis=-1).astype(np.float32)


def _create_offline_sf(sf_path: Path, sr: int, bank: int, program: int, is_drums: bool = False):
    import tinysoundfont

    synth = tinysoundfont.Synth(samplerate=sr)
    sfid = synth.sfload(str(sf_path), gain=-3.0)
    sf_obj = synth._get_soundfont(sfid)
    idx = sf_obj.get_preset_index(bank, program)
    if idx < 0:
        raise KeyError(f"Preset bank={bank} program={program} not found in {sf_path.name}")
    chan = 9 if is_drums else 0
    sf_obj.channel_set_preset_index(chan, idx)
    if is_drums:
        # Ensure drum rules apply on channel 9 (preset index is already set for bank 128)
        sf_obj.channel_set_volume(chan, 1.0)
    return sf_obj, chan


# --------------------------------------------------------------------------- Voice & Drum Backends

class SoundFontInstrumentVoice(InstrumentVoiceBackend):
    """Offline SoundFont melodic instrument voice with single-pass streaming track render."""

    def __init__(self, sf_path: Path, bank: int, program: int, preset_meta: dict):
        self.sf_path = sf_path
        self.bank = int(bank)
        self.program = int(program)
        family: InstrumentFamily = preset_meta["family"]
        self.info = InstrumentVoiceInfo(
            id=str(preset_meta["id"]),
            name=str(preset_meta["name"]),
            family=family,
            category="soundfont",
            backend="soundfont",
            description=f"{preset_meta['soundfont_name']} · Bank {bank}, Program {program}",
            accent_color=str(preset_meta.get("accent_color") or _FAMILY_ACCENT[family]),
            gm_program=int(program) % 128,
            default_octave=int(preset_meta.get("default_octave", _default_octave_for_gm(family, program))),
            default_chorus=0.0,
            monophonic_hint=(family == "bass"),
        )

    def render_note(
        self,
        midi_pitch: int,
        duration_sec: float,
        velocity: float = 0.85,
        sr: int = SR,
        brightness: float = 0.0,
        sustain: float = 0.0,
        rng=None,
    ) -> np.ndarray:
        sf_obj, chan = _create_offline_sf(self.sf_path, sr, self.bank, self.program, is_drums=False)
        s = _sustain_scale(sustain)
        dur = float(np.clip(duration_sec, 0.04, 15.0))
        rel = float(np.clip(0.45 * s, 0.15, 1.8))
        n_note = max(1, int(round(dur * sr)))
        n_rel = max(1, int(round(rel * sr)))
        n_total = n_note + n_rel
        buf = np.zeros((n_total, 2), dtype=np.float32)

        key = int(np.clip(midi_pitch, 0, 127))
        vel = float(np.clip(velocity, 0.05, 1.0))
        sf_obj.channel_note_on(chan, key, vel)
        _render_sf_chunk(sf_obj, n_note, buf, 0)
        sf_obj.channel_note_off(chan, key)
        _render_sf_chunk(sf_obj, n_rel, buf, n_note)

        buf = _apply_brightness_tilt(buf, brightness, sr)
        return _finish_note(buf, 0.96)

    def render_notes_stream(
        self,
        notes: list[NoteEvent],
        n_samples: int,
        sr: int = SR,
        brightness: float = 0.0,
        sustain: float = 0.0,
    ) -> np.ndarray:
        """Render the full NoteEvent list in a single streaming C++ tinysoundfont pass."""
        total = max(1, int(n_samples))
        if not notes:
            return np.zeros((total, 2), dtype=np.float32)

        sf_obj, chan = _create_offline_sf(self.sf_path, sr, self.bank, self.program, is_drums=False)
        dur_scale = float(np.clip(1.0 + 0.35 * float(sustain), 0.55, 1.65))

        # Build sample-accurate event queue (note-off before note-on at identical sample index)
        events: list[tuple[int, int, bool, int, float]] = []
        for ev in notes:
            s_on = max(0, int(round(max(0.0, float(ev.start)) * sr)))
            if s_on >= total:
                continue
            raw_dur = max(0.03, float(ev.end) - float(ev.start))
            s_off = min(total, max(s_on + int(0.02 * sr), s_on + int(round(raw_dur * dur_scale * sr))))
            key = int(np.clip(int(ev.pitch), 0, 127))
            vel = float(np.clip(float(ev.amp), 0.08, 1.0))
            events.append((s_on, 1, True, key, vel))
            events.append((s_off, 0, False, key, 0.0))

        events.sort(key=lambda item: (item[0], item[1], item[3]))
        out = np.zeros((total, 2), dtype=np.float32)
        cur = 0
        for sample_idx, _, is_on, key, vel in events:
            if sample_idx > cur:
                _render_sf_chunk(sf_obj, sample_idx - cur, out, cur)
                cur = sample_idx
            if is_on:
                sf_obj.channel_note_on(chan, key, vel)
            else:
                sf_obj.channel_note_off(chan, key)

        if cur < total:
            _render_sf_chunk(sf_obj, total - cur, out, cur)

        out = _apply_brightness_tilt(out, brightness, sr)
        return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


class SoundFontDrumKit(DrumKitBackend):
    """Offline SoundFont bank-128 drum kit backend with single-pass streaming & reusable synth."""

    def __init__(self, sf_path: Path, bank: int, program: int, drum_meta: dict):
        self.sf_path = sf_path
        self.bank = int(bank)
        self.program = int(program)
        self._hit_cache: dict[tuple[int, int, int], np.ndarray] = {}
        self._preview_sf: tuple[int, object, int] | None = None
        self._sf_lock = threading.Lock()
        self.info = DrumKitInfo(
            id=str(drum_meta["id"]),
            name=f"{drum_meta['name']} ({drum_meta['soundfont_name']})",
            category="soundfont",
            backend="soundfont",
            description=f"SoundFont drum kit · Bank {bank}, Program {program}",
            accent_color="#a78bfa",
            gm_midi_map=dict(DEFAULT_GM_MIDI_MAP),
        )

    def _get_reusable_sf(self, sr: int):
        if self._preview_sf is None or self._preview_sf[0] != sr:
            sf_obj, chan = _create_offline_sf(self.sf_path, sr, self.bank, self.program, is_drums=True)
            self._preview_sf = (sr, sf_obj, chan)
        return self._preview_sf[1], self._preview_sf[2]

    def render_hits_stream(
        self,
        scheduled: list[tuple[float, DrumPiece, str, float]],
        n_samples: int,
        sr: int = SR,
    ) -> np.ndarray:
        """Render all scheduled drum hits in ONE C++ `tinysoundfont` streaming pass."""
        total = max(1, int(n_samples))
        if not scheduled:
            return np.zeros((total, 2), dtype=np.float32)

        sf_obj, chan = _create_offline_sf(self.sf_path, sr, self.bank, self.program, is_drums=True)
        open_hh_midi = int(DEFAULT_GM_MIDI_MAP["hihat_open"])
        hold_samples = max(1, int(round(0.08 * sr)))

        events: list[tuple[int, int, bool, int, float]] = []
        for t_final, piece, sym, vel in scheduled:
            s_on = max(0, int(round(float(t_final) * sr)))
            if s_on >= total:
                continue
            key_name = "hihat_open" if (piece == "hihat" and sym == "o") else piece
            midi_note = int(DEFAULT_GM_MIDI_MAP.get(key_name, DEFAULT_GM_MIDI_MAP["snare"]))
            eff_vel = float(
                np.clip(vel * (1.14 if sym == "O" else (0.48 if sym == "g" else 1.0)), 0.08, 1.0)
            )
            if piece == "hihat" and sym != "o":
                events.append((s_on, 0, False, open_hh_midi, 0.0))
            events.append((s_on, 1, True, midi_note, eff_vel))
            events.append((min(total, s_on + hold_samples), 0, False, midi_note, 0.0))

        events.sort(key=lambda item: (item[0], item[1], item[3]))
        out = np.zeros((total, 2), dtype=np.float32)
        cur = 0
        for s_idx, _, is_on, key, vel in events:
            if s_idx > cur:
                _render_sf_chunk(sf_obj, s_idx - cur, out, cur)
                cur = s_idx
            if is_on:
                sf_obj.channel_note_on(chan, key, vel)
            else:
                sf_obj.channel_note_off(chan, key)
        if cur < total:
            _render_sf_chunk(sf_obj, total - cur, out, cur)

        return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    def render_hit(
        self,
        piece: DrumPiece,
        symbol: str = "o",
        velocity: float = 0.85,
        sr: int = SR,
        rng=None,
    ) -> np.ndarray:
        key_name = "hihat_open" if (piece == "hihat" and symbol == "o") else piece
        midi_note = int(DEFAULT_GM_MIDI_MAP.get(key_name, DEFAULT_GM_MIDI_MAP["snare"]))
        eff_vel = float(np.clip(velocity * (1.14 if symbol == "O" else (0.48 if symbol == "g" else 1.0)), 0.08, 1.0))
        vel_bucket = int(round(eff_vel * 16.0))
        ck = (midi_note, vel_bucket, sr)
        cached = self._hit_cache.get(ck)
        if cached is not None:
            return cached

        dur_sec = (
            1.45
            if piece == "crash"
            else (1.0 if piece == "ride" else (0.60 if key_name == "hihat_open" else 0.40))
        )
        n_total = max(1, int(round(dur_sec * sr)))
        buf = np.zeros((n_total, 2), dtype=np.float32)
        n_hold = min(n_total, int(round(0.08 * sr)))

        with self._sf_lock:
            sf_obj, chan = self._get_reusable_sf(sr)
            sf_obj.channel_sounds_off(chan)
            sf_obj.channel_note_on(chan, midi_note, max(0.08, min(1.0, vel_bucket / 16.0)))
            _render_sf_chunk(sf_obj, n_hold, buf, 0)
            sf_obj.channel_note_off(chan, midi_note)
            if n_hold < n_total:
                _render_sf_chunk(sf_obj, n_total - n_hold, buf, n_hold)

        # Trim trailing silence below -60 dB (keeping at least 80 ms)
        mag = np.max(np.abs(buf), axis=1)
        active = np.where(mag > 1e-3)[0]
        if active.size:
            end_idx = min(n_total, max(int(0.08 * sr), int(active[-1]) + int(0.02 * sr)))
            buf = buf[:end_idx]

        finished = _finish_note(buf, 0.96)
        if len(self._hit_cache) < 256:
            self._hit_cache[ck] = finished
        return finished


# --------------------------------------------------------------------------- Lookup & File Management

def _parse_sf_voice_id(voice_id: str, prefix: str) -> tuple[str, int, int]:
    parts = voice_id.split("__")
    if len(parts) != 4 or parts[0] != prefix or not parts[2].startswith("b") or not parts[3].startswith("p"):
        raise KeyError(f"Invalid SoundFont voice ID '{voice_id}'")
    return parts[1], int(parts[2][1:]), int(parts[3][1:])


def get_soundfont_instrument(voice_id: str) -> SoundFontInstrumentVoice:
    slug, bank, program = _parse_sf_voice_id(voice_id, "sf2")
    for fp in _iter_soundfont_files():
        if _sf_slug(fp.stem) != slug:
            continue
        info = inspect_soundfont(fp)
        for p in info["presets"]:
            if p["bank"] == bank and p["program"] == program:
                return SoundFontInstrumentVoice(fp, bank, program, p)
    raise KeyError(f"SoundFont preset '{voice_id}' not found")


def _get_or_create_sf_drum_kit(sf_path: Path, bank: int, program: int, drum_meta: dict) -> SoundFontDrumKit:
    st = sf_path.stat()
    ck = (str(sf_path.resolve()), int(st.st_mtime_ns), int(bank), int(program))
    with _CACHE_LOCK:
        cached = _SF_DRUM_KIT_CACHE.get(ck)
        if cached is not None:
            return cached
    kit = SoundFontDrumKit(sf_path, bank, program, drum_meta)
    with _CACHE_LOCK:
        if len(_SF_DRUM_KIT_CACHE) < 64:
            _SF_DRUM_KIT_CACHE[ck] = kit
    return kit


def list_soundfont_drum_kits() -> list[SoundFontDrumKit]:
    kits: list[SoundFontDrumKit] = []
    for fp in _iter_soundfont_files():
        try:
            info = inspect_soundfont(fp)
            for d in info["drums"]:
                kits.append(_get_or_create_sf_drum_kit(fp, d["bank"], d["program"], d))
        except Exception:
            continue
    return kits


def get_soundfont_drum_kit(kit_id: str) -> SoundFontDrumKit:
    slug, bank, program = _parse_sf_voice_id(kit_id, "sf2drum")
    for fp in _iter_soundfont_files():
        if _sf_slug(fp.stem) != slug:
            continue
        info = inspect_soundfont(fp)
        for d in info["drums"]:
            if d["bank"] == bank and d["program"] == program:
                return _get_or_create_sf_drum_kit(fp, bank, program, d)
    raise KeyError(f"SoundFont drum kit '{kit_id}' not found")


def save_uploaded_soundfont(filename: str, content: bytes) -> dict:
    raw_name = Path(filename or "soundfont.sf2").name
    ext = Path(raw_name).suffix.lower()
    if ext not in SOUNDFONT_EXTS:
        raise ValueError("Please upload a .sf2 or .sf3 SoundFont file.")
    if not content:
        raise ValueError("Uploaded SoundFont file is empty.")
    if len(content) > MAX_SOUNDFONT_BYTES:
        raise ValueError("SoundFont file exceeds the 512 MB limit.")

    safe_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(raw_name).stem).strip("._-") or "soundfont"
    sf_dir = get_soundfonts_dir()
    sf_dir.mkdir(parents=True, exist_ok=True)
    dest = sf_dir / f"{safe_stem}{ext}"
    tmp = sf_dir / f".{safe_stem}.tmp{ext}"
    tmp.write_bytes(content)
    try:
        info = _parse_sf_path_and_validate(tmp)
        if info["preset_count"] == 0 and info["drum_count"] == 0:
            raise ValueError("SoundFont loaded but contains no playable presets.")
        _clear_cache_for_path(dest)
        tmp.replace(dest)
    except Exception as exc:
        if tmp.exists():
            tmp.unlink()
        raise ValueError(f"Invalid SoundFont file: {exc}") from exc

    final_info = inspect_soundfont(dest)
    return {k: v for k, v in final_info.items() if not k.startswith("_")}


def download_starter_soundfont(starter_id: str) -> dict:
    item = _STARTER_BY_ID.get(starter_id)
    if item is None:
        raise KeyError(f"Unknown starter SoundFont '{starter_id}'")

    sf_dir = get_soundfonts_dir()
    sf_dir.mkdir(parents=True, exist_ok=True)
    dest = sf_dir / item["filename"]
    part = sf_dir / f".{item['filename']}.part"

    req = urllib.request.Request(item["url"], headers={"User-Agent": "DECOMPOST/0.1"})
    try:
        with urllib.request.urlopen(req, timeout=120) as resp, part.open("wb") as out_f:
            total_read = 0
            while True:
                chunk = resp.read(256 * 1024)
                if not chunk:
                    break
                total_read += len(chunk)
                if total_read > MAX_SOUNDFONT_BYTES:
                    raise ValueError("Downloaded SoundFont exceeded size limit.")
                out_f.write(chunk)
        info = _parse_sf_path_and_validate(part)
        if info["preset_count"] == 0 and info["drum_count"] == 0:
            raise ValueError("Downloaded SoundFont contained no playable presets.")
        _clear_cache_for_path(dest)
        part.replace(dest)
    except Exception:
        if part.exists():
            part.unlink()
        raise

    final_info = inspect_soundfont(dest)
    return {k: v for k, v in final_info.items() if not k.startswith("_")}


def delete_soundfont(slug: str) -> bool:
    deleted = False
    for fp in _iter_soundfont_files():
        if _sf_slug(fp.stem) == slug:
            _clear_cache_for_path(fp)
            fp.unlink()
            deleted = True
    return deleted
