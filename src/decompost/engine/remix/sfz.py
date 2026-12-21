"""SFZ (.sfz / .zip packs & drop-in folders) backend powered by `pysfizz` (sfizz C++ engine).

Supports:
- Safe `.zip` pack extraction into `soundfonts/sfz/<pack>/` (with Zip-Slip protection & wrapper unwrapping)
  plus direct drop-in folders inside `soundfonts/sfz/`.
- `#include` fragment filtering so helper `.sfz` snippets never clutter the preset browser.
- Automatic drum-kit vs. pitched-instrument classification + smart drum key mapping.
- Sample-accurate single-pass C++ offline streaming render via `_synth.note_on(delay, ...)` /
  `render_block()`, and cached velocity-bucketed drum hit rendering.
"""
from __future__ import annotations

import io
import re
import shutil
import threading
import zipfile
from pathlib import Path

import numpy as np

from ...config import SR
from ...models.remix import InstrumentFamily
from ...models.score import DrumPiece, NoteEvent
from .drum_kits import DEFAULT_GM_MIDI_MAP, DrumKitBackend, DrumKitInfo
from .instruments import (
    InstrumentVoiceBackend,
    InstrumentVoiceInfo,
    _finish_note,
    _sustain_scale,
)
from .soundfont import _apply_brightness_tilt, _display_name, _sf_slug, get_soundfonts_root

MAX_SFZ_ZIP_BYTES = 512 * 1024 * 1024  # 512 MB safety cap
_MAX_SFZ_EXPAND_BYTES = 1536 * 1024 * 1024  # 1.5 GB zip-bomb safety cap
_BLOCK_SIZE = 1024

_NON_ENTRY_DIRS = {
    "includes",
    "include",
    "headers",
    "header",
    "mappings",
    "mapping",
    "modules",
    "module",
    "parts",
    "components",
    "layers",
    "sub",
    "lib",
    "src",
    "scripts",
    "data",
    "samples",
    "audio",
}

_INCLUDE_RE = re.compile(r'^\s*#include\s+"([^"]+)"', re.MULTILINE | re.IGNORECASE)
_SAMPLE_RE = re.compile(r"sample\s*=\s*([^\r\n]+)", re.IGNORECASE)
_KV_RE = re.compile(r"\b(key|lokey|hikey|loop_mode)\s*=\s*([^\s/]+)", re.IGNORECASE)
_NOTE_RE = re.compile(r"^([a-g])([#b]?)(-?\d)$", re.IGNORECASE)
_NOTE_SEMI = {"c": 0, "d": 2, "e": 4, "f": 5, "g": 7, "a": 9, "b": 11}

_DRUM_KEYWORDS = (
    "drum",
    "linn",
    "lm-1",
    "lm1",
    "linnoleum",
    "808",
    "909",
    "707",
    "606",
    "perc",
    "kit",
    "cymbal",
    "snare",
    "hihat",
    "hi-hat",
    "beats",
)

_DRUM_ALIASES: dict[str, tuple[str, ...]] = {
    "kick": ("kick", "bd", "bassdrum", "bass_drum", "kik"),
    "snare": ("snare", "sd", "snr", "rim"),
    "hihat_open": ("oh", "openhat", "open_hat", "hat_open", "hh_open", "hho", "open"),
    "hihat": ("ch", "closedhat", "closed_hat", "hat_closed", "hh_closed", "hhc", "hihat", "hh", "hat", "closed"),
    "tom_high": ("tom_hi", "hitom", "high_tom", "tom1", "t1", "tom_h", "tom"),
    "tom_floor": ("tom_lo", "lotom", "floor", "tom_low", "ft", "tom3", "tom4", "tom"),
    "crash": ("crash", "cym", "cc"),
    "ride": ("ride", "rd", "bell"),
}

_FAMILY_ACCENT: dict[InstrumentFamily, str] = {
    "bass": "#facc15",
    "guitar": "#34d399",
    "keys": "#38bdf8",
    "pads": "#c084fc",
    "leads": "#fb923c",
}

_PACK_CACHE: dict[tuple[str, tuple[tuple[str, int, int], ...]], dict] = {}
_SFZ_DRUM_KIT_CACHE: dict[tuple[str, int, int], "SfzDrumKit"] = {}
_CACHE_LOCK = threading.Lock()


def get_sfz_dir() -> Path:
    return get_soundfonts_root() / "sfz"


def _parse_midi_or_note(token: str) -> int | None:
    t = token.strip().strip('"\'')
    if not t:
        return None
    if t.isdigit():
        v = int(t)
        return v if 0 <= v <= 127 else None
    m = _NOTE_RE.match(t)
    if not m:
        return None
    semi = _NOTE_SEMI[m.group(1).lower()]
    if m.group(2) == "#":
        semi += 1
    elif m.group(2) == "b":
        semi -= 1
    v = (int(m.group(3)) + 1) * 12 + semi
    return v if 0 <= v <= 127 else None


def _read_sfz_with_includes(sfz_path: Path, max_bytes: int = 512_000) -> str:
    """Read an SFZ file and shallowly inline local #include snippets for metadata inspection."""
    seen: set[Path] = set()
    parts: list[str] = []
    total = 0

    def _visit(fp: Path, depth: int) -> None:
        nonlocal total
        if depth > 4 or total >= max_bytes:
            return
        try:
            rp = fp.resolve()
        except Exception:
            return
        if rp in seen or not rp.is_file():
            return
        seen.add(rp)
        try:
            txt = rp.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            return
        chunk = txt[: max(0, max_bytes - total)]
        parts.append(chunk)
        total += len(chunk)
        for m in _INCLUDE_RE.finditer(txt):
            inc_rel = m.group(1).replace("\\", "/")
            cand = sfz_path.parent / inc_rel
            if not cand.is_file():
                cand = fp.parent / inc_rel
            if cand.is_file():
                _visit(cand, depth + 1)

    _visit(sfz_path, 0)
    return "\n".join(parts)


def _infer_melodic_family(preset_name: str, pack_name: str) -> tuple[InstrumentFamily, str, int]:
    low = f"{preset_name} {pack_name}".lower()
    if any(k in low for k in ("bass", "sub ", "808 bass")):
        return "bass", "bass", 2
    if any(k in low for k in ("guitar", "strat", "tele", "les paul", "nylon", "steel", "pluck", "banjo", "ukulele")):
        return "guitar", "guitar", 3
    if any(k in low for k in ("piano", "rhodes", "wurli", "ep ", "e-piano", "clav", "harpsi", "keys")):
        return "keys", "piano", 4
    if any(k in low for k in ("organ", "hammond", "tonewheel")):
        return "leads", "organ", 4
    if any(k in low for k in ("brass", "horn", "trumpet", "sax", "flute", "wind", "clarinet", "oboe")):
        return "leads", "brass_winds", 4
    if any(k in low for k in ("pad", "wavetable", "string", "violin", "cello", "viola", "choir", "ambient", "swell", "ensemble")):
        return "pads", "strings", 3
    return "leads", "synth", 4


def _parse_region_mappings(sfz_text: str) -> tuple[bool, dict[int, list[str]], bool]:
    """Return (has_oneshot, key_to_sample_names, single_key_drum_like)."""
    # Strip // comments
    cleaned = re.sub(r"//[^\r\n]*", "", sfz_text)
    tokens = re.split(r"(?=<(?:region|group|global|master|control)>)", cleaned, flags=re.IGNORECASE)
    has_oneshot = False
    global_oneshot = False
    group_oneshot = False
    key_samples: dict[int, list[str]] = {}
    single_key_count = 0
    region_count = 0

    for blk in tokens:
        low_blk = blk.lower()
        hdr_m = re.match(r"^<([a-z]+)>", low_blk)
        hdr = hdr_m.group(1) if hdr_m else ""
        kvs = dict((k.lower(), v.lower()) for k, v in _KV_RE.findall(blk))

        if hdr == "global":
            global_oneshot = kvs.get("loop_mode") == "one_shot"
            continue
        if hdr == "group":
            group_oneshot = kvs.get("loop_mode") == "one_shot"
            continue
        if hdr != "region":
            continue

        region_count += 1
        if kvs.get("loop_mode") == "one_shot" or group_oneshot or global_oneshot:
            has_oneshot = True

        k_val = _parse_midi_or_note(kvs["key"]) if "key" in kvs else None
        lo_val = _parse_midi_or_note(kvs["lokey"]) if "lokey" in kvs else None
        hi_val = _parse_midi_or_note(kvs["hikey"]) if "hikey" in kvs else None

        smp_m = _SAMPLE_RE.search(blk)
        smp_name = ""
        if smp_m:
            raw_smp = smp_m.group(1).split("  ")[0].strip().replace("\\", "/")
            smp_name = Path(raw_smp).stem.lower()

        if k_val is not None:
            single_key_count += 1
            key_samples.setdefault(k_val, []).append(smp_name)
        elif lo_val is not None and hi_val is not None and lo_val == hi_val:
            single_key_count += 1
            key_samples.setdefault(lo_val, []).append(smp_name)

    drum_like = False
    if region_count > 0 and single_key_count >= max(2, int(region_count * 0.5)):
        low_keys = [k for k in key_samples if 30 <= k <= 65]
        if has_oneshot and len(low_keys) >= max(1, len(key_samples) // 2):
            drum_like = True

    return has_oneshot, key_samples, drum_like


def _build_drum_key_map(playable_keys: list[int], key_samples: dict[int, list[str]]) -> dict[str, int]:
    """Map canonical drum pieces to MIDI keys present in the SFZ (GM defaults + filename fallback)."""
    playable_set = set(playable_keys)
    result: dict[str, int] = {}
    for piece, default_midi in DEFAULT_GM_MIDI_MAP.items():
        if default_midi in playable_set:
            result[piece] = default_midi
            continue
        aliases = _DRUM_ALIASES.get(piece, ())
        matched_midi: int | None = None
        for midi_k in sorted(playable_keys):
            names = key_samples.get(midi_k, [])
            if any(any(alias in nm for alias in aliases) for nm in names):
                matched_midi = midi_k
                break
        if matched_midi is not None:
            result[piece] = matched_midi
        elif piece == "crash" and 55 in playable_set:
            result[piece] = 55  # tambourine accent beats mapping crash to a tom
        elif piece == "crash" and 46 in playable_set:
            result[piece] = 46  # open hi-hat
        elif piece == "ride" and 54 in playable_set:
            result[piece] = 54  # tambourine
        elif piece == "ride" and 42 in playable_set:
            result[piece] = 42  # closed hi-hat
        elif playable_keys:
            # Nearest mapped key as a safe non-silent fallback
            result[piece] = min(playable_keys, key=lambda k: abs(k - default_midi))
        else:
            result[piece] = default_midi
    return result


def _create_sfz_synth(sfz_path: Path, sr: int = SR, block_size: int = _BLOCK_SIZE):
    import pysfizz

    synth = pysfizz.Synth(sample_rate=int(sr), block_size=int(block_size))
    ok = synth._synth.load_sfz_file(str(sfz_path))
    if not ok or synth._synth.get_num_regions() <= 0:
        raise ValueError(f"SFZ failed to load or contains no playable regions: {sfz_path.name}")
    return synth


def _render_sfz_samples(synth, n_samples: int, out: np.ndarray, offset: int) -> None:
    """Render `n_samples` frames into `out[offset:offset+n_samples]` (shape N x 2 float32)."""
    rem = int(max(0, n_samples))
    pos = int(offset)
    while rem > 0:
        left_blk, right_blk = synth._synth.render_block()
        step = min(rem, len(left_blk))
        out[pos : pos + step, 0] = left_blk[:step]
        out[pos : pos + step, 1] = right_blk[:step]
        pos += step
        rem -= step


# --------------------------------------------------------------------------- Voice & Drum Backends

class SfzInstrumentVoice(InstrumentVoiceBackend):
    """Offline SFZ melodic voice using sample-accurate single-pass `pysfizz` rendering."""

    def __init__(self, sfz_path: Path, preset_meta: dict):
        self.sfz_path = sfz_path
        family: InstrumentFamily = preset_meta["family"]
        self.info = InstrumentVoiceInfo(
            id=str(preset_meta["id"]),
            name=str(preset_meta["name"]),
            family=family,
            category="soundfont",
            backend="soundfont",
            description=f"{preset_meta['soundfont_name']} · SFZ Instrument",
            accent_color=str(preset_meta.get("accent_color") or _FAMILY_ACCENT[family]),
            gm_program=int(preset_meta.get("program", 0)) % 128,
            default_octave=int(preset_meta.get("default_octave", 4)),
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
        synth = _create_sfz_synth(self.sfz_path, sr=sr, block_size=_BLOCK_SIZE)
        s = _sustain_scale(sustain)
        dur = float(np.clip(duration_sec, 0.04, 15.0))
        rel = float(np.clip(0.45 * s, 0.15, 1.8))
        n_note = max(1, int(round(dur * sr)))
        n_rel = max(1, int(round(rel * sr)))
        n_total = n_note + n_rel
        buf = np.zeros((n_total, 2), dtype=np.float32)

        key = int(np.clip(midi_pitch, 0, 127))
        vel = max(1, min(127, int(round(float(np.clip(velocity, 0.05, 1.0)) * 127.0))))
        synth._synth.note_on(0, key, vel)
        cur = 0
        while cur < n_total:
            if cur <= n_note < cur + _BLOCK_SIZE:
                synth._synth.note_off(n_note - cur, key, 0)
            left_blk, right_blk = synth._synth.render_block()
            step = min(n_total - cur, len(left_blk))
            buf[cur : cur + step, 0] = left_blk[:step]
            buf[cur : cur + step, 1] = right_blk[:step]
            cur += step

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
        """Render the full NoteEvent list in a single sample-accurate C++ `pysfizz` pass."""
        total = max(1, int(n_samples))
        if not notes:
            return np.zeros((total, 2), dtype=np.float32)

        synth = _create_sfz_synth(self.sfz_path, sr=sr, block_size=_BLOCK_SIZE)
        dur_scale = float(np.clip(1.0 + 0.35 * float(sustain), 0.55, 1.65))

        events: list[tuple[int, int, bool, int, int]] = []
        for ev in notes:
            s_on = max(0, int(round(max(0.0, float(ev.start)) * sr)))
            if s_on >= total:
                continue
            raw_dur = max(0.03, float(ev.end) - float(ev.start))
            s_off = min(total, max(s_on + int(0.02 * sr), s_on + int(round(raw_dur * dur_scale * sr))))
            key = int(np.clip(int(ev.pitch), 0, 127))
            vel = max(1, min(127, int(round(float(np.clip(float(ev.amp), 0.08, 1.0)) * 127.0))))
            events.append((s_on, 1, True, key, vel))
            events.append((s_off, 0, False, key, 0))

        events.sort(key=lambda item: (item[0], item[1], item[3]))
        out = np.zeros((total, 2), dtype=np.float32)
        ev_idx = 0
        n_events = len(events)
        cur = 0
        while cur < total:
            blk_end = min(total, cur + _BLOCK_SIZE)
            while ev_idx < n_events and events[ev_idx][0] < blk_end:
                s_idx, _, is_on, key, vel = events[ev_idx]
                delay = max(0, min(_BLOCK_SIZE - 1, s_idx - cur))
                if is_on:
                    synth._synth.note_on(delay, key, vel)
                else:
                    synth._synth.note_off(delay, key, 0)
                ev_idx += 1
            left_blk, right_blk = synth._synth.render_block()
            step = blk_end - cur
            out[cur:blk_end, 0] = left_blk[:step]
            out[cur:blk_end, 1] = right_blk[:step]
            cur = blk_end

        out = _apply_brightness_tilt(out, brightness, sr)
        return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


class SfzDrumKit(DrumKitBackend):
    """Offline SFZ drum kit backend with single-pass streaming render & reusable preview synth."""

    def __init__(self, sfz_path: Path, drum_meta: dict, key_map: dict[str, int]):
        self.sfz_path = sfz_path
        self._key_map = dict(key_map)
        self._hit_cache: dict[tuple[int, int, int], np.ndarray] = {}
        self._preview_synth: tuple[int, object] | None = None
        self._synth_lock = threading.Lock()
        self.info = DrumKitInfo(
            id=str(drum_meta["id"]),
            name=f"{drum_meta['name']} ({drum_meta['soundfont_name']})",
            category="soundfont",
            backend="soundfont",
            description=f"{drum_meta['soundfont_name']} · SFZ Drum Kit",
            accent_color="#a78bfa",
            gm_midi_map=dict(self._key_map),
        )

    def _get_reusable_synth(self, sr: int):
        if self._preview_synth is None or self._preview_synth[0] != sr:
            self._preview_synth = (sr, _create_sfz_synth(self.sfz_path, sr=sr, block_size=_BLOCK_SIZE))
        return self._preview_synth[1]

    def _piece_midi(self, piece: DrumPiece, symbol: str) -> int:
        key_name = "hihat_open" if (piece == "hihat" and symbol == "o") else piece
        return int(self._key_map.get(key_name, DEFAULT_GM_MIDI_MAP.get(key_name, 38)))

    def render_hits_stream(
        self,
        scheduled: list[tuple[float, DrumPiece, str, float]],
        n_samples: int,
        sr: int = SR,
    ) -> np.ndarray:
        """Render all scheduled drum hits in ONE sample-accurate C++ `pysfizz` streaming pass."""
        total = max(1, int(n_samples))
        if not scheduled:
            return np.zeros((total, 2), dtype=np.float32)

        synth = _create_sfz_synth(self.sfz_path, sr=sr, block_size=_BLOCK_SIZE)
        open_hh_midi = int(self._key_map.get("hihat_open", 46))
        hold_samples = max(1, int(round(0.08 * sr)))

        events: list[tuple[int, int, bool, int, int]] = []
        for t_final, piece, sym, vel in scheduled:
            s_on = max(0, int(round(float(t_final) * sr)))
            if s_on >= total:
                continue
            midi_note = self._piece_midi(piece, sym)
            eff_vel = float(
                np.clip(vel * (1.14 if sym == "O" else (0.48 if sym == "g" else 1.0)), 0.08, 1.0)
            )
            vel_int = max(1, min(127, int(round(eff_vel * 127.0))))
            # Closed hi-hat chokes any ringing open hi-hat tail
            if piece == "hihat" and sym != "o":
                events.append((s_on, 0, False, open_hh_midi, 0))
            events.append((s_on, 1, True, midi_note, vel_int))
            s_off = min(total, s_on + hold_samples)
            events.append((s_off, 0, False, midi_note, 0))

        events.sort(key=lambda item: (item[0], item[1], item[3]))
        out = np.zeros((total, 2), dtype=np.float32)
        ev_idx = 0
        n_events = len(events)
        cur = 0
        while cur < total:
            blk_end = min(total, cur + _BLOCK_SIZE)
            while ev_idx < n_events and events[ev_idx][0] < blk_end:
                s_idx, _, is_on, key, vel_int = events[ev_idx]
                delay = max(0, min(_BLOCK_SIZE - 1, s_idx - cur))
                if is_on:
                    synth._synth.note_on(delay, key, vel_int)
                else:
                    synth._synth.note_off(delay, key, 0)
                ev_idx += 1
            left_blk, right_blk = synth._synth.render_block()
            step = blk_end - cur
            out[cur:blk_end, 0] = left_blk[:step]
            out[cur:blk_end, 1] = right_blk[:step]
            cur = blk_end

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
        midi_note = self._piece_midi(piece, symbol)
        eff_vel = float(
            np.clip(velocity * (1.14 if symbol == "O" else (0.48 if symbol == "g" else 1.0)), 0.08, 1.0)
        )
        vel_bucket = int(round(eff_vel * 16.0))
        ck = (midi_note, vel_bucket, sr)
        cached = self._hit_cache.get(ck)
        if cached is not None:
            return cached

        dur_sec = (
            1.45
            if piece == "crash"
            else (1.0 if piece == "ride" else (0.60 if key_name == "hihat_open" else 0.42))
        )
        n_total = max(1, int(round(dur_sec * sr)))
        buf = np.zeros((n_total, 2), dtype=np.float32)
        vel_int = max(1, min(127, int(round((vel_bucket / 16.0) * 127.0))))
        n_hold = min(n_total, int(round(0.08 * sr)))

        with self._synth_lock:
            synth = self._get_reusable_synth(sr)
            synth._synth.all_sound_off()
            # Drain 1 block to flush any residual voice state before triggering the new hit
            synth._synth.render_block()
            synth._synth.note_on(0, midi_note, vel_int)
            cur = 0
            while cur < n_total:
                if cur <= n_hold < cur + _BLOCK_SIZE:
                    synth._synth.note_off(n_hold - cur, midi_note, 0)
                left_blk, right_blk = synth._synth.render_block()
                step = min(n_total - cur, len(left_blk))
                buf[cur : cur + step, 0] = left_blk[:step]
                buf[cur : cur + step, 1] = right_blk[:step]
                cur += step

        mag = np.max(np.abs(buf), axis=1)
        active = np.where(mag > 1e-3)[0]
        if active.size:
            end_idx = min(n_total, max(int(0.08 * sr), int(active[-1]) + int(0.02 * sr)))
            buf = buf[:end_idx]

        finished = _finish_note(buf, 0.96)
        if len(self._hit_cache) < 256:
            self._hit_cache[ck] = finished
        return finished


# --------------------------------------------------------------------------- Pack Scanning & Management

def _iter_sfz_files(pack_dir: Path) -> list[Path]:
    found: list[Path] = []
    for fp in pack_dir.rglob("*"):
        if not fp.is_file() or fp.suffix.lower() != ".sfz":
            continue
        rel_parts = fp.relative_to(pack_dir).parts
        if any(p.lower() in ("__macosx", ".git") or p.startswith("._") for p in rel_parts):
            continue
        found.append(fp)
    found.sort()
    return found


def _filter_entry_sfz_files(pack_dir: Path, all_sfz: list[Path]) -> list[Path]:
    """Exclude `#include`d fragments and files tucked inside helper/include directories."""
    included: set[Path] = set()
    for fp in all_sfz:
        try:
            txt = fp.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        for m in _INCLUDE_RE.finditer(txt):
            inc_rel = m.group(1).replace("\\", "/")
            for base in (fp.parent, pack_dir):
                cand = (base / inc_rel).resolve()
                if cand.is_file():
                    included.add(cand)

    candidates: list[Path] = []
    for fp in all_sfz:
        if fp.resolve() in included:
            continue
        rel_dirs = [p.lower() for p in fp.relative_to(pack_dir).parts[:-1]]
        if any(d in _NON_ENTRY_DIRS for d in rel_dirs):
            continue
        candidates.append(fp)

    # If root/shallow entry SFZs exist, ignore deeply nested helper files (depth >= 3)
    shallow = [fp for fp in candidates if len(fp.relative_to(pack_dir).parts) <= 2]
    if shallow:
        candidates = shallow

    # Fallback if a pack stores all playable SFZs in a single folder named e.g. Mappings/
    if not candidates:
        candidates = [fp for fp in all_sfz if fp.resolve() not in included]
    return candidates or all_sfz


def _dir_size_mb(pack_dir: Path) -> float:
    total = 0
    for fp in pack_dir.rglob("*"):
        if fp.is_file():
            try:
                total += fp.stat().st_size
            except OSError:
                continue
    return round(total / (1024.0 * 1024.0), 1)


def inspect_sfz_pack(pack_dir: Path) -> dict:
    # Fast path: pre-generated index manifest for large imported libraries (e.g. Essential WAV From Mars)
    index_path = pack_dir / ".decompost_sfz_index.json"
    if index_path.is_file():
        st = index_path.stat()
        idx_cache_key = (str(pack_dir.resolve()), (("index", int(st.st_mtime_ns), int(st.st_size)),))
        with _CACHE_LOCK:
            cached = _PACK_CACHE.get(idx_cache_key)
            if cached is not None:
                return cached
        try:
            import json

            raw = json.loads(index_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and raw.get("schema_version") == 1:
                resolved_map: dict[str, tuple[str, dict]] = {}
                raw_fm = raw.get("file_map") if isinstance(raw.get("file_map"), dict) else {}
                for item_id, entry in raw_fm.items():
                    if isinstance(entry, list) and len(entry) == 2:
                        rel_sfz = str(entry[0])
                        key_map = entry[1] if isinstance(entry[1], dict) else {}
                        resolved_map[str(item_id)] = (str((pack_dir / rel_sfz).resolve()), dict(key_map))
                presets_out = list(raw.get("presets") or [])
                drums_out = list(raw.get("drums") or [])
                info = {
                    "slug": str(raw.get("slug") or f"sfz-{_sf_slug(pack_dir.name)}"),
                    "name": str(raw.get("name") or _display_name(pack_dir.name)),
                    "filename": str(raw.get("filename") or pack_dir.name),
                    "format": "sfz",
                    "size_mb": float(raw.get("size_mb") or 0.0),
                    "preset_count": int(raw.get("preset_count", len(presets_out))),
                    "drum_count": int(raw.get("drum_count", len(drums_out))),
                    "presets": presets_out,
                    "drums": drums_out,
                    "_file_map": resolved_map,
                    "_dir": str(pack_dir),
                }
                with _CACHE_LOCK:
                    _PACK_CACHE[idx_cache_key] = info
                return info
        except Exception:
            pass

    all_sfz = _iter_sfz_files(pack_dir)
    if not all_sfz:
        # Skip expensive recursive disk-size walk for raw unimported WAV folders
        return {
            "slug": f"sfz-{_sf_slug(pack_dir.name)}",
            "name": _display_name(pack_dir.name),
            "filename": pack_dir.name,
            "format": "sfz",
            "size_mb": 0.0,
            "preset_count": 0,
            "drum_count": 0,
            "presets": [],
            "drums": [],
            "_file_map": {},
            "_dir": str(pack_dir),
        }

    sig_items: list[tuple[str, int, int]] = []
    for fp in all_sfz:
        st = fp.stat()
        sig_items.append((str(fp.relative_to(pack_dir)), int(st.st_mtime_ns), int(st.st_size)))
    cache_key = (str(pack_dir.resolve()), tuple(sig_items))

    with _CACHE_LOCK:
        cached = _PACK_CACHE.get(cache_key)
        if cached is not None:
            return cached

    entry_files = _filter_entry_sfz_files(pack_dir, all_sfz)
    pack_slug = f"sfz-{_sf_slug(pack_dir.name)}"
    pack_name = _display_name(pack_dir.name)
    presets_out: list[dict] = []
    drums_out: list[dict] = []
    file_map: dict[str, tuple[str, dict]] = {}
    used_slugs: set[str] = set()

    for idx, fp in enumerate(entry_files):
        try:
            synth = _create_sfz_synth(fp, sr=SR, block_size=_BLOCK_SIZE)
        except Exception:
            continue
        playable_keys = [k for k in range(128) if len(synth._synth.get_regions_for_note(k)) > 0]
        if not playable_keys:
            continue

        rel_no_ext = fp.relative_to(pack_dir).with_suffix("")
        base_pslug = _sf_slug(str(rel_no_ext))
        pslug = base_pslug
        dup = 2
        while pslug in used_slugs:
            pslug = f"{base_pslug}-{dup}"
            dup += 1
        used_slugs.add(pslug)

        preset_name = _display_name(fp.stem)
        sfz_text = _read_sfz_with_includes(fp)
        _, key_samples, drum_like = _parse_region_mappings(sfz_text)
        preset_low = preset_name.lower()
        has_melodic_kw = any(
            kw in preset_low
            for kw in ("pad", "wavetable", "piano", "guitar", "bass", "string", "violin", "cello", "organ", "rhodes", "lead", "synth", "flute", "horn", "brass", "choir", "keys", "pluck", "bell")
        )
        is_drum = (
            drum_like
            or any(kw in preset_low for kw in _DRUM_KEYWORDS)
            or (not has_melodic_kw and any(kw in pack_name.lower() for kw in _DRUM_KEYWORDS))
        )

        if is_drum:
            kit_id = f"sfzdrum__{pack_slug}__{pslug}"
            key_map = _build_drum_key_map(playable_keys, key_samples)
            meta = {
                "id": kit_id,
                "name": preset_name,
                "soundfont_slug": pack_slug,
                "soundfont_name": pack_name,
                "bank": 0,
                "program": idx % 128,
            }
            drums_out.append(meta)
            file_map[kit_id] = (str(fp), key_map)
        else:
            family, gm_group, def_oct = _infer_melodic_family(preset_name, pack_name)
            voice_id = f"sfz__{pack_slug}__{pslug}"
            meta = {
                "id": voice_id,
                "name": preset_name,
                "soundfont_slug": pack_slug,
                "soundfont_name": pack_name,
                "bank": 0,
                "program": idx % 128,
                "family": family,
                "gm_group": gm_group,
                "default_octave": def_oct,
                "accent_color": _FAMILY_ACCENT[family],
            }
            presets_out.append(meta)
            file_map[voice_id] = (str(fp), {})

    info = {
        "slug": pack_slug,
        "name": pack_name,
        "filename": pack_dir.name,
        "format": "sfz",
        "size_mb": _dir_size_mb(pack_dir),
        "preset_count": len(presets_out),
        "drum_count": len(drums_out),
        "presets": presets_out,
        "drums": drums_out,
        "_file_map": file_map,
        "_dir": str(pack_dir),
    }
    with _CACHE_LOCK:
        _PACK_CACHE[cache_key] = info
    return info


def _clear_cache_for_dir(pack_dir: Path) -> None:
    target = str(pack_dir.resolve())
    with _CACHE_LOCK:
        stale = [k for k in _PACK_CACHE if k[0] == target]
        for k in stale:
            del _PACK_CACHE[k]
        stale_kits = [k for k in _SFZ_DRUM_KIT_CACHE if k[0].startswith(target)]
        for k in stale_kits:
            del _SFZ_DRUM_KIT_CACHE[k]


def _iter_sfz_pack_dirs() -> list[Path]:
    sfz_root = get_sfz_dir()
    if not sfz_root.is_dir():
        return []
    return [
        d for d in sorted(sfz_root.iterdir())
        if d.is_dir() and not d.name.startswith(".")
    ]


def list_sfz_packs_payload() -> list[dict]:
    out: list[dict] = []
    for pack_dir in _iter_sfz_pack_dirs():
        try:
            info = inspect_sfz_pack(pack_dir)
            if info["preset_count"] == 0 and info["drum_count"] == 0:
                continue
            out.append({k: v for k, v in info.items() if not k.startswith("_")})
        except Exception:
            continue
    return out


def _parse_sfz_id(voice_id: str, prefix: str) -> str:
    parts = voice_id.split("__")
    if len(parts) != 3 or parts[0] != prefix:
        raise KeyError(f"Invalid SFZ voice ID '{voice_id}'")
    return parts[1]


def get_sfz_instrument(voice_id: str) -> SfzInstrumentVoice:
    pack_slug = _parse_sfz_id(voice_id, "sfz")
    for pack_dir in _iter_sfz_pack_dirs():
        if f"sfz-{_sf_slug(pack_dir.name)}" != pack_slug:
            continue
        info = inspect_sfz_pack(pack_dir)
        entry = info["_file_map"].get(voice_id)
        if not entry:
            continue
        meta = next((p for p in info["presets"] if p["id"] == voice_id), None)
        if meta:
            return SfzInstrumentVoice(Path(entry[0]), meta)
    raise KeyError(f"SFZ instrument '{voice_id}' not found")


def _get_or_create_sfz_drum_kit(sfz_path: Path, meta: dict, key_map: dict[str, int]) -> SfzDrumKit:
    st = sfz_path.stat()
    ck = (str(sfz_path.resolve()), int(st.st_mtime_ns), int(st.st_size))
    with _CACHE_LOCK:
        cached = _SFZ_DRUM_KIT_CACHE.get(ck)
        if cached is not None:
            return cached
    kit = SfzDrumKit(sfz_path, meta, key_map)
    with _CACHE_LOCK:
        if len(_SFZ_DRUM_KIT_CACHE) < 32:
            _SFZ_DRUM_KIT_CACHE[ck] = kit
    return kit


def list_sfz_drum_kits() -> list[SfzDrumKit]:
    kits: list[SfzDrumKit] = []
    for pack_dir in _iter_sfz_pack_dirs():
        try:
            info = inspect_sfz_pack(pack_dir)
            for d in info["drums"]:
                entry = info["_file_map"].get(d["id"])
                if entry:
                    kits.append(_get_or_create_sfz_drum_kit(Path(entry[0]), d, entry[1]))
        except Exception:
            continue
    return kits


def get_sfz_drum_kit(kit_id: str) -> SfzDrumKit:
    pack_slug = _parse_sfz_id(kit_id, "sfzdrum")
    for pack_dir in _iter_sfz_pack_dirs():
        if f"sfz-{_sf_slug(pack_dir.name)}" != pack_slug:
            continue
        info = inspect_sfz_pack(pack_dir)
        entry = info["_file_map"].get(kit_id)
        if not entry:
            continue
        meta = next((d for d in info["drums"] if d["id"] == kit_id), None)
        if meta:
            return _get_or_create_sfz_drum_kit(Path(entry[0]), meta, entry[1])
    raise KeyError(f"SFZ drum kit '{kit_id}' not found")


def save_uploaded_sfz_zip(filename: str, content: bytes) -> dict:
    raw_name = Path(filename or "pack.zip").name
    if Path(raw_name).suffix.lower() != ".zip":
        raise ValueError("Please upload a .zip archive containing an SFZ instrument/kit.")
    if not content:
        raise ValueError("Uploaded ZIP file is empty.")
    if len(content) > MAX_SFZ_ZIP_BYTES:
        raise ValueError("SFZ ZIP archive exceeds the 512 MB limit.")

    safe_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(raw_name).stem).strip("._-") or "sfz_pack"
    if safe_stem.lower().endswith(".sfz"):
        safe_stem = safe_stem[:-4].strip("._-") or "sfz_pack"

    sfz_root = get_sfz_dir()
    sfz_root.mkdir(parents=True, exist_ok=True)
    tmp_dir = sfz_root / f".tmp_{safe_stem}"
    dest_dir = sfz_root / safe_stem
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    try:
        with zipfile.ZipFile(io.BytesIO(content)) as zf:
            members: list[tuple[zipfile.ZipInfo, tuple[str, ...]]] = []
            total_uncompressed = 0
            for zi in zf.infolist():
                if zi.is_dir():
                    continue
                norm = zi.filename.replace("\\", "/")
                if norm.startswith("/") or re.match(r"^[A-Za-z]:", norm):
                    raise ValueError("ZIP archive contains an unsafe absolute path.")
                parts = tuple(p for p in norm.split("/") if p and p != ".")
                if not parts:
                    continue
                if any(p == ".." for p in parts):
                    raise ValueError("ZIP archive contains an unsafe parent path.")
                if any(p.lower() == "__macosx" or p.startswith("._") for p in parts):
                    continue
                total_uncompressed += int(zi.file_size)
                if total_uncompressed > _MAX_SFZ_EXPAND_BYTES:
                    raise ValueError("Expanded SFZ ZIP exceeds the 1.5 GB safety limit.")
                members.append((zi, parts))

            if not members:
                raise ValueError("ZIP archive is empty.")

            # Unwrap single top-level wrapper folder so packs aren't double-nested
            top_dirs = {parts[0] for _, parts in members if len(parts) > 1}
            has_root_file = any(len(parts) == 1 for _, parts in members)
            strip_prefix = (not has_root_file) and len(top_dirs) == 1

            tmp_resolved = tmp_dir.resolve()
            for zi, parts in members:
                rel_parts = parts[1:] if strip_prefix else parts
                if not rel_parts:
                    continue
                out_path = (tmp_dir / Path(*rel_parts)).resolve()
                if not str(out_path).startswith(str(tmp_resolved)):
                    raise ValueError("ZIP archive entry escapes extraction folder.")
                out_path.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(zi, "r") as src, out_path.open("wb") as dst:
                    shutil.copyfileobj(src, dst)

        info = inspect_sfz_pack(tmp_dir)
        if info["preset_count"] == 0 and info["drum_count"] == 0:
            raise ValueError("ZIP archive contains no valid playable .sfz files.")

        _clear_cache_for_dir(tmp_dir)
        if dest_dir.exists():
            _clear_cache_for_dir(dest_dir)
            shutil.rmtree(dest_dir)
        tmp_dir.replace(dest_dir)
    except Exception as exc:
        _clear_cache_for_dir(tmp_dir)
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)
        if isinstance(exc, ValueError):
            raise
        raise ValueError(f"Invalid SFZ ZIP archive: {exc}") from exc

    final_info = inspect_sfz_pack(dest_dir)
    return {k: v for k, v in final_info.items() if not k.startswith("_")}


def delete_sfz_pack(slug: str) -> bool:
    deleted = False
    for pack_dir in _iter_sfz_pack_dirs():
        if f"sfz-{_sf_slug(pack_dir.name)}" == slug:
            _clear_cache_for_dir(pack_dir)
            shutil.rmtree(pack_dir)
            deleted = True
    return deleted
