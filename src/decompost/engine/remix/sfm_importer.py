"""In-place detector and SFZ generator for Samples From Mars 'Essential WAV From Mars' packs.

Supports both 16-bit and 24-bit folders extracted directly into `soundfonts/sfz/`.
Generates lightweight GM-mapped drum kit `.sfz` files (`sfz_drums/`) and multi-sampled synth
`.sfz` files (`sfz_synths/`) that reference the existing WAV files in-place without duplicating
audio data, plus a `.decompost_sfz_index.json` manifest for instant startup loading.
"""
from __future__ import annotations

import json
import os
import re
import shutil
from collections import defaultdict
from pathlib import Path

import soundfile as sf

from .drum_kits import DEFAULT_GM_MIDI_MAP
from .sfz import (
    _FAMILY_ACCENT,
    _clear_cache_for_dir,
    _create_sfz_synth,
    _parse_midi_or_note,
    get_sfz_dir,
)
from .soundfont import _display_name, _sf_slug

SFZ_INDEX_FILENAME = ".decompost_sfz_index.json"
SFZ_INDEX_SCHEMA_VERSION = 1
SFZ_DRUMS_SUBDIR = "sfz_drums"
SFZ_SYNTHS_SUBDIR = "sfz_synths"

_MAX_VARIATIONS_PER_PIECE = 4

# Drum piece matchers (case-insensitive, word-boundary safe)
_DRUM_BUCKET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("hihat_open", re.compile(r"\b(oh|open\s*hat|open\s*hh)\b", re.IGNORECASE)),
    ("hihat", re.compile(r"\b(ch|closed\s*hat|closed\s*hh|hi\s*hat|hihat|hh)\b", re.IGNORECASE)),
    ("kick", re.compile(r"(?:\b(?:bd|kick|bass\s*drum|kik)\b|^bass(?:[\s_-]|$))", re.IGNORECASE)),
    ("snare", re.compile(r"\b(sd|snare|snr)\b", re.IGNORECASE)),
    ("clap", re.compile(r"\b(clap|clp)\b", re.IGNORECASE)),
    ("rim", re.compile(r"\b(rim|rimshot|sidestick|stick|cross\s*stick)\b", re.IGNORECASE)),
    (
        "tom_high",
        re.compile(
            r"\b(tom\s*hi|hi\s*tom|high\s*tom|tom\s*high|tom\s*mid|mid\s*tom|tom\s*1|tom\s*2|th|tm|bongo\s*hi|conga\s*hi|timbale\s*hi|agogo\s*hi)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "tom_floor",
        re.compile(
            r"\b(tom\s*lo|lo\s*tom|low\s*tom|tom\s*low|floor\s*tom|tom\s*3|tom\s*4|tl|ft|bongo\s*lo|conga\s*lo|timbale\s*lo|agogo\s*lo)\b",
            re.IGNORECASE,
        ),
    ),
    ("tom_generic", re.compile(r"\b(tom|conga|bongo|timbale)\b", re.IGNORECASE)),
    ("crash", re.compile(r"\b(crash|china|splash|cym|cymbal)\b", re.IGNORECASE)),
    ("ride", re.compile(r"\b(ride|bell|cowbell|tamb|tambourine)\b", re.IGNORECASE)),
    (
        "perc_misc",
        re.compile(
            r"\b(shaker|cabasa|maracas|claves|clave|woodblock|agogo|block|triangle|perc|zap|blip)\b",
            re.IGNORECASE,
        ),
    ),
)
_OPEN_EXCLUDE_RE = re.compile(r"\b(oh|open)\b", re.IGNORECASE)

_SYNTH_SKIP_TOKENS = (
    "loops",
    "chords",
    "textures",
    "fx",
    "tape fragments",
    "trumpet fragments",
    "modular creations",
    "vinyl synths",
)

_SYNTH_NOTE_RE = re.compile(
    r"^(?P<prefix>.*?)[\s_-]+(?P<note>[A-Ga-g][#b]?-?[0-8])(?:[\s_-]+(?P<take>\d{1,4})|\s*\((?P<take2>\d+)\))?$"
)
_TRAILING_INDEX_RE = re.compile(r"\s+\d{1,2}$")
_LEADING_NUM_RE = re.compile(r"^\d+\.\s*")
_TRAILING_FM_RE = re.compile(r"\s+from\s+mars(?:\s*-\s*(?:legacy|\d+\s*bit))?$", re.IGNORECASE)


def _is_hidden_or_junk(name: str) -> bool:
    low = name.lower()
    return name.startswith(".") or name.startswith("._") or low in ("__macosx", "icon\r", "icon_")


def _resolve_sfm_content_root(pack_dir: Path) -> Path | None:
    """Return the root folder containing `Drums/02. Kits` or `Synths` (handles 1-level nesting)."""
    if not pack_dir.is_dir():
        return None
    if (pack_dir / "Drums" / "02. Kits").is_dir() or (pack_dir / "Synths").is_dir():
        return pack_dir
    children = [d for d in pack_dir.iterdir() if d.is_dir() and not _is_hidden_or_junk(d.name)]
    if len(children) == 1:
        child = children[0]
        if (child / "Drums" / "02. Kits").is_dir() or (child / "Synths").is_dir():
            return child
    return None


def _detect_bit_depth(content_root: Path, folder_name: str) -> str:
    low = folder_name.lower()
    if "16bit" in low or "16-bit" in low:
        return "16-bit"
    if "24bit" in low or "24-bit" in low:
        return "24-bit"
    for fp in content_root.rglob("*.wav"):
        if _is_hidden_or_junk(fp.name):
            continue
        try:
            info = sf.info(str(fp))
            return "16-bit" if "16" in str(info.subtype) else "24-bit"
        except Exception:
            break
    return "16-bit"


def _clean_machine_name(raw: str) -> str:
    s = _LEADING_NUM_RE.sub("", raw.strip())
    s = _TRAILING_FM_RE.sub("", s).strip()
    return s or raw.strip()


def _clean_label_part(raw: str) -> str:
    return _LEADING_NUM_RE.sub("", raw.strip()).strip() or raw.strip()


def _list_wavs(folder: Path) -> list[Path]:
    wavs: list[Path] = []
    try:
        for entry in sorted(folder.iterdir()):
            if entry.is_file() and entry.suffix.lower() == ".wav" and not _is_hidden_or_junk(entry.name):
                wavs.append(entry)
    except OSError:
        return []
    return wavs


def _iter_leaf_wav_dirs(base_dir: Path) -> list[Path]:
    """Return sorted directories under `base_dir` that directly contain at least one `.wav` file."""
    if not base_dir.is_dir():
        return []
    seen: set[Path] = set()
    for root, dirs, files in os.walk(base_dir):
        dirs[:] = sorted(d for d in dirs if not _is_hidden_or_junk(d))
        if any(f.lower().endswith(".wav") and not _is_hidden_or_junk(f) for f in files):
            seen.add(Path(root))
    return sorted(seen)


def _classify_drum_wavs(wavs: list[Path]) -> tuple[dict[str, list[Path]], bool]:
    """Bucket a kit folder's WAV files into canonical drum pieces and classify core vs percussion."""
    buckets: dict[str, list[Path]] = defaultdict(list)
    for fp in wavs:
        stem = fp.stem
        matched = False
        for bucket, pat in _DRUM_BUCKET_PATTERNS:
            if bucket == "hihat" and _OPEN_EXCLUDE_RE.search(stem):
                continue
            if pat.search(stem):
                buckets[bucket].append(fp)
                matched = True
                break
        if not matched:
            buckets["perc_misc"].append(fp)

    is_core = bool(buckets["kick"]) and bool(buckets["snare"] or buckets["clap"] or buckets["rim"])
    return buckets, is_core


def _first_distinct(candidates: list[Path], avoid: set[Path]) -> list[Path]:
    distinct = [p for p in candidates if p not in avoid]
    return distinct if distinct else candidates


def _resolve_drum_mapping(buckets: dict[str, list[Path]], all_wavs: list[Path]) -> dict[str, list[Path]]:
    """Produce a complete 8-piece GM mapping (+ optional rim/clap) using deterministic fallbacks."""
    chosen: dict[str, list[Path]] = {}
    used: set[Path] = set()

    def _assign(piece: str, *sources: str, prefer_distinct: bool = False, cap: int = _MAX_VARIATIONS_PER_PIECE) -> None:
        pool: list[Path] = []
        for src in sources:
            if buckets.get(src):
                pool = buckets[src]
                break
        if not pool:
            return
        if prefer_distinct:
            pool = _first_distinct(pool, used)
        picked = pool[:cap]
        chosen[piece] = picked
        used.update(picked)

    # Primary hits
    _assign("kick", "kick", "tom_floor", "tom_generic", "perc_misc")
    _assign("snare", "snare", "clap", "rim", "perc_misc", prefer_distinct=True)
    _assign("hihat", "hihat", "perc_misc", "rim", "ride", prefer_distinct=True)
    _assign("hihat_open", "hihat_open", "crash", "ride", "hihat", prefer_distinct=True)
    _assign("tom_high", "tom_high", "tom_generic", "perc_misc", "snare", prefer_distinct=True)
    _assign("tom_floor", "tom_floor", "tom_generic", "kick", "tom_high", prefer_distinct=True)
    _assign("crash", "crash", "ride", "hihat_open", "perc_misc", prefer_distinct=True)
    _assign("ride", "ride", "hihat", "crash", "perc_misc", prefer_distinct=True)

    # Guarantee every canonical piece has at least 1 real WAV file
    fallback_wav = all_wavs[0]
    for piece in ("kick", "snare", "tom_floor", "hihat", "hihat_open", "tom_high", "crash", "ride"):
        if not chosen.get(piece):
            chosen[piece] = [fallback_wav]

    # Bonus GM keys when distinct samples exist
    if buckets.get("rim"):
        rim_distinct = [p for p in buckets["rim"] if p not in used]
        if rim_distinct:
            chosen["rim"] = rim_distinct[:_MAX_VARIATIONS_PER_PIECE]
            used.update(chosen["rim"])
    if buckets.get("clap"):
        clap_distinct = [p for p in buckets["clap"] if p not in used]
        if clap_distinct:
            chosen["clap"] = clap_distinct[:_MAX_VARIATIONS_PER_PIECE]
            used.update(chosen["clap"])

    return chosen


def _write_drum_sfz(sfz_path: Path, mapping: dict[str, list[Path]]) -> dict[str, int]:
    """Write a GM-mapped one-shot drum SFZ with hi-hat choke group and return its key_map."""
    piece_midi: dict[str, int] = dict(DEFAULT_GM_MIDI_MAP)
    extra_midi = {"rim": 37, "clap": 39}

    lines: list[str] = [
        "<global>",
        "loop_mode=one_shot",
        "ampeg_release=0.06",
        "",
    ]

    for piece in ("kick", "snare", "rim", "clap", "tom_floor", "hihat", "hihat_open", "tom_high", "crash", "ride"):
        samples = mapping.get(piece)
        if not samples:
            continue
        midi_key = piece_midi.get(piece, extra_midi.get(piece, 38))
        is_hat = piece in ("hihat", "hihat_open")
        n_seq = len(samples)
        for idx, wav_path in enumerate(samples, start=1):
            rel = os.path.relpath(wav_path, sfz_path.parent).replace("\\", "/")
            hdr_parts = [f"key={midi_key}"]
            if is_hat:
                hdr_parts.extend(["group=1", "off_by=1", "off_mode=fast"])
            if n_seq > 1:
                hdr_parts.extend([f"seq_length={n_seq}", f"seq_position={idx}"])
            lines.append("<region>")
            lines.append(" ".join(hdr_parts))
            # Keep sample= on its own line so spaces/apostrophes in SFM filenames always parse cleanly
            lines.append(f"sample={rel}")
            lines.append("")

    sfz_path.parent.mkdir(parents=True, exist_ok=True)
    sfz_path.write_text("\n".join(lines), encoding="utf-8")
    return dict(DEFAULT_GM_MIDI_MAP)


def _should_skip_synth_dir(rel_parts: tuple[str, ...]) -> bool:
    for part in rel_parts:
        low = part.lower()
        if any(tok in low for tok in _SYNTH_SKIP_TOKENS):
            return True
    return False


def _extract_synth_groups(synths_root: Path, leaf_dir: Path) -> list[tuple[str, str, dict[int, list[Path]]]]:
    """Return list of `(display_name, machine_clean, {midi_pitch: [wav_paths]})` for a synth dir."""
    rel = leaf_dir.relative_to(synths_root)
    if _should_skip_synth_dir(rel.parts):
        return []

    wavs = _list_wavs(leaf_dir)
    if not wavs:
        return []

    machine_raw = rel.parts[0] if len(rel.parts) >= 2 else rel.parts[0]
    machine_clean = _clean_machine_name(machine_raw)
    folder_clean = _clean_label_part(leaf_dir.name) if len(rel.parts) >= 2 else ""

    groups: dict[str, dict[int, list[Path]]] = defaultdict(lambda: defaultdict(list))
    group_labels: dict[str, str] = {}
    matched_count = 0

    for fp in wavs:
        m = _SYNTH_NOTE_RE.match(fp.stem.strip())
        if not m:
            continue
        midi = _parse_midi_or_note(m.group("note"))
        if midi is None:
            continue
        prefix = m.group("prefix").strip(" _-")
        patch_stem = _TRAILING_INDEX_RE.sub("", prefix).strip(" _-") or folder_clean or machine_clean
        gkey = patch_stem.lower()
        groups[gkey][midi].append(fp)
        group_labels.setdefault(gkey, patch_stem)
        matched_count += 1

    if matched_count == 0:
        return []

    out: list[tuple[str, str, dict[int, list[Path]]]] = []
    if len(groups) == 1:
        if matched_count < max(1, int(len(wavs) * 0.7)):
            return []
        only_key = next(iter(groups))
        pitch_map = dict(groups[only_key])
        if len(pitch_map) < 1:
            return []
        disp = f"{machine_clean} — {folder_clean}" if folder_clean else machine_clean
        out.append((disp, machine_clean, pitch_map))
    else:
        for gkey, pitch_map in sorted(groups.items()):
            if len(pitch_map) < 2:
                continue
            sub_label = group_labels[gkey]
            # Strip redundant trailing machine name from subpatch label if present
            if machine_clean and sub_label.lower().endswith(machine_clean.lower()):
                trimmed = sub_label[: -len(machine_clean)].strip(" _-")
                if trimmed:
                    sub_label = trimmed
            disp = f"{machine_clean} — {sub_label}" if sub_label.lower() != machine_clean.lower() else machine_clean
            out.append((disp, machine_clean, dict(pitch_map)))

    return out


def _classify_synth_family(patch_name: str, machine_clean: str) -> tuple[str, str, int]:
    """Return `(family, gm_group, default_octave)` for an Essential WAV synth patch."""
    low = f"{patch_name} {machine_clean}".lower()
    if any(k in low for k in ("bass", "sub", "acid", "303", "reese", "moog")):
        return "bass", "bass", 2
    if any(k in low for k in ("guitar", "pluck", "harp", "banjo", "koto", "sitar", "clav", "strat", "nylon")):
        return "guitar", "guitar", 3
    if "organ" in low:
        return "leads", "organ", 4
    if any(k in low for k in ("piano", "rhodes", "e piano", "ep ", "wurli", "keys", "bell", "mallet", "marimba", "vibe", "dx100", "fm ")):
        return "keys", "piano", 4
    if any(k in low for k in ("pad", "string", "choir", "voice", "vocal", "vp330", "omni", "ensemble", "swell", "ambient", "warm", "poly", "chord")):
        return "pads", "strings", 3
    if any(k in low for k in ("brass", "horn", "trumpet", "flute", "sax")):
        return "leads", "brass_winds", 4
    return "leads", "synth", 4


def _write_synth_sfz(sfz_path: Path, pitch_map: dict[int, list[Path]], family: str) -> None:
    """Write a multi-sampled melodic SFZ with midpoint key ranges spanning 0..127."""
    if family == "pads":
        atk, rel = "0.05", "0.55"
    elif family == "bass":
        atk, rel = "0.004", "0.20"
    else:
        atk, rel = "0.004", "0.35"

    lines: list[str] = [
        "<global>",
        f"ampeg_attack={atk}",
        f"ampeg_release={rel}",
        "",
    ]

    pitches = sorted(pitch_map.keys())
    for i, root in enumerate(pitches):
        lokey = 0 if i == 0 else ((pitches[i - 1] + root) // 2) + 1
        hikey = 127 if i == len(pitches) - 1 else (root + pitches[i + 1]) // 2
        if lokey > hikey:
            lokey = hikey = root
        samples = sorted(pitch_map[root])[:_MAX_VARIATIONS_PER_PIECE]
        n_seq = len(samples)
        for s_idx, wav_path in enumerate(samples, start=1):
            rel_wav = os.path.relpath(wav_path, sfz_path.parent).replace("\\", "/")
            hdr_parts = [f"lokey={lokey}", f"hikey={hikey}", f"pitch_keycenter={root}"]
            if n_seq > 1:
                hdr_parts.extend([f"seq_length={n_seq}", f"seq_position={s_idx}"])
            lines.append("<region>")
            lines.append(" ".join(hdr_parts))
            # Keep sample= on its own line so spaces/apostrophes in SFM filenames always parse cleanly
            lines.append(f"sample={rel_wav}")
            lines.append("")

    sfz_path.parent.mkdir(parents=True, exist_ok=True)
    sfz_path.write_text("\n".join(lines), encoding="utf-8")


def _quick_dir_size_mb(pack_dir: Path) -> float:
    total = 0
    for root, dirs, files in os.walk(pack_dir):
        dirs[:] = [d for d in dirs if not _is_hidden_or_junk(d)]
        for fn in files:
            try:
                total += os.path.getsize(os.path.join(root, fn))
            except OSError:
                continue
    return round(total / (1024.0 * 1024.0), 1)


def _has_root_sfz_files(pack_dir: Path) -> bool:
    try:
        return any(
            entry.is_file() and entry.suffix.lower() == ".sfz" and not _is_hidden_or_junk(entry.name)
            for entry in pack_dir.iterdir()
        )
    except OSError:
        return False


def _scan_pack_counts(content_root: Path) -> dict[str, int]:
    core_drums = 0
    perc_drums = 0
    drum_machines: set[str] = set()
    kits_root = content_root / "Drums" / "02. Kits"
    for leaf in _iter_leaf_wav_dirs(kits_root):
        wavs = _list_wavs(leaf)
        if not wavs:
            continue
        rel = leaf.relative_to(kits_root)
        if len(rel.parts) >= 2:
            drum_machines.add(_clean_machine_name(rel.parts[0]))
        _, is_core = _classify_drum_wavs(wavs)
        if is_core:
            core_drums += 1
        else:
            perc_drums += 1

    synth_patches = 0
    synth_machines: set[str] = set()
    synths_root = content_root / "Synths"
    for leaf in _iter_leaf_wav_dirs(synths_root):
        extracted = _extract_synth_groups(synths_root, leaf)
        if not extracted:
            continue
        synth_patches += len(extracted)
        for _, machine_clean, _ in extracted:
            synth_machines.add(machine_clean)

    return {
        "core_drum_kits_count": core_drums,
        "percussion_kits_count": perc_drums,
        "synth_patches_count": synth_patches,
        "drum_machines_count": len(drum_machines),
        "synth_machines_count": len(synth_machines),
    }


def scan_pending_sfm_packs() -> list[dict]:
    """Scan `soundfonts/sfz/` for unpacked, un-imported Essential WAV From Mars folders."""
    sfz_root = get_sfz_dir()
    if not sfz_root.is_dir():
        return []

    pending: list[dict] = []
    for entry in sorted(sfz_root.iterdir()):
        if not entry.is_dir() or _is_hidden_or_junk(entry.name):
            continue
        if (entry / SFZ_INDEX_FILENAME).is_file():
            continue
        if _has_root_sfz_files(entry):
            continue
        content_root = _resolve_sfm_content_root(entry)
        if content_root is None:
            continue

        counts = _scan_pack_counts(content_root)
        if (
            counts["core_drum_kits_count"] == 0
            and counts["percussion_kits_count"] == 0
            and counts["synth_patches_count"] == 0
        ):
            continue

        pending.append(
            {
                "folder_name": entry.name,
                "display_name": _display_name(entry.name),
                "bit_depth": _detect_bit_depth(content_root, entry.name),
                **counts,
            }
        )
    return pending


def _unique_slug(base_slug: str, used: set[str]) -> str:
    slug = base_slug
    dup = 2
    while slug in used:
        slug = f"{base_slug}-{dup}"
        dup += 1
    used.add(slug)
    return slug


def _validate_folder_name(folder_name: str) -> Path:
    name = (folder_name or "").strip()
    if not name or "/" in name or "\\" in name or ".." in name or name.startswith("."):
        raise ValueError("Invalid SFZ pack folder name.")
    sfz_root = get_sfz_dir().resolve()
    pack_dir = (sfz_root / name).resolve()
    if pack_dir.parent != sfz_root or not pack_dir.is_dir():
        raise FileNotFoundError(f"SFZ folder '{name}' not found inside soundfonts/sfz/.")
    return pack_dir


def import_sfm_pack(
    folder_name: str,
    *,
    include_drums: bool = True,
    include_percussion: bool = False,
    include_synths: bool = True,
) -> dict:
    """Generate in-place SFZ drum/synth libraries and index JSON for an Essential WAV folder."""
    if not (include_drums or include_percussion or include_synths):
        raise ValueError("Select at least one category (drums, percussion, or synths) to import.")

    pack_dir = _validate_folder_name(folder_name)
    content_root = _resolve_sfm_content_root(pack_dir)
    if content_root is None:
        raise ValueError(
            f"Folder '{pack_dir.name}' does not look like an Essential WAV From Mars library "
            "(missing Drums/02. Kits or Synths)."
        )

    drums_out_dir = pack_dir / SFZ_DRUMS_SUBDIR
    synths_out_dir = pack_dir / SFZ_SYNTHS_SUBDIR
    for sub in (drums_out_dir, synths_out_dir):
        if sub.exists():
            shutil.rmtree(sub)

    pack_slug = f"sfz-{_sf_slug(pack_dir.name)}"
    pack_name = _display_name(pack_dir.name)

    drums_meta: list[dict] = []
    presets_meta: list[dict] = []
    file_map: dict[str, list] = {}
    used_drum_slugs: set[str] = set()
    used_synth_slugs: set[str] = set()
    first_drum_sfz: Path | None = None
    first_synth_sfz: Path | None = None

    # 1. Drum kits & specialty percussion kits
    if include_drums or include_percussion:
        kits_root = content_root / "Drums" / "02. Kits"
        for leaf in _iter_leaf_wav_dirs(kits_root):
            wavs = _list_wavs(leaf)
            if not wavs:
                continue
            buckets, is_core = _classify_drum_wavs(wavs)
            if is_core and not include_drums:
                continue
            if not is_core and not include_percussion:
                continue

            rel = leaf.relative_to(kits_root)
            if len(rel.parts) >= 2:
                machine_clean = _clean_machine_name(rel.parts[0])
                kit_clean = _clean_label_part(" / ".join(_clean_label_part(p) for p in rel.parts[1:]))
                display = f"{machine_clean} — {kit_clean}"
            else:
                display = _clean_label_part(leaf.name)

            pslug = _unique_slug(_sf_slug(display), used_drum_slugs)
            sfz_path = drums_out_dir / f"{pslug}.sfz"
            mapping = _resolve_drum_mapping(buckets, wavs)
            key_map = _write_drum_sfz(sfz_path, mapping)
            if first_drum_sfz is None:
                first_drum_sfz = sfz_path

            kit_id = f"sfzdrum__{pack_slug}__{pslug}"
            drums_meta.append(
                {
                    "id": kit_id,
                    "name": display,
                    "soundfont_slug": pack_slug,
                    "soundfont_name": pack_name,
                    "bank": 0,
                    "program": len(drums_meta) % 128,
                }
            )
            rel_sfz = sfz_path.relative_to(pack_dir).as_posix()
            file_map[kit_id] = [rel_sfz, key_map]

    # 2. Multi-sampled synth instruments
    if include_synths:
        synths_root = content_root / "Synths"
        for leaf in _iter_leaf_wav_dirs(synths_root):
            for display, machine_clean, pitch_map in _extract_synth_groups(synths_root, leaf):
                pslug = _unique_slug(_sf_slug(display), used_synth_slugs)
                family, gm_group, def_oct = _classify_synth_family(display, machine_clean)
                sfz_path = synths_out_dir / f"{pslug}.sfz"
                _write_synth_sfz(sfz_path, pitch_map, family)
                if first_synth_sfz is None:
                    first_synth_sfz = sfz_path

                voice_id = f"sfz__{pack_slug}__{pslug}"
                presets_meta.append(
                    {
                        "id": voice_id,
                        "name": display,
                        "soundfont_slug": pack_slug,
                        "soundfont_name": pack_name,
                        "bank": 0,
                        "program": len(presets_meta) % 128,
                        "family": family,
                        "gm_group": gm_group,
                        "default_octave": def_oct,
                        "accent_color": _FAMILY_ACCENT[family],  # type: ignore[index]
                    }
                )
                rel_sfz = sfz_path.relative_to(pack_dir).as_posix()
                file_map[voice_id] = [rel_sfz, {}]

    if not drums_meta and not presets_meta:
        raise ValueError("No playable drum kits or synth patches were found for the selected options.")

    # Sanity-validate 1 drum SFZ and 1 synth SFZ through pysfizz so broken relative paths fail loudly
    if first_drum_sfz is not None:
        _create_sfz_synth(first_drum_sfz)
    if first_synth_sfz is not None:
        _create_sfz_synth(first_synth_sfz)

    drums_meta.sort(key=lambda item: item["name"].lower())
    presets_meta.sort(key=lambda item: item["name"].lower())

    index_payload = {
        "schema_version": SFZ_INDEX_SCHEMA_VERSION,
        "slug": pack_slug,
        "name": pack_name,
        "filename": pack_dir.name,
        "format": "sfz",
        "size_mb": _quick_dir_size_mb(pack_dir),
        "preset_count": len(presets_meta),
        "drum_count": len(drums_meta),
        "presets": presets_meta,
        "drums": drums_meta,
        "file_map": file_map,
    }

    index_path = pack_dir / SFZ_INDEX_FILENAME
    tmp_index = pack_dir / f"{SFZ_INDEX_FILENAME}.tmp"
    tmp_index.write_text(json.dumps(index_payload, indent=2), encoding="utf-8")
    tmp_index.replace(index_path)

    _clear_cache_for_dir(pack_dir)
    from .sfz import inspect_sfz_pack

    final_info = inspect_sfz_pack(pack_dir)
    return {k: v for k, v in final_info.items() if not k.startswith("_")}
