"""Quick pre-split stem content analyzer and targeted bleed extractor (drums, sub-bass, high synth)."""
from __future__ import annotations

import librosa
import numpy as np

from ..config import SR, STEM_META
from ..models.project import BleedExtractPatch
from .tagger import format_detected_instruments, tag_stem_instruments

N_FFT = 2048
HOP = 512


def _conf_label(score: float) -> str:
    if score >= 0.45:
        return "strong"
    if score >= 0.18:
        return "moderate"
    return "faint"


def _rms_db(x: np.ndarray) -> float:
    if x.size == 0:
        return -120.0
    rms = float(np.sqrt(np.mean(np.square(x), dtype=np.float64)))
    return max(-120.0, 20.0 * float(np.log10(max(rms, 1e-12))))


def _fmt_time(sec: float) -> str:
    s = max(0, int(round(sec)))
    return f"{s // 60}:{s % 60:02d}"


def analyze_stem_contents(
    stem_audio: np.ndarray,
    stem_id: str,
    active_stem_ids: list[str],
    can_subsplit: bool = False,
    residual_audio: np.ndarray | None = None,
    stem_label: str | None = None,
    stem_color: str | None = None,
) -> dict:
    """Acoustic + OpenMIC-2008 PaSST inspection of a stem's contents, model recommendations & diagnostics."""
    mono = stem_audio.mean(axis=0) if stem_audio.ndim > 1 else stem_audio
    # Sample 6 evenly spaced 10-second windows across the full track so intros/outros aren't missed
    max_len = SR * 60
    if len(mono) > max_len:
        n_slices = 6
        slice_len = SR * 10
        max_start = len(mono) - slice_len
        starts = [int(round(i * max_start / (n_slices - 1))) for i in range(n_slices)]
        seg_mono = np.concatenate([mono[s:s + slice_len] for s in starts])
        if stem_audio.ndim > 1:
            seg_stereo = np.concatenate([stem_audio[:, s:s + slice_len] for s in starts], axis=1)
        else:
            seg_stereo = np.stack([seg_mono, seg_mono])
    else:
        seg_mono = mono
        seg_stereo = stem_audio if stem_audio.ndim > 1 else np.stack([seg_mono, seg_mono])

    S = librosa.stft(seg_mono, n_fft=N_FFT, hop_length=HOP)
    mag = np.abs(S)
    pow_spec = mag ** 2
    total_pow = float(np.sum(pow_spec)) + 1e-12
    freqs = librosa.fft_frequencies(sr=SR, n_fft=N_FFT)

    def band_share(flo: float, fhi: float) -> float:
        m = (freqs >= flo) & (freqs < fhi)
        return float(np.sum(pow_spec[m])) / total_pow

    sub_share = band_share(25.0, 130.0)
    low_mid_share = band_share(130.0, 420.0)
    mid_share = band_share(420.0, 2400.0)
    high_share = band_share(2400.0, 12000.0)

    # Fast HPSS for transient/percussive vs sustained harmonic balance
    H, P = librosa.decompose.hpss(mag, kernel_size=(21, 17), power=2.0, margin=1.0)
    h_pow = float(np.sum(H ** 2))
    p_pow = float(np.sum(P ** 2))
    perc_ratio = p_pow / (h_pow + p_pow + 1e-12)
    sustain_ratio = h_pow / (h_pow + p_pow + 1e-12)

    # Stereo width (Mid vs Side)
    mid_sig = 0.5 * (seg_stereo[0] + seg_stereo[1])
    side_sig = 0.5 * (seg_stereo[0] - seg_stereo[1])
    mid_e = float(np.mean(mid_sig ** 2))
    side_e = float(np.mean(side_sig ** 2))
    stereo_width = side_e / (mid_e + side_e + 1e-12)

    # Multi-label neural instrument tagging (OpenMIC-2008 PaSST; returns {} when disabled/offline)
    raw_tags = tag_stem_instruments(stem_audio, sr=SR)
    detected_instruments = format_detected_instruments(raw_tags, threshold=0.30, limit=8)
    wind_tags = [
        d for d in detected_instruments if d["family"] in ("brass", "woodwind") and d["score"] >= 0.32
    ]
    has_winds = len(wind_tags) > 0
    has_keys_or_guitar = any(
        d["family"] in ("keys", "guitar", "synth") and d["score"] >= 0.30
        for d in detected_instruments
    )
    has_strong_vocals = any(
        d["family"] == "vocals" and d["score"] >= 0.45 for d in detected_instruments
    )
    is_narrow_stereo = stereo_width < 0.15

    recommended_pass_models = {
        "vocals_kara": (
            "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt"
            if is_narrow_stereo
            else "UVR_MDXNET_KARA_2.onnx"
        ),
        "accomp_6s": (
            "BS-Roformer-SW.ckpt"
            if (has_keys_or_guitar or has_winds or sustain_ratio >= 0.45)
            else "htdemucs_6s"
        ),
        "other_2s": (
            "17_HP-Wind_Inst-UVR.pth"
            if (has_winds or (sustain_ratio >= 0.65 and stereo_width < 0.25))
            else "hpss_lead_pad"
        ),
    }

    # 1. Proposed sub-split child stems (if this stem supports Sub-Split)
    subsplit_targets: list[dict] = []
    recommended_preset: str | None = None
    recommended_model_id: str | None = None
    recommendation_reason: str = ""
    suggested_expansions: list[str] = []
    tree_children: dict[str, list[dict]] = {}
    if can_subsplit and stem_id == "full_mix":
        voc_sc = max(
            min(1.0, (mid_share * 1.55) * (0.65 + (1.0 - stereo_width) * 0.65)),
            float(raw_tags.get("voice", 0.0)),
        )
        drm_sc = max(
            min(1.0, perc_ratio * 2.3),
            float(raw_tags.get("drums", 0.0)),
            float(raw_tags.get("cymbals", 0.0)),
        )
        bas_sc = max(min(1.0, sub_share * 2.8), float(raw_tags.get("bass", 0.0)))
        acc_sc = min(1.0, sustain_ratio * 0.85 + stereo_width * 0.55 + low_mid_share * 0.45)

        if has_winds or (acc_sc >= 0.52 and perc_ratio >= 0.22):
            recommended_preset = "band_6s"
            suggested_expansions.append("accompaniment")
            recommendation_reason = (
                "Rich harmonic accompaniment & rhythmic instrument attacks detected — "
                "expanding Accompaniment can isolate Guitar, Piano/Keys & Synths/Strings."
            )
        elif (has_strong_vocals or voc_sc >= 0.45) and stereo_width >= 0.22:
            recommended_preset = "vocalist"
            suggested_expansions.append("vocals")
            recommendation_reason = (
                "Prominent center vocals with wide stereo harmonies detected — "
                "expanding Vocals can separate Lead Vocals from Backing Harmonies."
            )
        else:
            recommended_preset = "quick_4s"
            recommendation_reason = (
                "Balanced mix detected — starting with the 4 core stems is fastest, "
                "or expand any group below to split deeper right away."
            )

        if has_keys_or_guitar and "accompaniment" not in suggested_expansions and acc_sc >= 0.40:
            suggested_expansions.append("accompaniment")
        if has_winds and "other" not in suggested_expansions:
            suggested_expansions.append("other")
        elif sustain_ratio >= 0.55 and perc_ratio >= 0.18 and "other" not in suggested_expansions:
            suggested_expansions.append("other")

        if detected_instruments:
            top_names = ", ".join(d["label"] for d in detected_instruments[:5])
            extras: list[str] = []
            if has_winds:
                extras.append("UVR Wind & Brass Extractor is recommended for Other")
            if is_narrow_stereo:
                extras.append("narrow stereo detected — Mel-Band RoFormer Karaoke is recommended for Vocals")
            suffix = f" ({'; '.join(extras)})" if extras else ""
            recommendation_reason = f"Detected: {top_names}.{suffix} {recommendation_reason}"

        for cid, sc, note in (
            ("vocals", voc_sc, "Lead & backing singing / spoken vocals"),
            ("drums", drm_sc, "Kick, snare, hi-hats & percussive transients"),
            ("bass", bas_sc, "Sub-bass, bass guitar & low-end synth bass"),
            ("accompaniment", acc_sc, "Guitars, keys, synths, strings & harmonic bed"),
        ):
            meta = STEM_META[cid]
            subsplit_targets.append(
                {
                    "id": cid,
                    "label": meta["label"],
                    "color": meta["color"],
                    "score": round(sc, 2),
                    "confidence": _conf_label(sc),
                    "default_checked": True,
                    "note": note,
                }
            )

        # Child definitions for all 3 expandable levels in the Full Mix tree
        tree_children = {
            "vocals": [
                {
                    "id": "lead_vocals",
                    "label": STEM_META["lead_vocals"]["label"],
                    "color": STEM_META["lead_vocals"]["color"],
                    "note": "Main center-focused lead vocal performance",
                },
                {
                    "id": "backing_vocals",
                    "label": STEM_META["backing_vocals"]["label"],
                    "color": STEM_META["backing_vocals"]["color"],
                    "note": "Harmonies, doubles, ad-libs & stereo reverb tails",
                },
            ],
            "accompaniment": [
                {
                    "id": "guitar",
                    "label": STEM_META["guitar"]["label"],
                    "color": STEM_META["guitar"]["color"],
                    "note": "Plucked/strummed midrange chords & riffs (auto-hidden if silent)",
                },
                {
                    "id": "piano",
                    "label": STEM_META["piano"]["label"],
                    "color": STEM_META["piano"]["color"],
                    "note": "Keys, bells, electric piano & mallet attacks",
                },
                {
                    "id": "other",
                    "label": STEM_META["other"]["label"],
                    "color": STEM_META["other"]["color"],
                    "note": "Synths, strings, pads, brass & sustained accompaniment",
                },
            ],
            "other": [
                {
                    "id": "other_synths",
                    "label": STEM_META["other_synths"]["label"],
                    "color": STEM_META["other_synths"]["color"],
                    "note": "Rhythmic plucks, arps, bells & foreground synth attacks",
                },
                {
                    "id": "other_pads",
                    "label": STEM_META["other_pads"]["label"],
                    "color": STEM_META["other_pads"]["color"],
                    "note": "Smooth strings, sustained chords & ambient synth pads",
                },
            ],
        }
    elif can_subsplit and stem_id == "accompaniment":
        # Heuristic + tagger indicators for Guitar, Piano/Keys, and Synths/Strings
        recommended_model_id = recommended_pass_models["accomp_6s"]
        guitar_sc = min(1.0, (low_mid_share * 1.1 + mid_share * 0.9) * (0.4 + perc_ratio * 1.8))
        piano_sc = min(1.0, (mid_share * 1.0 + high_share * 0.6) * (0.35 + perc_ratio * 1.6))
        other_sc = min(1.0, sustain_ratio * 0.95 + (mid_share + low_mid_share) * 0.5)
        for cid, sc, note in (
            ("guitar", guitar_sc, "Plucked/strummed midrange chords & riffs (auto-hidden if silent)"),
            ("piano", piano_sc, "Keys, bells, electric piano & mallet attacks"),
            ("other", other_sc, "Synths, strings, pads, brass & sustained accompaniment"),
        ):
            meta = STEM_META[cid]
            subsplit_targets.append(
                {
                    "id": cid,
                    "label": meta["label"],
                    "color": meta["color"],
                    "score": round(sc, 2),
                    "confidence": _conf_label(sc),
                    "default_checked": sc >= 0.16 or cid == "other",
                    "note": note,
                }
            )
    elif can_subsplit and stem_id == "other":
        recommended_model_id = recommended_pass_models["other_2s"]
        syn_sc = min(1.0, perc_ratio * 2.1 + high_share * 0.8 + (1.0 - stereo_width) * 0.25)
        pad_sc = min(1.0, sustain_ratio * 0.95 + stereo_width * 0.4)
        for cid, sc, note in (
            ("other_synths", syn_sc, "Rhythmic plucks, arps, bells & foreground synth attacks"),
            ("other_pads", pad_sc, "Smooth strings, sustained chords & ambient synth pads"),
        ):
            meta = STEM_META[cid]
            subsplit_targets.append(
                {
                    "id": cid,
                    "label": meta["label"],
                    "color": meta["color"],
                    "score": round(sc, 2),
                    "confidence": _conf_label(sc),
                    "default_checked": True,
                    "note": note,
                }
            )
    elif can_subsplit and stem_id == "vocals":
        recommended_model_id = recommended_pass_models["vocals_kara"]
        lead_sc = min(1.0, (1.0 - stereo_width) * 0.95 + mid_share * 0.5)
        back_sc = min(1.0, stereo_width * 1.8 + high_share * 0.5)
        for cid, sc, note in (
            ("lead_vocals", lead_sc, "Main center-focused lead vocal performance"),
            ("backing_vocals", back_sc, "Harmonies, doubles, ad-libs & stereo reverb tails"),
        ):
            meta = STEM_META[cid]
            subsplit_targets.append(
                {
                    "id": cid,
                    "label": meta["label"],
                    "color": meta["color"],
                    "score": round(sc, 2),
                    "confidence": _conf_label(sc),
                    "default_checked": True,
                    "note": note,
                }
            )

    # 2. Targeted Mixed-In Bleed Watchlist (works on ANY separated stem; skip on unsplit full_mix)
    mixed_in_bleed: list[dict] = []

    if stem_id != "full_mix" and stem_id != "drums":
        # Percussive / Drum bleed detector
        drum_score = min(1.0, perc_ratio * 2.4)
        default_dest = "drums" if "drums" in active_stem_ids else None
        mixed_in_bleed.append(
            {
                "bleed_type": "drums",
                "label": "Percussive / Drum Bleed",
                "description": "Isolates sharp kick clicks, snare hits & percussive transients mixed into this stem.",
                "score": round(drum_score, 2),
                "confidence": _conf_label(drum_score),
                "default_destination": default_dest,
            }
        )

    if stem_id != "full_mix" and stem_id != "bass":
        bass_score = min(1.0, sub_share * 2.6)
        default_dest = "bass" if "bass" in active_stem_ids else None
        mixed_in_bleed.append(
            {
                "bleed_type": "bass",
                "label": "Sub-Bass / Low-End Bleed",
                "description": "Isolates deep bass notes (below 190 Hz) mixed underneath this stem.",
                "score": round(bass_score, 2),
                "confidence": _conf_label(bass_score),
                "default_destination": default_dest,
            }
        )

    if stem_id == "bass":
        high_synth_score = min(1.0, (mid_share + high_share) * 3.0)
        synth_dest = next(
            (c for c in ("other_synths", "other", "accompaniment") if c in active_stem_ids),
            None,
        )
        mixed_in_bleed.append(
            {
                "bleed_type": "high_synth",
                "label": "Faint Synth / Mid-High Bleed",
                "description": "Removes quiet synth leads, vocal/chord overtones & upper noise (> 280 Hz) from Bass.",
                "score": round(high_synth_score, 2),
                "confidence": _conf_label(high_synth_score),
                "default_destination": synth_dest,
            }
        )

    # 3. Section-level energy, clipping & residual sanity check across the full track
    n_samples = stem_audio.shape[1] if stem_audio.ndim > 1 else len(stem_audio)
    duration_sec = n_samples / float(SR)
    clip_count = int(np.sum(np.abs(stem_audio) >= 0.999)) if n_samples else 0
    stem_rms_db = round(_rms_db(stem_audio), 1)
    peak_val = float(np.max(np.abs(stem_audio))) if n_samples else 0.0
    stem_peak_db = round(max(-120.0, 20.0 * float(np.log10(max(peak_val, 1e-12)))), 1)

    n_sec = min(6, max(1, int(duration_sec // 5) or 1))
    sections: list[dict] = []
    worst_sec: dict | None = None
    overall_res_db: float | None = (
        round(_rms_db(residual_audio), 1) if residual_audio is not None else None
    )
    if n_samples > 0:
        edges = np.linspace(0, n_samples, n_sec + 1, dtype=np.int64)
        for i in range(n_sec):
            i0, i1 = int(edges[i]), int(edges[i + 1])
            if i1 <= i0:
                continue
            s_slice = stem_audio[:, i0:i1] if stem_audio.ndim > 1 else stem_audio[i0:i1]
            r_db_val: float | None = None
            if residual_audio is not None:
                r_slice = residual_audio[:, i0:i1] if residual_audio.ndim > 1 else residual_audio[i0:i1]
                r_db_val = round(_rms_db(r_slice), 1)
            sec_entry = {
                "start_sec": round(i0 / float(SR), 1),
                "end_sec": round(i1 / float(SR), 1),
                "stem_rms_db": round(_rms_db(s_slice), 1),
                "residual_rms_db": r_db_val,
            }
            sections.append(sec_entry)
            if r_db_val is not None and (
                worst_sec is None or r_db_val > worst_sec["residual_rms_db"]
            ):
                worst_sec = sec_entry

    section_diagnostics = {
        "duration_sec": round(duration_sec, 2),
        "stem_rms_db": stem_rms_db,
        "stem_peak_db": stem_peak_db,
        "clip_count": clip_count,
        "residual_rms_db": overall_res_db,
        "worst_residual_section": worst_sec,
        "sections": sections,
    }

    # 4. Honest actionable diagnostics
    diagnostics: list[dict] = []
    if is_narrow_stereo and stem_id in ("full_mix", "vocals"):
        diagnostics.append(
            {
                "id": "narrow_stereo",
                "severity": "warning",
                "title": "Narrow stereo image detected",
                "message": (
                    f"Side energy is only {round(stereo_width * 100)}%. "
                    "Mel-Band RoFormer Karaoke is recommended over stereo-dependent MDX-Net."
                ),
            }
        )
    if has_winds:
        wind_labels = ", ".join(d["label"] for d in wind_tags[:4])
        if stem_id in ("full_mix", "other"):
            diagnostics.append(
                {
                    "id": "winds_detected",
                    "severity": "info",
                    "title": f"Winds / brass detected ({wind_labels})",
                    "message": (
                        "UVR Wind & Brass Extractor is recommended for splitting Other "
                        "to isolate flute, horns, and sax from synths & FX."
                    ),
                }
            )
        elif stem_id == "other_pads" or stem_id.startswith("custom_"):
            diagnostics.append(
                {
                    "id": "winds_detected",
                    "severity": "tip",
                    "title": f"Winds / brass still present ({wind_labels})",
                    "message": (
                        "Highlight a clean solo phrase on this lane and click "
                        "'Extract Across Song (AI)' to pull it into a dedicated stem."
                    ),
                }
            )
    if stem_id not in ("full_mix", "accompaniment"):
        strong_families = sorted(
            {d["family"] for d in detected_instruments if d["score"] >= 0.45}
        )
        if len(strong_families) >= 2:
            top_lbls = ", ".join(
                d["label"] for d in detected_instruments if d["score"] >= 0.45
            )[:90]
            advice = (
                "Try sub-splitting below, highlighting a solo phrase for 'Extract Across Song (AI)', "
                "or adjusting Wiener Sharpness in Fine-Tune."
                if can_subsplit
                else "Highlight a solo phrase for 'Extract Across Song (AI)' or adjust Wiener Sharpness in Fine-Tune."
            )
            diagnostics.append(
                {
                    "id": "multi_instrument_congestion",
                    "severity": "warning",
                    "title": f"Multiple instrument families detected ({len(strong_families)})",
                    "message": f"Strong presence of {top_lbls}. {advice}",
                }
            )
    if overall_res_db is not None and overall_res_db > -42.0:
        loc = ""
        if worst_sec is not None:
            loc = f" (loudest {_fmt_time(worst_sec['start_sec'])}–{_fmt_time(worst_sec['end_sec'])} at {worst_sec['residual_rms_db']:.1f} dB)"
        diagnostics.append(
            {
                "id": "mix_residual",
                "severity": "info",
                "title": f"Audible mix residual ({overall_res_db:.1f} dB RMS)",
                "message": (
                    f"Unmodified root splits skip Wiener projection so native Demucs timing is preserved{loc}. "
                    "Switch to the Residual monitor bus or engage Fine-Tune to inspect/absorb it."
                ),
            }
        )
    if clip_count > 0:
        diagnostics.append(
            {
                "id": "peak_clipping",
                "severity": "warning",
                "title": f"Peak clipping detected ({clip_count} samples)",
                "message": (
                    f"{clip_count} sample(s) hit 0.0 dBFS on this stem. "
                    "Check level balance before exporting."
                ),
            }
        )

    base_meta = STEM_META.get(stem_id, {"label": stem_id.title(), "color": "#38bdf8"})
    return {
        "stem_id": stem_id,
        "label": stem_label or base_meta["label"],
        "color": stem_color or base_meta["color"],
        "can_subsplit": can_subsplit,
        "summary": {
            "percussive_pct": round(perc_ratio * 100),
            "sustained_pct": round(sustain_ratio * 100),
            "sub_bass_pct": round(sub_share * 100),
            "stereo_width_pct": round(stereo_width * 100),
        },
        "subsplit_targets": subsplit_targets,
        "mixed_in_bleed": mixed_in_bleed,
        "recommended_preset": recommended_preset,
        "recommended_model_id": recommended_model_id,
        "recommended_pass_models": recommended_pass_models,
        "recommendation_reason": recommendation_reason,
        "suggested_expansions": suggested_expansions,
        "tree_children": tree_children,
        "detected_instruments": detected_instruments,
        "diagnostics": diagnostics,
        "section_diagnostics": section_diagnostics,
    }


def apply_bleed_extract_patches(
    stems: dict[str, np.ndarray],
    extracts: list[BleedExtractPatch],
) -> dict[str, np.ndarray]:
    """Apply declarative targeted bleed extractions (drums, bass, high_synth) cleanly & losslessly."""
    out = {k: v.copy() for k, v in stems.items()}
    if not extracts or not out:
        return out

    freqs = librosa.fft_frequencies(sr=SR, n_fft=N_FFT)

    for ex in extracts:
        if ex.source_stem not in out:
            continue
        src = out[ex.source_stem]
        n_ch, n_samples = src.shape
        strength = float(np.clip(ex.strength, 0.1, 1.0))
        dest = ex.destination_stem if (ex.destination_stem in out and ex.destination_stem != ex.source_stem) else None

        extracted = np.zeros_like(src)
        for ch in range(n_ch):
            S = librosa.stft(src[ch], n_fft=N_FFT, hop_length=HOP)
            if ex.bleed_type == "drums":
                # Isolate sharp broadband percussive transients while leaving sustained tonal notes intact
                H, P = librosa.decompose.hpss(S, kernel_size=(17, 31), power=2.0, margin=1.2)
                mag_h = np.abs(H)
                mag_p = np.abs(P)
                # Soft Wiener percussive mask
                mask = (mag_p ** 1.6) / (mag_p ** 1.6 + mag_h ** 1.6 + 1e-8)
                if ex.source_stem == "bass":
                    # Protect smooth deep sub-bass fundamental below 75 Hz slightly unless strongly percussive
                    sub_protect = np.where(freqs < 75.0, 0.55, 1.0).astype(np.float32)
                    mask = mask * sub_protect[:, None]
                mask = np.clip(strength * mask, 0.0, 1.0)
            elif ex.bleed_type == "bass":
                w_lo = (1.0 / (1.0 + (freqs / 190.0) ** 8)).astype(np.float32)
                mask = np.clip(strength * w_lo[:, None], 0.0, 1.0)
            elif ex.bleed_type == "high_synth":
                cutoff = 275.0 if ex.source_stem == "bass" else 2200.0
                f_safe = np.maximum(1.0, freqs)
                w_hi = (1.0 / (1.0 + (cutoff / f_safe) ** 8)).astype(np.float32)
                mask = np.clip(strength * w_hi[:, None], 0.0, 1.0)
            else:
                continue

            extracted[ch] = librosa.istft(mask * S, hop_length=HOP, length=n_samples).astype(np.float32)

        out[ex.source_stem] -= extracted
        if dest is not None:
            out[dest] += extracted

    return out
