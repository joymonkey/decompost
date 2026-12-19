"""Quick pre-split stem content analyzer and targeted bleed extractor (drums, sub-bass, high synth)."""
from __future__ import annotations

import librosa
import numpy as np

from ..config import SR, STEM_META
from ..models.project import BleedExtractPatch

N_FFT = 2048
HOP = 512


def _conf_label(score: float) -> str:
    if score >= 0.45:
        return "strong"
    if score >= 0.18:
        return "moderate"
    return "faint"


def analyze_stem_contents(
    stem_audio: np.ndarray,
    stem_id: str,
    active_stem_ids: list[str],
    can_subsplit: bool = False,
) -> dict:
    """Fast (~0.4-0.8s) acoustic inspection of a single stem to preview likely sub-stems & mixed-in bleed."""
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

    # 1. Proposed sub-split child stems (if this stem supports Sub-Split)
    subsplit_targets: list[dict] = []
    recommended_preset: str | None = None
    recommended_model_id: str | None = None
    recommendation_reason: str = ""
    suggested_expansions: list[str] = []
    tree_children: dict[str, list[dict]] = {}
    if can_subsplit and stem_id == "full_mix":
        voc_sc = min(1.0, (mid_share * 1.55) * (0.65 + (1.0 - stereo_width) * 0.65))
        drm_sc = min(1.0, perc_ratio * 2.3)
        bas_sc = min(1.0, sub_share * 2.8)
        acc_sc = min(1.0, sustain_ratio * 0.85 + stereo_width * 0.55 + low_mid_share * 0.45)

        if acc_sc >= 0.52 and perc_ratio >= 0.22:
            recommended_preset = "band_6s"
            suggested_expansions.append("accompaniment")
            recommendation_reason = (
                "Rich harmonic accompaniment & rhythmic instrument attacks detected — "
                "expanding Accompaniment can isolate Guitar, Piano/Keys & Synths/Strings."
            )
        elif voc_sc >= 0.45 and stereo_width >= 0.22:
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

        if sustain_ratio >= 0.55 and perc_ratio >= 0.18:
            suggested_expansions.append("other")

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
        # Heuristic indicators for Guitar, Piano/Keys, and Synths/Strings
        recommended_model_id = "BS-Roformer-SW.ckpt" if sustain_ratio >= 0.45 else "htdemucs_6s"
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
        recommended_model_id = (
            "17_HP-Wind_Inst-UVR.pth"
            if (sustain_ratio >= 0.65 and stereo_width < 0.25)
            else "hpss_lead_pad"
        )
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
        recommended_model_id = "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt"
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

    meta = STEM_META.get(stem_id, {"label": stem_id.title(), "color": "#38bdf8"})
    return {
        "stem_id": stem_id,
        "label": meta["label"],
        "color": meta["color"],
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
        "recommendation_reason": recommendation_reason,
        "suggested_expansions": suggested_expansions,
        "tree_children": tree_children,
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
