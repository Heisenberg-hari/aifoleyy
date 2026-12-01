"""Lightweight scene-boundary, motion-energy, and impact peak detector."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import cv2
import numpy as np

from backend.ingestion.video_loader import VideoSample


@dataclass(frozen=True)
class VisualCue:
    """A candidate visual event detected from sampled frames."""

    timestamp_sec: float
    end_sec: float
    cue_type: str  # "scene_cut" | "impact_peak" | "motion_burst" | "sustained_motion"
    intensity: float  # [0, 1]
    confidence: float  # [0, 1]


def analyze_visual_cues(
    samples: Sequence[VideoSample],
    cut_threshold: float = 0.42,
    motion_z_threshold: float = 1.35,
    min_gap_sec: float = 0.35,
) -> list[VisualCue]:
    """Detect scene cuts, sharp impact peaks, and sustained motion bursts."""
    if len(samples) < 2:
        return []

    grays = [cv2.cvtColor(s.rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0 for s in samples]
    hists = []
    for s in samples:
        hsv = cv2.cvtColor(s.rgb, cv2.COLOR_RGB2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
        cv2.normalize(hist, hist)
        hists.append(hist)

    mad_diffs: list[float] = []
    hist_dists: list[float] = []
    lum_jumps: list[float] = []
    for i in range(1, len(samples)):
        mad_diffs.append(float(np.mean(np.abs(grays[i] - grays[i - 1]))))
        bhatt = float(cv2.compareHist(hists[i - 1], hists[i], cv2.HISTCMP_BHATTACHARYYA))
        hist_dists.append(bhatt)
        lum_jumps.append(float(grays[i].mean() - grays[i - 1].mean()))

    # Exclude large scene-cut spikes when estimating within-shot motion baseline
    non_cut_mads = [m for m, b in zip(mad_diffs, hist_dists) if b < cut_threshold]
    arr_mad = np.array(non_cut_mads if non_cut_mads else mad_diffs, dtype=np.float32)
    mean_mad = float(arr_mad.mean())
    std_mad = float(arr_mad.std()) + 1e-6

    cues: list[VisualCue] = []
    last_ts = -999.0

    for i in range(len(mad_diffs)):
        ts = samples[i + 1].timestamp_sec
        if ts - last_ts < min_gap_sec:
            continue

        bhatt = hist_dists[i]
        z_mad = (mad_diffs[i] - mean_mad) / std_mad
        lum_jump = lum_jumps[i]

        if lum_jump >= 0.09:
            cues.append(
                VisualCue(
                    timestamp_sec=ts,
                    end_sec=round(ts + 0.30, 4),
                    cue_type="flash_spike",
                    intensity=round(min(1.0, max(0.55, lum_jump / 0.25)), 3),
                    confidence=round(min(0.96, 0.72 + lum_jump), 3),
                )
            )
            last_ts = ts
        elif bhatt >= cut_threshold:
            cues.append(
                VisualCue(
                    timestamp_sec=ts,
                    end_sec=round(ts + 0.45, 4),
                    cue_type="scene_cut",
                    intensity=round(min(1.0, bhatt / 0.8), 3),
                    confidence=round(min(0.98, 0.65 + 0.35 * bhatt), 3),
                )
            )
            last_ts = ts
        elif z_mad >= motion_z_threshold:
            is_peak = (i == 0 or mad_diffs[i] >= mad_diffs[i - 1]) and (
                i == len(mad_diffs) - 1 or mad_diffs[i] >= mad_diffs[i + 1]
            )
            cue_type = "impact_peak" if is_peak and z_mad >= motion_z_threshold + 0.4 else "motion_burst"
            dur = 0.55 if cue_type == "impact_peak" else 0.80
            cues.append(
                VisualCue(
                    timestamp_sec=ts,
                    end_sec=round(ts + dur, 4),
                    cue_type=cue_type,
                    intensity=round(min(1.0, max(0.35, z_mad / 3.5)), 3),
                    confidence=round(min(0.95, 0.55 + 0.12 * z_mad), 3),
                )
            )
            last_ts = ts

    # Detect sustained moderate motion spans (e.g. character walking) over ~0.25s windows
    dt = max(1e-3, (samples[-1].timestamp_sec - samples[0].timestamp_sec) / max(1, len(samples) - 1))
    win = max(1, min(len(grays) - 1, int(round(0.25 / dt))))
    step_mads = [
        float(np.mean(np.abs(grays[i] - grays[i - win])))
        for i in range(win, len(grays))
    ]
    if step_mads:
        non_cut_step = [m for m, b in zip(step_mads, hist_dists[win - 1 :]) if b < cut_threshold]
        base_step = float(np.median(non_cut_step)) if non_cut_step else float(np.median(step_mads))
        active_floor = max(0.012, base_step * 0.90)
        run_start_idx: int | None = None
        for j in range(len(step_mads) + 1):
            i = j + win
            bhatt_ok = (i - 1) < len(hist_dists) and hist_dists[i - 1] < cut_threshold
            is_active = j < len(step_mads) and bhatt_ok and step_mads[j] >= active_floor
            if is_active and run_start_idx is None:
                run_start_idx = i - win
            elif not is_active and run_start_idx is not None:
                t0 = samples[run_start_idx].timestamp_sec
                t1 = samples[i - 1].timestamp_sec
                if t1 - t0 >= 0.8:
                    avg_mad = float(np.mean(step_mads[max(0, run_start_idx) : j]))
                    cues.append(
                        VisualCue(
                            timestamp_sec=round(t0, 4),
                            end_sec=round(t1, 4),
                            cue_type="sustained_motion",
                            intensity=round(min(1.0, max(0.35, avg_mad / (base_step * 2.0 + 1e-6))), 3),
                            confidence=0.82,
                        )
                    )
                run_start_idx = None

    return cues
