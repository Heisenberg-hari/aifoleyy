"""Mix individual SFX clips onto per-track stems, a master track, and mux onto video."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import soundfile as sf


def _render_track_array(
    events: Sequence[dict[str, Any]],
    duration_sec: float,
    sr: int = 44100,
) -> np.ndarray:
    total_samples = max(1, int(round(duration_sec * sr)))
    buf = np.zeros(total_samples, dtype=np.float32)

    for ev in events:
        wav_path = Path(ev["selected_asset"]["output_wav"])
        if not wav_path.exists():
            continue
        clip, clip_sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
        if clip.ndim == 2:
            clip = clip.mean(axis=1)
        if clip_sr != sr and clip.size > 0:
            x_old = np.linspace(0, 1, clip.size)
            new_n = max(1, int(round(clip.size * (sr / clip_sr))))
            x_new = np.linspace(0, 1, new_n)
            clip = np.interp(x_new, x_old, clip).astype(np.float32)

        start_idx = max(0, int(round(float(ev["start_time"]) * sr)))
        if start_idx >= total_samples:
            continue
        end_idx = min(total_samples, start_idx + clip.size)
        buf[start_idx:end_idx] += clip[: end_idx - start_idx]

    return buf


def export_track_stems(
    events: Sequence[dict[str, Any]],
    duration_sec: float,
    tracks_dir: str | Path,
    sr: int = 44100,
) -> dict[str, str]:
    """Render separate WAV stems for Audio 2 (Ambience) .. Audio 5 (Transitions)."""
    out_dir = Path(tracks_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    by_track: dict[str, list[dict[str, Any]]] = {}
    for ev in events:
        t_name = ev.get("track", "Audio 5 - Transitions & Weight")
        by_track.setdefault(t_name, []).append(ev)

    stem_paths: dict[str, str] = {}
    for track_name, track_events in sorted(by_track.items()):
        slug = track_name.lower().replace(" ", "_").replace("-", "").replace("__", "_").replace("&", "and")
        stem_file = out_dir / f"{slug}.wav"
        buf = _render_track_array(track_events, duration_sec, sr=sr)
        peak = float(np.max(np.abs(buf)))
        if peak > 0.92:
            buf = buf * (0.92 / peak)
        sf.write(str(stem_file), buf, sr, subtype="PCM_16")
        stem_paths[track_name] = str(stem_file)
    return stem_paths


def mix_sfx_timeline(
    events: Sequence[dict[str, Any]],
    duration_sec: float,
    out_wav: str | Path,
    sr: int = 44100,
) -> Path:
    """Mix all event WAV files at their ``start_time`` offsets into a master WAV."""
    master = _render_track_array(events, duration_sec, sr=sr)
    peak = float(np.max(np.abs(master)))
    if peak > 0.92:
        master = master * (0.92 / peak)

    out_path = Path(out_wav)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), master, sr, subtype="PCM_16")
    return out_path


def mux_audio_onto_video(
    video_path: str | Path,
    audio_wav: str | Path,
    out_mp4: str | Path,
) -> Path:
    """Mux a mixed WAV track onto an MP4 video using FFmpeg for browser playback."""
    out_path = Path(out_mp4)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(video_path),
        "-i",
        str(audio_wav),
        "-c:v",
        "copy",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-shortest",
        str(out_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg mux failed: {proc.stderr[-400:]}")
    return out_path
