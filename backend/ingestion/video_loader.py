"""Video metadata inspection and low-resolution frame extraction."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class VideoMetadata:
    """Technical metadata for a source video clip."""

    path: str
    fps: float
    frame_count: int
    duration_sec: float
    width: int
    height: int


@dataclass
class VideoSample:
    """A single sampled RGB frame paired with its exact source timestamp."""

    frame_idx: int
    timestamp_sec: float
    rgb: np.ndarray  # (H, W, 3) uint8


def inspect_video(video_path: str | Path) -> VideoMetadata:
    """Read video metadata using OpenCV."""
    path = Path(video_path)
    if not path.exists():
        raise FileNotFoundError(f"Video file not found: {path}")
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {path}")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        duration = round(frame_count / fps, 4) if fps > 0 else 0.0
        return VideoMetadata(
            path=str(path),
            fps=round(fps, 4),
            frame_count=frame_count,
            duration_sec=duration,
            width=width,
            height=height,
        )
    finally:
        cap.release()


def extract_frames(
    video_path: str | Path,
    sample_fps: float = 8.0,
    target_width: int = 320,
    in_sec: float | None = None,
    out_sec: float | None = None,
) -> tuple[VideoMetadata, list[VideoSample]]:
    """Sample resized RGB frames at ``sample_fps`` within [in_sec, out_sec] with 0-based timestamps."""
    meta = inspect_video(video_path)
    cap = cv2.VideoCapture(str(video_path))
    samples: list[VideoSample] = []
    eff_sample_fps = min(sample_fps, meta.fps) if meta.fps > 0 else sample_fps
    step = max(1, int(round(meta.fps / eff_sample_fps))) if (meta.fps > 0 and eff_sample_fps > 0) else 1

    start_sec = max(0.0, float(in_sec)) if in_sec is not None else 0.0
    end_sec = min(meta.duration_sec, float(out_sec)) if (out_sec is not None and out_sec > start_sec) else meta.duration_sec
    start_frame = int(round(start_sec * meta.fps)) if meta.fps > 0 else 0
    end_frame = int(round(end_sec * meta.fps)) if meta.fps > 0 else meta.frame_count

    try:
        if start_frame > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        idx = start_frame
        while idx <= end_frame:
            ok, frame_bgr = cap.read()
            if not ok:
                break
            if (idx - start_frame) % step == 0:
                h, w = frame_bgr.shape[:2]
                max_dim = max(h, w)
                if max_dim > target_width > 0:
                    scale = target_width / float(max_dim)
                    new_w = max(1, int(round(w * scale)))
                    new_h = max(1, int(round(h * scale)))
                    frame_bgr = cv2.resize(frame_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
                rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                ts = round((idx - start_frame) / meta.fps, 4) if meta.fps > 0 else 0.0
                samples.append(VideoSample(frame_idx=idx, timestamp_sec=ts, rgb=rgb))
            idx += 1
    finally:
        cap.release()

    trimmed_meta = VideoMetadata(
        path=meta.path,
        fps=meta.fps,
        frame_count=max(1, end_frame - start_frame),
        duration_sec=round(max(0.2, end_sec - start_sec), 4),
        width=meta.width,
        height=meta.height,
    )
    return trimmed_meta, samples
