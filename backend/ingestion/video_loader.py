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
) -> tuple[VideoMetadata, list[VideoSample]]:
    """Sample resized RGB frames at ``sample_fps`` while preserving exact timestamps."""
    meta = inspect_video(video_path)
    cap = cv2.VideoCapture(str(video_path))
    samples: list[VideoSample] = []
    step = max(1, int(round(meta.fps / sample_fps))) if meta.fps > 0 else 1

    try:
        idx = 0
        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                break
            if idx % step == 0:
                h, w = frame_bgr.shape[:2]
                if w > target_width > 0:
                    new_h = max(1, int(round(h * (target_width / w))))
                    frame_bgr = cv2.resize(frame_bgr, (target_width, new_h), interpolation=cv2.INTER_AREA)
                rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                ts = round(idx / meta.fps, 4) if meta.fps > 0 else 0.0
                samples.append(VideoSample(frame_idx=idx, timestamp_sec=ts, rgb=rgb))
            idx += 1
    finally:
        cap.release()

    return meta, samples
