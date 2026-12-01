"""End-to-end MVP tests for AutoFoley AI."""

from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from backend.main import app, run_autofoley_pipeline
from backend.retrieval import FeedbackReranker


def _make_synthetic_video(path: Path, fps: int = 24, seconds: int = 3) -> None:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (160, 120))
    total = fps * seconds
    for i in range(total):
        frame = np.zeros((120, 160, 3), dtype=np.uint8)
        if i < total // 2:
            frame[:, :] = (25, 45, 70)
        else:
            # Scene cut at 1.5s
            frame[:, :] = (160, 120, 50)
        # Sharp visual impact flash around t = 0.75s (frame 18)
        if 17 <= i <= 19:
            cv2.circle(frame, (80, 60), 40, (255, 255, 255), -1)
        writer.write(frame)
    writer.release()


def test_autofoley_mvp_end_to_end(tmp_path: Path) -> None:
    video_path = tmp_path / "sample.mp4"
    out_dir = tmp_path / "output"
    sfx_dir = tmp_path / "sfx"
    _make_synthetic_video(video_path)

    manifest = run_autofoley_pipeline(
        video_path=video_path,
        out_dir=out_dir,
        preset="cinematic",
        sfx_root=sfx_dir,
    )
    assert manifest["event_count"] >= 2
    assert (out_dir / "event_manifest.json").exists()
    for ev in manifest["events"]:
        assert Path(ev["selected_asset"]["output_wav"]).exists()


def test_api_health_and_process(tmp_path: Path) -> None:
    video_path = tmp_path / "api_clip.mp4"
    out_dir = tmp_path / "api_out"
    _make_synthetic_video(video_path)

    client = TestClient(app)
    assert client.get("/health").json() == {"status": "ok"}

    resp = client.post(
        "/process-video",
        json={"video_path": str(video_path), "out_dir": str(out_dir), "preset": "balanced"},
    )
    assert resp.status_code == 200
    assert resp.json()["event_count"] >= 2


def test_feedback_reranker_learns_preferences(tmp_path: Path) -> None:
    reranker = FeedbackReranker(tmp_path / "feedback")
    for aid, lbl in [("ocean_waves_01", 1), ("wind_calm_01", 1), ("bell_clang_01", 0), ("glitch_static_01", 0)]:
        res = reranker.log_feedback(
            clip_name="beach.mp4",
            event_id="ev1",
            event_type="room_ambience",
            visual_caption="people walking on ocean beach",
            retrieval_query="ocean waves",
            asset_id=aid,
            asset_tags=[aid.split("_")[0]],
            label=lbl,
            preset="feel_good",
        )
    assert res["ml_active"] is True
    good_score = reranker.score_asset(
        event_type="room_ambience",
        visual_caption="ocean beach waves",
        retrieval_query="ocean waves",
        asset_id="ocean_waves_01",
        asset_tags=["ocean", "waves"],
    )
    bad_score = reranker.score_asset(
        event_type="room_ambience",
        visual_caption="ocean beach waves",
        retrieval_query="ocean waves",
        asset_id="bell_clang_01",
        asset_tags=["bell"],
    )
    assert good_score > bad_score
