"""Download a curated pack of real CC0-1.0 studio WAVs from wyzowl/sfx-kit."""

from __future__ import annotations

import json
import sys
import urllib.request
from dataclasses import asdict
from pathlib import Path

import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.retrieval.sfx_index import SFXAsset  # noqa: E402

RAW_BASE = "https://raw.githubusercontent.com/wyzowl/sfx-kit/main"
TARGET_CATEGORIES = {
    "whooshes": 4,
    "impacts": 4,
    "cinematic-hits": 4,
    "booms-and-bass": 3,
    "foley": 4,
    "risers-and-fallers": 3,
    "tones": 3,
}

CATEGORY_MAP = {
    "whooshes": "cinematic",
    "cinematic-hits": "impacts",
    "booms-and-bass": "impacts",
    "impacts": "impacts",
    "foley": "movement",
    "risers-and-fallers": "cinematic",
    "tones": "environment",
}


def download_wyzowl_pack(sfx_root: str | Path) -> Path:
    root = Path(sfx_root)
    sounds_json = json.loads(
        urllib.request.urlopen(f"{RAW_BASE}/sounds.json", timeout=20).read().decode("utf-8")
    )["sounds"]

    counts: dict[str, int] = {k: 0 for k in TARGET_CATEGORIES}
    assets: list[SFXAsset] = []

    for item in sounds_json:
        cat = item.get("category", "")
        if cat not in TARGET_CATEGORIES or counts[cat] >= TARGET_CATEGORIES[cat]:
            continue
        rel_file = item["file"]
        dst = root / rel_file
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            urllib.request.urlretrieve(f"{RAW_BASE}/{rel_file}", dst)

        info = sf.info(str(dst))
        tags = list(item.get("tags", [])) + item.get("name", "").lower().split()
        assets.append(
            SFXAsset(
                asset_id=item["id"],
                file_path=str(dst),
                category=CATEGORY_MAP.get(cat, cat),
                tags=[t.strip(",.") for t in tags if t],
                duration_sec=round(float(info.duration), 3),
                sample_rate=int(info.samplerate),
                licence="CC0-1.0 (wyzowl/sfx-kit)",
                commercial_use=True,
            )
        )
        counts[cat] += 1

    meta_path = root / "metadata" / "index.json"
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps([asdict(a) for a in assets], indent=2), encoding="utf-8")
    print(f"Downloaded {len(assets)} real CC0 SFX files -> {meta_path}")
    return meta_path


if __name__ == "__main__":
    download_wyzowl_pack(ROOT / "sfx_library")
