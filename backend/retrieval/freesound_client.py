"""Freesound API v2 CC0-1.0 search, preview download, and local WAV cache."""

from __future__ import annotations

import json
import os
import subprocess
import urllib.parse
import urllib.request
from pathlib import Path

import soundfile as sf

from backend.retrieval.sfx_index import SFXAsset

FREESOUND_SEARCH_URL = "https://freesound.org/apiv2/search/text/"


def load_freesound_key(env_path: str | Path | None = None) -> str | None:
    """Read FREESOUND_API_KEY from environment or a local .env file."""
    key = os.environ.get("FREESOUND_API_KEY")
    if key:
        return key.strip()
    if env_path is None:
        env_path = Path(__file__).resolve().parents[2] / ".env"
    p = Path(env_path)
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("FREESOUND_API_KEY="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    return None


def search_freesound_cc0(
    query: str,
    cache_dir: str | Path,
    api_key: str | None = None,
    min_duration: float = 0.2,
    max_duration: float = 12.0,
    limit: int = 3,
) -> list[SFXAsset]:
    """Search Freesound for CC0 sounds, cache HQ previews as WAV, and return SFXAssets."""
    token = api_key or load_freesound_key()
    if not token:
        return []

    params = urllib.parse.urlencode(
        {
            "query": query,
            "filter": f'license:"Creative Commons 0" duration:[{min_duration} TO {max_duration}]',
            "fields": "id,name,tags,duration,license,previews",
            "page_size": limit,
            "token": token,
        }
    )
    url = f"{FREESOUND_SEARCH_URL}?{params}"
    req = urllib.request.Request(url, headers={"User-Agent": "AutoFoley-AI/0.1"})
    with urllib.request.urlopen(req, timeout=15) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    results = data.get("results", [])
    # Freesound uses AND across query words; retry with simpler 1-2 word fallback if empty
    if not results and " " in query.strip():
        words = [w for w in query.strip().split() if len(w) >= 3]
        for fallback_q in (words[0] if words else "", words[-1] if len(words) > 1 else ""):
            if not fallback_q:
                continue
            fb_params = urllib.parse.urlencode(
                {
                    "query": fallback_q,
                    "filter": f'license:"Creative Commons 0" duration:[{min_duration} TO {max_duration}]',
                    "fields": "id,name,tags,duration,license,previews",
                    "page_size": limit,
                    "token": token,
                }
            )
            fb_req = urllib.request.Request(
                f"{FREESOUND_SEARCH_URL}?{fb_params}",
                headers={"User-Agent": "AutoFoley-AI/0.1"},
            )
            with urllib.request.urlopen(fb_req, timeout=15) as resp:
                results = json.loads(resp.read().decode("utf-8")).get("results", [])
            if results:
                break

    cache_root = Path(cache_dir)
    cache_root.mkdir(parents=True, exist_ok=True)
    assets: list[SFXAsset] = []

    for item in results:
        sid = item["id"]
        previews = item.get("previews", {})
        preview_url = previews.get("preview-hq-mp3") or previews.get("preview-lq-mp3")
        if not preview_url:
            continue

        wav_path = cache_root / f"fs_{sid}.wav"
        if not wav_path.exists():
            mp3_path = cache_root / f"fs_{sid}.mp3"
            urllib.request.urlretrieve(preview_url, mp3_path)
            proc = subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-i",
                    str(mp3_path),
                    "-ac",
                    "1",
                    "-ar",
                    "44100",
                    "-sample_fmt",
                    "s16",
                    str(wav_path),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            if mp3_path.exists():
                mp3_path.unlink()
            if proc.returncode != 0 or not wav_path.exists():
                continue

        info = sf.info(str(wav_path))
        tags = [str(t).lower() for t in item.get("tags", [])] + str(item.get("name", "")).lower().split()
        assets.append(
            SFXAsset(
                asset_id=f"freesound_{sid}",
                file_path=str(wav_path),
                category="freesound_cc0",
                tags=tags,
                duration_sec=round(float(info.duration), 3),
                sample_rate=int(info.samplerate),
                licence="CC0-1.0 (Freesound)",
                commercial_use=True,
            )
        )

    return assets
