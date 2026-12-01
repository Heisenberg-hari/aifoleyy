"""Local SFX metadata indexer, lexical/tag retriever, and CC0 starter synthesizer."""

from __future__ import annotations

import json
import re
import wave
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class SFXAsset:
    """Licence-tracked local sound effect asset."""

    asset_id: str
    file_path: str
    category: str
    tags: list[str]
    duration_sec: float
    sample_rate: int
    licence: str
    commercial_use: bool


def _write_wav_mono(path: Path, samples: np.ndarray, sr: int = 44100) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(samples * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def ensure_starter_sfx_library(sfx_root: str | Path) -> Path:
    """Create a small, licence-verified (CC0-1.0 procedural) starter SFX library."""
    root = Path(sfx_root)
    meta_path = root / "metadata" / "index.json"
    if meta_path.exists():
        return meta_path

    sr = 44100
    rng = np.random.default_rng(42)
    assets: list[SFXAsset] = []

    # 1. Impact thump (0.45s decaying low-freq sine + click transient)
    t_imp = np.linspace(0, 0.45, int(sr * 0.45), endpoint=False)
    imp = (
        0.75 * np.sin(2 * np.pi * (95.0 * np.exp(-6.0 * t_imp)) * t_imp) * np.exp(-9.0 * t_imp)
        + 0.25 * rng.normal(0, 1, size=t_imp.size) * np.exp(-35.0 * t_imp)
    )
    imp_path = root / "impacts" / "body" / "starter_impact_01.wav"
    _write_wav_mono(imp_path, imp, sr)
    assets.append(
        SFXAsset(
            asset_id="sfx_impact_01",
            file_path=str(imp_path),
            category="impacts",
            tags=["impact", "hit", "thud", "thump", "heavy", "body", "action"],
            duration_sec=0.45,
            sample_rate=sr,
            licence="CC0-1.0 (Procedural Starter)",
            commercial_use=True,
        )
    )

    # 2. Transition whoosh / movement swing (0.55s bandpass-shaped noise swell)
    t_wh = np.linspace(0, 0.55, int(sr * 0.55), endpoint=False)
    env = np.sin(np.pi * t_wh / 0.55) ** 2
    noise = rng.normal(0, 1, size=t_wh.size)
    # Simple moving-average smoothing for warm air whoosh
    kernel = np.ones(45) / 45.0
    whoosh = np.convolve(noise, kernel, mode="same") * env * 1.8
    wh_path = root / "movement" / "whooshes" / "starter_whoosh_01.wav"
    _write_wav_mono(wh_path, whoosh, sr)
    assets.append(
        SFXAsset(
            asset_id="sfx_whoosh_01",
            file_path=str(wh_path),
            category="cinematic",
            tags=["whoosh", "sweep", "swing", "movement", "transition", "fast", "foley"],
            duration_sec=0.55,
            sample_rate=sr,
            licence="CC0-1.0 (Procedural Starter)",
            commercial_use=True,
        )
    )

    # 3. Subtle ambient air / room tone (2.5s soft pink-ish noise)
    t_amb = np.linspace(0, 2.5, int(sr * 2.5), endpoint=False)
    raw_n = rng.normal(0, 1, size=t_amb.size)
    amb_kernel = np.ones(120) / 120.0
    amb = np.convolve(raw_n, amb_kernel, mode="same") * 0.35
    amb_path = root / "environment" / "wind" / "starter_ambience_01.wav"
    _write_wav_mono(amb_path, amb, sr)
    assets.append(
        SFXAsset(
            asset_id="sfx_ambience_01",
            file_path=str(amb_path),
            category="environment",
            tags=["ambience", "room", "tone", "wind", "air", "subtle", "environment"],
            duration_sec=2.5,
            sample_rate=sr,
            licence="CC0-1.0 (Procedural Starter)",
            commercial_use=True,
        )
    )

    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(
        json.dumps([asdict(a) for a in assets], indent=2),
        encoding="utf-8",
    )
    return meta_path


class SFXLibraryIndex:
    """Searchable local SFX index using tag + category overlap."""

    def __init__(self, metadata_json: str | Path) -> None:
        raw = json.loads(Path(metadata_json).read_text(encoding="utf-8"))
        self.assets = [SFXAsset(**item) for item in raw]

    def search(self, query: str, category: str | None = None, top_k: int = 3) -> list[SFXAsset]:
        q_tokens = set(re.findall(r"[a-z0-9]+", query.lower()))
        prefer_soft = bool(q_tokens & {"soft", "slow", "gentle"})
        allow_glitch = "glitch" in q_tokens
        allow_metal = bool(q_tokens & {"metal", "sword", "armor", "clash", "blade"})
        allow_bell = "bell" in q_tokens or "gong" in q_tokens
        allow_click = "click" in q_tokens
        scored: list[tuple[float, int, SFXAsset]] = []
        for asset in self.assets:
            tag_set = {t.lower() for t in asset.tags}
            if not allow_glitch and (tag_set & {"glitch", "static"}):
                continue
            if not allow_metal and ("metal" in tag_set or "metallic" in tag_set):
                continue
            if not allow_bell and (tag_set & {"bell", "bells", "gong"}):
                continue
            if not allow_click and ("click" in tag_set):
                continue
            overlap = len(q_tokens & tag_set)
            cat_bonus = 1.5 if (category and asset.category.lower() == category.lower()) else 0.0
            penalty = -2.0 if (prefer_soft and bool(tag_set & {"short", "digital", "hard"})) else 0.0
            score = overlap * 2.0 + cat_bonus + penalty
            scored.append((score, overlap, asset))
        scored.sort(key=lambda x: x[0], reverse=True)
        if not scored:
            return []
        best_overlap = scored[0][1]
        if best_overlap >= 2:
            # Only return assets that share meaningful keyword overlap (avoid unrelated fallback rotation)
            min_ov = max(1, best_overlap - 1)
            filtered = [a for _, ov, a in scored if ov >= min_ov]
            if filtered:
                return filtered[:top_k]
        return [a for _, _, a in scored[:top_k]]


def _infer_category(rel_parts: tuple[str, ...]) -> str:
    joined = " ".join(rel_parts).lower()
    if any(k in joined for k in ("ambient", "environment", "rain", "wind", "nature")):
        return "environment"
    if any(k in joined for k in ("impact", "hit", "boom", "punch", "explosion")):
        return "impacts"
    if any(k in joined for k in ("whoosh", "riser", "transition", "swipe", "whip")):
        return "cinematic"
    if any(k in joined for k in ("door", "paper", "step", "foot", "cloth", "wet", "typing", "click")):
        return "objects"
    if "foley" in joined:
        return "movement"
    return "general"


def index_custom_sfx_folder(folder_path: str | Path, out_json: str | Path) -> Path:
    """Recursively index a user's local SFX folder (.wav/.mp3/.m4a), skipping macOS junk."""
    root = Path(folder_path)
    if not root.exists():
        raise FileNotFoundError(f"SFX folder not found: {root}")

    exts = {".wav", ".mp3", ".m4a"}
    assets: list[SFXAsset] = []
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in exts:
            continue
        if p.name.startswith("._") or "__MACOSX" in p.parts or "MACOSX" in p.parts or "Meme SFX" in p.parts:
            continue
        rel = p.relative_to(root)
        tokens = re.findall(r"[a-z0-9]+", " ".join(rel.parts).lower())
        if "tonal effects" in rel.parts:
            tokens.extend(["tonal", "musical", "warm"])
        if p.stem.lower() == "hit impact":
            tokens.append("metal")
        cat = _infer_category(rel.parts[:-1])
        assets.append(
            SFXAsset(
                asset_id=p.stem,
                file_path=str(p),
                category=cat,
                tags=sorted(set(tokens)),
                duration_sec=0.0,
                sample_rate=44100,
                licence="User Local Library",
                commercial_use=True,
            )
        )

    out_path = Path(out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps([asdict(a) for a in assets], indent=2), encoding="utf-8")
    return out_path
