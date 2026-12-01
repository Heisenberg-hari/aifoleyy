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


def _karplus_strong(
    freq: float,
    dur: float,
    sr: int,
    damping: float = 0.995,
    brightness: float = 0.5,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Synthesize a plucked/picked guitar string using Karplus-Strong physical modeling."""
    rng = rng or np.random.default_rng(7)
    n_samples = int(sr * dur)
    delay = max(2, int(round(sr / freq)))
    buf = rng.uniform(-1.0, 1.0, size=delay).astype(np.float64)
    # Shape initial pick transient
    buf -= np.mean(buf)
    out = np.zeros(n_samples, dtype=np.float64)
    idx = 0
    prev = buf[-1]
    for i in range(n_samples):
        cur = buf[idx]
        out[i] = cur
        filtered = brightness * cur + (1.0 - brightness) * prev
        buf[idx] = damping * filtered
        prev = cur
        idx = (idx + 1) % delay
    peak = np.max(np.abs(out)) or 1.0
    return out / peak


def _amp_overdrive(samples: np.ndarray, drive: float = 3.5) -> np.ndarray:
    """Asymmetric tube-style soft clipping + simple cabinet low-pass smoothing."""
    driven = np.tanh(samples * drive + 0.12 * (samples ** 2))
    # Smooth harsh aliasing above ~6 kHz with a tiny 5-tap cabinet filter
    cab = np.convolve(driven, np.array([0.1, 0.2, 0.4, 0.2, 0.1]), mode="same")
    peak = np.max(np.abs(cab)) or 1.0
    return cab / peak


def ensure_kinetic_sfx_pack(
    sfx_root: str | Path,
    index_json: str | Path | None = None,
) -> list[SFXAsset]:
    """Ensure electric guitar, flash, and shutter kinetic SFX exist and are indexed."""
    root = Path(sfx_root)
    pack_dir = root / "kinetic_pack"
    pack_dir.mkdir(parents=True, exist_ok=True)
    sr = 44100
    rng = np.random.default_rng(2026)

    specs: list[tuple[str, str, str, list[str], float, np.ndarray]] = []

    # 1. Electric guitar power chord hit (E2 + B2 + E3)
    d1 = 0.45
    t1 = np.linspace(0, d1, int(sr * d1), endpoint=False)
    chord = (
        0.50 * _karplus_strong(82.41, d1, sr, damping=0.996, brightness=0.65, rng=rng)
        + 0.35 * _karplus_strong(123.47, d1, sr, damping=0.995, brightness=0.65, rng=rng)
        + 0.25 * _karplus_strong(164.81, d1, sr, damping=0.994, brightness=0.70, rng=rng)
    )
    env1 = np.minimum(1.0, t1 / 0.004) * np.exp(-4.2 * t1)
    env1[-int(0.04 * sr):] *= np.linspace(1.0, 0.0, int(0.04 * sr))
    specs.append((
        "kinetic_guitar_power_chord",
        "kinetic_guitar_power_chord.wav",
        "impacts",
        ["electric", "guitar", "power", "chord", "hit", "impact", "kinetic", "stinger", "rock"],
        d1,
        _amp_overdrive(chord * env1, drive=4.2),
    ))

    # 2. Electric guitar palm-muted chug
    d2 = 0.24
    t2 = np.linspace(0, d2, int(sr * d2), endpoint=False)
    chug = (
        0.65 * _karplus_strong(82.41, d2, sr, damping=0.978, brightness=0.45, rng=rng)
        + 0.35 * _karplus_strong(123.47, d2, sr, damping=0.975, brightness=0.45, rng=rng)
    )
    env2 = np.minimum(1.0, t2 / 0.003) * np.exp(-13.0 * t2)
    specs.append((
        "kinetic_guitar_palm_mute",
        "kinetic_guitar_palm_mute.wav",
        "movement",
        ["electric", "guitar", "palm", "mute", "chug", "hit", "kinetic", "punch", "tight"],
        d2,
        _amp_overdrive(chug * env2, drive=3.8),
    ))

    # 3. Electric guitar pick scrape riser
    d3 = 0.38
    t3 = np.linspace(0, d3, int(sr * d3), endpoint=False)
    freq_sweep = 240.0 * np.exp(2.0 * (t3 / d3))
    phase = np.cumsum(2 * np.pi * freq_sweep / sr)
    scrape = np.sin(phase) + 0.55 * np.sin(2.0 * phase + 0.4) + 0.35 * rng.normal(0, 1, size=t3.size)
    env3 = (t3 / d3) ** 1.5
    env3[-int(0.02 * sr):] *= np.linspace(1.0, 0.0, int(0.02 * sr))
    specs.append((
        "kinetic_guitar_pick_scrape",
        "kinetic_guitar_pick_scrape.wav",
        "cinematic",
        ["electric", "guitar", "pick", "scrape", "slide", "riser", "kinetic", "transition"],
        d3,
        _amp_overdrive(scrape * env3, drive=3.0),
    ))

    # 4. Electric guitar harmonic pluck (bright UI / flash pop)
    d4 = 0.32
    t4 = np.linspace(0, d4, int(sr * d4), endpoint=False)
    harm = (
        0.55 * _karplus_strong(329.63, d4, sr, damping=0.996, brightness=0.82, rng=rng)
        + 0.45 * _karplus_strong(659.25, d4, sr, damping=0.994, brightness=0.88, rng=rng)
    )
    env4 = np.minimum(1.0, t4 / 0.002) * np.exp(-7.5 * t4)
    specs.append((
        "kinetic_guitar_harmonic_pluck",
        "kinetic_guitar_harmonic_pluck.wav",
        "objects",
        ["electric", "guitar", "harmonic", "pluck", "bright", "flash", "kinetic", "pop"],
        d4,
        _amp_overdrive(harm * env4, drive=2.2),
    ))

    # 5. Electric guitar bend stinger
    d5 = 0.42
    t5 = np.linspace(0, d5, int(sr * d5), endpoint=False)
    bend_f = 293.66 + (329.63 - 293.66) * (1.0 - np.exp(-7.0 * t5))
    bend_ph = np.cumsum(2 * np.pi * bend_f / sr)
    bend_sig = 0.65 * np.sin(bend_ph) + 0.40 * np.sin(2.0 * bend_ph) + 0.25 * np.sin(3.0 * bend_ph)
    env5 = np.minimum(1.0, t5 / 0.005) * np.exp(-5.0 * t5)
    specs.append((
        "kinetic_guitar_bend_stinger",
        "kinetic_guitar_bend_stinger.wav",
        "impacts",
        ["electric", "guitar", "bend", "stinger", "kinetic", "riff", "impact", "lead"],
        d5,
        _amp_overdrive(bend_sig * env5, drive=4.0),
    ))

    # 6. Kinetic camera flash + shutter snap
    d6 = 0.22
    t6 = np.linspace(0, d6, int(sr * d6), endpoint=False)
    c1 = rng.normal(0, 1, size=t6.size) * np.exp(-85.0 * t6)
    t_c2 = np.maximum(0.0, t6 - 0.042)
    c2 = np.where(t6 >= 0.042, rng.normal(0, 1, size=t6.size) * np.exp(-95.0 * t_c2), 0.0)
    cap_chirp = np.sin(2 * np.pi * (3400.0 * np.exp(-28.0 * t6) + 600.0) * t6) * np.exp(-45.0 * t6)
    thump = np.sin(2 * np.pi * 115.0 * t6) * np.exp(-30.0 * t6)
    shutter_pop = 0.55 * c1 + 0.45 * c2 + 0.30 * cap_chirp + 0.45 * thump
    shutter_pop /= np.max(np.abs(shutter_pop)) or 1.0
    specs.append((
        "kinetic_flash_shutter_pop",
        "kinetic_flash_shutter_pop.wav",
        "objects",
        ["flash", "shutter", "camera", "click", "pop", "kinetic", "snap", "photo"],
        d6,
        shutter_pop,
    ))

    # 7. Kinetic 3-shot DSLR shutter burst
    d7 = 0.30
    t7 = np.linspace(0, d7, int(sr * d7), endpoint=False)
    burst = np.zeros_like(t7)
    for offset in (0.0, 0.095, 0.19):
        dt = np.maximum(0.0, t7 - offset)
        mask = t7 >= offset
        snap = (rng.normal(0, 1, size=t7.size) * np.exp(-90.0 * dt) + 0.45 * np.sin(2 * np.pi * 130.0 * dt) * np.exp(-40.0 * dt))
        burst += np.where(mask, snap, 0.0)
    burst /= np.max(np.abs(burst)) or 1.0
    specs.append((
        "kinetic_shutter_burst",
        "kinetic_shutter_burst.wav",
        "objects",
        ["shutter", "camera", "burst", "motor", "click", "kinetic", "rapid", "snap"],
        d7,
        burst,
    ))

    # 8. Kinetic flash zap impact
    d8 = 0.32
    t8 = np.linspace(0, d8, int(sr * d8), endpoint=False)
    zap = np.sin(2 * np.pi * (2600.0 * np.exp(-22.0 * t8) + 140.0) * t8) * np.exp(-20.0 * t8)
    sub = np.sin(2 * np.pi * (85.0 * np.exp(-5.0 * t8)) * t8) * np.exp(-11.0 * t8)
    flash_zap = 0.45 * zap + 0.70 * sub + 0.25 * rng.normal(0, 1, size=t8.size) * np.exp(-60.0 * t8)
    flash_zap /= np.max(np.abs(flash_zap)) or 1.0
    specs.append((
        "kinetic_flash_zap_hit",
        "kinetic_flash_zap_hit.wav",
        "impacts",
        ["flash", "zap", "light", "impact", "kinetic", "pop", "reveal", "hit"],
        d8,
        flash_zap,
    ))

    # 9. Motion graphics UI pop / cutout blip
    d9 = 0.18
    t9 = np.linspace(0, d9, int(sr * d9), endpoint=False)
    pop_f = 380.0 + 620.0 * (1.0 - np.exp(-45.0 * t9))
    pop_ph = np.cumsum(2 * np.pi * pop_f / sr)
    ui_pop = (0.75 * np.sin(pop_ph) + 0.25 * np.sin(2.0 * pop_ph)) * np.minimum(1.0, t9 / 0.002) * np.exp(-26.0 * t9)
    ui_pop /= np.max(np.abs(ui_pop)) or 1.0
    specs.append((
        "mograph_ui_pop_blip",
        "mograph_ui_pop_blip.wav",
        "objects",
        ["mograph", "ui", "pop", "blip", "bubble", "cutout", "reveal", "clean"],
        d9,
        ui_pop,
    ))

    # 10. Motion graphics HUD / radar scan ping
    d10 = 0.34
    t10 = np.linspace(0, d10, int(sr * d10), endpoint=False)
    ping = (0.70 * np.sin(2 * np.pi * 1320.0 * t10) + 0.30 * np.sin(2 * np.pi * 2640.0 * t10)) * np.minimum(1.0, t10 / 0.004) * np.exp(-9.5 * t10)
    ping /= np.max(np.abs(ping)) or 1.0
    specs.append((
        "mograph_hud_radar_ping",
        "mograph_hud_radar_ping.wav",
        "objects",
        ["mograph", "hud", "radar", "scan", "ping", "tech", "digital", "monitor"],
        d10,
        ping,
    ))

    # 11. Motion graphics rapid data tick burst
    d11 = 0.22
    t11 = np.linspace(0, d11, int(sr * d11), endpoint=False)
    ticks = np.zeros_like(t11)
    for off in (0.0, 0.052, 0.104, 0.156):
        dt = np.maximum(0.0, t11 - off)
        mask = t11 >= off
        tk = (0.65 * np.sin(2 * np.pi * 1950.0 * dt) + 0.35 * rng.normal(0, 1, size=t11.size)) * np.exp(-110.0 * dt)
        ticks += np.where(mask, tk, 0.0)
    ticks /= np.max(np.abs(ticks)) or 1.0
    specs.append((
        "mograph_data_tick_burst",
        "mograph_data_tick_burst.wav",
        "objects",
        ["mograph", "data", "tick", "counter", "digital", "click", "tech", "fast"],
        d11,
        ticks,
    ))

    # 12. Motion graphics paper tear / cutout rip
    d12 = 0.24
    t12 = np.linspace(0, d12, int(sr * d12), endpoint=False)
    raw_rip = rng.normal(0, 1, size=t12.size)
    # High-frequency crispy paper texture envelope
    rip_env = np.minimum(1.0, t12 / 0.008) * np.exp(-11.0 * t12) * (0.6 + 0.4 * np.sin(2 * np.pi * 38.0 * t12))
    rip = (raw_rip - np.convolve(raw_rip, np.ones(12) / 12.0, mode="same")) * rip_env
    rip /= np.max(np.abs(rip)) or 1.0
    specs.append((
        "mograph_paper_cutout_rip",
        "mograph_paper_cutout_rip.wav",
        "objects",
        ["mograph", "paper", "tear", "rip", "cutout", "collage", "texture"],
        d12,
        rip,
    ))

    # 13. Energy charge-up riser
    d13 = 0.38
    t13 = np.linspace(0, d13, int(sr * d13), endpoint=False)
    ef_rise = 160.0 * np.exp(2.2 * (t13 / d13))
    ep_rise = np.cumsum(2 * np.pi * ef_rise / sr)
    e_riser = (0.6 * np.sin(ep_rise) + 0.35 * np.sin(2.0 * ep_rise) + 0.25 * np.sin(3.0 * ep_rise)) * ((t13 / d13) ** 1.4)
    e_riser[-int(0.02 * sr):] *= np.linspace(1.0, 0.0, int(0.02 * sr))
    e_riser /= np.max(np.abs(e_riser)) or 1.0
    specs.append((
        "kinetic_energy_charge_riser",
        "kinetic_energy_charge_riser.wav",
        "cinematic",
        ["energy", "charge", "power", "up", "surge", "electric", "riser", "kinetic", "mograph"],
        d13,
        e_riser,
    ))

    # 14. Energy pulse power hit
    d14 = 0.32
    t14 = np.linspace(0, d14, int(sr * d14), endpoint=False)
    arc = np.sin(2 * np.pi * (950.0 * np.exp(-15.0 * t14) + 110.0) * t14) * np.exp(-13.0 * t14)
    crackle = rng.normal(0, 1, size=t14.size) * np.exp(-42.0 * t14)
    e_hit = 0.65 * arc + 0.45 * np.sin(2 * np.pi * 78.0 * t14) * np.exp(-10.0 * t14) + 0.25 * crackle
    e_hit /= np.max(np.abs(e_hit)) or 1.0
    specs.append((
        "kinetic_energy_pulse_hit",
        "kinetic_energy_pulse_hit.wav",
        "impacts",
        ["energy", "electric", "pulse", "plasma", "impact", "hit", "power", "kinetic", "mograph"],
        d14,
        e_hit,
    ))

    # 15. Energy arc zap spark
    d15 = 0.24
    t15 = np.linspace(0, d15, int(sr * d15), endpoint=False)
    ez_f = 2200.0 * np.exp(-18.0 * t15) + 280.0 + 180.0 * np.sin(2 * np.pi * 55.0 * t15)
    ez_ph = np.cumsum(2 * np.pi * ez_f / sr)
    e_zap = (0.75 * np.sin(ez_ph) + 0.3 * rng.normal(0, 1, size=t15.size)) * np.exp(-18.0 * t15)
    e_zap /= np.max(np.abs(e_zap)) or 1.0
    specs.append((
        "kinetic_energy_arc_zap",
        "kinetic_energy_arc_zap.wav",
        "objects",
        ["energy", "arc", "zap", "spark", "electric", "flash", "mograph", "kinetic"],
        d15,
        e_zap,
    ))

    new_assets: list[SFXAsset] = []
    for asset_id, fname, cat, tags, dur, wav_data in specs:
        fpath = pack_dir / fname
        if not fpath.exists():
            _write_wav_mono(fpath, wav_data.astype(np.float32), sr)
        new_assets.append(
            SFXAsset(
                asset_id=asset_id,
                file_path=str(fpath),
                category=cat,
                tags=tags,
                duration_sec=dur,
                sample_rate=sr,
                licence="CC0-1.0 (Procedural Kinetic Pack)",
                commercial_use=True,
            )
        )

    if index_json and Path(index_json).exists():
        idx_path = Path(index_json)
        existing = json.loads(idx_path.read_text(encoding="utf-8"))
        by_id = {item["asset_id"]: item for item in existing}
        changed = False
        for asset in new_assets:
            if asset.asset_id not in by_id:
                existing.append(asdict(asset))
                changed = True
        if changed:
            idx_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")

    return new_assets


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
