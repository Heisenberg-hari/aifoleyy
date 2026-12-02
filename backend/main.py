"""AutoFoley AI — Standalone MVP pipeline & FastAPI service."""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Any, Callable

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from backend.audio import AudioLDMSFXGenerator, export_track_stems, mix_sfx_timeline, mux_audio_onto_video, prepare_event_audio
from backend.ingestion import extract_frames
from backend.planner import plan_sound_events
from backend.retrieval import (
    ClapSFXMatcher,
    FeedbackReranker,
    SFXLibraryIndex,
    ensure_kinetic_sfx_pack,
    ensure_starter_sfx_library,
    index_custom_sfx_folder,
    load_freesound_key,
    search_freesound_cc0,
)
from backend.timeline import export_premiere_xml
from backend.vision import KeyframeCaptioner, analyze_visual_cues

ROOT = Path(__file__).resolve().parents[1]


def run_autofoley_pipeline(
    video_path: str | Path,
    out_dir: str | Path,
    preset: str = "balanced",
    sfx_root: str | Path | None = None,
    use_freesound: bool = False,
    custom_sfx_dir: str | Path | None = None,
    use_vlm: bool = False,
    multi_layer: bool = True,
    use_clap: bool = False,
    use_feedback_reranker: bool = True,
    use_generative_sfx: bool = False,
    reusable_sfx_dir: str | Path | None = None,
    clip_in_sec: float | None = None,
    clip_out_sec: float | None = None,
    sequence_fps: float | None = None,
    render_preview: bool = True,
    progress_cb: Callable[[int, str], None] | None = None,
) -> dict[str, Any]:
    """Run the full local-first AutoFoley MVP pipeline on a video file."""
    def _report(pct: int, step: str) -> None:
        if progress_cb is not None:
            progress_cb(pct, step)

    _report(5, "Indexing local SFX library...")
    out_root = Path(out_dir)
    audio_dir = out_root / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    sfx_dir = Path(sfx_root) if sfx_root else (ROOT / "sfx_library")
    if custom_sfx_dir and Path(custom_sfx_dir).exists():
        meta_json = sfx_dir / "metadata" / "custom_index.json"
        if not meta_json.exists():
            index_custom_sfx_folder(custom_sfx_dir, meta_json)
    else:
        meta_json = ensure_starter_sfx_library(sfx_dir)
    ensure_kinetic_sfx_pack(sfx_dir, meta_json)
    sfx_index = SFXLibraryIndex(meta_json)

    reusable_dir = Path(reusable_sfx_dir) if reusable_sfx_dir else (sfx_dir / "reusable_sfx")
    reusable_dir.mkdir(parents=True, exist_ok=True)
    reusable_index: SFXLibraryIndex | None = None
    if any(reusable_dir.glob("*.wav")):
        reusable_meta = reusable_dir / "_index.json"
        index_custom_sfx_folder(reusable_dir, reusable_meta)
        reusable_index = SFXLibraryIndex(reusable_meta)

    _report(15, "Extracting frames & analyzing motion...")
    meta, samples = extract_frames(
        video_path, sample_fps=24.0, target_width=160, in_sec=clip_in_sec, out_sec=clip_out_sec
    )
    if preset in ("fast_paced", "kinetic"):
        cues = analyze_visual_cues(samples, cut_threshold=0.32, motion_z_threshold=1.10, min_gap_sec=0.18)
    elif preset == "sound_engineering":
        cues = analyze_visual_cues(samples, cut_threshold=0.36, motion_z_threshold=1.05, min_gap_sec=0.22)
    else:
        cues = analyze_visual_cues(samples)

    cue_captions: list[str] | None = None
    ambience_caption = ""
    shot_contexts: list[tuple[float, float, str]] = []
    if use_vlm and samples:
        _report(30, "Running BLIP scene & action analysis...")
        _, vlm_samples = extract_frames(
            video_path, sample_fps=2.0, target_width=480, in_sec=clip_in_sec, out_sec=clip_out_sec
        )
        cap_pool = vlm_samples if vlm_samples else samples
        # Build shot intervals from scene_cut timestamps
        cut_times = sorted(
            {round(c.timestamp_sec, 4) for c in cues if c.cue_type == "scene_cut" and 0.3 < c.timestamp_sec < meta.duration_sec - 0.3}
        )
        bounds = [0.0] + cut_times + [round(meta.duration_sec, 4)]
        shot_mid_frames = []
        shot_ranges: list[tuple[float, float]] = []
        for bi in range(len(bounds) - 1):
            s0, s1 = bounds[bi], bounds[bi + 1]
            if s1 - s0 < 0.8:
                continue
            mid_t = 0.5 * (s0 + s1)
            nearest_mid = min(cap_pool, key=lambda s: abs(s.timestamp_sec - mid_t))
            shot_mid_frames.append(nearest_mid.rgb)
            shot_ranges.append((s0, s1))

        key_frames = []
        for cue in cues:
            nearest = min(cap_pool, key=lambda s: abs(s.timestamp_sec - cue.timestamp_sec))
            key_frames.append(nearest.rgb)
        mid_frame = cap_pool[len(cap_pool) // 2].rgb
        cap_model = KeyframeCaptioner()
        try:
            shot_analyses = [cap_model.analyze_scene_stages(f) for f in shot_mid_frames]
            shot_contexts = [(r[0], r[1], a) for r, a in zip(shot_ranges, shot_analyses)]
            # Reuse shot-level analysis for cues inside each shot (avoids 3x redundant BLIP passes per cue)
            if shot_contexts:
                cue_captions = []
                for cue in cues:
                    matched = next(
                        (a.summary for s0, s1, a in shot_contexts if s0 <= cue.timestamp_sec <= s1),
                        shot_contexts[0][2].summary,
                    )
                    cue_captions.append(matched)
                ambience_caption = shot_contexts[0][2].summary
            else:
                ambience_caption = cap_model.caption_frame(mid_frame)
                cue_captions = [ambience_caption for _ in cues]
        finally:
            cap_model.unload()

    _report(50, "Planning 4-stage sound events...")
    events = plan_sound_events(
        cues,
        duration_sec=meta.duration_sec,
        preset=preset,
        cue_captions=cue_captions,
        ambience_caption=ambience_caption,
        multi_layer=multi_layer,
        shot_contexts=shot_contexts,
    )

    fs_key = load_freesound_key() if use_freesound else None
    fs_cache = sfx_dir / "freesound_cache"
    fs_query_cache: dict[str, list] = {}

    # Prefer curated local studio pack (KAVANGUN SFX if indexed, else wyzowl) for risers/booms/whooshes
    custom_meta = sfx_dir / "metadata" / "custom_index.json"
    cinematic_index = SFXLibraryIndex(custom_meta) if custom_meta.exists() else sfx_index
    cinematic_types = {"riser", "sub_boom", "transition_whoosh", "action_impact"}

    _report(65, "Matching SFX with CLAP & ML reranker...")
    reranker = FeedbackReranker(sfx_dir / "feedback") if use_feedback_reranker else None
    clap_matcher = ClapSFXMatcher(cache_path=sfx_dir / "metadata" / "clap_audio_cache.npz") if use_clap else None

    import hashlib
    from backend.audio.processor import _load_audio_mono, find_envelope_peak_sec
    shared_cache_dir = reusable_dir / "cache"
    shared_cache_dir.mkdir(parents=True, exist_ok=True)
    manifest_events: list[dict[str, Any]] = []
    asset_use_counts: dict[str, int] = {}
    recent_asset_ids: list[str] = []
    recent_families: list[str] = []
    last_flash_time: float = -999.0
    max_asset_repeats = 4 if preset == "kinetic" else (6 if preset == "fast_paced" else 999)
    pitch_variations = (0.0, -1.8, 2.2, -3.2)

    def _sfx_family(tags: list[str], aid: str) -> str:
        text = f"{aid} {' '.join(tags)}".lower()
        for fam in ("flash", "shutter", "guitar", "energy", "mograph", "glitch", "whoosh", "riser", "sub"):
            if fam in text:
                return fam
        return "other"

    fallback_gen_events: list[tuple[int, Any, float]] = []
    try:
        for ev in events:
            # Sound-engineer pacing: leave breathing room ("1 vitu onnu") on rapid back-to-back flashes
            if preset in ("kinetic", "fast_paced") and "flash_shutter" in ev.layers:
                if ev.start_time - last_flash_time < 0.42:
                    continue
                last_flash_time = ev.start_time
            candidates = []
            search_k = 24 if preset in ("kinetic", "fast_paced") else 8
            if fs_key and ev.event_type not in cinematic_types:
                if ev.retrieval_query not in fs_query_cache:
                    try:
                        fs_query_cache[ev.retrieval_query] = search_freesound_cc0(
                            ev.retrieval_query, cache_dir=fs_cache, api_key=fs_key, limit=3
                        )
                    except Exception:
                        fs_query_cache[ev.retrieval_query] = []
                candidates = fs_query_cache[ev.retrieval_query]
            if not candidates:
                active_idx = cinematic_index if ev.event_type in cinematic_types else sfx_index
                candidates = active_idx.search(ev.retrieval_query, category=ev.category, top_k=search_k)
            if reusable_index is not None and preset != "kinetic":
                reused = reusable_index.search(ev.retrieval_query, category=ev.category, top_k=2)
                seen_ids = {c.asset_id for c in candidates}
                candidates = list(candidates) + [r for r in reused if r.asset_id not in seen_ids]
            if preset in ("kinetic", "fast_paced") and candidates:
                under_cap = [c for c in candidates if asset_use_counts.get(c.asset_id, 0) < max_asset_repeats]
                if not under_cap:
                    # Pull a broader distinct pool from the same category/style so no SFX repeats > max_asset_repeats
                    active_idx = cinematic_index if ev.event_type in cinematic_types else sfx_index
                    broad_q = {
                        "riser": "riser sweep scrape charge",
                        "sub_boom": "boom bass sub impact hit",
                        "transition_whoosh": "whoosh swipe shutter glitch flash",
                        "action_impact": "impact hit guitar flash energy glitch",
                        "movement_foley": "shutter camera click glitch flash guitar",
                    }.get(ev.event_type, ev.retrieval_query)
                    broader = active_idx.search(broad_q, category=ev.category, top_k=40)
                    under_cap = [c for c in broader if asset_use_counts.get(c.asset_id, 0) < max_asset_repeats]
                    if not under_cap:
                        # Last resort: any asset in the entire library under cap
                        under_cap = [c for c in active_idx.assets if asset_use_counts.get(c.asset_id, 0) < max_asset_repeats]
                if under_cap:
                    candidates = under_cap
            if not candidates:
                if use_generative_sfx:
                    dur = max(0.15, ev.end_time - ev.start_time)
                    fallback_gen_events.append((len(manifest_events), ev, dur))
                    manifest_events.append({})
                continue

            semantic_query = f"{ev.retrieval_query} {ev.visual_caption}".strip() if ev.visual_caption else ev.retrieval_query
            clap_scores = clap_matcher.score_candidates(semantic_query, candidates) if clap_matcher else [0.0] * len(candidates)

            best_idx = 0
            best_score = -1e9
            for ci, cand in enumerate(candidates):
                fb_score = (
                    reranker.score_asset(
                        event_type=ev.event_type,
                        visual_caption=ev.visual_caption,
                        retrieval_query=ev.retrieval_query,
                        asset_id=cand.asset_id,
                        asset_tags=cand.tags,
                    )
                    if reranker
                    else 0.0
                )
                uses = asset_use_counts.get(cand.asset_id, 0)
                diversity_pen = (-0.45 if preset in ("kinetic", "fast_paced", "sound_engineering") else -0.12) * uses
                repeat_pen = -5.0 if cand.asset_id in recent_asset_ids else 0.0
                cand_fam = _sfx_family(cand.tags, cand.asset_id)
                fam_pen = 0.0
                if preset in ("kinetic", "fast_paced", "sound_engineering") and recent_families:
                    if len(recent_families) >= 2 and recent_families[-1] == cand_fam and recent_families[-2] == cand_fam:
                        fam_pen = -4.0  # Never >2 consecutive from same family
                    elif recent_families[-1] == cand_fam:
                        fam_pen = -1.5  # Encourage alternating ("1 vitu onnu")
                total_score = clap_scores[ci] + fb_score + diversity_pen + repeat_pen + fam_pen
                if total_score > best_score:
                    best_score = total_score
                    best_idx = ci

            if (
                use_generative_sfx
                and use_clap
                and ev.event_type not in cinematic_types
                and clap_scores[best_idx] < 0.12
            ):
                dur = max(0.15, ev.end_time - ev.start_time)
                fallback_gen_events.append((len(manifest_events), ev, dur))
                manifest_events.append({})
                continue

            asset = candidates[best_idx]
            prev_uses = asset_use_counts.get(asset.asset_id, 0)
            asset_use_counts[asset.asset_id] = prev_uses + 1
            recent_asset_ids = (recent_asset_ids + [asset.asset_id])[-2:]
            recent_families = (recent_families + [_sfx_family(asset.tags, asset.asset_id)])[-2:]
            pitch_st = (
                pitch_variations[prev_uses % len(pitch_variations)]
                if ev.event_type not in ("room_ambience", "sub_boom")
                else 0.0
            )
            dur = max(0.15, ev.end_time - ev.start_time)
            q_slug = "_".join((ev.retrieval_query or ev.event_type).split()[:3])
            q_slug = "".join(c if c.isalnum() or c == "_" else "_" for c in q_slug).strip("_")
            aid_slug = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in asset.asset_id).strip("_")[:24]
            spec_sig = f"{round(dur, 2)}_{round(ev.target_db, 1)}_{round(pitch_st, 1)}_{round(ev.highpass_hz or 0.0, 0)}_{int(ev.event_type == 'riser')}"
            spec_hash = hashlib.md5(spec_sig.encode("utf-8")).hexdigest()[:6]
            out_wav = shared_cache_dir / f"{q_slug}_{aid_slug}_{spec_hash}.wav"
            if out_wav.exists():
                if ev.event_type == "transition_whoosh":
                    _s, _sr = _load_audio_mono(out_wav)
                    peak_offset = find_envelope_peak_sec(_s, _sr) if _s.size else 0.0
                else:
                    peak_offset = 0.0
            else:
                _, peak_offset = prepare_event_audio(
                    asset.file_path,
                    out_wav,
                    target_duration_sec=dur,
                    target_db=ev.target_db,
                    fade_in_ms=45.0 if ev.event_type != "sub_boom" else 10.0,
                    fade_out_ms=20.0 if ev.event_type == "riser" else 60.0,
                    trim_silence=(ev.event_type not in ("room_ambience", "riser")),
                    highpass_hz=ev.highpass_hz,
                    align_end=(ev.event_type == "riser"),
                    pitch_semitones=pitch_st,
                )
            record = ev.to_dict()
            # Peak-align whooshes/transitions so their loudest crest lands on the cut frame
            if ev.event_type == "transition_whoosh":
                aligned_start = max(0.0, round(ev.onset_time - peak_offset, 4))
                record["start_time"] = aligned_start
                record["end_time"] = round(min(meta.duration_sec, aligned_start + dur), 4)
            record["peak_offset_sec"] = peak_offset
            record["selected_asset"] = {
                "asset_id": asset.asset_id,
                "licence": asset.licence,
                "output_wav": str(out_wav),
                "tags": asset.tags,
                "match_score": round(float(best_score), 4),
            }
            manifest_events.append(record)
    finally:
        if clap_matcher is not None:
            clap_matcher.unload()

    if fallback_gen_events:
        sfx_gen = AudioLDMSFXGenerator(cache_dir=sfx_dir / "generated_sfx")
        try:
            for slot_idx, ev, dur in fallback_gen_events:
                out_wav = audio_dir / f"{ev.event_id}_{ev.event_type}.wav"
                gen_path = sfx_gen.generate_sfx(ev.retrieval_query or ev.description, out_wav, duration_sec=min(5.0, dur))
                if gen_path is None:
                    continue
                _, peak_offset = prepare_event_audio(
                    gen_path,
                    out_wav,
                    target_duration_sec=dur,
                    target_db=ev.target_db,
                    fade_in_ms=45.0,
                    fade_out_ms=60.0,
                    trim_silence=(ev.event_type != "room_ambience"),
                    highpass_hz=ev.highpass_hz,
                )
                record = ev.to_dict()
                record["peak_offset_sec"] = peak_offset
                record["selected_asset"] = {
                    "asset_id": f"audioldm_{ev.event_id}",
                    "licence": "Generated (AudioLDM)",
                    "output_wav": str(out_wav),
                    "tags": ["generated", "audioldm"],
                    "match_score": 0.0,
                }
                manifest_events[slot_idx] = record
        finally:
            sfx_gen.unload()
        manifest_events = [m for m in manifest_events if m]

    _report(88, "Preparing individual SFX clips & Premiere timeline...")
    track_stems: dict[str, str] = {}
    mixed_wav: Path | None = None
    preview_mp4: Path | None = None
    if render_preview:
        track_stems = export_track_stems(manifest_events, meta.duration_sec, out_root / "tracks")
        mixed_wav = mix_sfx_timeline(manifest_events, meta.duration_sec, out_root / "mixed_sfx.wav")
        preview_mp4 = mux_audio_onto_video(video_path, mixed_wav, out_root / "preview_with_sfx.mp4")
    premiere_xml = export_premiere_xml(
        manifest_events,
        fps=float(sequence_fps) if (sequence_fps and sequence_fps > 0) else meta.fps,
        duration_sec=meta.duration_sec,
        out_xml=out_root / "timeline_premiere.xml",
    )

    manifest = {
        "video": {
            "path": meta.path,
            "fps": meta.fps,
            "duration_sec": meta.duration_sec,
            "resolution": [meta.width, meta.height],
        },
        "preset": preset,
        "event_count": len(manifest_events),
        "reusable_sfx_dir": str(reusable_dir),
        "track_stems": track_stems,
        "mixed_audio_wav": str(mixed_wav) if mixed_wav else "",
        "preview_video_mp4": str(preview_mp4) if preview_mp4 else "",
        "premiere_xml": str(premiere_xml),
        "events": manifest_events,
    }
    manifest_path = out_root / "event_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    manifest["manifest_path"] = str(manifest_path)
    _report(100, "Completed.")
    return manifest


class ProcessVideoRequest(BaseModel):
    video_path: str = Field(..., description="Local path to input video clip")
    out_dir: str = Field(str(ROOT / "data" / "manifests" / "latest"))
    preset: str = Field("balanced", pattern="^(feel_good|natural|balanced|cinematic|fast_paced|kinetic|sound_engineering|stylised)$")
    use_freesound: bool = False
    custom_sfx_dir: str | None = None
    use_vlm: bool = False
    multi_layer: bool = True
    use_clap: bool = False
    reusable_sfx_dir: str | None = None
    clip_in_sec: float | None = None
    clip_out_sec: float | None = None
    sequence_fps: float | None = None
    render_preview: bool = True
    job_id: str | None = None


_JOB_PROGRESS: dict[str, dict[str, Any]] = {}


class FeedbackRequest(BaseModel):
    clip_name: str
    event_id: str
    event_type: str
    visual_caption: str = ""
    retrieval_query: str = ""
    asset_id: str
    asset_tags: list[str] = Field(default_factory=list)
    label: int = Field(..., ge=0, le=1)
    preset: str = "balanced"


class GenerateSFXRequest(BaseModel):
    prompt: str = Field(..., min_length=2, description="Text description of SFX to generate")
    duration_sec: float = Field(2.5, ge=1.0, le=5.0)
    reusable_sfx_dir: str | None = None


class PluginAuthRequest(BaseModel):
    session_id: str = Field(..., min_length=4, max_length=128)
    uid: str = Field(..., min_length=1, max_length=128)
    email: str = ""


_PLUGIN_AUTH_SESSIONS: dict[str, dict[str, str]] = {}


app = FastAPI(title="AutoFoley AI Backend", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/progress/{job_id}")
def get_progress(job_id: str) -> dict[str, Any]:
    return _JOB_PROGRESS.get(job_id, {"percent": 0, "step": "Queued..."})


@app.post("/process-video")
def process_video(req: ProcessVideoRequest) -> dict[str, Any]:
    vp = Path(req.video_path)
    if not vp.exists():
        raise HTTPException(status_code=404, detail=f"Video not found: {vp}")

    def _on_progress(pct: int, step: str) -> None:
        if req.job_id:
            _JOB_PROGRESS[req.job_id] = {"percent": pct, "step": step}

    out_dir_target = Path(req.out_dir)
    if not req.render_preview and out_dir_target == (ROOT / "data" / "manifests" / "latest"):
        out_dir_target = ROOT / "data" / "manifests" / f"ppro_{int(time.time() * 1000)}"

    try:
        return run_autofoley_pipeline(
            vp,
            out_dir_target,
            preset=req.preset,
            use_freesound=req.use_freesound,
            custom_sfx_dir=req.custom_sfx_dir,
            use_vlm=req.use_vlm,
            multi_layer=req.multi_layer,
            use_clap=req.use_clap,
            reusable_sfx_dir=req.reusable_sfx_dir,
            clip_in_sec=req.clip_in_sec,
            clip_out_sec=req.clip_out_sec,
            sequence_fps=req.sequence_fps,
            render_preview=req.render_preview,
            progress_cb=_on_progress,
        )
    except Exception as exc:
        if req.job_id:
            _JOB_PROGRESS[req.job_id] = {"percent": 0, "step": f"Error: {exc}"}
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/plugin-auth")
def save_plugin_auth(req: PluginAuthRequest) -> dict[str, bool]:
    _PLUGIN_AUTH_SESSIONS[req.session_id] = {"uid": req.uid, "email": req.email}
    return {"ok": True}


@app.get("/plugin-auth/{session_id}")
def poll_plugin_auth(session_id: str) -> dict[str, Any]:
    data = _PLUGIN_AUTH_SESSIONS.pop(session_id, None)
    if not data:
        return {"authenticated": False}
    return {"authenticated": True, **data}


@app.post("/feedback")
def log_feedback(req: FeedbackRequest) -> dict[str, Any]:
    reranker = FeedbackReranker(ROOT / "sfx_library" / "feedback")
    return reranker.log_feedback(
        clip_name=req.clip_name,
        event_id=req.event_id,
        event_type=req.event_type,
        visual_caption=req.visual_caption,
        retrieval_query=req.retrieval_query,
        asset_id=req.asset_id,
        asset_tags=req.asset_tags,
        label=req.label,
        preset=req.preset,
    )


@app.post("/generate-sfx")
def generate_sfx_from_text(req: GenerateSFXRequest) -> dict[str, Any]:
    target_dir = Path(req.reusable_sfx_dir) if req.reusable_sfx_dir else (ROOT / "sfx_library" / "reusable_sfx")
    target_dir.mkdir(parents=True, exist_ok=True)
    slug = "".join(c if c.isalnum() else "_" for c in req.prompt.lower()).strip("_")[:36] or "custom_sfx"
    out_wav = target_dir / f"gen_{slug}.wav"

    # Try local AudioLDM first if cached; otherwise fall back to Freesound/local SFX + CLAP
    gen = AudioLDMSFXGenerator(cache_dir=target_dir)
    generated: Path | None = None
    try:
        generated = gen.generate_sfx(req.prompt, out_wav, duration_sec=req.duration_sec)
    except Exception:
        generated = None
    finally:
        gen.unload()

    if generated is not None and generated.exists():
        return {
            "ok": True,
            "asset_id": generated.stem,
            "wav_path": str(generated),
            "prompt": req.prompt,
            "duration_sec": req.duration_sec,
        }

    # Fast fallback: search Freesound CC0 + local SFX library
    sfx_dir = ROOT / "sfx_library"
    candidates = []
    fs_key = load_freesound_key()
    if fs_key:
        try:
            candidates = search_freesound_cc0(req.prompt, cache_dir=sfx_dir / "freesound_cache", api_key=fs_key, limit=6)
        except Exception:
            candidates = []
    if not candidates:
        custom_meta = sfx_dir / "metadata" / "custom_index.json"
        meta_json = custom_meta if custom_meta.exists() else ensure_starter_sfx_library(sfx_dir)
        candidates = SFXLibraryIndex(meta_json).search(req.prompt, top_k=6)
    if not candidates:
        raise HTTPException(status_code=404, detail=f"No SFX found for '{req.prompt}'.")

    best_asset = candidates[0]
    prepare_event_audio(
        best_asset.file_path,
        out_wav,
        target_duration_sec=req.duration_sec,
        target_db=-14.0,
        trim_silence=True,
    )
    return {
        "ok": True,
        "asset_id": best_asset.asset_id,
        "wav_path": str(out_wav),
        "prompt": req.prompt,
        "duration_sec": req.duration_sec,
    }
