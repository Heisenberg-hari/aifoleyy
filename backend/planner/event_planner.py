"""4-stage sound-event planner: (1) Ambience, (2) Elements, (3) Actions, (4) Transitions."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Sequence

from backend.vision.captioner import (
    ACTION_KEYWORDS,
    AMBIENCE_KEYWORDS,
    ELEMENT_KEYWORDS,
    SceneStageAnalysis,
    _match_keywords,
    caption_to_sfx_keywords,
    has_person,
)
from backend.vision.motion_analysis import VisualCue

TRACK_AMBIENCE = "Audio 2 - Ambience"
TRACK_FOLEY = "Audio 3 - Foley"
TRACK_HERO = "Audio 4 - Hero SFX"
TRACK_TRANSITIONS = "Audio 5 - Transitions & Weight"

STYLE_PRESETS = {
    "feel_good": {"gain_offset_db": -2.0, "whoosh_pre_roll": 0.08, "include_transitions": True, "stack_layers": False, "soft_only": True},
    "natural": {"gain_offset_db": -3.0, "whoosh_pre_roll": 0.05, "include_transitions": False, "stack_layers": False, "soft_only": True},
    "balanced": {"gain_offset_db": -1.5, "whoosh_pre_roll": 0.10, "include_transitions": True, "stack_layers": False, "soft_only": False},
    "cinematic": {"gain_offset_db": 0.0, "whoosh_pre_roll": 0.15, "include_transitions": True, "stack_layers": True, "soft_only": False},
    "fast_paced": {"gain_offset_db": 0.5, "whoosh_pre_roll": 0.05, "include_transitions": True, "stack_layers": True, "soft_only": False},
    "kinetic": {"gain_offset_db": 0.8, "whoosh_pre_roll": 0.04, "include_transitions": True, "stack_layers": True, "soft_only": False},
    "stylised": {"gain_offset_db": 1.0, "whoosh_pre_roll": 0.18, "include_transitions": True, "stack_layers": True, "soft_only": False},
}


@dataclass(frozen=True)
class SoundEvent:
    """Structured 5-track sound-event record with dB target and EQ."""

    event_id: str
    track: str
    start_time: float
    onset_time: float
    end_time: float
    event_type: str
    category: str
    description: str
    style: str
    intensity: float
    target_db: float
    highpass_hz: float | None
    confidence: float
    retrieval_query: str
    generation_prompt: str
    layers: list[str]
    visual_caption: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def _merge_spans(spans: list[tuple[float, float, str, str]]) -> list[tuple[float, float, str, str]]:
    """Merge consecutive (start, end, query, caption) spans with the same query."""
    if not spans:
        return []
    merged: list[tuple[float, float, str, str]] = [spans[0]]
    for s0, s1, q, cap in spans[1:]:
        p0, p1, pq, pcap = merged[-1]
        if q == pq and abs(s0 - p1) <= 0.1:
            merged[-1] = (p0, s1, pq, pcap)
        else:
            merged.append((s0, s1, q, cap))
    return merged


def plan_sound_events(
    cues: Sequence[VisualCue],
    duration_sec: float,
    preset: str = "balanced",
    min_confidence: float = 0.55,
    cue_captions: Sequence[str] | None = None,
    ambience_caption: str = "",
    multi_layer: bool = True,
    j_cut_sec: float = 0.33,
    shot_contexts: Sequence[tuple[float, float, str | SceneStageAnalysis]] | None = None,
) -> list[SoundEvent]:
    """Execute 4 stages in order: Ambience -> Scene Elements -> Actions -> Transitions."""
    cfg = STYLE_PRESETS.get(preset, STYLE_PRESETS["balanced"])
    do_stack = multi_layer and cfg["stack_layers"]
    soft_only = cfg.get("soft_only", False)
    is_kinetic = preset == "kinetic"
    is_fast = preset in ("fast_paced", "kinetic")
    db_off = cfg["gain_offset_db"]
    events: list[SoundEvent] = []
    idx = 1

    # Normalize shot_contexts into (start, end, SceneStageAnalysis)
    parsed_shots: list[tuple[float, float, SceneStageAnalysis]] = []
    for s0, s1, ctx in shot_contexts or []:
        if isinstance(ctx, SceneStageAnalysis):
            parsed_shots.append((s0, s1, ctx))
        else:
            parsed_shots.append(
                (
                    s0,
                    s1,
                    SceneStageAnalysis(
                        ambience_caption=ctx,
                        elements_caption=ctx,
                        action_caption=ctx,
                        ambience_queries=_match_keywords(ctx, AMBIENCE_KEYWORDS),
                        element_queries=_match_keywords(ctx, ELEMENT_KEYWORDS),
                        action_queries=_match_keywords(ctx, ACTION_KEYWORDS),
                    ),
                )
            )

    all_caps = " ".join(
        [ambience_caption] + list(cue_captions or []) + [sc.summary for _, _, sc in parsed_shots]
    ).lower()
    is_calm_scene = any(w in all_caps for w in ("beach", "ocean", "sunset", "park", "garden", "soccer"))

    # =========================================================================
    # STAGE 1: Scene Ambience (per scene, spanning scene_start -> scene_end)
    # =========================================================================
    amb_spans: list[tuple[float, float, str, str]] = []
    for s0, s1, sc in parsed_shots:
        if sc.ambience_queries:
            amb_spans.append((s0, s1, sc.ambience_queries[0], sc.ambience_caption))
    for s0, s1, q, cap in _merge_spans(amb_spans):
        events.append(
            SoundEvent(
                event_id=f"event_{idx:04d}",
                track=TRACK_AMBIENCE,
                start_time=round(s0, 4),
                onset_time=round(s0, 4),
                end_time=round(s1, 4),
                event_type="room_ambience",
                category="environment",
                description=f"Stage 1 Scene Ambience ({q})",
                style=preset,
                intensity=0.60,
                target_db=round((-24.0 if is_kinetic else -17.0) + db_off, 1),
                highpass_hz=120.0 if is_kinetic else 85.0,
                confidence=0.92,
                retrieval_query=q,
                generation_prompt=f"Scene ambience: {cap}",
                layers=["ambience_bed"],
                visual_caption=cap,
            )
        )
        idx += 1

    # =========================================================================
    # STAGE 2: Scene Elements & Living Things (spanning scene_start -> scene_end)
    # =========================================================================
    elem_spans: list[tuple[float, float, str, str]] = []
    for s0, s1, sc in parsed_shots:
        for eq in sc.element_queries[:2]:
            elem_spans.append((s0, s1, eq, sc.elements_caption))
    for s0, s1, q, cap in _merge_spans(elem_spans):
        events.append(
            SoundEvent(
                event_id=f"event_{idx:04d}",
                track=TRACK_FOLEY,
                start_time=round(s0, 4),
                onset_time=round(s0, 4),
                end_time=round(s1, 4),
                event_type="movement_foley",
                category="movement",
                description=f"Stage 2 Scene Element ({q})",
                style=preset,
                intensity=0.55,
                target_db=round(-19.5 + db_off, 1),
                highpass_hz=85.0,
                confidence=0.88,
                retrieval_query=q,
                generation_prompt=f"Scene element audio: {cap}",
                layers=["scene_element"],
                visual_caption=cap,
            )
        )
        idx += 1

    # =========================================================================
    # STAGE 3: Element Actions (within each scene + motion/impact cues)
    # =========================================================================
    for s0, s1, sc in parsed_shots:
        for aq in sc.action_queries[:2]:
            if (is_calm_scene or soft_only) and any(b in aq for b in ("explosion", "gunshot")):
                continue
            events.append(
                SoundEvent(
                    event_id=f"event_{idx:04d}",
                    track=TRACK_FOLEY,
                    start_time=round(s0, 4),
                    onset_time=round(s0, 4),
                    end_time=round(min(s1, s0 + 2.5), 4),
                    event_type="movement_foley",
                    category="movement",
                    description=f"Stage 3 Element Action ({aq})",
                    style=preset,
                    intensity=0.60,
                    target_db=round(-20.0 + db_off, 1),
                    highpass_hz=85.0,
                    confidence=0.88,
                    retrieval_query=aq,
                    generation_prompt=f"Element action: {sc.action_caption}",
                    layers=["element_action"],
                    visual_caption=sc.action_caption,
                )
            )
            idx += 1

    for cue_i, cue in enumerate(cues):
        if cue.confidence < min_confidence or cue.cue_type == "scene_cut":
            continue
        if cue.cue_type == "sustained_motion":
            # Pair sustained moderate motion with person-present shots to generate footsteps
            mid_c = 0.5 * (cue.timestamp_sec + cue.end_sec)
            matched_shot = next(
                ((s0, s1, sc) for s0, s1, sc in parsed_shots if s0 <= mid_c <= s1),
                None,
            )
            shot_cap = matched_shot[2].summary if matched_shot else ambience_caption
            if has_person(shot_cap) or not parsed_shots:
                events.append(
                    SoundEvent(
                        event_id=f"event_{idx:04d}",
                        track=TRACK_FOLEY,
                        start_time=cue.timestamp_sec,
                        onset_time=cue.timestamp_sec,
                        end_time=min(duration_sec, cue.end_sec),
                        event_type="movement_foley",
                        category="movement",
                        description="Stage 3 Character Walking (footsteps)",
                        style=preset,
                        intensity=round(min(1.0, cue.intensity), 3),
                        target_db=round(-19.0 + db_off, 1),
                        highpass_hz=90.0,
                        confidence=cue.confidence,
                        retrieval_query="footsteps walking",
                        generation_prompt=f"Walking footsteps: {shot_cap}",
                        layers=["footsteps"],
                        visual_caption=shot_cap,
                    )
                )
                idx += 1
            continue
        cap = cue_captions[cue_i] if (cue_captions and cue_i < len(cue_captions)) else ""
        scene_kw = caption_to_sfx_keywords(cap)
        if is_calm_scene or soft_only:
            for bad in ("gunshot", "explosion", "metal", "clash", "blade"):
                scene_kw = scene_kw.replace(bad, "").strip()
        scaled_int = round(min(1.0, cue.intensity), 3)

        if cue.cue_type == "impact_peak" and not soft_only:
            if is_kinetic:
                events.append(
                    SoundEvent(
                        event_id=f"event_{idx:04d}",
                        track=TRACK_FOLEY,
                        start_time=cue.timestamp_sec,
                        onset_time=cue.timestamp_sec,
                        end_time=min(duration_sec, round(cue.timestamp_sec + 0.25, 4)),
                        event_type="movement_foley",
                        category="objects",
                        description="Stage 3 Kinetic Shutter Pop",
                        style=preset,
                        intensity=scaled_int,
                        target_db=round(-17.0 + db_off, 1),
                        highpass_hz=180.0,
                        confidence=cue.confidence,
                        retrieval_query="camera shutter click pop",
                        generation_prompt=f"Kinetic shutter click: {cap}",
                        layers=["shutter_pop"],
                        visual_caption=cap,
                    )
                )
                idx += 1
            events.append(
                SoundEvent(
                    event_id=f"event_{idx:04d}",
                    track=TRACK_HERO,
                    start_time=cue.timestamp_sec,
                    onset_time=cue.timestamp_sec,
                    end_time=min(duration_sec, round(cue.timestamp_sec + 0.40, 4)) if is_fast else min(duration_sec, cue.end_sec),
                    event_type="action_impact",
                    category="impacts",
                    description="Stage 3 Hero Action Impact",
                    style=preset,
                    intensity=scaled_int,
                    target_db=round(-12.0 + db_off, 1),
                    highpass_hz=None,
                    confidence=cue.confidence,
                    retrieval_query=(f"flash reveal hit {scene_kw}".strip() if is_fast else f"heavy impact hit {scene_kw}".strip()),
                    generation_prompt=f"Physical impact: {cap}",
                    layers=["impact_hit"],
                    visual_caption=cap,
                )
            )
            idx += 1
        elif cue.cue_type == "motion_burst" and (cue_captions is None or scene_kw or is_fast):
            onset = max(0.0, round(cue.timestamp_sec - cfg["whoosh_pre_roll"] * 0.5, 4))
            foley_q = " ".join(scene_kw.split()[:2]) if scene_kw else ("short whoosh swipe" if is_fast else "movement swing whoosh foley")
            events.append(
                SoundEvent(
                    event_id=f"event_{idx:04d}",
                    track=TRACK_FOLEY,
                    start_time=onset,
                    onset_time=cue.timestamp_sec,
                    end_time=min(duration_sec, cue.end_sec),
                    event_type="movement_foley",
                    category="movement",
                    description="Stage 3 Motion Action Foley",
                    style=preset,
                    intensity=scaled_int,
                    target_db=round(-22.0 + db_off, 1),
                    highpass_hz=85.0,
                    confidence=cue.confidence,
                    retrieval_query=foley_q,
                    generation_prompt=f"Action foley: {cap}",
                    layers=["movement_swing"],
                    visual_caption=cap,
                )
            )
            idx += 1

    # =========================================================================
    # STAGE 4: Transitions (placed LAST on scene cuts)
    # =========================================================================
    for cue_i, cue in enumerate(cues):
        if cue.confidence < min_confidence or cue.cue_type != "scene_cut" or not cfg["include_transitions"]:
            continue
        cap = cue_captions[cue_i] if (cue_captions and cue_i < len(cue_captions)) else ""
        scaled_int = round(min(1.0, cue.intensity), 3)

        riser_pre = 0.35 if is_fast else 1.0
        if do_stack and cue.timestamp_sec >= riser_pre:
            events.append(
                SoundEvent(
                    event_id=f"event_{idx:04d}",
                    track=TRACK_TRANSITIONS,
                    start_time=round(cue.timestamp_sec - riser_pre, 4),
                    onset_time=cue.timestamp_sec,
                    end_time=cue.timestamp_sec,
                    event_type="riser",
                    category="cinematic",
                    description="Stage 4 Pre-cut Riser",
                    style=preset,
                    intensity=0.65,
                    target_db=round(-17.5 + db_off, 1),
                    highpass_hz=85.0,
                    confidence=cue.confidence,
                    retrieval_query="riser tonal warm",
                    generation_prompt=f"Riser: {cap}",
                    layers=["riser"],
                    visual_caption=cap,
                )
            )
            idx += 1

        onset = max(0.0, round(cue.timestamp_sec - cfg["whoosh_pre_roll"], 4))
        whoosh_end = min(duration_sec, round(cue.timestamp_sec + 0.22, 4)) if is_fast else min(duration_sec, cue.end_sec)
        whoosh_q = "soft slow whoosh" if soft_only else ("short whoosh swipe" if is_fast else "cinematic transition whoosh sweep")
        events.append(
            SoundEvent(
                event_id=f"event_{idx:04d}",
                track=TRACK_TRANSITIONS,
                start_time=onset,
                onset_time=cue.timestamp_sec,
                end_time=whoosh_end,
                event_type="transition_whoosh",
                category="cinematic",
                description="Stage 4 Cut Transition Whoosh",
                style=preset,
                intensity=scaled_int,
                target_db=round((-26.0 if soft_only else -19.0) + db_off, 1),
                highpass_hz=85.0,
                confidence=cue.confidence,
                retrieval_query=whoosh_q,
                generation_prompt=f"Transition whoosh: {cap}",
                layers=["whoosh"],
                visual_caption=cap,
            )
        )
        idx += 1

        if do_stack and cue.timestamp_sec + 0.2 <= duration_sec:
            boom_dur = 0.40 if is_fast else 1.1
            events.append(
                SoundEvent(
                    event_id=f"event_{idx:04d}",
                    track=TRACK_TRANSITIONS,
                    start_time=cue.timestamp_sec,
                    onset_time=cue.timestamp_sec,
                    end_time=min(duration_sec, round(cue.timestamp_sec + boom_dur, 4)),
                    event_type="sub_boom",
                    category="impacts",
                    description="Stage 4 Post-cut Sub-Boom",
                    style=preset,
                    intensity=0.85,
                    target_db=round(-12.0 + db_off, 1),
                    highpass_hz=None,
                    confidence=cue.confidence,
                    retrieval_query="boom bass sub hit",
                    generation_prompt=f"Sub-boom: {cap}",
                    layers=["sub_boom"],
                    visual_caption=cap,
                )
            )
            idx += 1

    return events
