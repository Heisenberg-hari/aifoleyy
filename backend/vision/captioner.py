"""3-pass FP16 BLIP-Large scene analyzer: (1) Ambience, (2) Elements, (3) Actions."""

from __future__ import annotations

import gc
import hashlib
import re
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch
from PIL import Image
from transformers import BlipForConditionalGeneration, BlipProcessor

DEFAULT_VLM_MODEL = "Salesforce/blip-image-captioning-large"

# Stage 1: Environment & Ambience keywords
AMBIENCE_KEYWORDS: dict[str, str] = {
    "ocean": "ocean waves",
    "beach": "ocean waves",
    "sea": "ocean waves",
    "rain": "rain storm",
    "storm": "thunder storm",
    "forest": "forest wind",
    "woods": "forest wind",
    "street": "city traffic",
    "city": "city traffic",
    "house": "wind outdoor",
    "outside": "wind outdoor",
    "porch": "wind outdoor",
    "dark": "room tone",
    "room": "room tone",
    "indoor": "room tone",
    "night": "night crickets",
}

# Stage 2: Scene Elements & Living Things keywords
ELEMENT_KEYWORDS: dict[str, str] = {
    "wave": "ocean waves",
    "waves": "ocean waves",
    "water": "water splash",
    "fire": "fire flame",
    "flame": "fire flame",
    "crowd": "crowd talking",
    "people": "crowd talking",
    "group": "crowd talking",
    "soccer": "crowd cheering",
    "child": "children playing",
    "children": "children playing",
    "dog": "dog bark",
    "horse": "horse hooves",
    "bird": "birds chirping",
    "car": "car engine",
    "truck": "car engine",
    "radar": "radar beep scan",
    "screen": "digital scan beep",
    "monitor": "digital scan beep",
    "poster": "paper cutout whoosh",
    "collage": "paper cutout whoosh",
}

# Stage 3: Action keywords
ACTION_KEYWORDS: dict[str, str] = {
    "walking": "footsteps",
    "walk": "footsteps",
    "running": "footsteps running",
    "run": "footsteps running",
    "door": "door open",
    "opening": "door open",
    "punch": "heavy impact",
    "hit": "heavy impact",
    "explosion": "explosion boom",
    "talking": "crowd talking",
    "cheering": "crowd cheering",
    "flash": "camera flash whoosh",
    "bright": "flash reveal whoosh",
}

SCENE_SFX_KEYWORDS: dict[str, str] = {**AMBIENCE_KEYWORDS, **ELEMENT_KEYWORDS, **ACTION_KEYWORDS}


PERSON_WORDS = ("man", "woman", "person", "people", "boy", "girl", "child", "children", "crowd")


def _match_keywords(text: str, mapping: dict[str, str]) -> list[str]:
    low = text.lower()
    seen: list[str] = []
    for word, sfx in mapping.items():
        if re.search(rf"\b{re.escape(word)}\b", low) and sfx not in seen:
            seen.append(sfx)
    return seen


def has_person(text: str) -> bool:
    """Return True if a caption mentions a person or character."""
    low = text.lower()
    return any(re.search(rf"\b{re.escape(w)}\b", low) for w in PERSON_WORDS)


def caption_to_sfx_keywords(caption: str) -> str:
    """Extract combined SFX-relevant keywords from a caption."""
    return " ".join(_match_keywords(caption, SCENE_SFX_KEYWORDS))


@dataclass(frozen=True)
class SceneStageAnalysis:
    """Structured 3-pass visual understanding for one shot/frame."""

    ambience_caption: str
    elements_caption: str
    action_caption: str
    ambience_queries: list[str]
    element_queries: list[str]
    action_queries: list[str]

    @property
    def summary(self) -> str:
        return f"{self.ambience_caption} | {self.elements_caption} | {self.action_caption}"


class KeyframeCaptioner:
    """Sequential FP16 BLIP-Large analyzer (~900 MB VRAM) for scenes, elements, and actions."""

    def __init__(self, model_id: str = DEFAULT_VLM_MODEL, device: str | None = None) -> None:
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.use_fp16 = self.device.startswith("cuda")
        self.processor = BlipProcessor.from_pretrained(model_id)
        dtype = torch.float16 if self.use_fp16 else torch.float32
        self.model = BlipForConditionalGeneration.from_pretrained(
            model_id, torch_dtype=dtype, low_cpu_mem_usage=False
        ).to(self.device)
        self.model.eval()
        # Several pipeline stages can select the same nearest frame. Keep
        # frame analyses for this run so those duplicates cost no extra passes.
        self._analysis_cache: dict[bytes, SceneStageAnalysis] = {}

    def _generate(self, rgb_uint8: np.ndarray, prompt: str) -> str:
        pil_img = Image.fromarray(rgb_uint8)
        inputs = self.processor(images=pil_img, text=prompt, return_tensors="pt")
        dtype = torch.float16 if self.use_fp16 else torch.float32
        inputs = {
            k: (v.to(self.device, dtype=dtype) if v.is_floating_point() else v.to(self.device))
            for k, v in inputs.items()
        }
        with torch.inference_mode():
            out_ids = self.model.generate(
                **inputs,
                max_new_tokens=28,
                repetition_penalty=1.25,
                no_repeat_ngram_size=3,
            )
        return self.processor.decode(out_ids[0], skip_special_tokens=True).strip()

    def analyze_scene_stages(self, rgb_uint8: np.ndarray) -> SceneStageAnalysis:
        """Run 3 targeted visual passes: (1) Ambience, (2) Elements/Living, (3) Actions."""
        frame = np.ascontiguousarray(rgb_uint8)
        cache_key = hashlib.blake2b(frame.view(np.uint8), digest_size=16).digest()
        cached = self._analysis_cache.get(cache_key)
        if cached is not None:
            return cached
        amb_cap = self._generate(rgb_uint8, "the environment and setting is")
        elem_cap = self._generate(rgb_uint8, "a photo of")
        act_cap = self._generate(rgb_uint8, "the person or object is")

        combined = f"{amb_cap} {elem_cap} {act_cap}"
        analysis = SceneStageAnalysis(
            ambience_caption=amb_cap,
            elements_caption=elem_cap,
            action_caption=act_cap,
            ambience_queries=_match_keywords(combined, AMBIENCE_KEYWORDS),
            element_queries=_match_keywords(combined, ELEMENT_KEYWORDS),
            action_queries=_match_keywords(combined, ACTION_KEYWORDS),
        )
        self._analysis_cache[cache_key] = analysis
        return analysis

    def caption_frame(self, rgb_uint8: np.ndarray, prompt: str = "a photo of") -> str:
        return self.analyze_scene_stages(rgb_uint8).summary

    def caption_keyframes(self, frames: Sequence[np.ndarray]) -> list[str]:
        return [self.caption_frame(f) for f in frames]

    def unload(self) -> None:
        self._analysis_cache.clear()
        del self.model
        del self.processor
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
