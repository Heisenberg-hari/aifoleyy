"""Text-to-SFX generative fallback using AudioLDM (FP16, 4 GB VRAM-safe)."""

from __future__ import annotations

import gc
import hashlib
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

DEFAULT_SFX_GEN_MODEL = "cvssp/audioldm-s-full-v2"
AUDIOLDM_SAMPLE_RATE = 16000


class AudioLDMSFXGenerator:
    """Sequential FP16 AudioLDM generator with attention slicing for 4 GB VRAM."""

    def __init__(
        self,
        model_id: str = DEFAULT_SFX_GEN_MODEL,
        cache_dir: str | Path | None = None,
    ) -> None:
        self.model_id = model_id
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self._pipe = None
        self._load_failed = False

    def _ensure_loaded(self) -> bool:
        if self._load_failed:
            return False
        if self._pipe is not None:
            return True
        try:
            from diffusers import AudioLDMPipeline

            self._pipe = AudioLDMPipeline.from_pretrained(
                self.model_id,
                torch_dtype=self.dtype,
            )
            if self.device == "cuda":
                self._pipe = self._pipe.to("cuda")
                self._pipe.enable_attention_slicing()
            return True
        except Exception:
            self._load_failed = True
            return False

    def generate_sfx(
        self,
        prompt: str,
        out_wav: str | Path,
        duration_sec: float = 2.5,
        num_inference_steps: int = 20,
    ) -> Path | None:
        """Generate a mono 16 kHz WAV sound effect from a text prompt."""
        clean_prompt = f"sound effect of {prompt}, clean studio foley, no music".strip()
        audio_len = max(1.0, min(5.0, float(duration_sec)))

        if self.cache_dir:
            key = hashlib.sha1(f"{clean_prompt}|{audio_len:.1f}".encode("utf-8")).hexdigest()[:16]
            cached = self.cache_dir / f"gen_{key}.wav"
            if cached.exists():
                return cached

        if not self._ensure_loaded():
            return None

        with torch.inference_mode():
            result = self._pipe(
                clean_prompt,
                negative_prompt="music, singing, speech, low quality, distortion, static",
                num_inference_steps=num_inference_steps,
                audio_length_in_s=audio_len,
            )
        audio = np.asarray(result.audios[0], dtype=np.float32)
        target = Path(out_wav)
        if self.cache_dir:
            key = hashlib.sha1(f"{clean_prompt}|{audio_len:.1f}".encode("utf-8")).hexdigest()[:16]
            target = self.cache_dir / f"gen_{key}.wav"
        target.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(target), audio, AUDIOLDM_SAMPLE_RATE)
        return target

    def unload(self) -> None:
        """Free GPU VRAM after generation."""
        if self._pipe is not None:
            del self._pipe
            self._pipe = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
