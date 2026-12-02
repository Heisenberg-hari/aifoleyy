"""Semantic CLAP (audio-text) SFX matcher with FP16 VRAM management and TF-IDF fallback."""

from __future__ import annotations

import gc
import hashlib
from pathlib import Path
from typing import Sequence

import numpy as np
import soundfile as sf
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from backend.retrieval.sfx_index import SFXAsset

DEFAULT_CLAP_MODEL = "laion/clap-htsat-unfused"
CLAP_SAMPLE_RATE = 48000


def _load_audio_for_clap(file_path: str | Path, max_sec: float = 6.0) -> np.ndarray | None:
    """Load mono 48 kHz waveform snippet for CLAP audio embedding."""
    try:
        data, sr = sf.read(str(file_path), dtype="float32", always_2d=True)
    except Exception:
        return None
    if data.size == 0:
        return None
    mono = data.mean(axis=1)
    max_in = int(sr * max_sec)
    if mono.shape[0] > max_in:
        mono = mono[:max_in]
    if sr != CLAP_SAMPLE_RATE and mono.shape[0] > 1:
        target_len = max(1, int(round(mono.shape[0] * CLAP_SAMPLE_RATE / sr)))
        x_old = np.linspace(0.0, 1.0, mono.shape[0], endpoint=False)
        x_new = np.linspace(0.0, 1.0, target_len, endpoint=False)
        mono = np.interp(x_new, x_old, mono).astype(np.float32)
    return mono.astype(np.float32)


def _tfidf_scores(query_text: str, assets: Sequence[SFXAsset]) -> list[float]:
    """Lightweight CPU fallback similarity between query_text and asset metadata."""
    if not assets:
        return []
    docs = [f"{a.asset_id} {a.category} {' '.join(a.tags)}".replace("_", " ") for a in assets]
    vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
    try:
        mat = vec.fit_transform([query_text] + docs)
        sims = cosine_similarity(mat[0:1], mat[1:]).flatten()
        return [float(s) for s in sims]
    except ValueError:
        return [0.0 for _ in assets]


class ClapSFXMatcher:
    """Sequential FP16 CLAP matcher that fits comfortably in 4 GB VRAM."""

    def __init__(self, model_name: str = DEFAULT_CLAP_MODEL, cache_path: str | Path | None = None) -> None:
        self.model_name = model_name
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        self._processor = None
        self._model = None
        self._load_failed = False
        self._cache_path = Path(cache_path) if cache_path else None
        self._audio_emb_cache: dict[str, np.ndarray] = {}
        self._load_emb_cache()

    def _load_emb_cache(self) -> None:
        if self._cache_path and self._cache_path.exists():
            try:
                data = np.load(self._cache_path, allow_pickle=False)
                for k in data.files:
                    self._audio_emb_cache[k] = data[k].astype(np.float32)
            except Exception:
                self._audio_emb_cache = {}

    def _save_emb_cache(self) -> None:
        if not self._cache_path or not self._audio_emb_cache:
            return
        try:
            self._cache_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(self._cache_path, **self._audio_emb_cache)
        except Exception:
            pass

    def _ensure_loaded(self) -> bool:
        if self._load_failed:
            return False
        if self._model is not None and self._processor is not None:
            return True
        try:
            from transformers import ClapModel, ClapProcessor

            self._processor = ClapProcessor.from_pretrained(self.model_name)
            self._model = ClapModel.from_pretrained(
                self.model_name,
                torch_dtype=self.dtype,
                low_cpu_mem_usage=False,
            ).to(self.device)
            self._model.eval()
            return True
        except Exception:
            self._load_failed = True
            return False

    def _encode_text(self, text: str) -> np.ndarray | None:
        if not self._ensure_loaded():
            return None
        inputs = self._processor(text=[text], return_tensors="pt", padding=True).to(self.device)
        with torch.no_grad():
            feats = self._model.get_text_features(**inputs)
        tensor = feats.pooler_output[0] if hasattr(feats, "pooler_output") and feats.pooler_output is not None else feats[0]
        vec = tensor.float().cpu().numpy().reshape(-1)
        norm = np.linalg.norm(vec)
        return (vec / norm) if norm > 1e-8 else vec

    def _encode_audio(self, file_path: str | Path) -> np.ndarray | None:
        path = Path(file_path).resolve()
        try:
            stat = path.stat()
        except OSError:
            return None
        # Include model and file version: replacements at the same path must
        # not silently reuse an embedding for the previous audio contents.
        fingerprint = f"{self.model_name}|{path}|{stat.st_size}|{stat.st_mtime_ns}"
        key = hashlib.sha256(fingerprint.encode("utf-8")).hexdigest()
        if key in self._audio_emb_cache and self._audio_emb_cache[key].ndim == 1:
            return self._audio_emb_cache[key]
        if not self._ensure_loaded():
            return None
        wav = _load_audio_for_clap(file_path)
        if wav is None:
            return None
        inputs = self._processor(audio=[wav], sampling_rate=CLAP_SAMPLE_RATE, return_tensors="pt").to(self.device)
        if self.device == "cuda":
            inputs = {
                k: (v.to(dtype=self.dtype) if v.is_floating_point() else v)
                for k, v in inputs.items()
            }
        with torch.no_grad():
            feats = self._model.get_audio_features(**inputs)
        tensor = feats.pooler_output[0] if hasattr(feats, "pooler_output") and feats.pooler_output is not None else feats[0]
        vec = tensor.float().cpu().numpy().reshape(-1)
        norm = np.linalg.norm(vec)
        emb = (vec / norm) if norm > 1e-8 else vec
        self._audio_emb_cache[key] = emb.astype(np.float32)
        return emb

    def score_candidates(self, query_text: str, assets: Sequence[SFXAsset]) -> list[float]:
        """Return semantic similarity scores in [-1, 1] for each candidate SFXAsset."""
        if not assets:
            return []
        tfidf = _tfidf_scores(query_text, assets)
        text_emb = self._encode_text(query_text)
        if text_emb is None:
            return tfidf

        scores: list[float] = []
        cache_dirty = False
        for idx, asset in enumerate(assets):
            key = str(Path(asset.file_path).resolve())
            had_cached = key in self._audio_emb_cache
            aud_emb = self._encode_audio(asset.file_path)
            if aud_emb is not None and aud_emb.shape == text_emb.shape:
                if not had_cached:
                    cache_dirty = True
                clap_sim = float(np.dot(text_emb, aud_emb))
                scores.append(0.75 * clap_sim + 0.25 * tfidf[idx])
            else:
                scores.append(tfidf[idx])
        if cache_dirty:
            self._save_emb_cache()
        return scores

    def unload(self) -> None:
        """Free GPU memory before or after other models run."""
        self._save_emb_cache()
        if self._model is not None:
            del self._model
            self._model = None
        if self._processor is not None:
            del self._processor
            self._processor = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
