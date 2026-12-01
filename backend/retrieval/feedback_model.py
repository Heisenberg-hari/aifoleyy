"""Keep/Reject feedback logger and lightweight scikit-learn SFX preference reranker."""

from __future__ import annotations

import json
import pickle
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


def _build_feature_text(
    event_type: str,
    visual_caption: str,
    retrieval_query: str,
    asset_id: str,
    asset_tags: list[str] | None = None,
) -> str:
    tags = " ".join(asset_tags or [])
    return f"{event_type} {visual_caption} {retrieval_query} {asset_id} {tags}".replace("_", " ").strip()


class FeedbackReranker:
    """Stores Keep/Reject feedback and trains a lightweight LogisticRegression reranker."""

    def __init__(self, feedback_dir: str | Path) -> None:
        self.feedback_dir = Path(feedback_dir)
        self.log_path = self.feedback_dir / "feedback_log.jsonl"
        self.model_path = self.feedback_dir / "reranker.pkl"
        self.records: list[dict[str, Any]] = []
        self._model: Pipeline | None = None
        self._pair_bias: dict[tuple[str, str], float] = {}
        self._asset_bias: dict[str, float] = {}
        self.reload()

    def reload(self) -> None:
        self.records = []
        self._pair_bias = {}
        self._asset_bias = {}
        if self.log_path.exists():
            for line in self.log_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    self.records.append(rec)
                except json.JSONDecodeError:
                    continue

        for rec in self.records:
            ev_type = str(rec.get("event_type", ""))
            aid = str(rec.get("asset_id", ""))
            lbl = int(rec.get("label", 1))
            delta = 0.25 if lbl == 1 else -0.60
            self._pair_bias[(ev_type, aid)] = max(-1.2, min(0.6, self._pair_bias.get((ev_type, aid), 0.0) + delta))
            self._asset_bias[aid] = max(-1.0, min(0.4, self._asset_bias.get(aid, 0.0) + delta * 0.5))

        if self.model_path.exists():
            try:
                with self.model_path.open("rb") as f:
                    self._model = pickle.load(f)
            except Exception:
                self._model = None

    def log_feedback(
        self,
        *,
        clip_name: str,
        event_id: str,
        event_type: str,
        visual_caption: str,
        retrieval_query: str,
        asset_id: str,
        asset_tags: list[str] | None = None,
        label: int,
        preset: str = "",
    ) -> dict[str, Any]:
        """Append a Keep (label=1) or Reject (label=0) record and retrain if ready."""
        self.feedback_dir.mkdir(parents=True, exist_ok=True)
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "clip_name": clip_name,
            "event_id": event_id,
            "event_type": event_type,
            "preset": preset,
            "visual_caption": visual_caption,
            "retrieval_query": retrieval_query,
            "asset_id": asset_id,
            "asset_tags": asset_tags or [],
            "label": 1 if label else 0,
        }
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        self.reload()
        trained = self.train_if_ready()
        return {"recorded": True, "model_trained": trained, **self.get_stats()}

    def train_if_ready(self, min_samples: int = 4) -> bool:
        """Train TF-IDF + LogisticRegression reranker when both Keep and Reject examples exist."""
        if len(self.records) < min_samples:
            return False
        labels = [int(r.get("label", 1)) for r in self.records]
        if len(set(labels)) < 2:
            return False

        texts = [
            _build_feature_text(
                str(r.get("event_type", "")),
                str(r.get("visual_caption", "")),
                str(r.get("retrieval_query", "")),
                str(r.get("asset_id", "")),
                r.get("asset_tags", []),
            )
            for r in self.records
        ]
        pipe = Pipeline(
            [
                ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=4096)),
                ("clf", LogisticRegression(max_iter=500, class_weight="balanced")),
            ]
        )
        pipe.fit(texts, labels)
        self._model = pipe
        self.feedback_dir.mkdir(parents=True, exist_ok=True)
        with self.model_path.open("wb") as f:
            pickle.dump(pipe, f)
        return True

    def score_asset(
        self,
        *,
        event_type: str,
        visual_caption: str,
        retrieval_query: str,
        asset_id: str,
        asset_tags: list[str] | None = None,
    ) -> float:
        """Return preference adjustment score (positive = preferred, negative = rejected)."""
        bias = self._pair_bias.get((event_type, asset_id), 0.0) + self._asset_bias.get(asset_id, 0.0) * 0.5
        if self._model is None:
            return bias
        text = _build_feature_text(event_type, visual_caption, retrieval_query, asset_id, asset_tags)
        try:
            prob_keep = float(self._model.predict_proba([text])[0][1])
            ml_adj = (prob_keep - 0.5) * 0.8
            return bias + ml_adj
        except Exception:
            return bias

    def clear_feedback(self) -> None:
        if self.log_path.exists():
            self.log_path.unlink()
        if self.model_path.exists():
            self.model_path.unlink()
        self._model = None
        self.reload()

    def get_stats(self) -> dict[str, Any]:
        keeps = sum(1 for r in self.records if int(r.get("label", 0)) == 1)
        rejects = sum(1 for r in self.records if int(r.get("label", 0)) == 0)
        return {
            "total": len(self.records),
            "keeps": keeps,
            "rejects": rejects,
            "ml_active": self._model is not None,
        }
