"""
Lightweight vector store for AgriAssist.

Uses scikit-learn's TfidfVectorizer + cosine similarity instead of a heavy
embedding model. This keeps the "simple chatbot" fast to install and run
(no GPU / multi-hundred-MB model download) while still giving solid
semantic-ish retrieval quality over a small, curated domain corpus.

Swap-in path: if you later want dense embeddings, replace `fit`/`query`
here with a sentence-transformers encoder + FAISS/Chroma index and keep
the same public interface (`fit`, `query`) so the rest of the app is
unaffected.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class Retrieved:
    record: dict[str, Any]
    score: float


class TfidfVectorStore:
    def __init__(self) -> None:
        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            stop_words="english",
            max_df=0.9,
        )
        self.matrix = None
        self.records: list[dict[str, Any]] = []

    def fit(self, records: list[dict[str, Any]]) -> None:
        self.records = records
        texts = [r["text"] for r in records]
        self.matrix = self.vectorizer.fit_transform(texts)

    def query(self, text: str, top_k: int = 4) -> list[Retrieved]:
        if self.matrix is None or not self.records:
            return []
        q_vec = self.vectorizer.transform([text])
        sims = cosine_similarity(q_vec, self.matrix)[0]
        ranked_idx = sims.argsort()[::-1][:top_k]
        return [Retrieved(record=self.records[i], score=float(sims[i])) for i in ranked_idx]


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records
