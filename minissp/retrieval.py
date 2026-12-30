from __future__ import annotations

import json
import random
from collections import OrderedDict
from pathlib import Path

from minissp.prompts import TAGS

QUERY_PREFIX = "query: "
INDEX_FILENAME = "corpus.faiss"
DOCS_FILENAME = "docs.jsonl"


class Retriever:
    def __init__(self, index_dir: str | Path, embed_name: str = "intfloat/e5-base-v2",
                 device: str = "cpu", cache_size: int = 4096) -> None:
        self.index_dir = Path(index_dir)
        self.embed_name = embed_name
        self.device = device
        self.cache_size = max(0, int(cache_size))
        self.model = None
        self.index = None
        self.docs: list[dict] = []
        self._cache: OrderedDict[tuple[str, int], list[dict]] = OrderedDict()

    @property
    def index_path(self) -> Path:
        return self.index_dir / INDEX_FILENAME

    @property
    def docs_path(self) -> Path:
        return self.index_dir / DOCS_FILENAME

    def is_loaded(self) -> bool:
        return self.model is not None and self.index is not None

    def load(self) -> Retriever:
        if self.is_loaded():
            return self

        import faiss
        from sentence_transformers import SentenceTransformer

        if not self.index_path.exists():
            raise FileNotFoundError(
                f"FAISS index not found at {self.index_path}. "
                f"Build it with `python -m minissp.data build-index --out {self.index_dir}`."
            )
        if not self.docs_path.exists():
            raise FileNotFoundError(f"docs.jsonl not found at {self.docs_path}.")

        self.model = SentenceTransformer(self.embed_name, device=self.device)
        self.index = faiss.read_index(str(self.index_path))
        with open(self.docs_path, "r", encoding="utf-8") as f:
            self.docs = [json.loads(line) for line in f if line.strip()]

        if self.index.ntotal != len(self.docs):
            raise ValueError(
                f"index/docs mismatch: {self.index.ntotal} vectors vs {len(self.docs)} docs"
            )
        return self

    def search(self, queries: list[str], topk: int = 3) -> list[list[dict]]:
        if not self.is_loaded():
            raise RuntimeError("Retriever.load() must be called before Retriever.search()")
        if not queries:
            return []

        k = min(topk, len(self.docs))
        results: list[list[dict] | None] = [None] * len(queries)
        miss_keys: list[tuple[str, int]] = []
        miss_texts: list[str] = []
        waiters: dict[tuple[str, int], list[int]] = {}

        for i, q in enumerate(queries):
            norm_q = (q or "").strip()
            key = (norm_q, k)
            if self.cache_size > 0 and key in self._cache:
                self._cache.move_to_end(key)
                results[i] = [dict(d) for d in self._cache[key]]
                continue
            if key not in waiters:
                waiters[key] = []
                miss_keys.append(key)
                miss_texts.append(QUERY_PREFIX + norm_q)
            waiters[key].append(i)

        if miss_texts:
            embeddings = self.model.encode(
                miss_texts,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
            scores, indices = self.index.search(embeddings, k)
            for key, row_scores, row_indices in zip(miss_keys, scores, indices):
                hits = [
                    {
                        "id": self.docs[int(idx)].get("id"),
                        "title": self.docs[int(idx)].get("title", ""),
                        "text": self.docs[int(idx)].get("text", ""),
                        "score": float(score),
                    }
                    for score, idx in zip(row_scores, row_indices)
                    if idx >= 0
                ]
                if self.cache_size > 0:
                    self._cache[key] = hits
                    self._cache.move_to_end(key)
                    while len(self._cache) > self.cache_size:
                        self._cache.popitem(last=False)
                for pos in waiters[key]:
                    results[pos] = [dict(d) for d in hits]

        return [r if r is not None else [] for r in results]

    def sample_pool(self, n: int = 500, seed: int = 0) -> list[dict]:
        if not self.docs:
            return []
        rng = random.Random(seed)
        return [dict(d) for d in rng.sample(self.docs, min(n, len(self.docs)))]


def _sanitize_protocol_tags(text: str) -> str:
    for tag in TAGS:
        if tag in text:
            text = text.replace(f"<{tag}>", f"[{tag}]").replace(f"</{tag}>", f"[/{tag}]")
    return text


def format_information(docs: list[dict], max_words: int | None = None,
                       sanitize_tags: bool = True) -> str:
    lines: list[str] = []
    for d in docs:
        title = d.get("title", "")
        text = d.get("text", "")
        if max_words is not None and max_words > 0:
            words = text.split()
            if len(words) > max_words:
                text = " ".join(words[:max_words]) + " ..."
        if sanitize_tags:
            title = _sanitize_protocol_tags(title)
            text = _sanitize_protocol_tags(text)
        lines.append(f'(Title: "{title}") {text}')
    return "\n".join(lines)
