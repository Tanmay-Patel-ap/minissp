from __future__ import annotations

import json
import threading
import urllib.error
import urllib.parse
import urllib.request
from collections import OrderedDict

WIKI_API_URL = "https://en.wikipedia.org/w/api.php"
DEFAULT_USER_AGENT = "minissp/1.0 (https://github.com/Tanmay-Patel-ap/minissp)"


class WikiRetriever:
    def __init__(self, cache_size: int = 512, timeout: float = 15.0,
                 user_agent: str = DEFAULT_USER_AGENT) -> None:
        self.cache_size = max(0, int(cache_size))
        self.timeout = timeout
        self.user_agent = user_agent
        self._cache: OrderedDict[tuple[str, int], list[dict]] = OrderedDict()
        self._lock = threading.Lock()
        self._local = threading.local()

    @property
    def last_error(self) -> str | None:
        return getattr(self._local, "last_error", None)

    @last_error.setter
    def last_error(self, value: str | None) -> None:
        self._local.last_error = value

    def _fetch(self, query: str, topk: int) -> tuple[list[dict], str | None]:
        params = urllib.parse.urlencode({
            "action": "query",
            "generator": "search",
            "gsrsearch": query,
            "gsrlimit": str(topk),
            "prop": "extracts",
            "exintro": "1",
            "explaintext": "1",
            "format": "json",
            "formatversion": "2",
        })
        req = urllib.request.Request(
            f"{WIKI_API_URL}?{params}",
            headers={"User-Agent": self.user_agent},
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, ValueError) as exc:
            return [], str(exc)

        pages = sorted(data.get("query", {}).get("pages", []), key=lambda p: p.get("index", 999))
        hits = [
            {
                "id": str(p.get("pageid", "")),
                "title": p.get("title", ""),
                "text": (p.get("extract") or "").strip(),
                "score": round(1.0 / (i + 1), 4),
            }
            for i, p in enumerate(pages[:topk])
            if (p.get("extract") or "").strip()
        ]
        return hits, None

    def search(self, queries: list[str], topk: int = 3) -> list[list[dict]]:
        results: list[list[dict]] = []
        last_err: str | None = None
        for raw in queries:
            q = (raw or "").strip()
            if not q:
                results.append([])
                continue
            key = (q.lower(), topk)
            if self.cache_size > 0:
                with self._lock:
                    cached = self._cache.get(key)
                    if cached is not None:
                        self._cache.move_to_end(key)
                        results.append([dict(d) for d in cached])
                        continue
            hits, err = self._fetch(q, topk)
            if err is not None:
                last_err = err
            elif self.cache_size > 0:
                with self._lock:
                    self._cache[key] = hits
                    self._cache.move_to_end(key)
                    while len(self._cache) > self.cache_size:
                        self._cache.popitem(last=False)
            results.append([dict(d) for d in hits])
        self._local.last_error = last_err
        return results
