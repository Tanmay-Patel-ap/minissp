from __future__ import annotations

import json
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
        self.last_error: str | None = None

    def _fetch(self, query: str, topk: int) -> list[dict]:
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
            self.last_error = None
        except (urllib.error.URLError, TimeoutError, ValueError) as exc:
            self.last_error = str(exc)
            return []

        pages = sorted(data.get("query", {}).get("pages", []), key=lambda p: p.get("index", 999))
        return [
            {
                "id": str(p.get("pageid", "")),
                "title": p.get("title", ""),
                "text": (p.get("extract") or "").strip(),
                "score": round(1.0 / (i + 1), 4),
            }
            for i, p in enumerate(pages[:topk])
            if (p.get("extract") or "").strip()
        ]

    def search(self, queries: list[str], topk: int = 3) -> list[list[dict]]:
        results: list[list[dict]] = []
        for raw in queries:
            q = (raw or "").strip()
            if not q:
                results.append([])
                continue
            key = (q.lower(), topk)
            if self.cache_size > 0 and key in self._cache:
                self._cache.move_to_end(key)
                results.append([dict(d) for d in self._cache[key]])
                continue
            hits = self._fetch(q, topk)
            if self.cache_size > 0 and self.last_error is None:
                self._cache[key] = hits
                self._cache.move_to_end(key)
                while len(self._cache) > self.cache_size:
                    self._cache.popitem(last=False)
            results.append([dict(d) for d in hits])
        return results
