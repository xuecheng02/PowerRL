"""Client side of the retrieval service (retrieval/server.py, Search-R1 compatible API) used by the agent loop.
  http_search(query, k, url)  ->  [{"title", "text"} x k]       format_passages(passages) -> Search-R1 style text
Env: POWERRL_RETRIEVER_URL (default http://127.0.0.1:8011)."""
from __future__ import annotations

import json
import os
import urllib.request


def format_passages(passages: list[dict]) -> str:
    """Search-R1 style rendering of the retrieved passages."""
    if not passages:
        return "No results found."
    return "\n".join(f'Doc {i + 1} (Title: "{p["title"]}") {p["text"]}' for i, p in enumerate(passages))


# The retrieval service is node-local: never route it through http_proxy/https_proxy (compute nodes may set them and
# Python's no_proxy matching does not understand CIDR entries), so build an opener with an empty ProxyHandler.
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def http_search(query: str, k: int = 3, url: str | None = None, timeout: float = 120.0) -> list[dict]:
    url = (url or os.environ.get("POWERRL_RETRIEVER_URL", "http://127.0.0.1:8011")).rstrip("/")
    req = urllib.request.Request(url + "/retrieve", data=json.dumps({"queries": [query], "topk": k}).encode(),
                                 headers={"Content-Type": "application/json"})
    with _OPENER.open(req, timeout=timeout) as resp:
        return json.loads(resp.read())["result"][0]
