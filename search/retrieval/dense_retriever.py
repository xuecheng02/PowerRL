"""e5-base-v2 + FAISS dense retrieval over wiki-18 (Search-R1 setup: mean pooling, L2-normalized, "query: " prefix, max_len 256).

  DenseRetriever(index_path, corpus_path, model_path, device).search_batch(queries, k) -> [[{"title","text"}...]]
Corpus lines: {"id": ..., "contents": "\"Title\"\nText"} (wiki-18.jsonl). Index: e5_HNSW64.index (CPU ANN) or e5_Flat.index.
Env: POWERRL_WIKI18_DIR (default $POWERRL_WORK/retrieval/wiki18_e5), POWERRL_E5_DEVICE (cuda|cpu), POWERRL_E5_INDEX (file name).
"""
from __future__ import annotations

import json
import os
import time

import numpy as np

WIKI18_DIR = os.environ.get("POWERRL_WIKI18_DIR", os.path.join(os.environ.get("POWERRL_WORK", ""), "retrieval", "wiki18_e5"))


class DenseRetriever:
    def __init__(self, index_path: str | None = None, corpus_path: str | None = None, model_path: str | None = None,
                 device: str | None = None, ef_search: int = 128, batch_size: int = 256):
        self.index_path = index_path or os.path.join(WIKI18_DIR, os.environ.get("POWERRL_E5_INDEX", "e5_HNSW64.index"))
        self.corpus_path = corpus_path or os.path.join(WIKI18_DIR, "wiki-18.jsonl")
        self.model_path = model_path or os.path.join(WIKI18_DIR, "e5-base-v2")
        self.device = device or os.environ.get("POWERRL_E5_DEVICE", "cuda")
        self.ef_search, self.batch_size = ef_search, batch_size
        self.index = self.model = self.tok = None
        self.titles: list[str] = []; self.texts: list[str] = []

    def load(self) -> "DenseRetriever":
        if self.index is not None:
            return self
        import faiss, torch  # noqa: E401
        from transformers import AutoModel, AutoTokenizer
        t0 = time.time()
        self.index = faiss.read_index(self.index_path)
        if hasattr(self.index, "hnsw"):
            self.index.hnsw.efSearch = self.ef_search
        faiss.omp_set_num_threads(int(os.environ.get("POWERRL_FAISS_THREADS", "16")))
        print(f"[dense] index loaded ({self.index.ntotal} vectors) in {time.time()-t0:.0f}s", flush=True)
        t0 = time.time()
        with open(self.corpus_path, encoding="utf-8", errors="replace") as f:  # wiki-18.jsonl has a few invalid UTF-8 bytes
            for line in f:
                c = json.loads(line)["contents"]
                title, _, text = c.partition("\n")
                self.titles.append(title.strip().strip('"')); self.texts.append(text.strip())
        assert len(self.titles) == self.index.ntotal, f"corpus {len(self.titles)} != index {self.index.ntotal}"
        print(f"[dense] corpus loaded ({len(self.titles)} passages) in {time.time()-t0:.0f}s", flush=True)
        self.tok = AutoTokenizer.from_pretrained(self.model_path)
        self.model = AutoModel.from_pretrained(self.model_path).eval()
        if self.device.startswith("cuda") and torch.cuda.is_available():
            self.model = self.model.half().to(self.device)
        else:
            self.device = "cpu"
        return self

    def encode(self, queries: list[str]) -> np.ndarray:
        import torch
        out = []
        with torch.no_grad():
            for i in range(0, len(queries), self.batch_size):
                batch = ["query: " + q.strip()[:2000] for q in queries[i:i + self.batch_size]]
                enc = self.tok(batch, max_length=256, padding=True, truncation=True, return_tensors="pt").to(self.device)
                h = self.model(**enc).last_hidden_state
                m = enc["attention_mask"].unsqueeze(-1).to(h.dtype)
                emb = (h * m).sum(1) / m.sum(1).clamp(min=1)
                emb = torch.nn.functional.normalize(emb.float(), dim=-1)
                out.append(emb.cpu().numpy())
        return np.concatenate(out, 0).astype("float32")

    def search_batch(self, queries: list[str], k: int = 3) -> list[list[dict]]:
        self.load()
        out: list[list[dict]] = [[] for _ in queries]
        idx = [i for i, q in enumerate(queries) if q and q.strip()]
        if not idx:
            return out
        emb = self.encode([queries[i] for i in idx])
        _scores, ids = self.index.search(emb, k)
        for row, i in enumerate(idx):
            out[i] = [{"title": self.titles[d], "text": self.texts[d]} for d in ids[row] if d >= 0]
        return out

    def search(self, query: str, k: int = 3) -> list[dict]:
        return self.search_batch([query], k)[0]
