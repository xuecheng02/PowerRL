"""Micro-batching retrieval HTTP service for RL rollouts (e5-base-v2 + FAISS over the Search-R1 wiki-18 passages).

Concurrent single-query requests (one per agent-loop turn) are queued and executed as one batched search. Search-R1
compatible API:

  POST /retrieve  {"queries": [...], "topk": 3}  ->  {"result": [[{"title","text"} ...] ...]}
  GET  /health

  python retrieval/server.py --port 8011 [--max_batch 256] [--wait_ms 20]
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from retrieval.dense_retriever import DenseRetriever  # noqa: E402

_Q: "queue.Queue[tuple[str, int, threading.Event, dict]]" = queue.Queue()
_STATS = {"queries": 0, "batches": 0, "t_retrieve": 0.0}


def _worker(retriever: DenseRetriever, max_batch: int, wait_ms: float):
    while True:
        first = _Q.get()
        items = [first]
        deadline = time.time() + wait_ms / 1000.0
        while len(items) < max_batch:
            remaining = deadline - time.time()
            if remaining <= 0:
                break
            try:
                items.append(_Q.get(timeout=remaining))
            except queue.Empty:
                break
        ks = {k for _, k, _, _ in items}
        t0 = time.time()
        try:
            for k in ks:  # one batched retrieve per distinct topk (normally a single value)
                sel = [it for it in items if it[1] == k]
                res = retriever.search_batch([q for q, _, _, _ in sel], k=k)
                for it, r in zip(sel, res):
                    it[3]["result"] = r
        except Exception as e:  # noqa: BLE001
            for it in items:
                it[3]["error"] = repr(e)
        _STATS["queries"] += len(items)
        _STATS["batches"] += 1
        _STATS["t_retrieve"] += time.time() - t0
        if _STATS["batches"] % 50 == 1:
            print(f"[retriever] {time.strftime('%H:%M:%S')} batches={_STATS['batches']} queries={_STATS['queries']} "
                  f"retrieve_s={_STATS['t_retrieve']:.1f} last_batch={len(items)}", flush=True)
        for _, _, ev, _ in items:
            ev.set()


class Server(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 4096  # default 5 -> connection resets under rollout bursts
    allow_reuse_address = True


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.startswith("/health"):
            self._send(200, {"status": "ok", **_STATS})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        if not self.path.startswith("/retrieve"):
            self._send(404, {"error": "not found"})
            return
        try:
            n = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(n) or b"{}")
            queries = req.get("queries") or ([req["query"]] if "query" in req else [])
            topk = int(req.get("topk", 3))
            slots = []
            for q in queries:
                ev, slot = threading.Event(), {}
                _Q.put((str(q), topk, ev, slot))
                slots.append((ev, slot))
            out = []
            for ev, slot in slots:
                ev.wait(timeout=300)
                if "error" in slot:
                    raise RuntimeError(slot["error"])
                out.append(slot.get("result", []))
            self._send(200, {"result": out})
        except Exception as e:  # noqa: BLE001
            self._send(500, {"error": repr(e)})

    def log_message(self, *args):  # quiet
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=int(os.environ.get("POWERRL_RETRIEVER_PORT", "8011")))
    ap.add_argument("--max_batch", type=int, default=256)
    ap.add_argument("--wait_ms", type=float, default=20.0)
    a = ap.parse_args()
    t0 = time.time()
    r = DenseRetriever().load()
    r.search_batch(["warm up query"], 1)
    print(f"[retriever] e5 + FAISS loaded in {time.time() - t0:.0f}s ({len(r.titles)} passages); serving on :{a.port}", flush=True)
    threading.Thread(target=_worker, args=(r, a.max_batch, a.wait_ms), daemon=True).start()
    Server(("0.0.0.0", a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
