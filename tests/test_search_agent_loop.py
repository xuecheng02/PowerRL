"""CPU test of search/rollout/search_agent_loop.py with a scripted fake LLM server and a fake retriever (real Qwen tokenizer).
    python tests/test_search_agent_loop.py        (POWERRL_TEST_TOKENIZER=<hf dir> selects the tokenizer; default $POWERRL_WORK/models/Qwen3.5-4B)
"""
from __future__ import annotations

import asyncio
import os
import sys
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HERE = os.path.join(ROOT, "search")
sys.path.insert(0, ROOT); sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

import rollout.search_agent_loop as sal  # noqa: E402
from powerrl.score_centering import BATCH_KEY, SC_PARAM, SamplerTopK  # noqa: E402

MODEL = os.environ.get("POWERRL_TEST_TOKENIZER", os.path.join(os.environ.get("POWERRL_WORK", ""), "models", "Qwen3.5-4B"))


class FakeServer:
    """Returns scripted assistant turns in order; records the prompt lengths it was called with."""

    def __init__(self, tok, turns):
        self.tok, self.turns, self.calls = tok, list(turns), []

    async def generate(self, request_id, prompt_ids, sampling_params):
        self.calls.append((len(prompt_ids), dict(sampling_params)))
        text = self.turns.pop(0)
        ids = self.tok.encode(text, add_special_tokens=False)
        ids = ids[: sampling_params["max_tokens"]]
        extra = {}
        if sampling_params.get(SC_PARAM):   # the score-centering server returns the top-k of every generated token
            k = sampling_params[SC_PARAM]
            extra[BATCH_KEY] = SamplerTopK(np.repeat(np.asarray(ids, dtype=np.int32)[:, None], k, 1), np.full((len(ids), k), -0.1, dtype=np.float32))
        return types.SimpleNamespace(token_ids=ids, log_probs=[-0.1] * len(ids), stop_reason="completed", extra_fields=extra)


def make_loop(tok, server, response_length=400):
    loop = object.__new__(sal.SearchR1AgentLoop)
    loop.tokenizer, loop.server_manager, loop.response_length = tok, server, response_length
    loop.loop = asyncio.get_event_loop()

    async def act(messages, **kw):
        return tok.encode(tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False), add_special_tokens=False)
    loop.apply_chat_template = act
    return loop


def run(loop, sp=None):
    return asyncio.get_event_loop().run_until_complete(loop.run(sp or {"temperature": 1.0}, raw_prompt=[{"role": "user", "content": "Q?"}]))


def main():
    tok = AutoTokenizer.from_pretrained(MODEL)
    sal._retrieve = lambda q: (f"Doc 1 (Title: \"T\") passage about {q}", 0)  # no HTTP

    # 1) search -> info -> answer: masks, counts, extra fields
    srv = FakeServer(tok, ["<think>a</think>\n<search> capital of france </search>", "<think>b</think>\n<answer> Paris </answer>"])
    out = run(make_loop(tok, srv))
    text = tok.decode(out.response_ids)
    assert out.extra_fields["n_search"] == 1 and out.extra_fields["has_answer"] == 1 and out.num_turns == 2, out.extra_fields
    assert "<information>" in text and "capital of france" in text and text.rstrip().endswith("</answer>"), text
    gen = tok.decode([t for t, m in zip(out.response_ids, out.response_mask) if m == 1])
    inf = tok.decode([t for t, m in zip(out.response_ids, out.response_mask) if m == 0])
    assert "<information>" not in gen and "<information>" in inf and "Paris" in gen, (gen, inf)
    assert len(out.response_logprobs) == len(out.response_ids) == len(out.response_mask)
    assert srv.calls[0][1]["stop"] == ["</search>", "</answer>"] and srv.calls[0][1]["include_stop_str_in_output"]
    assert srv.calls[1][0] > srv.calls[0][0]  # second turn continues from prompt + response so far
    print("PASS search->answer:", out.extra_fields, "| trained tokens", sum(out.response_mask), "/", len(out.response_ids))

    # 2) search limit: MAX_SEARCHES reached -> notice, no retrieval, search_limited=1
    sal.MAX_SEARCHES = 2
    srv = FakeServer(tok, ["<search> q1 </search>", "<search> q2 </search>", "<search> q3 </search>", "<answer> x </answer>"])
    out = run(make_loop(tok, srv, response_length=600))
    assert out.extra_fields["n_search"] == 2 and out.extra_fields["search_limited"] == 1 and out.extra_fields["has_answer"] == 1
    assert "Search limit reached" in tok.decode(out.response_ids)
    print("PASS search limit:", out.extra_fields)

    # 3) response budget exhausted during info -> hit_length, lengths capped
    sal.MAX_SEARCHES = 8
    srv = FakeServer(tok, ["<search> q1 </search>", "<answer> never reached </answer>"])
    out = run(make_loop(tok, srv, response_length=30))
    assert len(out.response_ids) == 30 and len(out.response_mask) == 30 and out.extra_fields["hit_length"] == 1
    print("PASS length cap:", out.extra_fields, len(out.response_ids))

    # 4) EOS without answer tag
    srv = FakeServer(tok, ["I don't know."])
    out = run(make_loop(tok, srv))
    assert out.extra_fields["has_answer"] == 0 and out.extra_fields["n_search"] == 0 and out.num_turns == 1
    print("PASS eos without answer")

    # 5) per-turn token cap and turn limit (defaults: 2,048 tokens per turn, 11 turns)
    sal.TURN_TOKENS = 64; sal.MAX_TURNS = 3
    srv = FakeServer(tok, ["<search> q1 </search>", "<search> q2 </search>", "<search> q3 </search>", "<answer> never </answer>"])
    out = run(make_loop(tok, srv, response_length=600))
    assert all(c[1]["max_tokens"] <= 64 for c in srv.calls), [c[1]["max_tokens"] for c in srv.calls]
    assert out.num_turns == 3 and out.extra_fields["has_answer"] == 0, out.extra_fields
    sal.TURN_TOKENS = 2048; sal.MAX_TURNS = 11
    print("PASS turn cap / turn limit")

    # 6) score centering: the top-k records follow the response; generated tokens carry them, retrieved tokens do not
    srv = FakeServer(tok, ["<think>a</think>\n<search> capital of france </search>", "<think>b</think>\n<answer> Paris </answer>"])
    out = run(make_loop(tok, srv), {"temperature": 1.0, SC_PARAM: 4})
    rec = out.extra_fields[BATCH_KEY]
    assert rec.length == len(out.response_ids) and rec.ids.shape[1] == 4 and all(c[1][SC_PARAM] == 4 for c in srv.calls)
    for t, (tid, m) in enumerate(zip(out.response_ids, out.response_mask)):
        assert (rec.ids[t, 0] == tid and np.isfinite(rec.logprobs[t]).all()) if m else np.isneginf(rec.logprobs[t]).all(), t
    srv = FakeServer(tok, ["<answer> Paris </answer>"])
    assert BATCH_KEY not in run(make_loop(tok, srv)).extra_fields      # no request, no record (validation)
    print("PASS score-centering records")
    print("6/6 agent-loop tests passed")


if __name__ == "__main__":
    main()
