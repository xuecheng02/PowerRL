"""Search-R1 style multi-turn agent loop for verl 0.9's AgentLoopManager (vLLM async server).

Trajectory = one assistant message. Each turn generates until "</search>" or "</answer>" (stop strings kept in the
output) or EOS / length. A <search>q</search> turn calls the retrieval service and appends
"\n<information>\n...\n</information>\n\n" with response_mask = 0 (not trained on, Search-R1's retrieved-token masking),
then generation continues. After POWERRL_MAX_SEARCHES searches the next search gets a "limit reached" notice instead;
the trajectory ends after POWERRL_MAX_TURNS turns (defaults: 8 searches, 11 turns, 2,048 tokens per turn, 8,192 per trajectory).
The reward manager reads extra_fields: n_search (env-counted searches), n_turns, has_answer, hit_length, search_limited.

Registered as "search_r1" through rollout/agent_loops.yaml (actor_rollout_ref.rollout.agent.agent_loop_config_path).
Env: POWERRL_RETRIEVER_URL (default http://127.0.0.1:8011), POWERRL_MAX_SEARCHES (8), POWERRL_MAX_TURNS (11),
     POWERRL_TURN_TOKENS (2048), POWERRL_TOPK (3), POWERRL_MAX_INFO_TOKENS (truncate one information block, 768 tokens).
"""
from __future__ import annotations

import logging
import os
import re
from typing import Any
from uuid import uuid4

from verl.experimental.agent_loop.agent_loop import AgentLoopBase, AgentLoopOutput, register

from powerrl.score_centering import BATCH_KEY, TopKCollector
from retrieval.retriever import format_passages, http_search

MAX_SEARCHES = int(os.environ.get("POWERRL_MAX_SEARCHES", "8"))
MAX_TURNS = int(os.environ.get("POWERRL_MAX_TURNS", "11"))
TURN_TOKENS = int(os.environ.get("POWERRL_TURN_TOKENS", "2048"))
TOPK = int(os.environ.get("POWERRL_TOPK", "3"))
MAX_INFO_TOKENS = int(os.environ.get("POWERRL_MAX_INFO_TOKENS", "768"))
STOP_STRINGS = ["</search>", "</answer>"]
SEARCH_RE = re.compile(r"<search>(.*?)</search>", re.DOTALL)
LIMIT_NOTICE = "Search limit reached: no more searches are allowed. Answer now with <answer> ... </answer>."


DEBUG_TRAJ = int(os.environ.get("POWERRL_AGENT_DEBUG", "0"))  # log the first N finished trajectories per worker
_STATS = {"retrieval_fail": 0, "retrieval_ok": 0, "debug_logged": 0, "last_error": ""}
logger = logging.getLogger(__name__)


def _retrieve(query: str) -> tuple[str, int]:
    try:
        out = format_passages(http_search(query, k=TOPK))
        _STATS["retrieval_ok"] += 1
        return out, 0
    except Exception as e:  # noqa: BLE001 - the env must never crash a rollout
        _STATS["retrieval_fail"] += 1
        _STATS["last_error"] = f"{type(e).__name__}: {e}"[:300]
        if _STATS["retrieval_fail"] <= 5 or _STATS["retrieval_fail"] % 500 == 0:
            print(f"[search_r1] retrieval failed ({_STATS['retrieval_fail']} so far, {_STATS['retrieval_ok']} ok): {e!r} "
                  f"url={os.environ.get('POWERRL_RETRIEVER_URL')} proxies={ {k: v for k, v in os.environ.items() if 'proxy' in k.lower()} }", flush=True)
        return f"Search failed ({type(e).__name__}); try a different query or answer from what you know.", 1


@register("search_r1")
class SearchR1AgentLoop(AgentLoopBase):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.response_length = int(self.rollout_config.response_length)

    def _info_ids(self, text: str) -> list[int]:
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        if len(ids) > MAX_INFO_TOKENS:  # keep the head (Doc 1 first)
            ids = ids[:MAX_INFO_TOKENS] + self.tokenizer.encode("\n...(truncated)\n</information>\n\n", add_special_tokens=False)
        return ids

    async def run(self, sampling_params: dict[str, Any], **kwargs) -> AgentLoopOutput:
        messages = list(kwargs["raw_prompt"])
        prompt_ids = list(await self.apply_chat_template(messages))
        max_searches = MAX_SEARCHES
        resp: list[int] = []
        mask: list[int] = []
        logp: list[float] = []
        have_logp = True
        n_search = 0
        n_turns = 0
        has_answer = 0
        hit_length = 0
        search_limited = 0
        retrieval_failed = 0
        topk = TopKCollector()  # sampler top-k log-probs of the generated tokens (score centering), if the server returns them
        while True:
            remaining = self.response_length - len(resp)
            if remaining <= 0:
                hit_length = 1
                break
            sp = dict(sampling_params)
            sp["max_tokens"] = min(remaining, TURN_TOKENS)
            sp["stop"] = list(STOP_STRINGS)
            sp["include_stop_str_in_output"] = True
            out = await self.server_manager.generate(request_id=uuid4().hex, prompt_ids=prompt_ids + resp, sampling_params=sp)
            ids = list(out.token_ids)
            n_turns += 1
            resp += ids
            mask += [1] * len(ids)
            topk.add(out, len(ids))
            if out.log_probs is not None and have_logp:
                logp += list(out.log_probs)
            else:
                have_logp = False
            text = self.tokenizer.decode(ids)
            stripped = text.rstrip()
            if len(resp) >= self.response_length:
                hit_length = 1
                break
            if stripped.endswith("</answer>"):
                has_answer = 1
                break
            if stripped.endswith("</search>"):
                m = SEARCH_RE.findall(text)
                query = m[-1].strip() if m else ""
                if n_search >= max_searches:
                    search_limited = 1
                    body = LIMIT_NOTICE
                else:
                    n_search += 1
                    body, failed = await self.loop.run_in_executor(None, _retrieve, query)
                    retrieval_failed += failed
                info = self._info_ids(f"\n<information>\n{body}\n</information>\n\n")
                info = info[: max(0, self.response_length - len(resp))]
                resp += info
                mask += [0] * len(info)
                topk.skip(len(info))
                if have_logp:
                    logp += [0.0] * len(info)
                if n_turns >= MAX_TURNS:  # hard guard against loops that never answer
                    break
                continue
            break  # EOS without an answer tag (or an unexpected stop)
        resp, mask = resp[: self.response_length], mask[: self.response_length]
        if _STATS["debug_logged"] < DEBUG_TRAJ:
            _STATS["debug_logged"] += 1
            print(f"[search_r1] debug trajectory {_STATS['debug_logged']}: n_search={n_search} turns={n_turns} has_answer={has_answer} "
                  f"tokens={len(resp)} trained={sum(mask)}\n{self.tokenizer.decode(resp)[-3000:]}", flush=True)
        logp = logp[: self.response_length] if have_logp and len(logp) == len(resp) else None
        out = AgentLoopOutput(prompt_ids=prompt_ids, response_ids=resp, response_mask=mask, response_logprobs=logp,
                              multi_modal_data={}, num_turns=n_turns, metrics={}, extra_fields={})
        out.extra_fields.update({"turn_scores": [], "tool_rewards": [], "n_search": n_search, "n_turns": n_turns,
                                 "has_answer": has_answer, "hit_length": hit_length, "search_limited": search_limited,
                                 "retrieval_failed": retrieval_failed})
        record = topk.result(self.response_length)
        if record is not None:
            out.extra_fields[BATCH_KEY] = record
        return out
