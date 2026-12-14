"""Prompt of the search-agent experiment (paper Section 5.4): the Search-R1 instruction followed by the preference level line
"Search budget level: b. <one-sentence instruction>" with b = lambda_cost in {0, 0.2, 0.4, 0.6, 0.8}; extra_info["lam_b"] = b,
so the estimator uses lambda = (1 - b, b) on (EM, search cost). The hop count of the question is not shown to the model.
Shared by data/build_search_data.py and the agent loop."""
import os as _os

LEVELS = {
    0.0: "Accuracy matters far more than the number of searches; search as often as you need.",
    0.2: "Prefer accuracy, but avoid searches that are clearly unnecessary.",
    0.4: "Balance accuracy against the number of searches; search only when it is likely to help.",
    0.6: "Keep the number of searches small; search only when you cannot answer confidently from what you already know.",
    0.8: "Searches are very costly; answer from your own knowledge whenever possible and search only if absolutely necessary.",
}
LEVEL_LIST = sorted(float(x) for x in _os.environ.get("POWERRL_LEVELS", "0,0.2,0.4,0.6,0.8").split(","))
assert all(b in LEVELS for b in LEVEL_LIST), f"POWERRL_LEVELS has an undefined level: {LEVEL_LIST}"

INSTRUCTION = (
    "Answer the given question. You must conduct reasoning inside <think> and </think> first every time you get new "
    "information. After reasoning, if you find you lack some knowledge, you can call a search engine by "
    "<search> query </search> and it will return the top searched results between <information> and </information>. "
    "You can search multiple times (one query per search). If you find no further external knowledge needed, you can "
    "directly provide the answer inside <answer> and </answer>, without detailed illustrations. "
    "For example, <answer> Beijing </answer>."
)


def level_line(b: float | None) -> str:
    if b is None:
        return ""
    return f"Search budget level: {float(b):g}. {LEVELS[float(b)]}"


def build_user_prompt(question: str, b: float | None = None) -> str:
    parts = [INSTRUCTION]
    ll = level_line(b)
    if ll:
        parts.append(ll)
    parts.append(f"Question: {question.strip()}")
    return "\n\n".join(parts)


def build_messages(question: str, b: float | None = None) -> list[dict]:
    return [{"role": "user", "content": build_user_prompt(question, b)}]
