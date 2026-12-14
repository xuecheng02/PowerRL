"""Prompts of the reasoning-effort experiment (paper Section 5.2).

User turn (DeepSeek-R1 / DAPO convention, no effort text in the user turn):
    <problem>
    Please reason step by step, and put your final answer within \\boxed{}.
Preference level: a SYSTEM prompt per level b = lambda_length in {0, 0.2, 0.4, 0.6, 0.8}: the Xhigh / High / Mid / Low
instructions of ORBIT (Liang et al., 2026, Table 5, verbatim) plus one additional instruction ("Limited") between Mid and Low.
extra_info["lam_b"] = b, so the estimator uses lambda = (1 - b, b) on (correctness, length). b = None -> no system prompt.
"""
import os as _os

INSTRUCTION = "Please reason step by step, and put your final answer within \\boxed{}."
CHOICE_INSTRUCTION = "Please reason step by step, and put the letter of the correct option within \\boxed{}."
_SEP = "\n"
LEVEL_LIST = sorted(float(x) for x in _os.environ.get("POWERRL_LEVELS", "0,0.2,0.4,0.6,0.8").split(","))

# ---- ORBIT mode prompts (Table 5 of the ORBIT paper, EMNLP Findings 2026; verbatim), used as system prompts.
ORBIT_MODES = {
    "Low": ("You have extremely limited time to think and respond to the user\u2019s query. Every additional second of processing and "
            "reasoning incurs a significant resource cost, which could affect efficiency and effectiveness. Your task is to prioritize "
            "speed without sacrificing essential clarity or accuracy. Provide the most direct and concise answer possible. Avoid "
            "unnecessary steps, reflections, verification, or refinements UNLESS ABSOLUTELY NECESSARY. Your primary goal is to deliver "
            "a quick, clear and correct response."),
    "Mid": ("You have sufficient time to think and respond to the user\u2019s query, allowing for a more thoughtful and in-depth answer. "
            "However, be aware that the longer you take to reason and process, the greater the associated resource costs and potential "
            "consequences. While you should not rush, aim to balance the depth of your reasoning with efficiency. Prioritize providing "
            "a well-thought-out response, but do not overextend your thinking if the answer can be provided with a reasonable level of "
            "analysis. Use your reasoning time wisely, focusing on what is essential for delivering an accurate response without "
            "unnecessary delays and overthinking."),
    "High": ("You have a substantial amount of time to think and respond. The pressure on reasoning cost is low, allowing you to "
             "prioritize accuracy and robustness over speed. You should verify your key steps and consider alternative interpretations "
             "to ensure your answer is reliable. While you are encouraged to think deeply, aim for a confident solution rather than an "
             "endless exploration. If you encounter ambiguity, take the time to resolve it, but remain focused on deriving the correct "
             "conclusion efficiently within a generous budget."),
    "Xhigh": ("You have unlimited time to think and respond. There are absolutely no constraints on reasoning length or associated "
              "costs. Your singular goal is to achieve the highest possible level of accuracy and certainty. You must exhaustively "
              "explore the problem space, considering all edge cases, theoretical nuances, and alternative methodologies. Engage in "
              "rigorous, iterative self-correction and deep verification to eliminate even the slightest possibility of error. Do not "
              "settle for a \u2019likely\u2019 correct answer; explore every angle until you are certain. Perfection is the only standard."),
}
# Fifth level (ours): "Limited" sits between Mid and Low in the same voice.
ORBIT_MODES["Limited"] = ("You have limited time to think and respond to the user\u2019s query. Reasoning costs are significant, so "
                          "efficiency matters: focus on the essential steps that lead to the answer and keep explanations brief. Verify "
                          "only the key result, and avoid exploring alternative approaches unless the primary one fails. Do not rush "
                          "into an unsupported guess, but do not overextend your thinking either. Your goal is a correct answer reached "
                          "through a lean, direct line of reasoning.")
ORBIT_MODE_OF_B = {0.0: "Xhigh", 0.2: "High", 0.4: "Mid", 0.6: "Limited", 0.8: "Low"}   # b = lambda_length -> level name
assert all(b in ORBIT_MODE_OF_B for b in LEVEL_LIST), f"POWERRL_LEVELS has an undefined level: {LEVEL_LIST}"


def build_messages(problem: str, b=None, choice: bool = False) -> list[dict]:
    """Chat messages for one row: level system prompt + user turn (b=None -> no system prompt, the initial model's prompt)."""
    user = f"{problem.strip()}{_SEP}{CHOICE_INSTRUCTION if choice else INSTRUCTION}"
    if b is None:
        return [{"role": "user", "content": user}]
    mode = ORBIT_MODE_OF_B.get(round(float(b), 2))
    if mode is None:
        raise ValueError(f"no level for b={b}; supported {sorted(ORBIT_MODE_OF_B)}")
    return [{"role": "system", "content": ORBIT_MODES[mode]}, {"role": "user", "content": user}]


def format_choices(question: str, options: list[str]) -> str:
    letters = "ABCDEFGHIJ"
    return question.strip() + "\n\n" + "\n".join(f"({letters[i]}) {o}" for i, o in enumerate(options))
