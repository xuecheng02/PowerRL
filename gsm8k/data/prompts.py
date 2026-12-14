"""Prompts of the GSM8K experiment (paper Section 5.1).

One user turn, sent to the base model as plain text (env/setup_gsm8k_assets.sh gives the model an identity chat template):
    <simple-evals instruction>

    <question>

    Remember to put your answer on its own line after "Answer:".

    Brevity level: <b>. <one-sentence instruction of the level>
Preference level b = lambda_short in {0.1, 0.3, 0.5, 0.7, 0.9}; extra_info["lam_b"] = b, so the estimator uses
lambda = (1 - b, b) on (correct, short).
"""
INSTRUCTION = ("Solve the following math problem step by step. The last line of your response should be of the form "
               "Answer: $Answer (without quotes) where $Answer is the answer to the problem.")
REMINDER = '\n\nRemember to put your answer on its own line after "Answer:".'
LEVELS = {0.1: "Explain every step of your reasoning in full detail; the length of your answer does not matter at all.",
          0.3: "Explain your reasoning; a moderately detailed answer is fine.",
          0.5: "Keep your reasoning concise.",
          0.7: "Be brief: use only a few short steps before the answer.",
          0.9: "Answer as briefly as possible: at most one or two very short lines, then the Answer line."}
LEVEL_LIST = sorted(LEVELS)


def build_messages(question: str, b: float) -> list[dict]:
    """Chat messages of one row at preference level b."""
    level = f"\n\nBrevity level: {b:.1f}. {LEVELS[round(float(b), 1)]}"
    return [{"role": "user", "content": INSTRUCTION + "\n\n" + question + REMINDER + level}]
