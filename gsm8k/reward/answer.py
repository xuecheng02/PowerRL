"""Answer extraction and matching of the GSM8K experiment. No verl / CUDA imports here."""
from __future__ import annotations

import re


def extract(text: str) -> str | None:
    """The final answer of a response: the last 'Answer: N', else the last \\boxed{...}, else the last '#### N'."""
    m = re.findall(r"Answer:\s*\$?\s*(-?[\d,]*\.?\d+)", text)
    if m:
        return m[-1].replace(",", "")
    m = re.findall(r"\\boxed\{([^}]*)\}", text)
    if m:
        return re.sub(r"[^\d.\-]", "", m[-1])
    m = re.findall(r"####\s*(-?[\d,]*\.?\d+)", text)
    if m:
        return m[-1].replace(",", "")
    return None


def same(pred: str | None, truth: str) -> bool:
    """Numeric match within 1e-6, string match if either side is not a number."""
    if pred is None:
        return False
    try:
        return abs(float(pred) - float(truth)) < 1e-6
    except ValueError:
        return pred.strip() == truth.strip()
