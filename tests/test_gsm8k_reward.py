"""Reward checks of the GSM8K task (no verl trainer): answer extraction and matching, prompt template.
    python tests/test_gsm8k_reward.py"""
import os, sys
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "gsm8k", "reward")); sys.path.insert(0, os.path.join(HERE, "gsm8k", "data"))
from answer import extract, same  # noqa: E402
from prompts import INSTRUCTION, LEVEL_LIST, REMINDER, build_messages  # noqa: E402


def test_extract():
    assert extract("18 - 3 = 15\nAnswer: 15") == "15" and extract("Answer: $1,080.50") == "1080.50" and extract("Answer: -7") == "-7"
    assert extract("Answer: 3\n... wait\nAnswer: 4") == "4"                       # the last Answer line counts
    assert extract("so \\boxed{72} clips") == "72" and extract("#### 2,250") == "2250" and extract("no final line") is None
    assert same("72", "72") and same("72.0", "72") and not same("71", "72") and not same(None, "72") and same("1080", "1080")
    print("PASS answer extraction and matching")


def test_prompt():
    assert LEVEL_LIST == [0.1, 0.3, 0.5, 0.7, 0.9]
    for b in LEVEL_LIST:
        (m,) = build_messages("How many?", b)
        assert m["role"] == "user" and m["content"].startswith(INSTRUCTION + "\n\nHow many?" + REMINDER + f"\n\nBrevity level: {b:.1f}. ")
    assert len({build_messages("q", b)[0]["content"] for b in LEVEL_LIST}) == 5
    print("PASS prompt template")


if __name__ == "__main__":
    test_extract(); test_prompt(); print("2/2 gsm8k reward tests passed")
