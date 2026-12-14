"""Reward checks of the effort task (no verl trainer): linear length reward, verifiers, multiple choice.
    python tests/test_effort_reward.py"""
import importlib.util, os, sys
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "effort", "reward"))
import verifiers as v  # noqa: E402


def _load_rm():
    spec = importlib.util.spec_from_file_location("rm", os.path.join(HERE, "effort", "reward", "reward_manager.py"))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


def test_length_reward():
    m = _load_rm(); f = lambda t: m.length_reward(t, 16384)  # noqa: E731
    assert f(0) == 1.0 and f(16384) == 0.0 and f(30000) == 0.0 and abs(f(8192) - 0.5) < 1e-9 and abs(f(4096) - 0.75) < 1e-9
    assert all(f(a) >= f(b) for a, b in zip(range(0, 17000, 500), range(500, 17500, 500)))  # monotone
    print("PASS length reward 1 - l/L")


def test_verifiers():
    assert v.verify_boxed("… so \\boxed{34}", "34")[0] and not v.verify_boxed("\\boxed{35}", "34")[0] and v.verify_boxed("no box", "34") == (False, "")
    assert v.verify_boxed("\\boxed{\\dfrac{1}{2}}", "\\frac{1}{2}")[0]
    assert v.verify_choice("answer \\boxed{C}", "C")[0] and v.verify_choice("\\boxed{(D)}", "D")[0] and v.verify_choice("\\boxed{\\text{B}}", "B")[0]
    assert not v.verify_choice("\\boxed{B}", "C")[0] and not v.verify_choice("B is right", "B")[0]
    assert v.is_choice_gt("J") and not v.is_choice_gt("34") and not v.is_choice_gt("AB")
    print("PASS verifiers")


if __name__ == "__main__":
    test_length_reward(); test_verifiers(); print("2/2 effort reward tests passed")
