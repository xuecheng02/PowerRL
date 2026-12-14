"""Verifiers and reward shapes shared by the training reward manager, the offline evaluation and the probes.
No verl / CUDA imports here (the vllm env can import it). The Hendrycks-equivalence helpers (is_equiv, remove_boxed,
last_boxed_only_string, strip_string, ...) are vendored from verl.utils.reward_score.math_reward (Apache-2.0).
"""
from __future__ import annotations

import os
import queue
import subprocess
import sys
import threading
from typing import Any

DEFAULT_OBJECTIVE_KEYS = ["correctness_reward", "length_reward"]
SUPPORTED_OBJECTIVE_KEYS = ["correctness_reward", "length_reward", "gated_length_reward", "format_reward"]

def is_equiv(str1, str2, verbose=False):
    if str1 is None and str2 is None:
        print("WARNING: Both None")
        return True
    if str1 is None or str2 is None:
        return False

    try:
        ss1 = strip_string(str1)
        ss2 = strip_string(str2)
        if verbose:
            print(ss1, ss2)
        return ss1 == ss2
    except Exception:
        return str1 == str2


def remove_boxed(s):
    if "\\boxed " in s:
        left = "\\boxed "
        assert s[: len(left)] == left
        return s[len(left) :]

    left = "\\boxed{"

    assert s[: len(left)] == left
    assert s[-1] == "}"

    return s[len(left) : -1]


def last_boxed_only_string(string):
    idx = string.rfind("\\boxed")
    if "\\boxed " in string:
        return "\\boxed " + string.split("\\boxed ")[-1].split("$")[0]
    if idx < 0:
        idx = string.rfind("\\fbox")
        if idx < 0:
            return None

    i = idx
    right_brace_idx = None
    num_left_braces_open = 0
    while i < len(string):
        if string[i] == "{":
            num_left_braces_open += 1
        if string[i] == "}":
            num_left_braces_open -= 1
            if num_left_braces_open == 0:
                right_brace_idx = i
                break
        i += 1

    retval = None if right_brace_idx is None else string[idx : right_brace_idx + 1]

    return retval


def fix_fracs(string):
    substrs = string.split("\\frac")
    new_str = substrs[0]
    if len(substrs) > 1:
        substrs = substrs[1:]
        for substr in substrs:
            new_str += "\\frac"
            if substr[0] == "{":
                new_str += substr
            else:
                try:
                    assert len(substr) >= 2
                except Exception:
                    return string
                a = substr[0]
                b = substr[1]
                if b != "{":
                    if len(substr) > 2:
                        post_substr = substr[2:]
                        new_str += "{" + a + "}{" + b + "}" + post_substr
                    else:
                        new_str += "{" + a + "}{" + b + "}"
                else:
                    if len(substr) > 2:
                        post_substr = substr[2:]
                        new_str += "{" + a + "}" + b + post_substr
                    else:
                        new_str += "{" + a + "}" + b
    string = new_str
    return string


def fix_a_slash_b(string):
    if len(string.split("/")) != 2:
        return string
    a = string.split("/")[0]
    b = string.split("/")[1]
    try:
        a = int(a)
        b = int(b)
        assert string == "{}/{}".format(a, b)
        new_string = "\\frac{" + str(a) + "}{" + str(b) + "}"
        return new_string
    except Exception:
        return string


def remove_right_units(string):
    # "\\text{ " only ever occurs (at least in the val set) when describing units
    if "\\text{ " in string:
        splits = string.split("\\text{ ")
        assert len(splits) == 2
        return splits[0]
    else:
        return string


def fix_sqrt(string):
    if "\\sqrt" not in string:
        return string
    splits = string.split("\\sqrt")
    new_string = splits[0]
    for split in splits[1:]:
        if split[0] != "{":
            a = split[0]
            new_substr = "\\sqrt{" + a + "}" + split[1:]
        else:
            new_substr = "\\sqrt" + split
        new_string += new_substr
    return new_string


def strip_string(string):
    # linebreaks
    string = string.replace("\n", "")

    # remove inverse spaces
    string = string.replace("\\!", "")

    # replace \\ with \
    string = string.replace("\\\\", "\\")

    # replace tfrac and dfrac with frac
    string = string.replace("tfrac", "frac")
    string = string.replace("dfrac", "frac")

    # remove \left and \right
    string = string.replace("\\left", "")
    string = string.replace("\\right", "")

    # Remove circ (degrees)
    string = string.replace("^{\\circ}", "")
    string = string.replace("^\\circ", "")

    # remove dollar signs
    string = string.replace("\\$", "")

    # remove units (on the right)
    string = remove_right_units(string)

    # remove percentage
    string = string.replace("\\\\%", "")
    string = string.replace("\\%", "")

    # " 0." equivalent to " ." and "{0." equivalent to "{." Alternatively, add "0" if "." is the start of the string
    string = string.replace(" .", " 0.")
    string = string.replace("{.", "{0.")
    # if empty, return empty string
    if len(string) == 0:
        return string
    if string[0] == ".":
        string = "0" + string

    # to consider: get rid of e.g. "k = " or "q = " at beginning
    if len(string.split("=")) == 2 and len(string.split("=")[0]) <= 2:
        string = string.split("=")[1]

    # fix sqrt3 --> sqrt{3}
    string = fix_sqrt(string)

    # remove spaces
    string = string.replace(" ", "")

    # \frac1b or \frac12 --> \frac{1}{b} and \frac{1}{2}, etc. Even works with \frac1{72} (but not \frac{72}1).
    # Also does a/b --> \\frac{a}{b}
    string = fix_fracs(string)

    # manually change 0.5 --> \frac{1}{2}
    if string == "0.5":
        string = "\\frac{1}{2}"

    # NOTE: X/Y changed to \frac{X}{Y} in dataset, but in simple cases fix in case the model output is X/Y
    string = fix_a_slash_b(string)

    return string


# ---------------------------------------------------------------------------------------------
# math-verify with a HARD timeout.
#
# math-verify's own timeout uses signal.alarm, which only works in a main thread; verl's reward
# loop calls us from ThreadPoolExecutor threads, so with the library timeout disabled a single
# pathological answer (e.g. a trig expression that sympy tries to factor as a degree-144
# polynomial) spins a RewardLoopWorker forever and the whole training step hangs.
# A thread cannot be interrupted, so the
# symbolic check runs in small helper subprocesses (plain subprocess.Popen, no CUDA involved) that are
# killed and respawned when a call exceeds MATH_VERIFY_TIMEOUT seconds. A timeout counts as
# "not equivalent".
# ---------------------------------------------------------------------------------------------
MATH_VERIFY_TIMEOUT = float(os.environ.get("POWERRL_MATH_VERIFY_TIMEOUT", "5"))
MATH_VERIFY_WORKERS = int(os.environ.get("POWERRL_MATH_VERIFY_WORKERS", "4"))
MATH_VERIFY_MAX_CHARS = int(os.environ.get("POWERRL_MATH_VERIFY_MAX_CHARS", "2000"))
MATH_VERIFY_STARTUP_TIMEOUT = float(os.environ.get("POWERRL_MATH_VERIFY_STARTUP_TIMEOUT", "300"))


def _math_verify_inproc(gt: str, pred: str) -> bool:
    from math_verify import parse, verify

    return bool(verify(parse(f"${gt}$", parsing_timeout=None), parse(f"${pred}$", parsing_timeout=None), timeout_seconds=None))


def _math_verify_server_stdio() -> None:
    """Helper-process loop (plain subprocess): length-prefixed pickled (gt, pred) on stdin -> bool on stdout."""
    import pickle
    import struct

    # die with the parent even if stuck inside sympy: a watchdog thread polls the parent pid
    # (PR_SET_PDEATHSIG is NOT used: it is tied to the spawning *thread*, and the reward loop
    # calls us from pool threads)
    import threading as _th
    import time as _time

    _ppid = os.getppid()

    def _watch():
        while True:
            _time.sleep(2)
            if os.getppid() != _ppid:
                os._exit(0)

    _th.Thread(target=_watch, daemon=True).start()
    inp, out = sys.stdin.buffer, sys.stdout.buffer
    _math_verify_inproc("1", "1")  # warm the imports (sympy/math_verify) before signalling ready
    out.write(b"\x02")  # handshake: ready
    out.flush()
    while True:
        hdr = inp.read(4)
        if len(hdr) < 4:
            return
        (n,) = struct.unpack("!I", hdr)
        gt, pred = pickle.loads(inp.read(n))
        try:
            ok = _math_verify_inproc(gt, pred)
        except Exception:  # noqa: BLE001
            ok = False
        out.write(b"\x01" if ok else b"\x00")
        out.flush()


class _VerifyHelper:
    """One helper subprocess. Uses subprocess (not multiprocessing) so it never re-imports the parent's
    __main__ and works identically under Ray workers, pytest and plain scripts."""

    def __init__(self):
        self.proc = None
        self.start()

    def start(self) -> None:
        import subprocess

        here = os.path.dirname(os.path.abspath(__file__))  # effort/reward: makes `verifiers` importable in the helper
        env = dict(os.environ)
        env["PYTHONPATH"] = here + os.pathsep + env.get("PYTHONPATH", "")
        env.setdefault("PYTHONUNBUFFERED", "1")
        self.proc = subprocess.Popen(
            [sys.executable, "-c", "from verifiers import _math_verify_server_stdio as f; f()"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            env=env,
        )
        # wait for the ready byte so the per-call timeout never includes the (slow) sympy import
        import select

        ready, _, _ = select.select([self.proc.stdout], [], [], MATH_VERIFY_STARTUP_TIMEOUT)
        if not ready or self.proc.stdout.read(1) != b"\x02":
            self.kill()
            raise RuntimeError("math-verify helper failed to start")

    def kill(self) -> None:
        try:
            self.proc.kill()
            self.proc.wait(5)
        except Exception:  # noqa: BLE001
            pass

    def call(self, gt: str, pred: str, timeout: float):
        """True/False from math-verify, or None if the call timed out / the helper died."""
        import pickle
        import select
        import struct

        try:
            payload = pickle.dumps((gt, pred))
            self.proc.stdin.write(struct.pack("!I", len(payload)) + payload)
            self.proc.stdin.flush()
            ready, _, _ = select.select([self.proc.stdout], [], [], timeout)
            if ready:
                b = self.proc.stdout.read(1)
                if len(b) == 1:
                    return b == b"\x01"
        except (OSError, ValueError, BrokenPipeError):
            pass
        self.kill()
        try:
            self.start()
        except RuntimeError:
            self.start()  # second attempt; if this also fails let it raise (verify_boxed catches)
        return None


class MathVerifyPool:
    """A few helper processes, each serving one symbolic check at a time; thread-safe."""

    def __init__(self, n_workers: int = MATH_VERIFY_WORKERS, timeout: float = MATH_VERIFY_TIMEOUT):
        self.timeout = timeout
        self.idle: queue.Queue = queue.Queue()
        for _ in range(max(1, n_workers)):
            self.idle.put(_VerifyHelper())
        self.n_timeouts = 0

    def verify(self, gt: str, pred: str):
        helper = self.idle.get()
        try:
            out = helper.call(gt, pred, self.timeout)
        finally:
            self.idle.put(helper)
        if out is None:
            self.n_timeouts += 1
        return out


_POOL: MathVerifyPool | None = None
_POOL_LOCK = threading.Lock()


def _pool() -> MathVerifyPool:
    global _POOL
    if _POOL is None:
        with _POOL_LOCK:
            if _POOL is None:
                _POOL = MathVerifyPool()
    return _POOL


def math_verify_equiv(gt: str, pred: str, timeout: float | None = None) -> bool:
    """Symbolic equivalence with a hard wall-clock timeout (False on timeout/parse failure)."""
    if len(pred) > MATH_VERIFY_MAX_CHARS or len(gt) > MATH_VERIFY_MAX_CHARS:
        return False
    pool = _pool()
    if timeout is not None and timeout != pool.timeout:
        helper = pool.idle.get()
        try:
            out = helper.call(gt, pred, timeout)
        finally:
            pool.idle.put(helper)
    else:
        out = pool.verify(gt, pred)
    return bool(out)


def verify_boxed(solution_str: str, ground_truth: str, verifier: str = "math_verify") -> tuple[bool, str]:
    """Correctness of the last \\boxed{...} in ``solution_str`` against ``ground_truth``.

    verifier="math_verify" (default, the paper's setting): Hendrycks-MATH string equivalence of the boxed answer, and when
    that fails, math-verify symbolic equivalence run in a helper process with a hard timeout (MathVerifyPool); a failure,
    timeout or parse error keeps the string-check result.
    verifier="hendrycks": the string check alone.
    No boxed answer -> wrong (so truncated responses score 0).
    """
    try:
        boxed = last_boxed_only_string(solution_str)
        if boxed is None:
            return False, ""
        pred = remove_boxed(boxed)
        gt = str(ground_truth).strip()
        gt_boxed = last_boxed_only_string(gt)
        if gt_boxed is not None:
            gt = remove_boxed(gt_boxed)
        ok = bool(is_equiv(pred, gt))
        if not ok and verifier == "math_verify":
            try:
                ok = math_verify_equiv(gt, pred)
            except Exception:  # noqa: BLE001
                ok = False
        return ok, pred
    except Exception:  # noqa: BLE001
        return False, ""




def is_choice_gt(gt: str) -> bool:
    return len(gt.strip()) == 1 and gt.strip().upper() in "ABCDEFGHIJ"


def verify_choice(solution_str: str, ground_truth: str) -> tuple[bool, str]:
    """Multiple-choice: the last \\boxed{} must contain the gold letter (optionally wrapped: \\boxed{(C)}, \\boxed{\\text{C}})."""
    import re
    boxed = last_boxed_only_string(solution_str)
    if boxed is None:
        return False, ""
    pred = remove_boxed(boxed)
    m = re.search(r"\b([A-J])\b", pred.replace("\\text{", " ").replace("}", " ").replace("(", " ").replace(")", " ").upper())
    letter = m.group(1) if m else ""
    return letter == ground_truth.strip().upper(), pred


def log_length_reward(tokens: int, l0: float, lmax: float) -> float:
    import math
    if tokens <= l0:
        return 1.0
    if tokens >= lmax:
        return 0.0
    return min(1.0, max(0.0, 1.0 - math.log(tokens / l0) / math.log(lmax / l0)))


def linear_length_reward(tokens: int, l0: float, lmax: float) -> float:
    """clip(1 - (l - L0) / (Lmax - L0), 0, 1): the share of the [L0, Lmax] budget left unused (threshold measure uniform on
    [L0, Lmax]). Pressure per e-fold grows with l (l / (Lmax - L0)), so levels settle at intermediate lengths instead of all
    collapsing to L0 as under the log form."""
    if tokens <= l0:
        return 1.0
    if tokens >= lmax:
        return 0.0
    return min(1.0, max(0.0, 1.0 - (tokens - l0) / (lmax - l0)))


LENGTH_MODES = ("log", "linear", "step")


def length_reward_fn(tokens: float, l0: float, lmax: float, mode: str = "log") -> float:
    if mode == "linear":
        return linear_length_reward(tokens, l0, lmax)
    if mode == "log":
        return log_length_reward(tokens, l0, lmax)
    raise ValueError(f"unknown length mode {mode!r}")


