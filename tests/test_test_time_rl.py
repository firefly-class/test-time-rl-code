"""CPU-only unit tests for test_time_rl.py and the exported HumanEval artifacts."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import test_time_rl as rl  # noqa: E402

BENCH = json.loads((ROOT / "data" / "humaneval_subset_24.json").read_text(encoding="utf-8"))
BY_ID = {p["task_id"]: p for p in BENCH}


def test_top_level_asserts_excludes_loop_nested_asserts_on_he53():
    he53 = BY_ID["HumanEval/53"]
    asserts = rl.top_level_asserts(he53["test"], he53["entry_point"])
    assert len(asserts) == 5
    assert all("x, y" not in a and "x + y" not in a for a in asserts)


def test_compute_reward_full_pass_on_he53_including_loop_check():
    he53 = BY_ID["HumanEval/53"]
    code = "def add(x: int, y: int):\n    return x + y\n"
    reward, all_pass, detail = rl.compute_reward(he53, code)
    assert all_pass is True
    assert detail["n_pass"] == detail["n_explicit"] == 5
    assert reward == 3.0


def test_compute_reward_partial_credit_without_full_pass_bonus():
    he53 = BY_ID["HumanEval/53"]
    # Passes only candidate(0, 1) == 1 and candidate(1, 0) == 1 out of 5 top-level asserts.
    code = "def add(x: int, y: int):\n    return 1\n"
    reward, all_pass, detail = rl.compute_reward(he53, code)
    assert all_pass is False
    assert detail["n_explicit"] == 5
    assert detail["n_pass"] == 2
    assert abs(reward - 0.4) < 1e-9


def test_compute_reward_exported_he132_solution_passes_full_suite():
    he132 = BY_ID["HumanEval/132"]
    sol = (ROOT / "logs" / "he132_solution.py").read_text(encoding="utf-8")
    reward, all_pass, detail = rl.compute_reward(he132, sol)
    assert all_pass is True
    assert detail["n_pass"] == detail["n_explicit"]
    assert reward == 3.0


def test_compute_reward_handles_infinite_loop_timeout():
    prob = {
        "task_id": "Synthetic/timeout",
        "entry_point": "spin",
        "prompt": "def spin(x):\n    pass\n",
        "test": "def check(candidate):\n    assert candidate(1) == 1\n",
    }
    code = "def spin(x):\n    while True:\n        pass\n"
    reward, all_pass, detail = rl.compute_reward(prob, code, timeout_s=1)
    assert all_pass is False
    assert reward == 0.0
    assert detail["err"] == "timeout_check"


def test_compute_reward_handles_syntax_error_and_missing_entrypoint():
    he53 = BY_ID["HumanEval/53"]
    r1, ap1, d1 = rl.compute_reward(he53, "def add(x, y:\n    return x + y")
    assert r1 == 0.0 and ap1 is False and d1["err"].startswith("def:SyntaxError")
    # HumanEval prompts contain a docstring-only stub for entry_point, so a wrong
    # function name falls back to the stub returning None and fails assertions.
    r2, ap2, d2 = rl.compute_reward(he53, "def wrong_name(x, y):\n    return x + y")
    assert r2 == 0.0 and ap2 is False and d2["err"].startswith("check:AssertionError")
    # Without a stub in prompt, missing entry_point is flagged explicitly.
    no_stub = {**he53, "prompt": ""}
    r3, ap3, d3 = rl.compute_reward(no_stub, "def wrong_name(x, y):\n    return x + y")
    assert r3 == 0.0 and ap3 is False and d3["err"] == "add_not_defined"


def test_extract_code_handles_fenced_and_raw_blocks():
    fenced = "Here is the code:\n```python\ndef f(x):\n    return x + 1\n```\nDone."
    assert rl.extract_code(fenced) == "def f(x):\n    return x + 1"
    raw = "  def g(x):\n      return x * 2  "
    assert rl.extract_code(raw) == "def g(x):\n      return x * 2"


def test_cosine_anneal_endpoints_and_monotonic_decay():
    assert rl.cosine_anneal(0, 10, 1.2, 0.3) == 1.2
    assert abs(rl.cosine_anneal(9, 10, 1.2, 0.3) - 0.3) < 1e-9
    assert rl.cosine_anneal(0, 1, 1.2, 0.3) == 0.3
    vals = [rl.cosine_anneal(i, 10, 1.2, 0.3) for i in range(10)]
    assert vals == sorted(vals, reverse=True)


def test_build_initial_user_contains_prompt_and_asserts():
    he132 = BY_ID["HumanEval/132"]
    asserts = rl.top_level_asserts(he132["test"], he132["entry_point"])
    msg = rl.build_initial_user(he132["prompt"], asserts)
    assert "### SPEC START ###" in msg
    assert "def is_nested(string):" in msg
    assert asserts[0] in msg
    assert "### SPEC END ###" in msg


def test_all_24_benchmark_entries_have_clean_standard_schema():
    assert len(BENCH) == 24
    for prob in BENCH:
        assert set(prob.keys()) == {"task_id", "entry_point", "prompt", "test"}
        assert isinstance(rl.top_level_asserts(prob["test"], prob["entry_point"]), list)
