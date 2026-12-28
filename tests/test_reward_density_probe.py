"""Unit tests for reward_density_probe.parse_log on synthetic and real JSONL logs."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import reward_density_probe as rdp  # noqa: E402


def test_parse_log_computes_conversion_and_density(tmp_path: Path):
    log_file = tmp_path / "sample.jsonl"
    rows = [
        {"ev": "greedy_before", "pass": False},
        {"ev": "iter", "iter": 0, "max_r": 0.0},
        {"ev": "iter", "iter": 1, "max_r": 0.5},
        {"ev": "iter", "iter": 2, "max_r": 3.0},
        {"ev": "iter", "iter": 3, "max_r": 0.0},
        {"ev": "greedy_after", "pass": True},
        {"ev": "EXHAUSTED", "best_reward": 3.0},
    ]
    log_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    res = rdp.parse_log(log_file)
    assert res["greedy_before"] is False
    assert res["greedy_after"] is True
    assert res["converted"] is True
    assert res["best_reward"] == 3.0
    assert res["reward_density"] == 0.5
    assert res["n_iter"] == 4


def test_parse_log_handles_non_converted_collapse_log():
    res = rdp.parse_log(ROOT / "logs" / "he132_no_entropy_collapse.jsonl")
    assert res["converted"] is False
    assert res["n_iter"] == 121
    assert abs(res["best_reward"] - 0.929) < 1e-6
    assert res["reward_density"] == 1.0


def test_parse_log_handles_entropy_pass_log():
    res = rdp.parse_log(ROOT / "logs" / "he132_with_entropy_pass.jsonl")
    assert res["best_reward"] == 3.0
    assert res["n_iter"] == 4  # 3 iter records + 1 SUCCESS record carrying max_r=3.0
