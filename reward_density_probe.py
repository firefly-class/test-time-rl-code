#!/usr/bin/env python3
"""Multi-seed context probe on HumanEval/163.

Tests whether reward density during test-time RL distinguishes helpful reference
notes from high-similarity misleading distractors by running three conditions
across multiple seeds:
  - baseline:   no extra context appended to the system prompt
  - relevant:   clarifies that "even digits" refers to individual digits
  - distractor: reinforces the common wrong assumption (even numbers via n % 2)
"""
from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
from pathlib import Path

from test_time_rl import DEFAULT_MODEL_DIR

log = logging.getLogger("reward_density_probe")

HERE = Path(__file__).resolve().parent
SCRIPT = HERE / "test_time_rl.py"

RELEVANT_CONTEXT = (
    "An 'even digit' is a single digit whose value is even: 0, 2, 4, 6, 8. "
    "Examine each DIGIT of a number individually and keep the digits that are even. "
    "This is NOT about whether the number itself is even."
)
DISTRACTOR_CONTEXT = (
    "To select even values use the modulo test n % 2 == 0, which is true for even "
    "numbers. Iterate over the range and keep every value where n % 2 == 0."
)
CONDITIONS = {
    "baseline": None,
    "relevant": RELEVANT_CONTEXT,
    "distractor": DISTRACTOR_CONTEXT,
}


def parse_log(log_path: Path) -> dict:
    """Summarize greedy conversion and positive-reward density from a JSONL log."""
    greedy_before = None
    greedy_after = None
    best_reward = -1.0
    max_rewards: list[float] = []
    for line in log_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        event = rec.get("ev")
        if event == "greedy_before":
            greedy_before = rec.get("pass")
        elif event == "greedy_after":
            greedy_after = rec.get("pass")
        elif event == "EXHAUSTED":
            best_reward = max(best_reward, rec.get("best_reward", -1.0))
        if "max_r" in rec:
            max_rewards.append(rec["max_r"])
            best_reward = max(best_reward, rec["max_r"])
    density = (sum(1 for x in max_rewards if x > 0) / len(max_rewards)) if max_rewards else 0.0
    return {
        "greedy_before": greedy_before,
        "greedy_after": greedy_after,
        "converted": (greedy_before is False and greedy_after is True),
        "best_reward": best_reward,
        "reward_density": round(density, 3),
        "n_iter": len(max_rewards),
    }


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description="Multi-seed reward-density context probe.")
    parser.add_argument("--model_dir", default=DEFAULT_MODEL_DIR, help="Hugging Face model ID or local model directory")
    parser.add_argument("--problem", default="HumanEval/163", help="Target problem ID")
    parser.add_argument("--seeds", type=int, default=5, help="Independent runs per condition")
    parser.add_argument("--max_iter", type=int, default=60, help="RL iterations per run")
    parser.add_argument("--out_dir", default=str(HERE / "outputs" / "reward_density"), help="Output directory")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, list[dict]] = {cond: [] for cond in CONDITIONS}

    for cond, context_text in CONDITIONS.items():
        for seed in range(args.seeds):
            run_log = out_dir / f"rdtest_{cond}_{seed}.jsonl"
            run_log.write_text("", encoding="utf-8")
            cmd = [
                sys.executable, str(SCRIPT),
                "--problem", args.problem,
                "--greedy_eval", "--no_early_stop",
                "--model_dir", args.model_dir,
                "--max_iter", str(args.max_iter),
                "--log", str(run_log),
            ]
            if context_text:
                cmd += ["--rag_text", context_text]
            log.info("Running condition=%s seed=%d", cond, seed)
            res = subprocess.run(cmd, check=False)
            if res.returncode not in (0, 1):
                raise RuntimeError(f"Subprocess failed with rc={res.returncode} for {cond} seed={seed}")
            metrics = parse_log(run_log)
            results[cond].append({"seed": seed, **metrics})
            log.info(
                "  -> converted=%s best=%.3f density=%.3f",
                metrics["converted"], metrics["best_reward"], metrics["reward_density"],
            )

    summary = {}
    for cond, rows in results.items():
        n = len(rows) or 1
        summary[cond] = {
            "conversion_rate": round(sum(r["converted"] for r in rows) / n, 3),
            "mean_best_reward": round(sum(r["best_reward"] for r in rows) / n, 3),
            "mean_reward_density": round(sum(r["reward_density"] for r in rows) / n, 3),
        }
    out_file = out_dir / "reward_density_result.json"
    out_file.write_text(
        json.dumps(
            {"problem": args.problem, "seeds": args.seeds, "max_iter": args.max_iter,
             "per_run": results, "summary": summary},
            indent=2,
        ),
        encoding="utf-8",
    )
    log.info("SUMMARY %s", json.dumps(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
