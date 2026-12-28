#!/usr/bin/env python3
"""Screen benchmark problems for non-zero sampling support (pass@k > 0).

Per-instance test-time RL works when the base model already samples a passing
solution occasionally even though greedy decoding fails. This script samples
K independent candidates per problem with no weight updates so we can separate
targets with non-zero support from problems completely outside the base model's
sampling distribution.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import torch

from test_time_rl import (
    BENCH,
    DEFAULT_MODEL_DIR,
    SYS_PROMPT_FILE,
    build_prompt_ids,
    compute_reward,
    extract_code,
    gen_mode,
    load_policy,
)

log = logging.getLogger("passk_screen")


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description="Screen benchmark problems by sampling pass@k.")
    parser.add_argument("--model_dir", default=DEFAULT_MODEL_DIR, help="Hugging Face model ID or local model directory")
    parser.add_argument("--bench", default=str(BENCH), help="Path to benchmark JSON file")
    parser.add_argument("--K", type=int, default=8, help="Samples drawn per problem")
    parser.add_argument("--batch", type=int, default=4, help="Generation batch size (caps VRAM)")
    parser.add_argument("--temperature", type=float, default=0.8, help="Sampling temperature")
    parser.add_argument("--max_new_tokens", type=int, default=512, help="Maximum tokens generated per sample")
    parser.add_argument(
        "--log",
        default=str(Path(__file__).resolve().parent / "outputs" / "passk_screen.jsonl"),
        help="Output JSONL path",
    )
    args = parser.parse_args()

    t0 = time.time()
    log_path = Path(args.log)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    bench = json.loads(Path(args.bench).read_text(encoding="utf-8"))
    system = (
        SYS_PROMPT_FILE.read_text(encoding="utf-8")
        if SYS_PROMPT_FILE.exists()
        else "You are an expert Python programmer. Write correct, efficient code."
    )

    with open(log_path, "a", encoding="utf-8") as logf:
        def emit(rec: dict) -> None:
            rec["t"] = round(time.time() - t0, 1)
            logf.write(json.dumps(rec) + "\n")
            logf.flush()
            log.info("%s", json.dumps({k: v for k, v in rec.items() if k != "t"}))

        emit({"ev": "load", "model_dir": args.model_dir, "K": args.K, "T": args.temperature, "n_prob": len(bench)})
        model, tok, _ = load_policy(torch.bfloat16, args.model_dir)
        gen_mode(model)
        model.eval()

        candidates = []
        for prob in bench:
            ids = build_prompt_ids(tok, prob, system)
            n_passed, best = 0, 0.0
            done = 0
            while done < args.K:
                batch_n = min(args.batch, args.K - done)
                with torch.no_grad():
                    out = model.generate(
                        ids, do_sample=True, temperature=args.temperature, top_p=0.95,
                        max_new_tokens=args.max_new_tokens, num_return_sequences=batch_n,
                        use_cache=True, pad_token_id=tok.pad_token_id,
                    )
                for k in range(batch_n):
                    gen_tokens = out[k, ids.shape[1]:]
                    code = extract_code(tok.decode(gen_tokens, skip_special_tokens=True))
                    reward, all_pass, _ = compute_reward(prob, code)
                    n_passed += int(all_pass)
                    best = max(best, reward)
                done += batch_n
                torch.cuda.empty_cache()
            task_id = prob["task_id"]
            emit({"ev": "prob", "task_id": task_id, "pass_at_k": n_passed, "K": args.K, "best_reward": round(best, 3)})
            if n_passed > 0:
                candidates.append(task_id)

        emit({"ev": "DONE", "candidates_passk_gt0": candidates, "n_candidates": len(candidates), "n_total": len(bench)})
    return 0


if __name__ == "__main__":
    sys.exit(main())
