# Disposable Test-Time RL for Small Code Models

## What problem this solves

When a small open code model such as Qwen2.5-Coder-3B-Instruct fails on a programming problem, the issue is often not that it lacks the algorithmic knowledge. In earlier diagnostic runs on HumanEval and LiveCodeBench, I kept hitting the same wall: even when I wrote out a complete step-by-step specification by hand, or explicitly showed the model its own previous failed attempts and asked it to try a different approach, it still produced the exact same wrong boilerplate with very high confidence and low token entropy.

That happens because familiar coding patterns are baked directly into the weights during pre-training. Prompt instructions live only in the context window, and on high-confidence failures a prompt instruction is not strong enough to dislodge a weight-level habit.

This repository tests a different way to spend test-time compute. Instead of spending extra compute only on longer chains of thought from frozen weights, we attach a fresh, disposable LoRA adapter to a frozen 3B model for one hard problem, update only the adapter weights using real unit-test execution as the reward signal, and throw the adapter away once the problem is solved. Everything runs locally on a single 16 GB GPU.

## How it works

Given a single coding problem and its unit tests (`test_time_rl.py`):

1. Load the frozen base model (Qwen2.5-Coder-3B-Instruct in `bf16`) and attach a rank-16 LoRA adapter to the attention and MLP projections (about 30M trainable parameters).
2. At each iteration, sample `K` candidate implementations from the current policy under a cosine temperature schedule.
3. Run each candidate in Python with a timeout against the problem's test suite. The reward combines smooth partial credit from individual top-level assertions with a `+2.0` bonus for passing the complete `check(candidate)` test suite.
4. Update only the LoRA weights with REINFORCE using the batch mean reward as baseline, a KL penalty anchoring the adapter to the frozen base model, and a per-token entropy bonus so the policy does not collapse prematurely onto a partial-credit shortcut.
5. Every few iterations, check greedy accuracy on a small held-out set of anchor problems; if accuracy drops past a tolerance threshold, roll back to the last clean checkpoint and halve the learning rate.

The pass criterion is deliberately strict: we do not count a lucky high-temperature sample as a win. Instead, we test whether deterministic greedy decoding (`do_sample=False`) flips from failing before training to passing after training.

## What the experiments showed

These are small, targeted proof-of-concept experiments meant to isolate mechanisms and failure modes rather than a full benchmark sweep. Every number below comes directly from the raw JSONL logs in `logs/`.

### 1. Weight updates shift the policy, not just lucky sampling

On `HumanEval/132` (`is_nested`), where Qwen2.5-Coder-3B-Instruct reaches partial credit (`0.929`, 13 of 14 explicit assertions) without solving the full suite at `pass@8`, I ran a paired comparison under the exact same cosine temperature decay (`T` from `1.2` down to `0.3`, `50` iterations, `K = 4`, `beta = 0.1`, `ent_coef = 0.0`, `--no_early_stop --greedy_eval`): RL weight updates (`lr = 1e-4`, `logs/he132_ablation_lr1e4.jsonl`) against a frozen control (`lr = 0.0`, pure resampling with `kl = 0.0` throughout, `logs/he132_ablation_lr0.jsonl`).

- First half (`iter 0` to `24`, `T = 1.20` down to `0.76`): mean reward `0.780` (`lr = 1e-4`) vs `0.568` (`lr = 0.0`).
- Second half (`iter 25` to `49`, `T = 0.74` down to `0.30`): mean reward `0.701` vs `0.322`.
- Last 10 iterations (`T <= 0.37`): mean reward `0.596` vs `0.232`, with the frozen control returning `0/4` positive samples on `4` of the last `10` iterations (`5/25` across the second half) compared to `0/25` for the RL-updated run.

Neither run crosses the `+2.0` full-pass cliff without entropy regularization (both peak at `0.929` and remain `greedy_after = False`), which shows two things at once: gradient updates concentrate mass on the high-reward region as temperature cools rather than relying on sampling luck, and plain REINFORCE without entropy regularization stalls on the partial-credit plateau.

Note on provenance: the raw JSONL from my original June 50-iteration ablation was not preserved, so `logs/he132_ablation_lr1e4.jsonl` and `logs/he132_ablation_lr0.jsonl` are fresh reproductions run directly with `test_time_rl.py` on the native Hugging Face `bf16` checkpoint. The separate fixed-temperature resampling control (`T = 1.2` throughout, `30` iterations, `K = 8`, `240` samples, `lr = 0.0`) is kept in `logs/he132_fixed_temp_control_lr0.jsonl` and referenced in Section 2 below.

### 2. Entropy regularization, not temperature, breaks sparse-reward collapse

These `HumanEval/132` runs used `Qwen2.5-Coder-3B-Instruct` loaded from a `Q4_K_M` GGUF checkpoint dequantized to `bf16` via `test_time_rl.py`.

When I scaled `HumanEval/132` to `K = 8` samples per iteration with plain REINFORCE and KL anchoring (`beta = 0.1`, no entropy bonus, stopped at `iter 120`, `logs/he132_no_entropy_collapse.jsonl`), the policy locked onto the `0.93` partial-credit local optimum. Between iterations `90` and `120`, even while temperature remained high (`T = 1.182` down to `1.168`), `17` out of `31` iterations (including `9` consecutive iterations from `91` through `99`) produced all `8` samples at `0.93` with `pg = 0.0`, and `max_r` never exceeded `0.929`.

High temperature reshapes an existing distribution, but it cannot revive a distribution that has already spiked toward one-hot. Adding a per-token entropy bonus (`ent_coef = 0.02`) on the exact same setup kept generation diversity alive and crossed the cliff to a verified full pass on `iter 3` (`logs/he132_with_entropy_pass.jsonl`, saved passing solution in `logs/he132_solution.py`, verified against all `14` assertions and `check()`). As an attribution check against pure sampling at `T = 1.2`, running `30` iterations of frozen resampling (`K = 8`, `240` samples, `lr = 0.0`, `logs/he132_fixed_temp_control_lr0.jsonl`) never cleared `0.929`.

### 3. Deterministic greedy conversion and its operating boundary

To test whether the method moves weights from deterministic greedy failure to greedy success on the native Hugging Face `Qwen/Qwen2.5-Coder-3B-Instruct` (`bf16`) checkpoint, I screened the 24-problem failure subset (`data/humaneval_subset_24.json`) with `passk_screen.py` (`K = 8`, `T = 0.8`; raw log in `logs/passk_screen_24.jsonl`, with only the local filesystem path in `model_dir` on line 1 replaced by the Hugging Face model ID).

Running `60` iterations per problem (`K = 4`, `T = 1.2` down to `0.3`, `beta = 0.2`, `ent_coef = 0.005`, `lr = 1e-4`, `--no_early_stop --greedy_eval`) converted **4 out of 5** target problems from deterministic greedy FAIL to greedy PASS:

| Problem | Base `pass@8` | Greedy before | Greedy after | Outcome | Raw log |
|---|---:|---|---|---|---|
| `HumanEval/10` | 3/8 | FAIL | PASS | Converted | `logs/he10_greedy_eval.jsonl` |
| `HumanEval/26` | 4/8 | FAIL | PASS | Converted | `logs/he26_greedy_eval.jsonl` |
| `HumanEval/142` | 2/8 | FAIL | PASS | Converted (anchor rollback at iter 39 halved `lr` to `5e-5`) | `logs/he142_greedy_eval.jsonl` |
| `HumanEval/120` | 1/8 | FAIL | PASS | Converted | `logs/he120_greedy_eval.jsonl` |
| `HumanEval/163` | 1/8 | FAIL | FAIL | Reached `3.0` (iter 24–45), then late entropy overshoot at iter 46 | `logs/he163_greedy_eval.jsonl` |

A sixth screened problem (`HumanEval/75`, `pass@8 = 2/8`, `logs/he75_greedy_eval.jsonl`) already passed greedy decoding under the native `bf16` Instruct checkpoint (`greedy_before = True`) and was excluded as a non-target. Note on log headers: these six logs were recorded before `ent_coef` was added to the initial `load` JSON event; `ent_coef = 0.005` was active throughout, as reflected in the per-iteration `ent` values.

Two details from the raw traces are worth calling out directly:
- **Late entropy overshoot under `--no_early_stop` (`HumanEval/163`)**: `HumanEval/163` did not fail to learn from sparse reward. After a slow start (`iter 0` to `16`), it hit `max_r = 3.0` on every iteration from `iter 24` through `iter 45` (`mean_r = 3.0`, all `4/4` samples passing, on `14` of those `22` iterations). Because `--no_early_stop` kept updating after the batch saturated at `3.0` (where uniform batch rewards set `pg = 0`), the constant entropy bonus kept pushing entropy upward (`0.058` at `iter 24` to `0.154` at `iter 45`, then `0.242` to `1.103` from `iter 46` onward), destabilizing the policy at `iter 46` and dropping `mean_r` to `<= 0.125` through `iter 59`. Annealing `ent_coef` down or stopping once greedy passes avoids this failure mode.
- **Anchor rollback in action (`HumanEval/142`)**: at `iter 39`, held-out anchor pass rate dropped from `0.5` to `0.0`, triggering rollback to the `iter 19` LoRA checkpoint and halving `lr` to `5e-5`; the run held `mean_r = 3.0` through `iter 59` and finished with `greedy_after = True`.

Taken together, these runs sketch a clear operating boundary for disposable per-instance test-time RL:
- Moderate sampling support (`2/8` to `4/8`): `3` out of `3` converted reliably.
- Sparse support (`1/8`): marginal (`1` out of `2` converted cleanly; the other learned the solution mid-run and then overshot under fixed `ent_coef` + `--no_early_stop`).
- Zero support (`0/8`): outside the reach of a per-instance weight nudge alone.

### 4. Practical pitfalls caught along the way
- **Silent reward-harness failure on loop-nested assertions**: My first assertion extractor walked every `assert` node in the test file's AST. On problems whose test suite includes randomized checks inside a `for` loop (such as `HumanEval/53`), executing that inner assertion standalone raised `NameError` on the loop variables and silently made the full-pass bonus unreachable. Separating top-level assertions (used only for fractional credit) from running the complete `check(candidate)` function fixed the bug; `tests/test_test_time_rl.py` verifies this directly.
- **Reward density as a context-relevance probe (open follow-up, not a claimed result)**: `reward_density_probe.py` tests whether reward density during test-time RL can tell helpful reference notes apart from high-similarity misleading distractors on `HumanEval/163`. A single-seed Instruct run showed a misleading distractor blocking conversion while baseline and relevant context both converted, whereas a 5-seed rerun accidentally targeted the base checkpoint instead of Instruct and stayed at 0/5 across all three conditions (no dynamic range). The probe script is kept here as an open starting point rather than a confirmed finding.

## Repository layout

- `test_time_rl.py`: Self-contained per-instance LoRA REINFORCE loop with unit-test reward execution, KL anchoring, entropy regularization, anchor rollback, and greedy before/after evaluation.
- `passk_screen.py`: Samples `K` candidates per problem to separate targets with non-zero sampling support from zero-support problems.
- `reward_density_probe.py`: Multi-seed probe comparing baseline, relevant, and misleading context passed through `--rag_text`.
- `data/humaneval_subset_24.json`: The 24 HumanEval problems used for screening and testing.
- `prompts/system_code.txt`: System prompt shared across all runs.
- `logs/`: Raw JSONL traces for the `HumanEval/132` cosine-annealed ablation (`he132_ablation_lr1e4.jsonl`, `he132_ablation_lr0.jsonl`), the `HumanEval/132` collapse, entropy-pass, and fixed-temperature resampling control (`he132_no_entropy_collapse.jsonl`, `he132_with_entropy_pass.jsonl`, `he132_fixed_temp_control_lr0.jsonl`, `he132_solution.py`), the `pass@8` screen (`passk_screen_24.jsonl`), and all six `greedy_eval` trajectories (`he10`, `he26`, `he142`, `he120`, `he163`, `he75`).
- `tests/`: CPU-only unit tests (`test_test_time_rl.py` and `test_reward_density_probe.py`) covering the reward harness, loop-nested assertion handling, timeouts, code extraction, schedules, and log parsing.

## Quick start

Run the unit tests on CPU (no GPU or model weights needed):

```bash
pip install -r requirements.txt
pytest -q
```

Screen a model for problems with non-zero sampling support (`pass@8`):

```bash
python3 passk_screen.py \
  --model_dir Qwen/Qwen2.5-Coder-3B-Instruct \
  --K 8 --batch 4 --temperature 0.8
```

Run per-instance test-time RL with deterministic greedy before/after verification:

```bash
python3 test_time_rl.py \
  --model_dir Qwen/Qwen2.5-Coder-3B-Instruct \
  --problem HumanEval/142 \
  --max_iter 60 --K 4 --beta 0.2 --ent_coef 0.005 --lr 1e-4 \
  --no_early_stop --greedy_eval \
  --log outputs/he142_run.jsonl
```

## License

MIT. The included HumanEval problem definitions in `data/humaneval_subset_24.json` come from OpenAI's MIT-licensed `human-eval` benchmark.
