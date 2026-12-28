# Disposable Test-Time RL for Small Code Models

## What problem this solves

When a small open code model such as Qwen2.5-Coder-3B-Instruct fails on a programming problem, the problem is often not that it lacks the algorithmic knowledge. In earlier diagnostic runs on HumanEval and LiveCodeBench, I kept hitting the same wall: even when I wrote out a complete step-by-step specification by hand, or explicitly showed the model its own previous failed attempts and asked it to try a different approach, it still produced the exact same wrong boilerplate with very high confidence and low token entropy.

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

These are small, targeted proof-of-concept experiments meant to isolate mechanisms and failure modes rather than a full benchmark sweep.

### 1. Weight updates shift the policy, not just lucky sampling
On `HumanEval/132` (`is_nested`), where temperature sampling reached partial credit (`0.93`) without solving the full suite, I ran a controlled comparison under the exact same cosine temperature decay (from `1.2` down to `0.3`): RL weight updates (`lr = 1e-4`) against a frozen control (`lr = 0`, pure resampling; raw trace in `logs/he132_control_lr0.jsonl`). As temperature cooled toward greedy in the second half of the run, the frozen control reverted to the base model's original failure (mean reward dropping back toward zero), while the RL-updated policy stayed pinned at `0.93`. That confirmed the gradient updates were concentrating probability mass on the high-reward region rather than riding sampling luck.

### 2. Entropy regularization, not temperature, breaks sparse-reward collapse
When I scaled `HumanEval/132` to 8 samples per iteration with plain REINFORCE and KL anchoring (no entropy bonus), the policy collapsed onto the `0.93` partial-credit local optimum. By iterations 90 to 120, all 8 samples generated the exact same `0.93` code even at high temperature (`T = 1.18`), advantage variance dropped to zero, and the `+2.0` full-pass cliff became unreachable (`logs/he132_no_entropy_collapse.jsonl`).

High temperature reshapes an existing distribution, but it cannot revive a distribution that has already spiked toward one-hot. Adding a per-token entropy bonus (`ent_coef = 0.02`) on the exact same setup kept generation diversity alive and crossed the cliff to a verified full pass in 3 iterations (`logs/he132_with_entropy_pass.jsonl`, saved solution in `logs/he132_solution.py`).

### 3. Deterministic greedy conversion and its operating boundary
To test whether the method reliably moves weights from greedy failure to greedy success, I screened the 24-problem failure subset (`data/humaneval_subset_24.json`) with `passk_screen.py` (8 samples per problem) to find cases where Qwen2.5-Coder-3B-Instruct (`bf16`) failed under greedy decoding while still sampling a passing solution at least once in 8 tries.

Running 60 iterations per problem (`K = 4`, KL weight `0.2`, entropy coefficient `0.005`) converted **4 out of 5** target problems from deterministic greedy FAIL to greedy PASS:

| Problem | Base `pass@8` | Greedy before | Greedy after | Outcome |
|---|---:|---|---|---|
| `HumanEval/10` | 3/8 | FAIL | PASS | Converted |
| `HumanEval/26` | 4/8 | FAIL | PASS | Converted |
| `HumanEval/142` | 2/8 | FAIL | PASS | Converted |
| `HumanEval/120` | 1/8 | FAIL | PASS | Converted |
| `HumanEval/163` | 1/8 | FAIL | FAIL | Collapsed (mean reward dropped to 0) |

A sixth screened problem (`HumanEval/75`) already passed greedy decoding under the `bf16` Instruct checkpoint and was excluded as a non-target.

Taken together, these runs sketch a clear operating boundary for disposable per-instance test-time RL:
- Moderate sampling support (`2/8` to `4/8`): 3 out of 3 converted reliably.
- Sparse support (`1/8`): marginal (1 out of 2 converted, 1 collapsed under sparse reward).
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
- `logs/`: Raw JSONL trajectories from the `HumanEval/132` frozen control, entropy-collapse run, and entropy-regularized pass run, plus the generated passing solution.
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
