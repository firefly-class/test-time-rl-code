#!/usr/bin/env python3
"""Disposable per-instance test-time RL for small code models.

For a single coding problem, attaches a fresh rank-16 LoRA adapter to a frozen
base model and updates only the adapter weights using executed unit tests as
reward. Uses REINFORCE with a group mean baseline, a KL penalty anchoring the
policy to the base model, and a per-token entropy bonus to prevent premature
collapse onto partial-credit shortcuts.

Reward shaping separates top-level assertions inside check() (smooth fractional
credit in [0, 1]) from running the complete check(candidate) function (+2.0
bonus) so loop-nested assertions execute in their proper lexical scope.
"""
from __future__ import annotations

import argparse
import ast
import glob
import json
import logging
import math
import os
import re
import signal
import sys
import time
from pathlib import Path

log = logging.getLogger("test_time_rl")

THIS = Path(__file__).resolve().parent
DEFAULT_MODEL_DIR = "Qwen/Qwen2.5-Coder-3B-Instruct"
DEVICE = "cuda"
BENCH = THIS / "data" / "humaneval_subset_24.json"
SYS_PROMPT_FILE = THIS / "prompts" / "system_code.txt"
LORA_TARGETS = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
]
CODE_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL)


# --------------------------------------------------------------------------- #
# Prompt formatting and code extraction
# --------------------------------------------------------------------------- #
def extract_code(raw: str) -> str:
    """Return the first fenced Python code block, or the trimmed raw text."""
    match = CODE_FENCE_RE.search(raw)
    if match:
        return match.group(1).strip()
    return raw.strip()


def format_test_block(asserts: list[str]) -> str:
    return "\n".join(asserts)


def build_initial_user(problem_prompt: str, asserts: list[str]) -> str:
    return (
        "### SPEC START ###\n"
        "Function signature and docstring:\n\n"
        f"{problem_prompt}\n\n"
        "TEST CASES the function must pass:\n"
        "```python\n"
        f"{format_test_block(asserts)}\n"
        "```\n"
        "### SPEC END ###\n\n"
        "Write the function implementation now. Output only one ```python fenced block."
    )


# --------------------------------------------------------------------------- #
# Unit-test execution reward harness
# --------------------------------------------------------------------------- #
class _Timeout(Exception):
    pass


def _alarm(_sig, _frm):
    raise _Timeout()


def top_level_asserts(test_code: str, entry_point: str = "") -> list[str]:
    """Extract only top-level assertions inside check().

    Ignoring nested statements prevents loop-scoped assertions (such as
    randomized checks inside a for-loop) from raising NameError when run
    individually for fractional credit.
    """
    _ = entry_point
    try:
        tree = ast.parse(test_code)
    except SyntaxError:
        return []
    fn = next(
        (n for n in ast.walk(tree)
         if isinstance(n, ast.FunctionDef) and n.name == "check"),
        None,
    )
    body = fn.body if fn else tree.body
    out: list[str] = []
    for node in body:
        if isinstance(node, ast.Assert):
            src = ast.get_source_segment(test_code, node)
            if src and "candidate" in src:
                out.append(src.strip())
    return out


def compute_reward(prob: dict, code: str, timeout_s: int = 10) -> tuple[float, bool, dict]:
    """Score a candidate implementation by executing its unit tests.

    Returns (reward, all_pass, detail), where reward is the fraction of passing
    top-level assertions plus 2.0 when the full check(candidate) suite passes.
    """
    prompt, test, entry_point = prob["prompt"], prob["test"], prob["entry_point"]
    detail: dict = {"n_explicit": 0, "n_pass": 0, "full_pass": False, "err": None}

    # Define the candidate function inside a fresh namespace.
    namespace: dict = {}
    try:
        signal.signal(signal.SIGALRM, _alarm)
        signal.alarm(int(timeout_s))
        exec(prompt + "\n" + code + "\n", namespace)
        signal.alarm(0)
        candidate = namespace.get(entry_point)
    except _Timeout:
        signal.alarm(0)
        detail["err"] = "timeout_def"
        return 0.0, False, detail
    except Exception as exc:
        signal.alarm(0)
        detail["err"] = f"def:{type(exc).__name__}:{exc}"
        return 0.0, False, detail

    if candidate is None:
        detail["err"] = f"{entry_point}_not_defined"
        return 0.0, False, detail

    # Award smooth partial credit for each passing top-level assertion.
    explicit = top_level_asserts(test, entry_point)
    detail["n_explicit"] = len(explicit)
    n_pass = 0
    for src in explicit:
        try:
            signal.signal(signal.SIGALRM, _alarm)
            signal.alarm(int(timeout_s))
            exec(src, {**namespace, "candidate": candidate})
            signal.alarm(0)
            n_pass += 1
        except Exception:
            signal.alarm(0)
    detail["n_pass"] = n_pass
    frac = (n_pass / len(explicit)) if explicit else 0.0

    # Run the complete check(candidate) suite so randomized loops keep their scope.
    full_pass = False
    try:
        signal.signal(signal.SIGALRM, _alarm)
        signal.alarm(int(timeout_s))
        test_ns: dict = {}
        exec(test, test_ns)
        test_ns["check"](candidate)
        signal.alarm(0)
        full_pass = True
    except _Timeout:
        signal.alarm(0)
        detail["err"] = "timeout_check"
    except Exception as exc:
        signal.alarm(0)
        detail["err"] = f"check:{type(exc).__name__}:{exc}"
    detail["full_pass"] = full_pass

    reward = frac + (2.0 if full_pass else 0.0)
    return reward, full_pass, detail


def cosine_anneal(step: int, total: int, hi: float, lo: float) -> float:
    """Smoothly anneal sampling temperature from hi down to lo."""
    if total <= 1:
        return lo
    return lo + 0.5 * (hi - lo) * (1.0 + math.cos(math.pi * step / (total - 1)))


# --------------------------------------------------------------------------- #
# Model and policy helpers (torch/transformers imported lazily for CPU tests)
# --------------------------------------------------------------------------- #
def load_policy(dtype, model_dir: str):
    """Load the frozen base model and wrap it with a fresh rank-16 LoRA adapter."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, get_peft_model

    ggufs = glob.glob(os.path.join(model_dir, "*.gguf")) if os.path.isdir(model_dir) else []
    kw = {"gguf_file": os.path.basename(ggufs[0])} if ggufs else {}
    tok = AutoTokenizer.from_pretrained(model_dir, **kw)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(
        model_dir, dtype=dtype, attn_implementation="eager", **kw,
    ).to(DEVICE)
    cfg = LoraConfig(
        r=16, lora_alpha=32, target_modules=LORA_TARGETS,
        lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
    )
    model = get_peft_model(base, cfg)
    # Gradient checkpointing needs input gradients even when base weights are frozen.
    model.enable_input_require_grads()
    model.train()
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return model, tok, n_train


def build_prompt_ids(tok, prob: dict, system: str):
    asserts = top_level_asserts(prob["test"], prob["entry_point"])
    user = build_initial_user(prob["prompt"], asserts)
    msgs = ([{"role": "system", "content": system}] if system else []) + [
        {"role": "user", "content": user},
    ]
    out = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt")
    ids = out["input_ids"] if hasattr(out, "keys") else out
    return ids.to(DEVICE)


def seq_logprob(model, full_ids, prompt_len: int, want_entropy: bool = False):
    """Compute log-probabilities (and optional mean entropy) over generated tokens.

    Restricts lm_head projection to generated positions only so backward passes
    fit comfortably inside 16 GB of VRAM.
    """
    import torch.nn.functional as F

    n_gen = full_ids.shape[1] - prompt_len
    out = model(full_ids, use_cache=False, logits_to_keep=n_gen + 1)
    logits = out.logits[0, :-1, :]
    targets = full_ids[0, prompt_len:]
    logp = F.log_softmax(logits.float(), dim=-1)
    gen_lp = logp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    ent = -(logp.exp() * logp).sum(-1).mean() if want_entropy else None
    return gen_lp.sum(), gen_lp.numel(), gen_lp, ent


def gen_mode(model) -> None:
    """Switch to fast inference: enable KV cache and disable checkpointing."""
    model.gradient_checkpointing_disable()
    model.get_base_model().config.use_cache = True


def train_mode(model) -> None:
    """Switch to memory-lean training: enable checkpointing and disable KV cache."""
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    model.get_base_model().config.use_cache = False


def anchor_passrate(model, tok, anchors: list[dict], system: str, max_new: int) -> float:
    """Measure greedy pass rate on held-out anchor problems to catch forgetting."""
    import torch

    gen_mode(model)
    model.eval()
    n_ok = 0
    with torch.no_grad():
        for prob in anchors:
            ids = build_prompt_ids(tok, prob, system)
            out = model.generate(
                ids, do_sample=False, max_new_tokens=max_new,
                use_cache=True, pad_token_id=tok.pad_token_id,
            )
            gen = out[0, ids.shape[1]:]
            code = extract_code(tok.decode(gen, skip_special_tokens=True))
            _, passed, _ = compute_reward(prob, code)
            n_ok += int(passed)
    model.train()
    return n_ok / max(1, len(anchors))


def greedy_pass(model, tok, prob: dict, system: str, max_new: int) -> bool:
    """Check deterministic greedy decoding on the target problem.

    Greedy FAIL before training flipping to greedy PASS after training verifies
    that probability mass actually shifted in the weights rather than relying on
    a lucky high-temperature sample.
    """
    import torch

    gen_mode(model)
    model.eval()
    with torch.no_grad():
        ids = build_prompt_ids(tok, prob, system)
        out = model.generate(
            ids, do_sample=False, max_new_tokens=max_new,
            use_cache=True, pad_token_id=tok.pad_token_id,
        )
        code = extract_code(tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True))
        _, passed, _ = compute_reward(prob, code)
    model.train()
    return bool(passed)


# --------------------------------------------------------------------------- #
# Main per-instance RL loop
# --------------------------------------------------------------------------- #
def run(args: argparse.Namespace) -> int:
    import torch

    t0 = time.time()
    log_path = Path(args.log)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    out_root = Path(args.out_dir)

    with open(log_path, "a", encoding="utf-8") as logf:
        def emit(rec: dict) -> None:
            rec["t"] = round(time.time() - t0, 1)
            logf.write(json.dumps(rec) + "\n")
            logf.flush()
            summary = " ".join(f"{k}={v}" for k, v in rec.items() if k != "t")
            log.info("[%7.1fs] %s", rec["t"], summary)

        bench = json.loads(Path(args.bench).read_text(encoding="utf-8"))
        by_id = {p["task_id"]: p for p in bench}
        if args.problem not in by_id:
            raise KeyError(f"Problem {args.problem!r} not found in {args.bench}")
        prob = by_id[args.problem]
        anchors = [p for p in bench if p["task_id"] != args.problem][:args.anchor_k]
        system = (
            SYS_PROMPT_FILE.read_text(encoding="utf-8")
            if SYS_PROMPT_FILE.exists()
            else "You are an expert Python programmer. Write correct, efficient code."
        )
        if args.rag_text:
            system = system + "\n\n# Relevant reference (retrieved):\n" + args.rag_text
            emit({"ev": "rag_inject", "rag_chars": len(args.rag_text)})

        dtype = torch.bfloat16 if args.bf16 else torch.float16
        emit({
            "ev": "load", "problem": args.problem, "dtype": str(dtype),
            "max_iter": args.max_iter, "K": args.K, "beta": args.beta,
            "ent_coef": args.ent_coef, "lr": args.lr,
        })
        model, tok, n_train = load_policy(dtype, args.model_dir)
        free, _ = torch.cuda.mem_get_info()
        emit({"ev": "loaded", "trainable_params": n_train, "vram_free_gb": round(free / 1e9, 2)})

        opt = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad], lr=args.lr,
        )

        prompt_ids = build_prompt_ids(tok, prob, system)
        prompt_len = prompt_ids.shape[1]
        if args.greedy_eval:
            emit({"ev": "greedy_before", "pass": greedy_pass(model, tok, prob, system, args.max_new_tokens)})

        best_reward = -1.0
        best_ckpt = {
            k: v.detach().clone()
            for k, v in model.state_dict().items()
            if "lora" in k.lower()
        }
        base_anchor = None
        lr_now = args.lr

        for step in range(args.max_iter):
            temp = cosine_anneal(step, args.max_iter, args.t_high, args.t_low)

            # 1. Sample K candidate implementations from the current LoRA policy.
            gen_mode(model)
            model.eval()
            with torch.no_grad():
                gen = model.generate(
                    prompt_ids, do_sample=True, temperature=temp, top_p=0.95,
                    max_new_tokens=args.max_new_tokens, num_return_sequences=args.K,
                    use_cache=True, pad_token_id=tok.pad_token_id,
                )
            model.train()

            # 2. Score every candidate by executing the problem's unit tests.
            samples, rewards, pass_flags = [], [], []
            for k in range(args.K):
                gen_tokens = gen[k, prompt_len:]
                eos = (gen_tokens == tok.eos_token_id).nonzero()
                if eos.numel():
                    gen_tokens = gen_tokens[:eos[0, 0] + 1]
                code = extract_code(tok.decode(gen_tokens, skip_special_tokens=True))
                reward, all_pass, _ = compute_reward(prob, code)
                samples.append(gen_tokens)
                rewards.append(reward)
                pass_flags.append(all_pass)

            rt = torch.tensor(rewards)
            mean_r = rt.mean().item()
            max_r = rt.max().item()

            # Optionally stop as soon as any sample passes the full test suite.
            if any(pass_flags) and not args.no_early_stop:
                winner = samples[pass_flags.index(True)]
                code = extract_code(tok.decode(winner, skip_special_tokens=True))
                out_dir = out_root / args.problem.replace("/", "_")
                out_dir.mkdir(parents=True, exist_ok=True)
                model.save_pretrained(str(out_dir))
                (out_dir / "solution.py").write_text(code, encoding="utf-8")
                emit({
                    "ev": "SUCCESS", "iter": step, "T": round(temp, 3),
                    "max_r": round(max_r, 3), "saved": str(out_dir),
                })
                return 0

            # 3. Accumulate REINFORCE + KL anchor + entropy bonus gradients over K samples.
            del gen
            torch.cuda.empty_cache()  # Free generation KV cache before backward pass.
            train_mode(model)
            advantages = rt - rt.mean()
            opt.zero_grad()
            pg_acc, kl_acc, ent_acc = 0.0, 0.0, 0.0
            for k in range(args.K):
                adv = float(advantages[k])
                full = torch.cat([prompt_ids[0], samples[k]]).unsqueeze(0)
                lp_sum, n_gen, gen_lp, ent = seq_logprob(
                    model, full, prompt_len, want_entropy=(args.ent_coef > 0),
                )
                pg = -(adv * lp_sum / max(1, n_gen))
                kl = torch.tensor(0.0, device=DEVICE)
                if args.beta > 0:
                    # Anchor against the frozen base policy by temporarily disabling LoRA.
                    with torch.no_grad(), model.disable_adapter():
                        _, _, base_lp, _ = seq_logprob(model, full, prompt_len)
                    kl = (gen_lp - base_lp).mean()
                ent_term = ent if ent is not None else torch.zeros((), device=DEVICE)
                # Subtract entropy from loss to reward diversity and prevent policy collapse.
                loss = (pg + args.beta * kl - args.ent_coef * ent_term) / args.K
                loss.backward()
                pg_acc += float(pg)
                kl_acc += float(kl)
                ent_acc += float(ent_term)

            gnorm = torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], 1.0,
            )
            opt.step()

            emit({
                "ev": "iter", "iter": step, "T": round(temp, 3),
                "mean_r": round(mean_r, 3), "max_r": round(max_r, 3),
                "rewards": [round(x, 2) for x in rewards],
                "pg": round(pg_acc / args.K, 4), "kl": round(kl_acc / args.K, 4),
                "ent": round(ent_acc / args.K, 3),
                "gnorm": round(float(gnorm), 3), "lr": lr_now,
            })

            # 4. Periodically check held-out anchor problems and roll back on degradation.
            if args.n_check > 0 and (step + 1) % args.n_check == 0:
                passrate = anchor_passrate(model, tok, anchors, system, args.max_new_tokens)
                if base_anchor is None:
                    base_anchor = passrate
                degrade = base_anchor - passrate
                rec = {
                    "ev": "anchor", "iter": step, "passrate": round(passrate, 3),
                    "base": round(base_anchor, 3), "degrade": round(degrade, 3),
                }
                if degrade > args.anchor_tol:
                    model.load_state_dict(
                        {**model.state_dict(), **best_ckpt}, strict=False,
                    )
                    lr_now *= 0.5
                    for group in opt.param_groups:
                        group["lr"] = lr_now
                    rec["action"] = f"ROLLBACK lr->{lr_now:.1e}"
                else:
                    best_ckpt = {
                        k: v.detach().clone()
                        for k, v in model.state_dict().items()
                        if "lora" in k.lower()
                    }
                    rec["action"] = "checkpoint"
                emit(rec)

            if max_r > best_reward:
                best_reward = max_r

        if args.greedy_eval:
            emit({"ev": "greedy_after", "pass": greedy_pass(model, tok, prob, system, args.max_new_tokens)})
        emit({"ev": "EXHAUSTED", "iters": args.max_iter, "best_reward": best_reward})
        return 1


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(
        description="Disposable per-instance test-time LoRA RL rewarded by unit-test execution.",
    )
    parser.add_argument("--problem", default="HumanEval/142", help="Target problem ID from benchmark JSON")
    parser.add_argument("--rag_text", default=None, help="Optional reference note appended to the system prompt")
    parser.add_argument("--bench", default=str(BENCH), help="Path to benchmark JSON file")
    parser.add_argument("--model_dir", default=DEFAULT_MODEL_DIR, help="Hugging Face model ID or local model directory")
    parser.add_argument("--max_iter", type=int, default=60, help="Number of RL iterations")
    parser.add_argument("--K", type=int, default=4, help="Candidate samples drawn per iteration")
    parser.add_argument("--t_high", type=float, default=1.2, help="Initial sampling temperature")
    parser.add_argument("--t_low", type=float, default=0.3, help="Final sampling temperature")
    parser.add_argument("--beta", type=float, default=0.2, help="KL penalty weight toward frozen base model")
    parser.add_argument("--ent_coef", type=float, default=0.005, help="Per-token entropy bonus weight")
    parser.add_argument("--lr", type=float, default=1e-4, help="AdamW learning rate for LoRA parameters")
    parser.add_argument("--n_check", type=int, default=20, help="Anchor evaluation interval in iterations (0 disables)")
    parser.add_argument("--anchor_k", type=int, default=4, help="Number of held-out anchor problems")
    parser.add_argument("--anchor_tol", type=float, default=0.34, help="Allowed anchor pass-rate drop before rollback")
    parser.add_argument("--max_new_tokens", type=int, default=256, help="Maximum tokens generated per sample")
    parser.add_argument("--bf16", action="store_true", default=True, help="Load base model in bfloat16")
    parser.add_argument("--log", default=str(THIS / "outputs" / "run.jsonl"), help="Output JSONL log path")
    parser.add_argument("--out_dir", default=str(THIS / "outputs" / "lora"), help="Directory for saved winning adapters")
    parser.add_argument("--no_early_stop", action="store_true", help="Train for the full budget even after a sample passes")
    parser.add_argument("--greedy_eval", action="store_true", help="Measure deterministic greedy pass before and after")
    parser.add_argument("--dry_run", action="store_true", help="Short 5-iteration smoke run")
    args = parser.parse_args()
    if args.dry_run:
        args.max_iter, args.n_check, args.anchor_k = 5, 3, 2
        args.log = str(THIS / "outputs" / "dryrun.jsonl")
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
