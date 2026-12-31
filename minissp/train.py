from __future__ import annotations

import argparse
import json
import math
import random
import time
import uuid
from collections import deque
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import torch

from minissp.config import Config, add_config_args, config_from_namespace
from minissp.data import ANSWERS_TOY_PATH, EVAL_TOY_PATH
from minissp.judge import JudgeParseError
from minissp.prompts import get_proposer_prompt, solver_no_search_prompt, solver_prompt
from minissp.rollout import Traj, rag_verify_batch, rule_filter, run_trajectories, traj_tag
from minissp.runtime import (
    MetricsWriter,
    capture_rng_state,
    config_hash,
    git_sha,
    gpu_name,
    index_sha,
    load_checkpoint,
    read_latest,
    restore_rng_state,
    save_checkpoint,
)

TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
DUMMY_QUESTION = "What is the capital city of France?"
DUMMY_ANSWER = "Paris"
MICRO_BATCH = 1
GRAD_CLIP = 1.0
_ZERO_REWARD_REASONS = frozenset({
    "format_invalid", "no_question", "no_search", "empty_search",
    "answer_in_question", "partial_answer_leak", "missing_qmark", "yes_no_question",
})
_BAD_TARGETS = frozenset({"yes", "no", "true", "false"})


def _is_clean_target(answer: str) -> bool:
    s = (answer or "").strip()
    if len(s) < 2 or s.lower() in _BAD_TARGETS:
        return False
    return not (s.endswith("'s") or s.endswith("\u2019s"))


def traj_answer(traj: Traj) -> str:
    return traj_tag(traj, "answer")


def traj_question(traj: Traj) -> str:
    return traj_tag(traj, "question")


def solver_rewards(judge, questions: list[str], targets: list[list[str]],
                   trajs: list[Traj], stats: dict | None = None) -> list[float]:
    rewards = [0.0] * len(trajs)
    live = [i for i, t in enumerate(trajs) if t.format_valid and traj_answer(t).strip()]
    errors = 0
    if live:
        q = [questions[i] for i in live]
        t = [list(targets[i]) for i in live]
        p = [traj_answer(trajs[i]) for i in live]
        try:
            verdicts = judge.is_correct(q, t, p)
        except JudgeParseError:
            verdicts = []
            for qi, ti, pi in zip(q, t, p):
                try:
                    verdicts.append(bool(judge.is_correct(qi, ti, pi)))
                except JudgeParseError:
                    verdicts.append(False)
                    errors += 1
        for i, verdict in zip(live, verdicts):
            rewards[i] = 1.0 if verdict else 0.0
    if stats is not None:
        stats["judge_errors"] = stats.get("judge_errors", 0) + errors
    return rewards


def grpo_advantages(rewards: list[float], group: int) -> list[float]:
    if group <= 0:
        raise ValueError("group size must be positive")
    if len(rewards) % group != 0:
        raise ValueError(f"{len(rewards)} rewards is not divisible by group size {group}")
    out: list[float] = []
    for start in range(0, len(rewards), group):
        chunk = rewards[start:start + group]
        mean = sum(chunk) / group
        std = math.sqrt(sum((r - mean) ** 2 for r in chunk) / group)
        out.extend((r - mean) / (std + 1e-6) for r in chunk)
    return out


def proposer_reward(
    kind: str,
    solver_acc: float,
    status: str = "verified",
    parametric_solved: bool = False,
) -> float:
    if kind == "1-acc":
        return 0.0 if status != "verified" else 1.0 - solver_acc
    if kind == "intermediate_difficulty":
        return 0.0 if status != "verified" else 1.0 - abs(2.0 * solver_acc - 1.0)
    if kind == "shaped":
        if status in _ZERO_REWARD_REASONS:
            return 0.0
        if status == "rag_fail":
            return 0.25
        if status != "verified":
            return 0.05
        if parametric_solved or solver_acc >= 1.0:
            return 0.45
        if solver_acc <= 0.0:
            return 0.50
        return 0.60 + 0.40 * (1.0 - abs(2.0 * solver_acc - 1.0))
    raise ValueError(f"unknown proposer_reward {kind!r}")


def baseline_advantages(rewards: list[float]) -> list[float]:
    if not rewards:
        return []
    mean = sum(rewards) / len(rewards)
    return [r - mean for r in rewards]


def build_loss_mask(tok, traj: Traj, include_tags: bool = True) -> tuple[list[int], list[int]]:
    full = traj.prompt + traj.text
    input_ids = tok(full, add_special_tokens=False)["input_ids"]
    n = len(input_ids)

    def prefix_len(char_offset: int) -> int:
        return 0 if char_offset <= 0 else len(tok(full[:char_offset], add_special_tokens=False)["input_ids"])

    mask = [1] * n
    for i in range(min(prefix_len(len(traj.prompt)), n)):
        mask[i] = 0

    offset = len(traj.prompt)
    for start, end in traj.info_spans:
        if not include_tags:
            body = traj.text[start:end]
            if body.startswith("<information>"):
                start += len("<information>")
            if body.endswith("</information>"):
                end -= len("</information>")
        for i in range(min(prefix_len(offset + start), n), min(prefix_len(offset + end), n)):
            mask[i] = 0
    return input_ids, mask


@dataclass
class ReplayItem:
    question: str
    answer: str
    docs: list[dict] = field(default_factory=list)
    is_dummy: bool = False
    proposer_idx: int | None = None


def dummy_item() -> ReplayItem:
    return ReplayItem(question=DUMMY_QUESTION, answer=DUMMY_ANSWER, docs=[], is_dummy=True)


class ReplayBuffer:
    def __init__(self, maxlen: int = 512) -> None:
        self.items: deque[ReplayItem] = deque(maxlen=maxlen)

    def __len__(self) -> int:
        return len(self.items)

    def push(self, item: ReplayItem) -> None:
        self.items.append(replace(item, proposer_idx=None))

    def extend(self, items) -> None:
        for item in items:
            self.push(item)

    def clear(self) -> None:
        self.items.clear()

    def maybe_clear(self, step: int, every: int) -> bool:
        if every <= 0 or step <= 0 or step % every != 0:
            return False
        self.clear()
        return True

    def fill_batch(self, fresh: list[ReplayItem], size: int) -> tuple[list[ReplayItem], dict]:
        rows = list(fresh[:size])
        n_fresh = len(rows)
        n_replay = 0
        for item in reversed(self.items):
            if len(rows) >= size:
                break
            rows.append(item)
            n_replay += 1
        n_dummy = max(0, size - len(rows))
        rows.extend(dummy_item() for _ in range(n_dummy))
        return rows, {"fresh": n_fresh, "replay": n_replay, "dummy": n_dummy}

    def serialize(self) -> list[dict]:
        return [asdict(item) for item in self.items]

    def load(self, rows) -> ReplayBuffer:
        self.clear()
        for row in rows:
            self.push(ReplayItem(**row))
        return self

    def to_jsonl(self, path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            for row in self.serialize():
                f.write(json.dumps(row) + "\n")

    @classmethod
    def from_jsonl(cls, path, maxlen: int = 512) -> ReplayBuffer:
        buf = cls(maxlen=maxlen)
        path = Path(path)
        if not path.exists():
            return buf
        with open(path, "r", encoding="utf-8") as f:
            return buf.load([json.loads(line) for line in f if line.strip()])


def build_policy(cfg: Config, device: str = "cuda", adapter_dir: str | Path | None = None,
                 wrap_lora: bool = True):
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(cfg.policy_name, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    if cfg.policy_4bit and device == "cuda":
        from transformers import BitsAndBytesConfig
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )
        base = AutoModelForCausalLM.from_pretrained(
            cfg.policy_name,
            quantization_config=quant_config,
            device_map=device,
        )
    else:
        base = AutoModelForCausalLM.from_pretrained(
            cfg.policy_name,
            torch_dtype=torch.float16 if device == "cuda" else torch.float32,
            device_map=device,
        )
    if not wrap_lora and adapter_dir is None:
        base.eval()
        return base, tok
    if cfg.policy_4bit and device == "cuda":
        base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=True)
    else:
        base.gradient_checkpointing_enable()
        base.enable_input_require_grads()
    if adapter_dir is not None:
        model = PeftModel.from_pretrained(base, str(adapter_dir), is_trainable=True)
    else:
        lora = LoraConfig(
            r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=0.05,
            target_modules=TARGET_MODULES, task_type="CAUSAL_LM",
        )
        model = get_peft_model(base, lora)
    model.eval()
    return model, tok


def token_logprobs(model, input_ids, attention_mask, chunk_size: int = 256):
    logits = model(input_ids=input_ids, attention_mask=attention_mask).logits[:, :-1, :]
    targets = input_ids[:, 1:]
    bsz, seqlen, vocab = logits.shape
    chunks = [
        -torch.nn.functional.cross_entropy(
            logits[:, s:s + chunk_size, :].float().reshape(-1, vocab),
            targets[:, s:s + chunk_size].reshape(-1),
            reduction="none",
        ).view(bsz, min(chunk_size, seqlen - s))
        for s in range(0, seqlen, chunk_size)
    ]
    return torch.cat(chunks, dim=1)


def k3_kl(logp_policy, logp_ref):
    diff = (logp_ref - logp_policy).clamp(-20.0, 20.0)
    return torch.exp(diff) - diff - 1.0


def pad_batch(rows: list[tuple], pad_id: int, device):
    width = max(len(r[0]) for r in rows)
    ids_t, attn_t, mask_t, adv_t, w_t = [], [], [], [], []
    for row in rows:
        ids, mask, adv = row[0], row[1], row[2]
        pad = width - len(ids)
        ids_t.append(ids + [pad_id] * pad)
        attn_t.append([1] * len(ids) + [0] * pad)
        mask_t.append(mask + [0] * pad)
        adv_t.append(adv)
        w_t.append(row[3] if len(row) > 3 else 1.0)
    return (
        torch.tensor(ids_t, dtype=torch.long, device=device),
        torch.tensor(attn_t, dtype=torch.long, device=device),
        torch.tensor(mask_t, dtype=torch.float32, device=device),
        torch.tensor(adv_t, dtype=torch.float32, device=device),
        torch.tensor(w_t, dtype=torch.float32, device=device),
    )


def compute_update(model, tok, optimizer, scaler, samples, cfg,
                   micro_batch: int = MICRO_BATCH) -> dict:
    device = next(model.parameters()).device
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    total_mask = float(sum(sum(s[1][1:]) for s in samples))
    if total_mask <= 0:
        return {"loss": 0.0, "kl": 0.0, "grad_norm": 0.0, "skipped": True, "skip_reason": "no_signal"}

    use_weighted = any(len(s) > 3 for s in samples)
    was_training = model.training
    config_obj = getattr(model, "config", None)
    prev_use_cache = getattr(config_obj, "use_cache", None)
    if config_obj is not None and prev_use_cache is not None:
        config_obj.use_cache = False
    model.train()
    try:
        return _compute_update(model, optimizer, scaler, samples, cfg, micro_batch, device, pad_id, total_mask, use_weighted)
    finally:
        if config_obj is not None and prev_use_cache is not None:
            config_obj.use_cache = prev_use_cache
        if not was_training:
            model.eval()


def _compute_update(model, optimizer, scaler, samples, cfg, micro_batch,
                    device, pad_id, total_mask, use_weighted: bool) -> dict:
    optimizer.zero_grad(set_to_none=True)
    loss_sum = 0.0
    kl_sum = 0.0
    use_amp = device.type == "cuda"
    scaler_on = scaler is not None and scaler.is_enabled()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    for start in range(0, len(samples), micro_batch):
        ids, attn, mask, adv, weights = pad_batch(samples[start:start + micro_batch], pad_id, device)
        mask = mask[:, 1:]
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            with torch.no_grad(), model.disable_adapter():
                logp_ref = token_logprobs(model, ids, attn)
            logp = token_logprobs(model, ids, attn)

        kl_tok = k3_kl(logp, logp_ref)
        if use_weighted:
            seq_lens = mask.sum(dim=1).clamp_min(1.0)
            pg = (-(mask * adv.unsqueeze(1) * logp).sum(dim=1) / seq_lens * weights).sum()
            kl = ((mask * kl_tok).sum(dim=1) / seq_lens * weights).sum()
            loss = pg + cfg.kl_beta * kl
            kl_contrib = float(kl.detach())
        else:
            pg = -(mask * adv.unsqueeze(1) * logp).sum()
            kl = (mask * kl_tok).sum()
            loss = (pg + cfg.kl_beta * kl) / total_mask
            kl_contrib = float(kl.detach()) / total_mask

        if not torch.isfinite(loss):
            optimizer.zero_grad(set_to_none=True)
            return {"loss": float("nan"), "kl": float("nan"), "grad_norm": float("nan"),
                    "skipped": True, "skip_reason": "non_finite"}

        (scaler.scale(loss) if scaler_on else loss).backward()
        loss_sum += float(loss.detach())
        kl_sum += kl_contrib

    if scaler_on:
        scaler.unscale_(optimizer)
    grad_norm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], GRAD_CLIP)

    if not torch.isfinite(grad_norm):
        optimizer.zero_grad(set_to_none=True)
        if scaler_on:
            scaler.update()
        return {"loss": loss_sum, "kl": kl_sum, "grad_norm": float("nan"),
                "skipped": True, "skip_reason": "non_finite"}

    if scaler_on:
        scaler.step(optimizer)
        scaler.update()
    else:
        optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return {"loss": loss_sum, "kl": kl_sum, "grad_norm": float(grad_norm), "skipped": False, "skip_reason": "none"}


def _read_jsonl(path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


class Trainer:
    def __init__(self, cfg: Config, run_dir, model, tok, retriever, judge,
                 answers, optimizer=None, scaler=None, session_id: str | None = None,
                 index_dir=None):
        self.cfg = cfg
        self.run_dir = Path(run_dir)
        self.model = model
        self.tok = tok
        self.retriever = retriever
        self.judge = judge
        self.answers = answers
        self.optimizer = optimizer
        self.scaler = scaler
        self.session_id = session_id or str(uuid.uuid4())
        self.index_dir = index_dir
        self.replay = ReplayBuffer()
        self.step_idx = 0
        self.attempt_idx = 0
        self.metrics = MetricsWriter(self.run_dir / "metrics.jsonl")
        self._distractor_pool: list[dict] = (
            retriever.sample_pool(500, seed=cfg.seed) if hasattr(retriever, "sample_pool") else []
        )
        self._clean_answers: list[dict] = [r for r in answers if _is_clean_target(r.get("answer", ""))] or list(answers)

    def _rag_verifier(self):
        return self.model if self.cfg.rag_solver == "policy" else self.judge

    def _check_parametric_leaks(self, questions: list[str], answers: list[str]) -> list[bool]:
        if not questions:
            return []
        from minissp.judge import parse_answer

        was_training = getattr(self.model, "training", False)
        if hasattr(self.model, "eval"):
            self.model.eval()
        prev_pad = getattr(self.tok, "padding_side", "right")
        self.tok.padding_side = "left"
        try:
            rendered = [
                self.tok.apply_chat_template(
                    [{"role": "user", "content": solver_no_search_prompt(q)}],
                    tokenize=False, add_generation_prompt=True,
                )
                for q in questions
            ]
            batch = self.tok(rendered, return_tensors="pt", padding=True, add_special_tokens=False).to(self.model.device)
            with torch.no_grad():
                out = self.model.generate(**batch, max_new_tokens=64, do_sample=False, pad_token_id=self.tok.pad_token_id)
            texts = self.tok.batch_decode(out[:, batch["input_ids"].shape[1]:], skip_special_tokens=True)
            preds = [parse_answer(t, allow_plain=True) for t in texts]
        finally:
            self.tok.padding_side = prev_pad
            if was_training and hasattr(self.model, "train"):
                self.model.train()

        verdicts = [False] * len(questions)
        live = [i for i, p in enumerate(preds) if p and p.strip()]
        if live:
            res = self.judge.is_correct([questions[i] for i in live], [[answers[i]] for i in live], [preds[i] for i in live])
            for i, v in zip(live, res):
                verdicts[i] = bool(v)
        return verdicts

    def step(self) -> dict:
        cfg = self.cfg
        self.attempt_idx += 1
        attempt_idx = self.attempt_idx
        next_opt_step = self.step_idx + 1
        rng = random.Random((cfg.seed * 1_000_003 + attempt_idx) & 0xFFFFFFFF)
        stats: dict = {"judge_errors": 0}

        rows = [self._clean_answers[rng.randrange(len(self._clean_answers))] for _ in range(cfg.batch_answers)]

        t0 = time.time()
        prompts = [get_proposer_prompt(r["answer"], r["n"], r["examples"], version=cfg.proposer_prompt_version) for r in rows]
        proposer_trajs = run_trajectories(self.model, self.tok, self.retriever, prompts, "proposer", cfg)
        t_propose = time.time() - t0

        t0 = time.time()
        pool = self._distractor_pool or [d for t in proposer_trajs for d in t.docs_seen]
        fail_reasons: dict[str, int] = {}
        prop_status = [""] * len(proposer_trajs)
        passing_idx, passing_items, q_word_counts = [], [], []
        exact_turn_hits = 0

        for i, (traj, row) in enumerate(zip(proposer_trajs, rows)):
            q_text = traj_question(traj)
            if q_text:
                q_word_counts.append(len(q_text.split()))
            if sum(1 for t in traj.turns if t.kind == "search") == row["n"]:
                exact_turn_hits += 1
            ok, reason = rule_filter(
                traj, row["answer"],
                expected_n=row["n"] if cfg.enforce_exact_turns else None,
                require_answer_in_docs=cfg.require_answer_in_docs,
                allow_partial_answer_leak=cfg.allow_partial_answer_leak,
            )
            if not ok:
                fail_reasons[reason] = fail_reasons.get(reason, 0) + 1
                prop_status[i] = reason
                continue
            passing_idx.append(i)
            passing_items.append((q_text, row["answer"], traj.docs_seen))

        rule_pass = len(passing_idx)
        verified_flags = rag_verify_batch(
            passing_items, pool, self._rag_verifier(), k_noise=cfg.noise_docs,
            rng=rng, max_evidence_docs=cfg.max_rag_docs, double_check=cfg.double_check_rag,
        )
        fresh: list[ReplayItem] = []
        for idx, ok in zip(passing_idx, verified_flags):
            if ok:
                prop_status[idx] = "verified"
                fresh.append(ReplayItem(
                    question=traj_question(proposer_trajs[idx]),
                    answer=rows[idx]["answer"],
                    docs=list(proposer_trajs[idx].docs_seen),
                    proposer_idx=idx,
                ))
            else:
                prop_status[idx] = "rag_fail"
                fail_reasons["rag_fail"] = fail_reasons.get("rag_fail", 0) + 1

        parametric_by_prop: dict[int, bool] = {}
        if cfg.filter_parametric_leaks and fresh:
            leaks = self._check_parametric_leaks([it.question for it in fresh], [it.answer for it in fresh])
            for it, leaked in zip(fresh, leaks):
                if it.proposer_idx is not None:
                    parametric_by_prop[it.proposer_idx] = leaked
        t_verify = time.time() - t0

        batch, fill = self.replay.fill_batch(fresh, cfg.batch_answers)
        real_batch = [item for item in batch if not item.is_dummy]

        t0 = time.time()
        solver_trajs = (
            run_trajectories(
                self.model, self.tok, self.retriever,
                [solver_prompt(item.question) for item in real_batch for _ in range(cfg.n_solver)],
                "solver", cfg,
            )
            if real_batch else []
        )
        t_solve = time.time() - t0

        t0 = time.time()
        if real_batch:
            questions = [item.question for item in real_batch for _ in range(cfg.n_solver)]
            targets = [[item.answer] for item in real_batch for _ in range(cfg.n_solver)]
            rewards = solver_rewards(self.judge, questions, targets, solver_trajs, stats)
            advantages = grpo_advantages(rewards, cfg.n_solver)
            per_question_acc = [
                sum(rewards[q * cfg.n_solver:(q + 1) * cfg.n_solver]) / cfg.n_solver
                for q in range(len(real_batch))
            ]
            nonzero_var = sum(
                1 for q in range(len(real_batch))
                if len(set(rewards[q * cfg.n_solver:(q + 1) * cfg.n_solver])) > 1
            )
        else:
            rewards, advantages, per_question_acc, nonzero_var = [], [], [], 0
        t_judge = time.time() - t0

        acc_by_prop = {
            item.proposer_idx: per_question_acc[q]
            for q, item in enumerate(real_batch)
            if item.proposer_idx is not None
        }
        prop_rewards = [
            proposer_reward(cfg.proposer_reward, acc_by_prop.get(i, 0.0),
                            status=prop_status[i], parametric_solved=parametric_by_prop.get(i, False))
            for i in range(len(proposer_trajs))
        ]
        prop_advantages = baseline_advantages(prop_rewards)

        t0 = time.time()
        active_solver = [(t, a) for t, a in zip(solver_trajs, advantages) if a != 0.0]
        active_prop = [(proposer_trajs[i], a) for i, a in enumerate(prop_advantages) if a != 0.0]
        samples = []
        if active_solver:
            ws = 1.0 / len(active_solver)
            for traj, adv in active_solver:
                ids, mask = build_loss_mask(self.tok, traj)
                samples.append((ids, mask, adv, ws))
        if active_prop:
            wp = cfg.proposer_loss_weight / len(active_prop)
            for traj, adv in active_prop:
                ids, mask = build_loss_mask(self.tok, traj)
                samples.append((ids, mask, adv, wp))

        update = (
            compute_update(self.model, self.tok, self.optimizer, self.scaler, samples, cfg)
            if samples and self.optimizer is not None
            else {"loss": 0.0, "kl": 0.0, "grad_norm": 0.0, "skipped": True, "skip_reason": "no_signal"}
        )
        t_update = time.time() - t0

        self.replay.maybe_clear(next_opt_step, cfg.replay_reset_every)
        self.replay.extend(fresh)

        t0 = time.time()
        if not update["skipped"]:
            self.step_idx = next_opt_step
            self._write_samples(self.step_idx, real_batch, solver_trajs)
            self._checkpoint(self.step_idx)
        t_ckpt = time.time() - t0

        all_trajs = list(proposer_trajs) + list(solver_trajs)
        real_acc = sum(rewards) / len(rewards) if rewards else 0.0
        return {
            "step": self.step_idx,
            "attempt": attempt_idx,
            "session_id": self.session_id,
            "t_propose": round(t_propose, 3),
            "t_verify": round(t_verify, 3),
            "t_solve": round(t_solve, 3),
            "t_judge": round(t_judge, 3),
            "t_update": round(t_update, 3),
            "t_ckpt": round(t_ckpt, 3),
            "rule_pass_rate": rule_pass / max(1, len(proposer_trajs)),
            "rag_verified_rate": len(fresh) / max(1, len(proposer_trajs)),
            "rag_pass_given_rule_pass": len(fresh) / max(1, rule_pass),
            "rule_fail_reasons": fail_reasons,
            "exact_turn_match_rate": exact_turn_hits / max(1, len(proposer_trajs)),
            "avg_question_words": sum(q_word_counts) / len(q_word_counts) if q_word_counts else 0.0,
            "fresh_verified": fill["fresh"],
            "replay_filled": fill["replay"],
            "dummy_filled": fill["dummy"],
            "solver_acc": real_acc,
            "solver_acc_real": real_acc,
            "proposer_mean_reward": sum(prop_rewards) / len(prop_rewards) if prop_rewards else 0.0,
            "frac_groups_nonzero_var": nonzero_var / max(1, len(real_batch)),
            "avg_turns_proposer": sum(t.turns_used for t in proposer_trajs) / max(1, len(proposer_trajs)),
            "avg_turns_solver": sum(t.turns_used for t in solver_trajs) / len(solver_trajs) if solver_trajs else 0.0,
            "format_valid_rate": sum(1 for t in all_trajs if t.format_valid) / max(1, len(all_trajs)),
            "format_valid_proposer": sum(1 for t in proposer_trajs if t.format_valid) / max(1, len(proposer_trajs)),
            "format_valid_solver": sum(1 for t in solver_trajs if t.format_valid) / len(solver_trajs) if solver_trajs else 0.0,
            "proposer_samples_used": len(active_prop),
            "solver_samples_used": len(active_solver),
            "loss": update["loss"],
            "kl": update["kl"],
            "grad_norm": update["grad_norm"],
            "skipped_update": bool(update["skipped"]),
            "skip_reason": update.get("skip_reason", "none"),
            "judge_errors": stats["judge_errors"],
            "eval_acc": None,
        }

    def _write_samples(self, step_idx: int, batch, solver_trajs) -> None:
        path = self.run_dir / "samples" / f"step_{step_idx:05d}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        n = self.cfg.n_solver
        with open(path, "w", encoding="utf-8") as f:
            for q, item in enumerate(batch):
                traj = solver_trajs[q * n] if q * n < len(solver_trajs) else None
                f.write(json.dumps({
                    "question": item.question, "answer": item.answer, "is_dummy": item.is_dummy,
                    "solver_text": traj.text if traj else "", "solver_format_valid": traj.format_valid if traj else False,
                }) + "\n")

    def _checkpoint(self, step_idx: int) -> None:
        save_checkpoint(self.run_dir, self.model, self.optimizer, self.scaler, capture_rng_state(), self.replay, {
            "step": step_idx,
            "attempt_idx": self.attempt_idx,
            "session_id": self.session_id,
            "gpu_name": gpu_name(),
            "git_sha": git_sha(),
            "config_hash": config_hash(self.cfg),
            "index_sha": index_sha(self.index_dir) if self.index_dir else "unknown",
            "judge_name": self.cfg.judge_name,
        })


def run_dir_for(runs_root, run_id: str) -> Path:
    return Path(runs_root) / run_id


def _verify_resume_provenance(state: dict, cfg: Config, index_dir: str) -> None:
    checks = (
        ("config_hash", state.get("config_hash"), config_hash(cfg)),
        ("index_sha", state.get("index_sha"), index_sha(index_dir)),
        ("judge_name", state.get("judge_name"), cfg.judge_name),
    )
    mismatches = [
        f"{name}: checkpoint={saved!r} current={curr!r}"
        for name, saved, curr in checks
        if saved not in (None, "unknown") and curr != "unknown" and saved != curr
    ]
    if mismatches:
        raise RuntimeError(
            "Refusing to resume across mismatched provenance (--allow-config-mismatch to override): "
            + "; ".join(mismatches)
        )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m minissp.train")
    add_config_args(parser)
    parser.add_argument("--max-steps", dest="max_steps", type=int, default=50)
    parser.add_argument("--runs-root", dest="runs_root", default="runs")
    parser.add_argument("--index-dir", dest="index_dir", default=None)
    parser.add_argument("--answers", default=str(ANSWERS_TOY_PATH))
    parser.add_argument("--eval-file", dest="eval_file", default=str(EVAL_TOY_PATH))
    parser.add_argument("--allow-config-mismatch", dest="allow_config_mismatch", action="store_true")
    args = parser.parse_args(argv)
    cfg = config_from_namespace(args)

    from minissp import eval as eval_mod
    from minissp.judge import Judge
    from minissp.retrieval import Retriever

    device = "cuda" if torch.cuda.is_available() else "cpu"
    index_dir = args.index_dir or str(Path(cfg.drive_root) / "index")
    run_dir = run_dir_for(args.runs_root, cfg.run_id)
    run_dir.mkdir(parents=True, exist_ok=True)
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    latest = read_latest(run_dir)
    ckpt = load_checkpoint(run_dir) if latest is not None else None
    if ckpt is not None and not args.allow_config_mismatch:
        _verify_resume_provenance(ckpt["state"], cfg, index_dir)

    model, tok = build_policy(cfg, device=device, adapter_dir=ckpt["adapter_dir"] if ckpt else None)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg.lr)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))
    retriever = Retriever(index_dir, cfg.embed_name).load()
    if cfg.judge_backend == "ollama":
        from minissp.ollama_backend import OllamaJudge
        judge = OllamaJudge(model=cfg.ollama_model, base_url=cfg.ollama_url)
    else:
        judge = Judge(cfg.judge_name, device=cfg.judge_device or device).load()

    trainer = Trainer(cfg, run_dir, model, tok, retriever, judge, _read_jsonl(args.answers),
                      optimizer=optimizer, scaler=scaler, index_dir=index_dir)
    eval_rows = _read_jsonl(args.eval_file)

    if ckpt is not None:
        if ckpt["optimizer"] is not None:
            optimizer.load_state_dict(ckpt["optimizer"])
        if ckpt["scaler"] is not None:
            scaler.load_state_dict(ckpt["scaler"])
        if ckpt["rng_state"] is not None:
            restore_rng_state(ckpt["rng_state"])
        trainer.replay.load(ckpt["replay"])
        trainer.step_idx = ckpt["step"]
        trainer.attempt_idx = int(ckpt["state"].get("attempt_idx", ckpt["step"]))
        dropped = trainer.metrics.truncate_after(ckpt["step"])
        print(f"[train] resumed at step {ckpt['step']} (attempt {trainer.attempt_idx}, dropped {dropped} rows)")
    else:
        print(f"[train] fresh run {cfg.run_id} in {run_dir}")

    consecutive_nonfinite = 0
    consecutive_empty = 0
    while trainer.step_idx < args.max_steps:
        row = trainer.step()
        if not row["skipped_update"] and cfg.eval_every > 0 and row["step"] % cfg.eval_every == 0:
            row["eval_acc"] = eval_mod.run(model, tok, retriever, judge, cfg, eval_rows,
                                           step=row["step"], run_dir=run_dir)["acc"]
        trainer.metrics.write(row)
        print(
            f"[train] step {row['step']:>4} (att {row['attempt']:>4})  "
            f"loss={row['loss']:.4f} acc={row['solver_acc_real']:.3f} "
            f"rule={row['rule_pass_rate']:.2f} rag={row['rag_verified_rate']:.2f} "
            f"skip={row['skip_reason']} fails={row['rule_fail_reasons']}"
        )
        if row["skipped_update"]:
            if row["skip_reason"] == "non_finite":
                consecutive_nonfinite += 1
                if consecutive_nonfinite >= 3:
                    print("[train] three consecutive non-finite updates; stopping")
                    break
            else:
                consecutive_nonfinite = 0
                consecutive_empty += 1
                if consecutive_empty >= cfg.max_empty_attempts:
                    print(f"[train] {consecutive_empty} consecutive empty-signal attempts; stopping")
                    break
        else:
            consecutive_nonfinite = 0
            consecutive_empty = 0


if __name__ == "__main__":
    main()
