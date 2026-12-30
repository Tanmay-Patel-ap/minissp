# 05 — Concrete Fix Blueprints & Patches

Each patch below maps directly to bug IDs in [03-bugs-and-loopholes.md](03-bugs-and-loopholes.md) and is ordered so P0 blockers can be resolved cleanly in one focused PR.

---

## Fix 1 — Merge `origin/kaggle-notebook` into `main` (B-01, B-02, B-08)

Bring the 2 newer commits (`a75383a`, `6b39afe`) onto `main` first so you don't patch already-fixed code:

```powershell
git -c http.sslBackend=schannel fetch origin
git switch main
git merge --ff-only origin/kaggle-notebook
```

This immediately resolves:
- `ReplayBuffer.push()` dropping `proposer_idx` (B-01)
- `compute_update()` calling `model.train()` and restoring `eval()` (B-02)
- `data.py` tar.gz reading, `searchR1_` prefix stripping, quoted titles, Aho-Corasick matcher, shared-passage coverage, `--answer-sample`, `--eval-sources` (B-08)
- `--judge-device` for 2-GPU hosts (`kaggle/minissp_kaggle.ipynb`)

Also fix the Windows git TLS setting once:
```powershell
git config --global http.sslbackend schannel
```

---

## Fix 2 — Fix Resume Adapter / Optimizer Binding (B-03)

In `minissp/train.py`, **load the adapter *before* creating `AdamW`**, and use `PeftModel.from_pretrained()` instead of overwriting `"default"` via `model.load_adapter()`:

```python
def build_policy(cfg: Config, device: str = "cuda", adapter_dir: str | Path | None = None):
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(cfg.policy_name, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    base = AutoModelForCausalLM.from_pretrained(
        cfg.policy_name,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        device_map=device,
    )
    base.gradient_checkpointing_enable()
    base.enable_input_require_grads()

    if adapter_dir is not None:
        model = PeftModel.from_pretrained(base, str(adapter_dir), is_trainable=True)
    else:
        model = get_peft_model(base, LoraConfig(
            r=cfg.lora_r,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=0.05,
            target_modules=TARGET_MODULES,
            task_type="CAUSAL_LM",
        ))
    return model, tok
```

In `main()`:
```python
latest = read_latest(run_dir)
ckpt = load_checkpoint(run_dir) if latest is not None else None
if ckpt is not None:
    _verify_resume_provenance(ckpt["state"], cfg, index_dir)  # Fix 11 (B-23)

model, tok = build_policy(
    cfg, device=device,
    adapter_dir=ckpt["adapter_dir"] if ckpt is not None else None,
)
optimizer = torch.optim.AdamW(
    [p for p in model.parameters() if p.requires_grad], lr=cfg.lr
)
scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))
if ckpt is not None:
    if ckpt["optimizer"] is not None:
        optimizer.load_state_dict(ckpt["optimizer"])
    if ckpt["scaler"] is not None:
        scaler.load_state_dict(ckpt["scaler"])
    if ckpt["rng_state"] is not None:
        restore_rng_state(ckpt["rng_state"])
```

Apply the same `adapter_dir` path in `minissp/eval.py` (and for `--step 0`, evaluate the bare base model without wrapping an untrained LoRA + gradient checkpointing!).

**Test to add:** In `tests/test_runtime.py`, call `optimizer.step()` after resume and assert adapter tensors actually change from the restored checkpoint and match a non-resumed run's parameter update.

---

## Fix 3 — Separate `attempt_idx` from `opt_step` & Checkpoint Only on Real Updates (B-04, B-05)

Track `self.attempt_idx` (increments every loop iteration for unique RNG seeds and `metrics.jsonl` rows) separately from `self.step_idx` (real optimizer updates only):

```python
attempt_idx = self.attempt_idx + 1
self.attempt_idx = attempt_idx
next_opt_step = self.step_idx + 1
seed_int = (cfg.seed * 1_000_003 + attempt_idx) & 0xFFFFFFFF
rng = random.Random(seed_int)
```

After `compute_update()`:
- Distinguish `"skip_reason"`: `"no_signal"` (`samples == []`) vs. `"non_finite"` (NaN/Inf loss or grad norm).
- Only increment `self.step_idx = next_opt_step` and call `self._checkpoint(self.step_idx)` when `not update["skipped"]`.
- Save `attempt_idx` in `state.json` (and add `"attempt"` to `METRICS_COLUMNS`, or write separate `attempts.jsonl`).
- In `main()`, abort after 3 consecutive `"non_finite"` skips, **not** `"no_signal"` skips (use a separate generous patience like `--max-empty-attempts 30` so the proposer has room to warm up!).

---

## Fix 4 — Fix `rag_solver_prompt` Chat-Template Placement & Verifier Bias (B-07, B-12, B-25)

In `minissp/prompts.py`, remove the trailing `<answer>` from inside the user message (so it doesn't land before `<|im_end|>\n<|im_start|>assistant\n`):

```python
def rag_solver_prompt(question: str, information: str) -> str:
    return f"""\
You are a research assistant answering a question using ONLY the documents below. \
You have no search tool and you may not use outside knowledge.

Documents:
{information}

Question: {question}

Rules:
- Answer in a single turn. Do not write <search> or <think>.
- Write exactly <answer>your short answer</answer> and nothing else.
- Give the shortest exact answer (an entity, date, number, or short phrase).
- Only write <answer>unknown</answer> if the answer truly cannot be inferred from the documents.\
"""
```

Alternatively, if you want to keep assistant prefill, append `"<answer>"` **after** `apply_chat_template(..., add_generation_prompt=True)` inside `Judge._render_rag()`, not inside the user string.

In `minissp/judge.py`:
- Add `generation_config` cleanup (`temperature=None, top_p=None`) or pass `max_batch=8` chunking inside `_generate()`.
- Fast-return `False` inside `is_correct` when `prediction.strip().lower() in ("", "unknown", "none", "n/a")`.
- Allow `parse_verdict()` to strip a leading `"Verdict:"` prefix if the model echoes it.

In `minissp/rollout.py` / `minissp/train.py`:
- Pass a **corpus-wide distractor pool** (e.g., pre-sampled 500 random docs from `retriever.docs`) instead of only `[d for t in proposer_trajs for d in t.docs_seen]`.
- Keep evidence docs focused (all docs containing `answer` + top scoring docs up to `max_evidence_docs=5`, truncated to 140 words each) + `k_noise` distractors (start at `1` or `2` during early warmup, ablate `0/1/4`).
- Batch all rule-passing proposals through one `rag_solve(qs, mats)` + one `is_correct(qs, targets, preds)`.

---

## Fix 5 — Fix Token Truncation, Passage Clipping, `use_cache`, and Wrap-Up Turn (B-09, B-18, B-26)

1. **Truncate retrieved docs in `format_information()`:**
   ```python
   def format_information(docs: list[dict], max_words: int = 150) -> str:
       lines = []
       for d in docs:
           words = d.get("text", "").split()
           text = " ".join(words[:max_words]) + (" ..." if len(words) > max_words else "")
           # Neutralize accidental protocol tags inside Wikipedia HTML/XML articles (B-26)
           for tag in ("think", "search", "information", "answer", "question"):
               text = text.replace(f"<{tag}>", f"[{tag}]").replace(f"</{tag}>", f"[/{tag}]")
           lines.append(f'(Title: "{d.get("title", "")}") {text}')
       return "\n".join(lines)
   ```
2. **Raise defaults** in `Config` (within T4 VRAM using chunked rollout batch size):
   - `max_new_tokens_per_turn: int = 384`
   - `max_total_tokens: int = 3072`
   - Add `rollout_batch_size: int = 8` (chunk `run_trajectories` so prefill never allocates 32×2048×151k logits at once!).
3. **Forced wrap-up turn instead of abrupt kill:** when `searches_used[i] == max_turns` or `n_tokens >= max_total_tokens - max_new_tokens_per_turn`, do **not** mark `done[i] = True` right after `<information>` — instead run one final turn with `stop_strings=["</question>"]` / `["</answer>"]` (and optionally a short nudge or higher `max_new_tokens`).
4. **Toggle `use_cache` cleanly:**
   ```python
   prev_cache = getattr(model.config, "use_cache", True)
   model.config.use_cache = False
   model.train()
   try:
       return _compute_update(...)
   finally:
       model.config.use_cache = prev_cache
       if not was_training:
           model.eval()
   ```
   Verify with a GPU smoke test: `run_trajectories → compute_update → run_trajectories` asserting non-degenerate generation after the update!

---

## Fix 6 — Overhaul `rule_filter()` & Log Rejection Reasons (B-10, B-11, B-19)

```python
import re
import unicodedata

_SELF_REF_RE = re.compile(
    r"\b(the passage|the text|above|below|search results?|the document|the article|the context|given info)\b",
    re.IGNORECASE,
)
_DANGLING_START_RE = re.compile(r"^(he|she|it|they|his|her|their|this|that)\b", re.IGNORECASE)
_STOPWORDS = {"the", "a", "an", "of", "in", "on", "at", "to", "for", "and", "or", "by", "new", "united", "states", "city"}

def norm_strict(s: str) -> str:
    s = unicodedata.normalize("NFKD", s or "").encode("ascii", "ignore").decode("ascii")
    s = s.lower()
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    words = s.split()
    if words and words[0] in ("a", "an", "the"):
        words = words[1:]
    return " ".join(words)

def _contains_phrase(needle: str, haystack: str) -> bool:
    if not needle:
        return False
    return re.search(r"(?<!\w)" + re.escape(needle) + r"(?!\w)", haystack) is not None

def rule_filter(traj: Traj, answer: str, expected_n: int | None = None,
                max_question_words: int = 55, require_answer_in_docs: bool = True) -> tuple[bool, str]:
    if not traj.format_valid:
        return False, "format_invalid"
    questions = [t for t in traj.turns if t.kind == "question"]
    if not questions:
        return False, "no_question"
    question = questions[-1].text

    searches = [t.text.strip() for t in traj.turns if t.kind == "search"]
    if not searches:
        return False, "no_search"
    if any(len(q) < 2 for q in searches):
        return False, "empty_search"
    if len(set(norm_strict(q) for q in searches)) < len(searches):
        return False, "duplicate_search"
    if expected_n is not None and len(searches) != expected_n:
        return False, "wrong_search_count"

    words = question.split()
    if len(words) < MIN_QUESTION_WORDS:
        return False, "question_too_short"
    if len(words) > max_question_words:
        return False, "question_too_long"
    if not question.rstrip().endswith("?"):
        return False, "missing_question_mark"
    if _SELF_REF_RE.search(question):
        return False, "not_self_contained"
    if _DANGLING_START_RE.search(question.strip()):
        return False, "dangling_pronoun"

    nq = norm_strict(question)
    na = norm_strict(answer)
    if _contains_phrase(na, nq):
        return False, "answer_in_question"
    # Optional partial-token leak guard for multi-word answers (surnames / distinctive tokens)
    ans_tokens = [w for w in na.split() if len(w) >= 5 and w not in _STOPWORDS]
    if len(na.split()) >= 2 and any(_contains_phrase(tok, nq) for tok in ans_tokens):
        return False, "partial_answer_leak"

    if require_answer_in_docs:
        docs_text = " ".join(norm_strict(d.get("title", "") + " " + d.get("text", "")) for d in traj.docs_seen)
        if na and not _contains_phrase(na, docs_text):
            return False, "answer_not_in_docs"

    return True, "ok"
```

In `Trainer.step()`, count `reasons[reason] = reasons.get(reason, 0) + 1` and record all counters (or a JSON dict) in `metrics.jsonl` (fixing B-19). Note: during initial warmup, make `wrong_search_count` soft (`<= expected_n` or small bonus) so format learns first!

---

## Fix 7 — Skip Dummy Rollouts & Fix Replay Clear Ordering (B-15, B-16)

1. **Do not run solver rollouts on dummy rows (`minissp/train.py`):**
   ```python
   real_batch = [item for item in batch if not item.is_dummy]
   if not real_batch:
       # No real questions to solve this step; log proposer stats and retry
       ...
   ```
   Compute `solver_acc`, `frac_groups_nonzero_var`, and `avg_turns_solver` strictly over `real_batch` (keep `dummy_filled = cfg.batch_answers - len(real_batch)` so stalls stay visible!).
2. **Fix replay reset order:**
   ```python
   # Reset BEFORE pushing this step's fresh items so step-10 successes survive to step 11.
   self.replay.maybe_clear(next_opt_step, cfg.replay_reset_every)
   self.replay.extend(fresh)
   ```

---

## Fix 8 — Fix Proposer Single-Success Zero-Gradient & Reward Shaping (B-06, B-13, B-14, B-17)

1. Include **all `B` proposer trajectories** in the proposer update using the non-negative shaped ladder from [04-question-maker-analysis.md](04-question-maker-analysis.md#6-redesigning-the-proposer-reward--advantage-math):
   - Format/search fail: `0.00`
   - Rule fail: `0.05`
   - Verifier fail: `0.15`
   - Verified + trivial (`acc == 1.0`): `0.35`
   - Verified + unsolvable (`acc == 0.0`): `0.40`
   - Verified + intermediate (`0.25–0.75`): peak `1.00` at `acc = 0.5`
2. Compute `baseline_advantages` over all `B` proposer rewards (or maintain an EMA baseline `b = 0.9 * b + 0.1 * mean(prop_rewards)` so even an all-equal batch gives honest signal relative to history).
3. Switch default `proposer_reward` from `"1-acc"` to `"intermediate_difficulty"` (and keep `"1-acc"` as a CLI flag for paper-comparison ablations).
4. Compute **per-role losses** (`solver_loss` over solver trajectories + `proposer_loss_weight * proposer_loss` over proposer trajectories) so 32 solver rollouts don't drown out proposer gradients, and divide each trajectory's loss by its own unmasked length (or normalize per batch) to prevent rambling `<think>` bias.

---

## Fix 9 — Add Paired Significance Testing & Per-Question Eval Logs (B-20)

In `minissp/eval.py`:
- Save `predictions` list in `eval_step_<step>.json` (or companion `eval_step_<step>_preds.jsonl`) containing `index`, `source`, `question`, `targets`, `pred`, `format_valid`, `turns_used`, `correct`.
- Compute `acc_if_format_valid` and `format_valid_rate` per source (`nq`, `hotpotqa`).
- Add exact McNemar's test comparing two eval files (`python -m minissp.eval --compare eval_step_0.json eval_step_50.json`), reporting `b` (wrong→right), `c` (right→wrong), net gain, and two-sided exact binomial p-value.
- Fix `bootstrap_ci` index symmetry: `lo = means[round((alpha / 2) * (n_resamples - 1))]`, `hi = means[round((1 - alpha / 2) * (n_resamples - 1))]`.

---

## Fix 10 — De-Bias Corpus Scoping & Answer Pool (B-21, B-22)

- In `scope_corpus()`, replace `"first per_entity_cap passages"` with a per-entity reservoir sample (`random.Random(seed)` keyed per entity) so common entities draw uniformly across all of Wikipedia instead of `"A*"` articles.
- Hash both `corpus.faiss` and `docs.jsonl` in `runtime.index_sha()`.
- In `_freeze()`, deduplicate `answers_toy` by `norm_strict(answer)` and optionally filter low-specificity answers (stopwords, `yes`/`no`, short common words) using `--min-answer-specificity` or named-entity heuristics.
- Allow `data.py _download()` to avoid duplicating the 13 GB wiki-18 file via symlink/direct HF path.

---

## Fix 11 — Runtime Safety & Packaging Hygiene (B-23, B-24, B-27, B-28)

- **Resume provenance check (`train.py`):** compare `state["config_hash"]`, `state["index_sha"]`, and `state["judge_name"]` against current run; raise loudly on mismatch unless `--allow-config-mismatch` is passed.
- **Durable checkpoints (`runtime.py`):** stage into `step_XXXXX.tmp/`, `os.fsync()` JSON/JSONL files, then atomically `os.replace()` (never `shutil.rmtree` an existing valid step dir).
- **Retriever query cache (`retrieval.py`):** add a bounded dict/LRU cache from `QUERY_PREFIX + query.strip()` → `list[dict]` (or embedding vector) to eliminate redundant CPU e5 passes across identical queries.
- **Kaggle subprocess timeout:** spawn with `start_new_session=True` and kill the process group (`os.killpg`) on timeout so child GPU processes never leak VRAM.
- **`pyproject.toml`:** add:
  ```toml
  [tool.pytest.ini_options]
  pythonpath = ["."]
  ```
  so bare `pytest -q` works as documented in `README.md`.
- **Clean dead code & README:** remove unused `_PUNCT_STRIP` and either enforce or drop `max_prompt_tokens`; update `README.md` to reflect that `data/` is generated (not committed) and list `pyahocorasick` + core ML deps.
