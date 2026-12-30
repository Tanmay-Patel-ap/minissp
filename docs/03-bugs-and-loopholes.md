# 03 — Complete Audit of Bugs, Loopholes & Design Flaws

Every item below was verified directly against the source code. Branch status legend:
- **Both** — present on both `main` (`2c85699`) and `origin/kaggle-notebook` (`6b39afe`).
- **`main` only (fixed on `kaggle-notebook`)** — fixed in `a75383a`/`6b39afe`, still broken on `main`.

Severity scale: **P0 Critical** (breaks correctness, crashes, or stalls training), **P1 High** (major quality/metric/reward distortion), **P2 Medium** (loopholes, bias, edge cases, performance), **P3 Low** (hygiene, minor inaccuracies).

---

## Summary Table

| ID | Severity | Area | Short Title | Branch |
|---|---|---|---|---|
| B-01 | P0 | `train.py` | Cross-step `proposer_idx` credit corruption via replay buffer | `main` only (fixed on `kaggle-notebook`) |
| B-02 | P0 | `train.py` | `compute_update` never calls `model.train()` (no grad checkpointing / OOM) | `main` only (fixed on `kaggle-notebook`) |
| B-03 | P0 | `train.py` / `eval.py` | Broken resume: `load_adapter(..., "default")` after `AdamW` creation | Both |
| B-04 | P0 | `train.py` | Skipped updates write checkpoints, advance `latest`, duplicate `step` rows | Both |
| B-05 | P0 | `train.py` | 3 consecutive skipped updates abort run (`latest` falsely advances!) | Both |
| B-06 | P0 | `train.py` | `baseline_advantages([r]) == [0.0]`: single verified proposal gets 0 gradient | Both |
| B-07 | P0 | `prompts.py` / `judge.py` | `<answer>` pre-seed placed inside `user` turn in `rag_solver_prompt` | Both |
| B-08 | P0 | `data.py` | Broken `read_test` prefix, `.tar.gz` reading, quoted titles, slow regex, coverage bug | `main` only (fixed on `kaggle-notebook`) |
| B-09 | P1 | `rollout.py` | `max_total_tokens=2048` + no passage truncation kills `n=2,3` trajectories | Both |
| B-10 | P1 | `rollout.py` | `rule_filter` ignores `n`, self-containment, `?`, `answer_in_docs`, empty `<search>` | Both |
| B-11 | P1 | `rollout.py` | Answer-leak check: naive substring causes false positives & misses punctuation/partial leaks | Both |
| B-12 | P1 | `train.py` / `rollout.py` | `rag_verify` stuffs 13 full docs into 4-bit 3B with `"unknown"` abstention bias & batch-only pool | Both |
| B-13 | P1 | `train.py` | `proposer_reward="1-acc"` rewards ambiguous/unanswerable verifier false positives | Both |
| B-14 | P1 | `train.py` | Invalid/rejected proposer trajectories dropped instead of penalized (`r=0` in baseline) | Both |
| B-15 | P1 | `train.py` | Dummy rows run full solver rollouts + judge calls and pollute `solver_acc` & metrics | Both |
| B-16 | P1 | `train.py` | `replay.maybe_clear()` runs *after* `replay.extend(fresh)` (wipes step-10 fresh items) | Both |
| B-17 | P1 | `train.py` | Unbalanced gradient scale/count between solver GRPO and proposer REINFORCE + length bias | Both |
| B-18 | P1 | `rollout.py` / `train.py` | `model.config.use_cache` never toggled; potential post-update generation bug & T4 prefill OOM | Both |
| B-19 | P1 | `train.py` | Rule/verifier rejection reasons discarded (`_reason`), flying blind in `metrics.jsonl` | Both |
| B-20 | P2 | `eval.py` | No paired test (McNemar), no saved per-question verdicts, no format-conditional accuracy | Both |
| B-21 | P2 | `data.py` | Alphabetical `per_entity_cap` bias, missing short/numeric text match, duplicate/generic `answers_toy` | Both |
| B-22 | P2 | `data.py` | `eval_toy` target scoping leakage & `index_sha` omits `docs.jsonl` | Both |
| B-23 | P2 | `runtime.py` | `config_hash` / `index_sha` / `judge_name` saved in `state.json` but never verified on resume | Both |
| B-24 | P2 | `runtime.py` | `save_checkpoint` omits `os.fsync` on JSON/JSONL files and deletes existing dir in place | Both |
| B-25 | P2 | `retrieval.py` / `judge.py` | No query embedding cache, sequential `rag_solve`, no `max_batch` cap, no explicit `"unknown"` fast-reject | Both |
| B-26 | P2 | `rollout.py` | Wikipedia text containing protocol tags (`<think>`, `</information>`) breaks `parse()` | Both |
| B-27 | P2 | `kaggle/` / `colab/` | Placeholder URL, stale branch, `proc.kill()` orphan subprocess risk on timeout | Both |
| B-28 | P3 | Repo / `config.py` / `eval.py` | Unused `max_prompt_tokens` & `_PUNCT_STRIP`, missing `pythonpath` in `pyproject.toml`, stale README claims, minor `bootstrap_ci` off-by-one | Both |

---

## Detailed Findings

### P0 — Critical Bugs

#### B-01: Cross-step `proposer_idx` credit corruption
- **Where:** `minissp/train.py:262-263`, `555-564` (`main` only; fixed in `a75383a`).
- **Mechanism:** `ReplayBuffer.push()` stores `ReplayItem` with its original `proposer_idx` intact. When replayed on a later step, `Trainer.step()` reads `if item.proposer_idx is not None:` and assigns the **replayed** question's `per_question_acc[q]` to `proposer_trajs[item.proposer_idx]` from the **current** step—even if that unrelated trajectory failed `rule_filter` or `format_valid`!
- **Fix:** Merge `origin/kaggle-notebook` (`replace(item, proposer_idx=None)`).

#### B-02: `compute_update` never calls `model.train()`
- **Where:** `minissp/train.py:401-467` (`main` only; fixed in `a75383a`).
- **Mechanism:** `from_pretrained()` returns an eval-mode model, and `eval_mod.run()` sets `model.eval()`. Transformers only executes gradient checkpointing when `self.gradient_checkpointing and self.training` is True. On `main`, every layer's activations stay in VRAM across 2048-token sequences (risking T4 OOM), and `lora_dropout=0.05` never activates.
- **Fix:** Merge `origin/kaggle-notebook` (and also verify `use_cache=False` during `compute_update`, see B-18).

#### B-03: Broken resume — `load_adapter(..., "default")` after `AdamW` creation
- **Where:** `minissp/train.py:739-755`, `minissp/eval.py:199-203` (Both).
- **Mechanism:** `build_policy()` creates a `"default"` LoRA adapter via `get_peft_model(...)`, and `train.py:741` immediately binds `AdamW` to `[p for p in model.parameters() if p.requires_grad]`. Only *afterward* does line 750 call `model.load_adapter(str(ckpt["adapter_dir"]), adapter_name="default", is_trainable=True)`. In PEFT, reusing an existing `"default"` name may ignore/warn/recreate tensors inconsistently across versions, leaving `AdamW` holding stale parameter objects or loading wrong weights. `tests/test_runtime.py` never exercises `optimizer.step()` after resume.
- **Fix:** Build the base model first, load the checkpoint adapter via `PeftModel.from_pretrained(base, adapter_dir, is_trainable=True)` (or `set_peft_model_state_dict`), and construct `AdamW` *after* loading weights.

#### B-04: Skipped updates still write checkpoints, advance `latest`, and append duplicate `step` rows
- **Where:** `minissp/train.py:581-592`, `760-764` (Both).
- **Mechanism:** When `update["skipped"]` is `True` (e.g., all dummy rows, zero GRPO variance, or non-finite loss/grad), `self.step_idx` is not incremented, yet `self._write_samples(step_idx, ...)` and `self._checkpoint(step_idx)` **still run** with `state["step"] = step_idx` and update `latest` to `step_idx`! On the next iteration, `step_idx = self.step_idx + 1` repeats the *same* integer:
  - Overwrites `ckpt/step_XXXXX/` and `samples/step_XXXXX.jsonl`.
  - Appends duplicate `"step": step_idx` rows to `metrics.jsonl`.
  - Retries with the exact same `rng = random.Random(hash((cfg.seed, step_idx)))` (sampling the exact same 8 answers!).
  - On resume, `trainer.step_idx = ckpt["step"]` falsely jumps past the skipped step as if a real gradient update had occurred.
- **Fix:** Only save checkpoints (and only update `latest`) when `not update["skipped"]`; separate `attempt_idx` (monotonically incremented for RNG/logging) from `opt_step` (incremented only on real updates).

#### B-05: Three consecutive skipped updates abort training (and resume fakes progress)
- **Where:** `minissp/train.py:768-779` (Both).
- **Mechanism:** When proposer RAG verification yields 0 fresh items and replay is empty for 3 attempts in a row, all 8 rows are dummy, `samples == []`, `update["skipped"] == True`, and `train.py` terminates the run. Combined with B-04, `latest` has already been bumped by +1 on the first skipped step, so Kaggle's `if latest_step() == start:` check fails to catch that zero real updates occurred!
- **Fix:** Distinguish **non-finite loss/grad** (true numerical failure → stop after 3) from **empty training signal** (`samples == []` → keep rolling with a new `attempt_idx` seed up to a generous cap like 20 attempts, while logging rejection reasons).

#### B-06: Single-success zero-gradient bug in proposer REINFORCE
- **Where:** `minissp/train.py:171-176`, `555-561` (Both).
- **Mechanism:** `baseline_advantages(prop_rewards)` computes `r - mean(prop_rewards)`. When only **1** proposer trajectory passes RAG verification in a step (the typical regime early in 1.5B training—e.g., 1/1,192 overall!), `mean == rewards[0]`, so `prop_advantages == [0.0]` and line 567 skips it. **The proposer receives literally zero gradient from isolated verified successes!** Even when 2 trajectories pass with equal reward (e.g., both `0.5`), both get `0.0`.
- **Fix:** Either maintain an exponential moving average (EMA) baseline across steps, **or** include all `B` proposer trajectories in the baseline with `r = 0.0` for rule/verifier failures (so a single verified success gets strictly positive advantage over the failed ones!). See [04-question-maker-analysis.md](04-question-maker-analysis.md).

#### B-07: `<answer>` pre-seed inside `user` turn in `rag_solver_prompt`
- **Where:** `minissp/prompts.py:138`, `minissp/judge.py:113-119`, `195-197` (Both).
- **Mechanism:** `rag_solver_prompt()` ends with literal `<answer>`, and `Judge._render()` wraps the entire prompt as `{"role": "user", "content": prompt}` followed by `<|im_end|>\n<|im_start|>assistant\n`. The 3B model never sees `<answer>` in its own assistant prefix; if it replies plainly (e.g., `Paris` with no tags, thinking the tag was already opened or ignoring it), `parse_answer()` returns `""`, silently failing RAG verification! Same minor mismatch for `Verdict:` in `judge_prompt()` (`prompts.py:179`).
- **Fix:** Either move the instruction to emit `<answer>...</answer>` cleanly without trailing `<answer>` inside the user message, **or** append `"<answer>"` directly to the rendered chat prompt string *after* `apply_chat_template(..., add_generation_prompt=True)`.

#### B-08: `data.py` pipeline blockers on `main`
- **Where:** `minissp/data.py:165-295` (`main` only; fixed in `a75383a`/`6b39afe`).
- **Issues on `main`:** `read_test` keeps `"searchR1_"` prefix so `freeze` gets 0 eval rows; `iter_wiki` crashes on the HF `.tar.gz` archive header and doesn't unquote `"Title"`; `iter_wiki` crashes on a single bad JSON line; `scope_corpus` uses `O(passages × entities)` regex instead of Aho-Corasick and fails to increment `coverage[B]` when a passage already matched entity `A`.
- **Fix:** Merge `origin/kaggle-notebook`.

---

### P1 — High-Severity Quality, Reward & Loop Bugs

#### B-09: Token-budget truncation kills multi-hop trajectories
- **Where:** `minissp/config.py:34-35`, `minissp/rollout.py:219-247` (Both).
- **Mechanism:**
  1. `max_new_tokens_per_turn=256` is tight for `<think>...</think>` + `<question>...</question>` after reading retrieved docs; hitting 256 tokens marks `done[i] = True` → unclosed tag → `format_invalid`.
  2. `topk=3` × 3 turns = 9 full Wikipedia passages (~1,200–1,800 tokens) + ~500 prompt tokens + generated tokens routinely exceeds `max_total_tokens=2048`. Line 245 sets `done[i] = True` **immediately after injecting `<information>`**, guaranteeing no terminal tag (`format_invalid`).
  3. Over-budget `<search>` (attempting a 4th search after `searches_used == max_turns`, line 231) also sets `done[i] = True` instead of forcing a wrap-up `<question>`/`<answer>` turn.
- **Fix:** Truncate each retrieved passage (e.g., 120–160 words), raise `max_total_tokens` to 3072–4096 (or `max_new_tokens_per_turn` to 384–512), and when search budget hits 0, append a system nudge / mask `<search>` or run one forced final turn asking for `<question>`/`<answer>`.

#### B-10: `rule_filter` fails to enforce most prompt rules
- **Where:** `minissp/rollout.py:269-299`, `minissp/prompts.py:66-76` (Both).
- **Missing checks:**
  1. Prompt demands **exact** `n` searches; `rule_filter` checks only `>= 1` and `train.py` doesn't even pass `row["n"]`.
  2. Empty `<search></search>` queries pass `any(t.kind == "search")` and retrieve arbitrary docs for `"query: "`.
  3. Self-containment (rule 5: `"the passage"`, `"above"`, `"search results"`, `"document"`, `"context"`) is unchecked.
  4. No trailing `?` check, no max-word cap (model can dump a whole paragraph into `<question>`), no check for exact copy-paste from docs.
  5. No `answer_in_docs` check — if the proposer never actually retrieved a passage containing `answer`, `rag_verify` ("ONLY the documents below") is nearly impossible to pass.
  6. No ambiguity/dangling-pronoun/entity-anchor heuristic check.

#### B-11: Answer-leak check loopholes & false rejections
- **Where:** `minissp/rollout.py:295-297`, `minissp/data.py:61, 68-78` (Both).
- **Mechanism:** `norm_answer in normalize(question)` uses raw substring matching with punctuation intact (since `_PUNCT_STRIP` is unused):
  - **False rejects (hurting pass rate):** `"art"` matches `"start"` / `"party"`, `"us"` matches `"famous"`, `"he"` matches `"the"`, `"war"` matches `"award"`.
  - **Bypassed leaks (loopholes):** `"New York"` vs `"New-York"`, `"U.S."` vs `"US"` / `"United States"`, `"William Shakespeare"` vs `"Shakespeare"` (partial/surname leak!), `"four"` vs `"4"`.
- **Fix:** Normalize internal punctuation/hyphens/diacritics, check **word-boundary regex** instead of substring, and block significant non-stopword answer-token overlaps (e.g., surnames/unique tokens ≥ 4 chars) plus common acronym/number aliases.

#### B-12: Overloaded, miscalibrated RAG verifier (`1 / 1,192` bottleneck)
- **Where:** `minissp/rollout.py:310-356`, `minissp/train.py:502-510`, `minissp/prompts.py:118-139` (Both).
- **Mechanism:**
  - Concatenates *all* `proposer_docs` (up to 9 passages across 3 turns!) + `4` distractors = **up to 13 full passages** (~2,000+ tokens) into a **4-bit quantized 3B** model in one shot with no truncation.
  - Instructs `"If the documents do not contain the answer, write <answer>unknown</answer>"`, encouraging conservative abstention.
  - Draws distractors only from the **other 7 proposals in the same batch** — tiny, non-independent, and sometimes containing conflicting or duplicate entities (making `rag_verify` fluctuate wildly depending on batchmates).
  - Combined with B-07 (`<answer>` in user turn), rule-passing proposals pass verification only `~0.6%` of the time.

#### B-13: `proposer_reward="1-acc"` rewards impossible and ambiguous questions
- **Where:** `minissp/config.py:27`, `minissp/train.py:143-163` (Both).
- **Mechanism:** Default `proposer_reward` is `"1-acc"`. Any **ambiguous, misleading, underspecified, or misgrounded** question that happens to slip past the noisy 3B verifier yields `solver_acc = 0.0` → **maximum reward `1.0`**! Meanwhile, valid easy questions (`solver_acc = 1.0`) get `0.0` (and negative advantage once centered!). This directly incentivizes reward-hacking into unsolvable/ambiguous phrasing.
- **Fix:** Default to `"intermediate_difficulty"` (peaking at `0.5`) — and confirm the exact paper formula if aiming for strict reproduction — plus add an explicit validity/answerability bonus and parametric-leak penalty (see Doc 04).

#### B-14: Invalid/rejected proposals are dropped instead of penalized vs. baseline
- **Where:** `minissp/train.py:505-511`, `555-561` (Both).
- **Mechanism:** Contrary to Slide 6 (*"Zero reward (not negative) for invalid questions"*), rejected proposals are omitted from `prop_indices` completely. They get **no gradient** — neither encouraging valid formatting nor discouraging skipping `<search>`, leaking answers, or writing vague questions.
- **Fix:** Either add explicit format/rule reward shaping (e.g., `r=0.0` for invalid, `r=0.2` for rule-pass, `r=0.2 + 0.8 * difficulty_score` for RAG-verified) inside the proposer group baseline — keeping rewards non-negative `[0, 1]` while giving the proposer a smooth learning ladder!

#### B-15: Dummy rows execute full rollouts + judge calls and corrupt metrics
- **Where:** `minissp/train.py:517-549`, `599-620` (Both).
- **Mechanism:** When `fill["dummy"] > 0`, `"What is the capital city of France?"` still runs `n_solver=4` multi-turn rollouts with retrieval and judge verification, then has its advantages zeroed out. When `dummy_filled = 8`, an entire step runs 32 wasted solver trajectories, inflates `solver_acc` (making a dead loop look ~100% accurate!), skews `avg_turns_solver` and `format_valid_rate`, and dilutes `frac_groups_nonzero_var`.
- **Fix:** Exclude `item.is_dummy` items from solver rollouts, judge calls, and non-dummy metrics (report `solver_acc_real` vs `dummy_filled` separately). If 0 non-dummy items exist, skip straight to logging/next attempt.

#### B-16: `replay.maybe_clear()` discards fresh items on every 10th step
- **Where:** `minissp/train.py:578-579` (Both).
- **Mechanism:**
  ```python
  self.replay.extend(fresh)
  self.replay.maybe_clear(step_idx, cfg.replay_reset_every)
  ```
  On steps 10, 20, 30, …, the newly verified `fresh` items from that step are pushed and **immediately wiped** before step 11 can ever reuse them!
- **Fix:** Call `maybe_clear(step_idx, cfg.replay_reset_every)` **before** `extend(fresh)` (or before `fill_batch`).

#### B-17: Unbalanced solver vs. proposer gradient magnitudes + length bias
- **Where:** `minissp/train.py:435-445`, `566-573` (Both).
- **Mechanism:** Solver GRPO advantages are std-normalized (`±0.57` to `±1.73`, up to 32 trajectories); proposer REINFORCE advantages are unnormalized (`0.0` to `±0.5`, typically 0–2 trajectories). Combined in one token-summed loss `/ total_mask`, solver gradients overwhelm proposer gradients, and long rambling `<think>` chains dominate short crisp trajectories.
- **Fix:** Normalize proposer advantages separately (or apply explicit `proposer_loss_weight` / per-role mean), and consider per-trajectory mean normalization (Dr. GRPO / sequence-level normalization) to prevent length explosion.

#### B-18: `model.config.use_cache` conflict, post-update generation bug & T4 prefill OOM risk
- **Where:** `minissp/train.py:345-355`, `minissp/rollout.py:214-224` (Both).
- **Mechanism:**
  - `build_policy()` enables `gradient_checkpointing_enable()` without setting `model.config.use_cache = False` during training / `True` during generation. Slide 8 explicitly reports a **post-update generation bug** requiring adapter reload as a stopgap; interaction between gradient checkpointing, `use_cache`, PEFT `disable_adapter()`, and `stop_strings` in `transformers` is the prime suspect.
  - In `run_trajectories()`, batching all `32` solver prompts (`max_total_tokens=2048`) through `model.generate()` can materialize full prefill logits `[32, 2048, 151936]` in fp16 (~19.9 GB) on older/default `transformers` versions without `logits_to_keep=1` → sudden OOM on a 16 GB T4.
- **Fix:** Set `model.config.use_cache = False` inside `compute_update` and restore `True` in `finally`; write a minimal GPU unit test calling `run_trajectories → compute_update → run_trajectories`; chunk `run_trajectories` by `eval_batch`/micro-batch size (e.g., 8–16) and pass `use_cache=True`.

#### B-19: Rejection reasons discarded from metrics
- **Where:** `minissp/train.py:505` (Both).
- **Mechanism:** `ok, _reason = rule_filter(traj, row["answer"])` throws away `_reason`. Only `rule_pass_rate` and `rag_verified_rate` hit `metrics.jsonl`, making it impossible to diagnose whether drops come from `format_invalid`, `no_search`, `question_too_short`, `answer_in_question`, or `rag_verify`.

---

### P2 — Medium-Severity Loopholes, Biases & Robustness Issues

#### B-20: Evaluation lacks statistical power and diagnostics
- **Where:** `minissp/eval.py:132-160` (Both).
- **Issues:** Per-question verdicts, predictions, retrieved docs, and judge verdicts are never saved; no paired McNemar's test between checkpoints; no `format_valid_rate` or `avg_turns` breakdown per source (`nq` vs `hotpotqa`); no accuracy conditional on `format_valid == True` (Slide 7 couldn't tell how much of `+5.0 pts` came from `52% → 69%` well-formed rate vs. better search!). Also `eval.py` wraps step-0 base model in an untrained LoRA with gradient checkpointing enabled.

#### B-21: Corpus scoping & answer-pool biases in `data.py`
- **Where:** `minissp/data.py:249-290`, `449-475` (Both).
- **Issues:**
  - `per_entity_cap=20` keeps the **first 20 passages** encountered in wiki-18 file order (alphabetical bias toward `"A*"` articles!), not a reservoir sample.
  - `if len(e_lower) >= 4 and not e_lower.isdigit():` excludes short entities (`USA`, `IBM`, `DNA`, `Bob`) and all numeric/date answers (`1994`, `42`) from text matching, skewing `answers_toy`.
  - `norm_to_entity[normalize(e)] = e` overwrites colliding normalized answers silently (leaving the overwritten raw key with `coverage=0`).
  - `_freeze()` does not deduplicate `answers_toy` by `normalize(answer)` and does not filter out ultra-generic/non-entity answers (e.g., common nouns/adjectives/yes/no) that make unambiguous multi-hop question writing nearly impossible.
  - `read_train()` drops `search_turns > 3` and doesn't guard against empty `sys_question_example`.

#### B-22: Eval target scoping leakage & incomplete `index_sha`
- **Where:** `minissp/data.py:225-290`, `minissp/runtime.py:438-443` (Both).
- **Issues:** `eval_toy` gold target passages are intentionally included in the scoped corpus alongside only 20k random distractors (already documented as making absolute accuracy incomparable to the paper). Separately, `index_sha()` hashes only `corpus.faiss`, not `docs.jsonl` — a mismatched `docs.jsonl` with the same line count would pass silently.

#### B-23: Saved provenance never validated on resume
- **Where:** `minissp/train.py:633-642`, `745-758` (Both).
- **Mechanism:** `state.json` records `config_hash`, `index_sha`, `judge_name`, and `git_sha`, yet resume ignores all of them. You can silently resume a checkpoint with a different LoRA config, different reward, different judge, or different FAISS index!

#### B-24: Checkpoint durability gaps
- **Where:** `minissp/runtime.py:306-341` (Both).
- **Mechanism:** `save_checkpoint()` calls `shutil.rmtree(ckpt_dir)` if a step dir exists (unsafe under B-04), writes directly into the final path instead of staging in a tmp dir + rename, and does not call `os.fsync` on `replay.jsonl`, `state.json`, or `manifest.json` (important on Google Drive FUSE mounts).

#### B-25: Retrieval & Judge efficiency/edge-case gaps
- **Where:** `minissp/retrieval.py:98-137`, `minissp/judge.py:40-57, 130-198`, `minissp/train.py:508-510` (Both).
- **Issues:**
  - `Retriever.search()` has no query embedding cache across identical queries inside a group or across steps (CPU e5 encoding is the retrieval bottleneck, not FAISS).
  - `train.py` calls `rag_verify()` sequentially one question at a time instead of batching all rule-passing proposals into one `judge.rag_solve()` + one `judge.is_correct()`.
  - `Judge._generate()` has no `max_batch` chunking and no `max_length` check; `parse_verdict()` fails on `"Verdict: Correct"` or `"Yes"`/`"No"`.
  - `"unknown"` answers are still sent to `judge.is_correct()` instead of fast-failing to `False`.

#### B-26: Protocol tags inside retrieved Wikipedia text corrupt `parse()`
- **Where:** `minissp/rollout.py:101-130`, `minissp/retrieval.py:140-148` (Both).
- **Mechanism:** Rare Wikipedia articles discussing HTML/XML could contain `<think>`, `<search>`, `</information>`, etc., which `_TAG_RE` matches outside `info_spans`, breaking `parse()`.
- **Fix:** Sanitize `<` / `>` of protocol tag strings inside `format_information()` (or track exact `info_spans` and skip them in `parse()`).

#### B-27: Notebook fragility
- **Where:** `colab/run.ipynb`, `kaggle/minissp_kaggle.ipynb` (`origin/kaggle-notebook`).
- **Issues:** `colab/run.ipynb` still has `REPO = "YOUR_GIT_REMOTE_URL"`, expects pre-built Drive wheels (`--no-index`), pulls unfixed `main`, and skips step-0 eval. In `kaggle/minissp_kaggle.ipynb`, `sh()` uses `shell=True` + `proc.kill()`, which on timeout kills the shell wrapper while potentially leaving the child Python GPU process alive holding VRAM; `BRANCH = "kaggle-notebook"` is hardcoded.

---

### P3 — Low-Severity Hygiene & Minor Bugs

#### B-28: Dead code, packaging, README drift & tiny stats bug
- `Config.max_prompt_tokens = 1536` (`minissp/config.py:33`) is never referenced anywhere.
- `_PUNCT_STRIP` (`minissp/data.py:61`) is unused.
- `pyproject.toml` lacks `[tool.pytest.ini_options] pythonpath = ["."]` (so bare `pytest -q` fails) and has `dependencies = []`.
- `README.md` claims `data/` JSONL files are committed when they are not, and omits `pyahocorasick`, `torch`, `transformers`, `huggingface_hub`.
- `data._download()` uses `shutil.copy()` on a ~13 GB wiki-18 file, temporarily doubling disk usage (~26 GB) instead of returning the HF cache path or symlinking.
- `eval.bootstrap_ci()` (`minissp/eval.py:48-49`) uses asymmetric indices (`means[24]` vs `means[975]` for `n=1000, alpha=0.05` — ~0.001 effect, negligible next to ±0.05 CI).
- `load_checkpoint()` uses `torch.load(..., weights_only=False)` (acceptable for trusted local checkpoints; document trust boundary).
- `train.py:499`: `hash((cfg.seed, step_idx))` happens to be stable across `PYTHONHASHSEED` in Python 3.12 for `(int, int)` tuples, **not** by language guarantee for general objects; prefer an explicit integer hash (e.g. `blake2b` or `(cfg.seed * 1_000_003) ^ attempt_idx`).
- `train.py:68`: duplicate helper `traj_answer` / `eval.py:163` `_answer_of`.
- `rollout.py:216`: `stop_strings` with batched HF `generate()` should be verified against the exact Colab/Kaggle `transformers` version for residual tokens or premature stops.
- `judge_prompt` / `solver_prompt` / `proposer_prompt` never explicitly pin `generation_config.temperature=None, top_p=None` under greedy decoding in `Judge` / `_GreedyModel`, which can trigger warnings with Qwen2.5's bundled `generation_config.json`.
