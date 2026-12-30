# 02 — Complete Module, Config, Schema & Test Reference

Line counts below correspond to `main` (`2c85699`). Differences on `origin/kaggle-notebook` (`6b39afe`) are marked explicitly.

---

## 1. Module Overview

| Module | Lines (`main`) | Lazy ML Imports? | Primary Responsibility |
|---|---:|---|---|
| [minissp/config.py](../minissp/config.py) | 114 | Yes (stdlib only) | `Config` dataclass + automatic `--field-name` CLI flag generation. |
| [minissp/prompts.py](../minissp/prompts.py) | 180 | Yes (stdlib only) | Protocol tags (`TAGS`, `TERMINAL_TAG_BY_ROLE`) and 4 prompt builders. |
| [minissp/data.py](../minissp/data.py) | 589 | Yes (HF/FAISS/ST inside funcs) | Text normalization, raw JSONL readers, wiki-18 streaming, corpus scoping, toy freeze, FAISS indexing. |
| [minissp/retrieval.py](../minissp/retrieval.py) | 148 | Yes (`faiss`/`ST` in `.load()`) | Dense CPU retrieval (`e5-base-v2` + `IndexFlatIP`) and `<information>` formatting. |
| [minissp/judge.py](../minissp/judge.py) | 206 | Yes (`torch`/`transformers`/`bnb` in `.load()`) | 4-bit NF4 `Qwen2.5-3B-Instruct` judge (`is_correct`, `rag_solve`) and response parsers. |
| [minissp/rollout.py](../minissp/rollout.py) | 506 | Yes (`torch`/`transformers` in funcs) | Tag parser, batched multi-turn loop, proposer `rule_filter`, `rag_verify`, `--smoke` CLI. |
| [minissp/runtime.py](../minissp/runtime.py) | 456 | Yes (`torch`/`numpy` in funcs) | Fixed-schema `MetricsWriter`, atomic writes, checkpoint save/load, SHA256 manifest, provenance helpers. |
| [minissp/train.py](../minissp/train.py) | 785 | No (imports `torch` at top) | Rewards, advantages, token loss mask, `ReplayBuffer`, LoRA setup, `compute_update`, `Trainer`, resume CLI. |
| [minissp/eval.py](../minissp/eval.py) | 215 | Yes (`torch` in funcs) | `_GreedyModel` proxy, batched eval over `eval_toy.jsonl`, percentile bootstrap CI, CLI. |

---

## 2. `minissp/config.py`

All `Config` fields are exposed as hyphenated CLI flags via `add_config_args()` (generated dynamically from `dataclasses.fields(Config)`). Unset flags default to `None` so dataclass defaults remain the single source of truth.

| Field | CLI Flag | Type | Default | Notes |
|---|---|---|---|---|
| `run_id` | `--run-id` | `str` | *(required)* | Raises `SystemExit` if missing. |
| `seed` | `--seed` | `int` | `0` | Global + per-step RNG seed. |
| `policy_name` | `--policy-name` | `str` | `"Qwen/Qwen2.5-1.5B-Instruct"` | Trainable LoRA policy. |
| `judge_name` | `--judge-name` | `str` | `"Qwen/Qwen2.5-3B-Instruct"` | Frozen 4-bit judge & default RAG verifier. |
| `embed_name` | `--embed-name` | `str` | `"intfloat/e5-base-v2"` | Dense embedding model. |
| `judge_device` | `--judge-device` | `str` | `""` | **`kaggle-notebook` only.** `""` = same GPU as policy; e.g., `"cuda:1"`. |
| `rag_solver` | `--rag-solver` | `str` | `"judge"` | `"judge"` or `"policy"`. |
| `proposer_reward` | `--proposer-reward` | `str` | `"1-acc"` | `"1-acc"` or `"intermediate_difficulty"`. |
| `batch_answers` | `--batch-answers` | `int` | `8` | Answers sampled / questions solved per step (`B`). |
| `n_solver` | `--n-solver` | `int` | `4` | Solver GRPO group size per question. |
| `max_turns_proposer` | `--max-turns-proposer` | `int` | `3` | Max `<search>` turns for proposer. |
| `max_turns_solver` | `--max-turns-solver` | `int` | `3` | Max `<search>` turns for solver. |
| `topk` | `--topk` | `int` | `3` | Passages returned per search call. |
| `noise_docs` | `--noise-docs` | `int` | `4` | Random distractor docs added in `rag_verify`. |
| `max_prompt_tokens` | `--max-prompt-tokens` | `int` | `1536` | **Unused in code** (never referenced anywhere in `minissp/`!). |
| `max_new_tokens_per_turn` | `--max-new-tokens-per-turn` | `int` | `256` | `max_new_tokens` per turn in `run_trajectories`. |
| `max_total_tokens` | `--max-total-tokens` | `int` | `2048` | Post-`<information>` hard stop threshold. |
| `lora_r` | `--lora-r` | `int` | `16` | LoRA rank. |
| `lora_alpha` | `--lora-alpha` | `int` | `32` | LoRA alpha (`scale = 2.0`). |
| `lr` | `--lr` | `float` | `2e-5` | AdamW learning rate. |
| `kl_beta` | `--kl-beta` | `float` | `0.01` | Weight on Schulman `k3` KL penalty. |
| `replay_reset_every` | `--replay-reset-every` | `int` | `10` | Clears replay buffer on multiples of N steps. |
| `eval_every` | `--eval-every` | `int` | `10` | Runs `eval.run()` when `row["step"] % eval_every == 0`. |
| `drive_root` | `--drive-root` | `str` | `"/content/drive/MyDrive/minissp"` | Default root for `--index-dir` fallback. |

---

## 3. `minissp/prompts.py`

- `TAGS = ("think", "search", "information", "answer", "question")`
- `TERMINAL_TAG_BY_ROLE = {"solver": "answer", "rag_solver": "answer", "proposer": "question"}`
- `_PROTOCOL_BLOCK`: mandates `<think>...</think>`, `<search>...</search>`, forbids generating `<information>`, forbids nesting, forbids text outside tags.
- `proposer_prompt(answer, n, examples)`: asks for a question whose exact answer is `answer`, using **exactly `n` searches**, grounded, unambiguous, no answer leak, self-contained, ≥10 words, plus `sys_question_example` style exemplars; ends with `Begin now with <think>.`.
- `solver_prompt(question)`: multi-turn `<think>`/`<search>` ending in short `<answer>...</answer>`; ends with `Begin now with <think>.`.
- `rag_solver_prompt(question, information)`: single-turn strictly-from-docs answer, forbids `<search>` and `<think>`, instructs `"<answer>unknown</answer>"` if missing; ends with `<answer>` (inside the user message!).
- `judge_prompt(question, targets, prediction)`: lists `- {t}` gold answers, meaning-based grading rules, requires single-word `Correct` or `Wrong`; ends with `Verdict:`.

---

## 4. `minissp/data.py`

### Constants & Paths
- `DATA_DIR = Path(__file__).resolve().parent.parent / "data"`
- `HF_TRAIN_REPO = "Quark-LLM/SSP"`
- `HF_TRAIN_FILENAME = "train_answers_random_hop_50000_proposer.jsonl"`
- `HF_TEST_FILENAME = "test.jsonl"`
- `HF_WIKI_REPO = "PeterJinGo/wiki-18-corpus"`
- `HF_WIKI_FILENAME = "wiki-18.jsonl.gz"` (note: actual HF file is a gzipped tar!)
- `WIKI_PATH = Path.home() / "wiki-18.jsonl.gz"`

### Functions & CLI Subcommands
- `normalize(s)`: lowercases, strips whitespace, strips *trailing* punctuation, collapses whitespace, drops single leading article (`a`, `an`, `the`). Note: `_PUNCT_STRIP` on line 61 is unused.
- `read_train(path)`: reads `ground_truth`, `search_turns` (`∈ {1,2,3}`), `sys_question_example`; drops empty or `>60`-char normalized answers.
- `read_test(path)`: reads `extra_info.question`, `reward_model.ground_truth.target`, `data_source`. On `kaggle-notebook`, strips leading `"searchR1_"`.
- `iter_wiki(path)`: yields `{"id", "title", "text"}` for either `{"id","title","text"}` or Search-R1 `{"id","contents"}`. On `kaggle-notebook`, adds `_iter_text_lines()` for `.tar.gz`, unquotes `"Title"`, and tolerates up to `max_bad_lines=1000`.
- `scope_corpus(...)`: single pass over `wiki_stream` matching exact normalized title or whole-word case-insensitive text (only if `len(e_lower) >= 4` and not `isdigit()`), up to `per_entity_cap=20` per entity, plus reservoir-sampled `n_distractors=20_000`. On `kaggle-notebook`, uses `pyahocorasick` and counts shared passages toward every matched entity.
- `build_index(corpus_path, out_dir, embed_name, force)`: embeds `"passage: {title}\n{text}"` normalized with `e5-base-v2`, writes `corpus.faiss` (`IndexFlatIP`) and parallel `docs.jsonl`.
- **CLI subcommands:**
  - `python -m minissp.data download [--skip-wiki] [--wiki-out PATH] [--force]`
  - `python -m minissp.data scope [--wiki PATH] [--per-entity-cap 20] [--n-distractors 20000] [--seed 0]` (+ `--answer-sample`, `--eval-sources` on `kaggle-notebook`)
  - `python -m minissp.data freeze [--seed 0]` — freezes 800 `answers_toy` (coverage ≥ 3, stratified across `n=1,2,3`) and 300 `eval_toy` (150 `nq` + 150 `hotpotqa`, any target coverage ≥ 1, no normalized overlap with `answers_toy`), writes `manifest.json` with SHA256 hashes.
  - `python -m minissp.data build-index --out DIR [--embed-name NAME] [--force]`

---

## 5. `minissp/retrieval.py`

- `QUERY_PREFIX = "query: "` (asymmetric e5 pairing with `"passage: "`).
- `Retriever(index_dir, embed_name="intfloat/e5-base-v2", device="cpu")`: lazy; `.load()` loads `SentenceTransformer`, `faiss.read_index("corpus.faiss")`, and `docs.jsonl`, verifying `index.ntotal == len(docs)`.
- `.search(queries, topk=3)`: batched query encode + FAISS search; returns `list[list[{"id","title","text","score"}]]`; ignores `-1` indices.
- `format_information(docs)`: renders `(Title: "{title}") {text}` joined by `\n`.

---

## 6. `minissp/judge.py`

- `VERDICTS = {"Correct", "Wrong"}`
- `JudgeParseError`: raised by `parse_verdict()` when the first whitespace-delimited token (stripped of `.,:;!?'\"*`) is neither `"Correct"` nor `"Wrong"`.
- `parse_answer(text)`: extracts `<answer>...</answer>` or leading `...</answer>` (since `rag_solver_prompt` ends with `<answer>`), else `""`.
- `Judge(name="Qwen/Qwen2.5-3B-Instruct", device="cuda")`: lazy 4-bit NF4 (`bnb_4bit_compute_dtype=torch.float16`), `padding_side="left"`, greedy decoding (`do_sample=False`).
  - `is_correct(question, targets, prediction)`: single or batched; `max_new_tokens=8`.
  - `rag_solve(question, docs)`: single or batched; `max_new_tokens=256`.

---

## 7. `minissp/rollout.py`

- `STOP_STRINGS = ["</search>", "</answer>", "</question>"]`
- `MIN_QUESTION_WORDS = 10` (flagged `[INFERRED]`)
- `Turn(kind, text, start, end)` and `Traj(text, info_spans, docs_seen, turns_used, turns, format_valid, prompt)`.
- `parse(text, terminal_tag=None)`: strict context-free tag parser requiring closed matching tags, no nesting, no stray closes, no non-whitespace outside tags, exactly one terminal tag matching `terminal_tag` as the last turn. Does **not** check tag ordering.
- `run_trajectories(model, tok, retriever, prompts, role, cfg)`: wraps raw prompts via `apply_chat_template`, loops up to `max_turns + 1` iterations, re-prefills full string each turn, samples with `temperature=1.0, top_p=1.0`, checks `tail.endswith("</search>") and searches_used[i] < max_turns`, injects `<information>\n...\n</information>\n`, records `info_spans` char offsets, stops early if `n_tokens >= cfg.max_total_tokens`.
- `rule_filter(traj, answer)`: checks `format_invalid`, `no_question`, `no_search`, `question_too_short` (<10 words), `answer_in_question` (`normalize(answer) in normalize(question)`).
- `build_rag_materials(proposer_docs, other_docs_pool, k_noise, rng)`: deduplicates `proposer_docs`, samples up to `k_noise` unique distractors from `other_docs_pool` excluding `proposer_docs`, shuffles.
- `rag_verify(question, answer, proposer_docs, other_docs_pool, judge_or_policy, k_noise=4, rng=None)`: requires explicit `rng`, calls `rag_solve` + `is_correct`.
- **CLI:** `python -m minissp.rollout --smoke [--n 8] [--run-id smoke] [--index-dir DIR] [--data-dir data] [--out runs/smoke]` (+ `--judge-device` on `kaggle-notebook`).

---

## 8. `minissp/train.py`

- Constants: `TARGET_MODULES` (all 7 Qwen2.5 linear projections), `DUMMY_QUESTION = "What is the capital city of France?"`, `DUMMY_ANSWER = "Paris"`, `MICRO_BATCH = 2`, `GRAD_CLIP = 1.0`.
- `solver_rewards(judge, questions, targets, trajs, stats)`: malformed/empty → `0.0` (never sent to judge); falls back from batched `is_correct` to per-item on `JudgeParseError`, counting failures in `stats["judge_errors"]`.
- `grpo_advantages(rewards, group)`: `(r - mean_g) / (std_g + 1e-6)` over contiguous chunks.
- `proposer_reward(kind, solver_acc)`: `"1-acc"` → `1 - acc`; `"intermediate_difficulty"` → `1 - |2*acc - 1|` (`# TODO [PAPER-UNCONFIRMED]`).
- `baseline_advantages(rewards)`: `r - mean(rewards)` (returns `[0.0]` when `len == 1`!).
- `build_loss_mask(tok, traj, include_tags=True)`: tokenizes full string once, masks prompt and `info_spans` via prefix re-tokenization length counts.
- `ReplayBuffer(maxlen=512)`: `deque`, `maybe_clear(step, every)`, `fill_batch(fresh, size)` (fresh → newest replay → dummy), JSONL serialization. On `kaggle-notebook`, `push()` clears `proposer_idx=None`.
- `build_policy(cfg, device)`: fp16 (CUDA) / fp32 (CPU) base + `gradient_checkpointing_enable()` + `enable_input_require_grads()` + LoRA (`lora_dropout=0.05`).
- `token_logprobs`, `k3_kl` (`diff.clamp(-20, 20)`), `pad_batch` (right-pad).
- `compute_update(..., micro_batch=2)`: `L = (-Σ mask·A·logπ + β·Σ mask·KL_k3) / Σ mask`; reference logprobs via `torch.no_grad()` + `model.disable_adapter()`; skips update on non-finite loss or grad norm. On `kaggle-notebook`, enters `model.train()` and restores prior mode.
- `Trainer.step()`: 9-stage step (sample → propose → rule+RAG verify → fill → solve → judge+GRPO → proposer rewards → combined update → replay push/clear, samples, checkpoint, return metrics dict).
- **CLI:** `python -m minissp.train <Config flags> [--max-steps 50] [--runs-root runs] [--index-dir DIR] [--answers ...] [--eval-file ...]`. Automatically resumes if `<runs_root>/<run_id>/latest` exists; stops after 3 consecutive skipped updates.

---

## 9. `minissp/runtime.py`

### `METRICS_COLUMNS` (25 columns, strictly validated in both directions)
```text
step, session_id,
t_propose, t_verify, t_solve, t_judge, t_update, t_ckpt,
rule_pass_rate, rag_verified_rate,
fresh_verified, replay_filled, dummy_filled,
solver_acc, proposer_mean_reward, frac_groups_nonzero_var,
avg_turns_proposer, avg_turns_solver, format_valid_rate,
loss, kl, grad_norm, skipped_update, judge_errors, eval_acc
```
- `MetricsWriter`: append-only JSONL with `flush()` + `os.fsync()`; `truncate_after(step)` uses atomic tmp + `os.replace`.
- Checkpoints under `runs/<run_id>/ckpt/step_XXXXX/`: `adapter/`, `optimizer.pt`, `scaler.pt`, `rng.pt`, `replay.jsonl`, `state.json`, `manifest.json` (SHA256 of every other file).
- `KEEP_LAST = 2`, `KEEP_EVERY = 10`.
- `load_checkpoint()` calls `verify_manifest()` *before* reading any file or calling `torch.load(..., weights_only=False)`.
- Provenance helpers: `git_sha()`, `config_hash(cfg)` (16 hex), `index_sha(index_dir)` (16 hex of `corpus.faiss` only), `gpu_name()`.

---

## 10. `minissp/eval.py`

- `BOOTSTRAP_RESAMPLES = 1000`, `EVAL_BATCH = 16`.
- `bootstrap_ci(values, n_resamples=1000, alpha=0.05, seed=0)`: percentile bootstrap CI.
- `_GreedyModel`: proxy wrapping `model.generate()` to force `do_sample=False` and strip `temperature`/`top_p`.
- `run(model, tok, retriever, judge, cfg, eval_rows, step=0, run_dir=None, out_path=None)`: returns & writes `{"step", "n", "acc", "ci95", "judge_errors", "format_valid_rate", "by_source"}` to `eval_step_<step>.json`.
- **CLI:** `python -m minissp.eval <Config flags> [--step 0] [--runs-root runs] [--index-dir DIR] [--eval-file ...]`.

---

## 11. Notebooks & Packaging

- **`colab/run.ipynb`:** 3 cells (`bootstrap` with placeholder `REPO = "YOUR_GIT_REMOTE_URL"` and `--no-index` wheel cache, `--smoke`, `train --max-steps 50`).
- **`kaggle/minissp_kaggle.ipynb` (`origin/kaggle-notebook`):** self-contained T4×2 pipeline — checks pushed fixes via `assert`, auto-restores inputs from `/kaggle/input`, downloads & scopes wiki-18 (`ANSWER_SAMPLE=6000`), builds index, runs smoke test with `SMOKE_MIN_FORMAT_VALID=0.2` gate, runs step-0 eval, trains in `EVAL_EVERY=10` chunks up to `TIME_BUDGET_HOURS=11.0`, generates 6-panel plot, runs README success checks, writes `results/summary.json`, `metrics.csv`, `training_curves.png`.
- **`pyproject.toml`:** `requires-python = ">=3.10"`, `dependencies = []`, ruff excludes `[".venv", "venv", "__pycache__"]`. No `[tool.pytest.ini_options]`.
- **`requirements.txt`:** `peft>=0.13`, `bitsandbytes>=0.44`, `faiss-cpu>=1.9`, `sentence-transformers>=3.3` (+ `pyahocorasick>=2.0` on `kaggle-notebook`). Implicitly relies on pre-installed `torch`, `transformers`, `huggingface_hub`, `numpy`, `matplotlib`, `pandas`.
- **`requirements-dev.txt`:** `pytest>=8`, `ruff>=0.7.4`, `pre-commit>=4`.
- **`.pre-commit-config.yaml`:** `ruff v0.7.4` with `--fix`.

---

## 12. Test Suite Inventory

| File | `def test_` (`main`) | Collected Cases (`main`) | External Deps Required |
|---|---:|---:|---|
| `tests/test_core.py` | 33 | 45 | None (pure CPU/stdlib) |
| `tests/test_pipeline.py` | 17 | 27 | 4 tests skip without `faiss` / `sentence-transformers` / e5 weights |
| `tests/test_runtime.py` | 14 | 14 | `torch`, `peft` |
| `tests/test_train.py` | 31 | 34 | 3 tests require `peft`; rest use `ToyLM` / `CharTokenizer` |
| `tests/test_data.py` (`kaggle-notebook` only) | 8 | 9 | 2 tests skip without `pyahocorasick` |
| **Total (`main` / `kaggle-notebook`)** | **95 / 105** | **120 / 131** | — |

**Notable test coverage gaps:** No tests exist for `run_trajectories()`, `Trainer.step()`, `Trainer` resume + `optimizer.step()`, `eval.run()`, `eval.bootstrap_ci()`, `data._freeze()`, `data.build_index()`, `prompts.py` chat-template rendering, or GPU post-update generation.
