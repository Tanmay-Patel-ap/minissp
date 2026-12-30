# 06 — Recommendations, Ablation Plan & Paper Reference Guide

---

## 1. Prioritized Roadmap

### Phase P0 — Unblock & Trust the Pipeline (1–2 hours)
Do these before spending any more GPU hours:
1. Merge `origin/kaggle-notebook` into `main` (resolves B-01, B-02, B-08) and set `git config --global http.sslbackend schannel` on Windows.
2. Fix resume order in `train.py` / `eval.py`: load adapter via `PeftModel.from_pretrained()` **before** creating `AdamW` (B-03).
3. Separate `attempt_idx` from `opt_step`; checkpoint **only** on real updates; don't abort on 3 empty-signal attempts (B-04, B-05).
4. Fix `rag_solver_prompt` (`<answer>` out of user turn) and batch `rag_verify` (B-07, B-25).
5. Skip dummy rows during solver rollouts and exclude them from `solver_acc` (B-15).
6. Fix `replay.maybe_clear()` to run **before** `replay.extend(fresh)` (B-16).
7. Add `[tool.pytest.ini_options] pythonpath = ["."]` in `pyproject.toml` and write a minimal GPU regression test: `run_trajectories → compute_update → run_trajectories` to nail the post-update generation bug (B-18).

### Phase P1 — Fix the Weak Question Maker / Proposer (half day)
1. Rewrite `proposer_prompt` with **one complete worked multi-hop trajectory** (bridge entity + ambiguity self-check) and trim bloated examples (see Doc 04 §4).
2. Truncate retrieved passages to ~140–150 words, sanitize accidental XML tags, raise `max_new_tokens_per_turn=384` and `max_total_tokens=3072`, add chunked `rollout_batch_size=8`, and add a forced wrap-up turn when search budget hits 0 (B-09, B-18, B-26).
3. Upgrade `rule_filter` with word-boundary + partial-token leak checks, `answer_in_docs`, empty/duplicate search checks, self-containment, trailing `?`, dangling pronouns, and full **per-reason logging** (B-10, B-11, B-19).
4. Calibrate `rag_verify`: focus evidence to top 3–5 docs (instead of 13 raw passages), draw noise docs from the **full FAISS corpus** instead of only batchmates, and sweep `noise_docs ∈ {0, 1, 2, 4}` (B-12).
5. Fix proposer RL math: include all `B` proposals with the non-negative shaped ladder (`0.00 / 0.05 / 0.15 / 0.35 / 0.40 / peak 1.00`), switch default reward to `"intermediate_difficulty"`, and balance proposer vs. solver loss weights (B-06, B-13, B-14, B-17).
6. Run `python -m minissp.rollout --smoke --n 32` and **manually read 20+ proposer outputs** before starting a training run! Do not launch RL until:
   - `format_valid_rate` (proposer) ≥ `70%`
   - `rule_pass_rate` ≥ `40%`
   - `rag_verified_rate` ≥ `15%`

### Phase P2 — Statistical Rigor & Data Quality (half day)
1. Save per-question eval predictions + `acc_if_format_valid` + per-source `format_valid_rate`/`avg_turns` + exact McNemar's test in `eval.py` (B-20).
2. Add resume provenance enforcement (`config_hash`, `index_sha` covering both `corpus.faiss` and `docs.jsonl`, `judge_name`) and durable tmp+rename checkpoints with `fsync` (B-22, B-23, B-24).
3. Switch `scope_corpus()` `per_entity_cap` to per-entity reservoir sampling, dedup `answers_toy`, and filter generic/non-entity target answers (B-21).
4. Add query-embedding LRU cache in `Retriever` to cut CPU search overhead.
5. Expand `METRICS_COLUMNS` with diagnostic breakdowns (see §3 below).

### Phase P3 — Research-Grade Upgrades (if GPU budget allows)
1. **Cold-start SFT warm-up** (200–500 disjoint multi-hop trajectories) to compare zero-shot RL vs. SFT+RL proposer quality cleanly.
2. **No-search parametric filter:** reject or downweight proposed questions that the policy already answers without searching (eliminates trivial 1-hop clues and boosts true multi-hop search pressure).
3. **2-sample shuffled-order RAG ambiguity check:** run `rag_solve` twice with different doc permutations / temperatures; keep only when answers agree with `target` (eliminates order-sensitive lucky guesses and ambiguous questions).
4. **Upgrade proposer/judge scale (if using T4×2 or A100):** try `Qwen2.5-3B-Instruct` as policy or `Qwen2.5-7B-Instruct` (4-bit) as judge/verifier (the jump from 1.5B → 3B and 3B → 7B dramatically reduces format failures and verifier false negatives).
5. **Fast rollout engine:** swap HF `generate` re-prefill loop for `vLLM` / `sglang` when scaling past `B=8` or `max_turns=3`.
6. **Exact `eval` robustness:** run the full NQ/HotpotQA dev slice (e.g., 1,000+ questions) once per milestone to tighten 95% CI from `±5 pts` to `±2.5 pts`.

---

## 2. Recommended Ablation Matrix (Clean Diagnostics)

Run short 30–50 real-step runs with distinct `--run-id`s, changing **one variable at a time** against your fixed baseline:

| Run ID | Change vs. Baseline | Question Answered |
|---|---|---|
| `abl-00-base` | All P0 + P1 fixes, `noise_docs=2`, `intermediate_difficulty`, worked-example prompt | Healthy baseline self-play curve? |
| `abl-01-noise0` | `--noise-docs 0` | How much is `noise_docs` helping vs. choking the 3B verifier? |
| `abl-02-noise4` | `--noise-docs 4` | Does stronger distraction improve solver robustness once proposer works? |
| `abl-03-rag-policy` | `--rag-solver policy` | Does using the 1.5B policy itself beat 4-bit 3B as verifier? |
| `abl-04-1minusacc` | `--proposer-reward 1-acc` | Does `1-acc` cause ambiguous/unanswerable collapse vs. `intermediate_difficulty`? |
| `abl-05-sft-init` | Cold-start LoRA SFT (300 multi-hop traces) → SSP | How much of the bottleneck is 1.5B cold-start vs. RL dynamics? |
| `abl-06-no-search-gate` | Downweight questions answerable without search | Does filtering parametric trivia force harder multi-hop search? |

---

## 3. Recommended Diagnostic Metrics (Additions to `METRICS_COLUMNS`)

Keep existing columns and add these so stalls are immediately obvious:

- `attempt_idx` vs `opt_step` (never hide skipped attempts)
- `skip_reason` (`"none"`, `"no_signal"`, `"non_finite"`)
- `format_valid_proposer`, `format_valid_solver` (separated!)
- `solver_acc_real` (strictly excluding dummy rows!)
- `rule_fail_counts` (or individual cols: `fail_format`, `fail_no_search`, `fail_empty_search`, `fail_wrong_n`, `fail_short`, `fail_long`, `fail_no_qmark`, `fail_self_ref`, `fail_pronoun`, `fail_leak`, `fail_partial_leak`, `fail_ans_not_in_docs`)
- `rag_pass_given_rule_pass` (isolates verifier hardness from proposer format!)
- `exact_turn_match_rate`
- `parametric_leak_rate` (if no-search filter is enabled)
- `proposer_samples_used`, `solver_samples_used`
- `proposer_mean_loss`, `solver_mean_loss`
- `avg_question_words`

### Healthy Training Signals vs. Red Flags

| Signal | Healthy Target | Red Flag / Action |
|---|---|---|
| `format_valid_proposer` | `> 70%` | `< 50%`: prompt/chat-template/token-cap bug; inspect samples. |
| `rag_pass_given_rule_pass` | `25%–70%` | `< 10%`: verifier overloaded or questions ambiguous; lower `noise_docs` or shorten docs. |
| `frac_groups_nonzero_var` | `25%–60%` | `< 10%`: questions all trivial or all impossible; check `intermediate_difficulty` + leak checks. |
| `proposer_mean_reward` vs `solver_acc_real` | Oscillating / co-evolving | `proposer → 1.0` & `solver → 0.0` for 3+ steps = collapse/reward hack. |
| `eval_acc_if_format_valid` | Rising alongside `eval_acc` | Only `format_valid_rate` rising while conditional acc flat = format-only gain! |
| `dummy_filled` | `0–2` (out of 8) | `≥ 6` persistently = proposer funnel stalled; check `rule_fail_counts`. |

---

## 4. Do You Need to Provide the Original SSP Research Paper PDF?

| Purpose | Is `Search Self-Play (SSP).pdf` (your slide deck) enough? | Should you attach `arXiv:2510.18821` PDF? |
|---|---|---|
| Auditing `minissp` code for bugs, loopholes, and leaks | **Yes** — code + deck were completely sufficient. | Not required. |
| Fixing the weak question maker & `1/1,192` stall at 1.5B scale | **Yes** — root causes are in the code/prompts/verifier/reward math. | Not required (though helpful for extra prompt inspiration). |
| Confirming exact `intermediate_difficulty` formula (`# TODO [PAPER-UNCONFIRMED]`) | **No** — deck does not state the formula. | **Yes** (or the `Quark-LLM/SSP` reward file). |
| Verifying verbatim Appendix D prompts & `include_tags` loss-mask convention | **No** — deck paraphrases prompts at high level. | **Yes** (or `Quark-LLM/SSP` prompt/trainer code). |
| Checking Table 3 `noise_docs` (`0/1/4/7`) ablation & exact `rule_filter` thresholds | **No** — deck cites `0/1/4/7` without exact numbers or rule thresholds. | **Yes**. |
| Writing a paper-faithful academic divergence table for your course report | **Partial** — deck covers scale only (model/corpus/batch/turns). | **Yes**. |

**Bottom line:** Everything needed to fix the repository and make the proposer produce strong, unambiguous, multi-hop questions is already documented here. Only upload the `arXiv:2510.18821` PDF (or relevant `Quark-LLM/SSP` files) if you want exact formula-by-formula and prompt-by-prompt fidelity to the original paper.
