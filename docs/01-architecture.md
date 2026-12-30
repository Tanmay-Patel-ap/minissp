# 01 — System Architecture & Empirical Context

## 1. High-Level Purpose

`minissp` is a single-process, single-GPU (Colab T4 / Kaggle T4×2) reimplementation of **Search Self-Play (SSP, arXiv:2510.18821)**. Instead of training a search agent on static human-written QA pairs, a single LLM policy (`Qwen/Qwen2.5-1.5B-Instruct` with LoRA) plays two roles in a closed loop:

1. **Proposer:** Given a ground-truth answer and target hop count `n ∈ {1, 2, 3}`, searches a scoped Wikipedia corpus and synthesizes a self-contained multi-hop question whose answer is that target.
2. **Solver:** Given only the synthesized question, performs multi-turn search over the same corpus and emits a short `<answer>...</answer>`.

A frozen **judge** (`Qwen/Qwen2.5-3B-Instruct`, 4-bit NF4) performs two checks:
- **RAG Verification:** Answers each rule-passing proposed question from the proposer's retrieved docs plus `noise_docs=4` distractor docs (no search tool). Only questions whose intended answer is recovered enter training.
- **Equivalence Grading:** Scores solver predictions against ground-truth answers with a strict single-word `Correct`/`Wrong` verdict.

---

## 2. Closed-Loop Self-Play Pipeline

```mermaid
flowchart TD
    A["answers_toy.jsonl (target answer, n, examples)"] --> B["Proposer Rollout (Qwen2.5-1.5B + LoRA, max 3 turns)"]
    B <--> R["Dense Retriever (e5-base-v2 + FAISS IndexFlatIP, top-3)"]
    B --> C["Rule Filter (format, search, length, leak)"]
    C -- "Fail (reward dropped)" --> X["Discarded (no RL gradient today)"]
    C -- "Pass" --> D["RAG Verification (proposer_docs + 4 batch-pool distractors)"]
    D --> J1["Judge / Policy one-shot RAG Solve + Equivalence Check"]
    J1 -- "Fail" --> X
    J1 -- "Pass" --> E["Fresh Verified Items"]
    RB["Replay Buffer (reset every 10 steps)"] --> F["Batch Fill (size B=8: fresh -> replay -> dummy)"]
    E --> F
    E --> RB
    F --> G["Solver Rollouts (B x 4 = 32 trajectories, max 3 turns)"]
    G <--> R
    G --> J2["Judge Equivalence Grading -> Solver Rewards {0, 1}"]
    J2 --> H["GRPO Advantages (group=4; dummy zeroed)"]
    J2 --> I["Proposer Rewards (1-acc or intermediate_difficulty) + Mean Baseline"]
    H --> K["Combined Update: LoRA PG + k3 KL (beta=0.01)"]
    I --> K
    K --> CK["Checkpoint + Manifest + Metrics + Samples"]
    CK --> B
```

### Runtime Execution Sequence (Single Step)

```mermaid
sequenceDiagram
    participant T as Trainer.step()
    participant P as Policy (1.5B LoRA)
    participant Ret as Retriever (CPU e5+FAISS)
    participant J as Judge (3B 4-bit)
    participant Opt as AdamW + GradScaler

    T->>T: Sample B=8 answers via seeded RNG
    loop up to max_turns_proposer + 1
        T->>P: Batched generate (stop: </search>, </question>)
        T->>Ret: Search pending <search> queries (top-3)
        Ret-->>T: Append <information>...</information>
    end
    T->>T: rule_filter(traj, answer) for each proposal
    loop each rule-passing proposal (sequential today)
        T->>J: rag_solve(question, proposer_docs + 4 noise)
        T->>J: is_correct(question, [answer], prediction)
    end
    T->>T: Fill batch B=8 (fresh -> replay -> dummy)
    loop up to max_turns_solver + 1
        T->>P: Batched generate for B*n_solver=32 prompts
        T->>Ret: Search pending <search> queries (top-3)
        Ret-->>T: Append <information>...</information>
    end
    T->>J: Batched is_correct() on format-valid solver answers
    T->>Opt: Micro-batched (size 2) PG + k3 KL vs disable_adapter()
    T->>T: Push fresh to replay; maybe_clear(step, 10)
    T->>T: Write samples JSONL, checkpoint + manifest, metrics row
```

---

## 3. Repository Layout

```text
minissp/
  __init__.py               empty package marker
  config.py                 Config dataclass (T4 defaults) + CLI override generator
  prompts.py                TAGS, TERMINAL_TAG_BY_ROLE, 4 prompt templates
  data.py                   normalize, readers, wiki-18 stream, scoping, FAISS build
  retrieval.py              lazy e5-base-v2 + FAISS IndexFlatIP + format_information
  judge.py                  lazy 4-bit Qwen2.5-3B Judge + verdict/answer parsers
  rollout.py                strict tag parser, multi-turn loop, rule_filter, rag_verify, --smoke
  train.py                  rewards, GRPO/REINFORCE advantages, loss mask, replay, Trainer, CLI
  runtime.py                MetricsWriter (25 cols), atomic writes, checkpoints + SHA256 manifest
  eval.py                   greedy eval proxy, bootstrap 95% CI, eval_step_<N>.json
colab/
  run.ipynb                 3-cell Colab bootstrap, smoke test, train loop
kaggle/                     (exists ONLY on origin/kaggle-notebook)
  minissp_kaggle.ipynb      end-to-end Kaggle T4x2 pipeline with data prep, chunked train, plots
tests/
  conftest.py               macOS OpenMP workaround (OMP_NUM_THREADS=1, KMP_DUPLICATE_LIB_OK=TRUE)
  test_core.py              config, parser table, rule_filter, rag_verify, prompts, CLI overrides
  test_data.py              (exists ONLY on origin/kaggle-notebook) wiki tar/unquote/Aho-Corasick
  test_pipeline.py          import hygiene, format_information, real FAISS test, stubbed Judge tests
  test_runtime.py           MetricsWriter, latest/pruning, LoRA checkpoint round-trip, manifest
  test_train.py             GRPO/baseline advantages, rewards, loss mask, zero-grad, replay, update
pyproject.toml              setuptools config + ruff exclude list
requirements.txt            runtime extras (peft, bitsandbytes, faiss-cpu, sentence-transformers; +pyahocorasick on kaggle-notebook)
requirements-dev.txt        pytest, ruff, pre-commit
Search Self-Play (SSP).pdf  11-slide CS60021 course presentation deck
```

---

## 4. Scale Comparison: Original Paper vs. `minissp`

| Dimension | Original Paper (Lu et al., ICLR 2026 / arXiv:2510.18821) | `minissp` (`Config` defaults) | Practical Consequence |
|---|---|---|---|
| Policy Model | Qwen2.5-7B (up to 32B), full fine-tune | `Qwen/Qwen2.5-1.5B-Instruct`, fp16, LoRA `r=16, α=32` | ~5×–20× smaller policy; much weaker tag compliance and zero-shot question writing. |
| Judge / Verifier | Qwen2.5-32B | `Qwen/Qwen2.5-3B-Instruct`, 4-bit NF4 | ~10× smaller + quantized; struggles with long-context (13-doc) RAG verification and subtle aliases. |
| Retriever / Corpus | HTTP server, FAISS-GPU, full wiki-18 (21M passages) | In-process CPU FAISS `IndexFlatIP`, scoped wiki-18 (116,688 passages per slide deck) | ~180× smaller corpus; easier retrieval; absolute accuracy is **not** comparable to paper. |
| Rollout Engine | `sglang` async multi-turn + veRL/Ray/FSDP | HF `model.generate` with `stop_strings`, full re-prefill each turn | Simple single-process design, but slower and sensitive to padding/KV-cache/token-cap edge cases. |
| Batch Size & Group | `B=256`, `n=5` | `batch_answers=8`, `n_solver=4` | Very noisy gradients; high risk of zero-variance groups or 0–1 verified questions per step. |
| Search Depth / Context | 10 turns, 8k tokens | `max_turns=3`, `max_total_tokens=2048`, `max_new_tokens_per_turn=256` | Multi-hop `n=3` proposals routinely exceed 2,048 tokens once 9 passages are injected. |
| Training Hardware | Multi-GPU cluster | Single Colab T4 (16 GB) or Kaggle T4×2 | On `kaggle-notebook`, policy sits on `cuda:0` and judge on `cuda:1` via `--judge-device`. |

---

## 5. Branch Comparison: `main` vs. `origin/kaggle-notebook`

`origin/kaggle-notebook` (`6b39afe`, 2026-11-11) is **2 commits ahead** of `main` (`2c85699`, 2026-09-17) and contains critical fixes discovered during the first real end-to-end run:

| Commit | File(s) | What Changed |
|---|---|---|
| `a75383a` | `minissp/config.py`, `eval.py`, `rollout.py`, `train.py` | Added `judge_device` (`--judge-device`) for 2-GPU hosts (e.g., Kaggle T4×2). |
| `a75383a` | `minissp/data.py`, `requirements.txt`, `tests/test_data.py` | Stripped `searchR1_` prefix in `read_test()`; unquoted Search-R1 titles; added `pyahocorasick` Aho-Corasick matcher; fixed shared-passage coverage counting; added `--answer-sample` and `--eval-sources`. |
| `a75383a` | `minissp/train.py`, `tests/test_train.py` | Fixed **cross-step `proposer_idx` leak** in `ReplayBuffer.push` (`replace(item, proposer_idx=None)`). |
| `a75383a` | `minissp/train.py`, `tests/test_train.py` | Wrapped `_compute_update` in `model.train()` (restoring prior mode) so gradient checkpointing actually activates. |
| `a75383a` | `kaggle/minissp_kaggle.ipynb`, `README.md` | Added full end-to-end Kaggle notebook (data prep, smoke test, step-0 eval, 10-step chunked training, plots, success checks). |
| `6b39afe` | `minissp/data.py`, `tests/test_data.py` | Added `_iter_text_lines()` to stream gzipped tar archives (`PeterJinGo/wiki-18-corpus`'s `wiki-18.jsonl.gz` is actually a `.tar.gz`), plus `max_bad_lines=1000` JSON error tolerance. |

**Important:** None of these fixes are on `main` yet, and many deeper bugs (documented in [03-bugs-and-loopholes.md](03-bugs-and-loopholes.md)) remain open on **both** branches.

---

## 6. Discrepancies Between `README.md`, Slide Deck, and Code

| Claim | Source | Reality in Repository |
|---|---|---|
| `data/answers_toy.jsonl, eval_toy.jsonl, manifest.json, corpus_ids.json # frozen, committed` | `README.md` line 45 | No `data/` directory is committed on either `main` or `origin/kaggle-notebook`. |
| `pytest -q` runs cleanly after setup | `README.md` line 66 | Fails without `pip install -e .` because `pyproject.toml` lacks `pythonpath = ["."]`. |
| `131 Unit Tests Passing` | Slide deck pp. 2, 4, 6, 9 | True only on `origin/kaggle-notebook` with all optional deps (`peft`, `faiss-cpu`, `sentence-transformers`, `pyahocorasick`). On `main`, there are 120 collected cases. |
| `Zero reward (not negative) for invalid questions` | Slide deck p. 6 | Invalid questions are **dropped** from `prop_indices` (`train.py:555-561`), receiving no gradient at all—not `r = 0.0` inside the batch-mean baseline. |
| `Scoped Corpus: 116,688 wiki-18 passages (Aho-Corasick)` | Slide deck p. 4 | Aho-Corasick only exists on `origin/kaggle-notebook`; `main` still uses quadratic regex scanning. |
| `50 contiguous steps` / `no duplicated step` | `README.md` line 114 | `Trainer.step()` writes duplicate `step` rows and overwrites checkpoints on skipped updates (`train.py:581-592`). |
| Slide 7/8 plots & numbers (`16.3% → 21.3%`, `1,192 → 1`) | Slide deck pp. 7–8 | Slide 7/8 have `[ Insert image ]` placeholders in the exported PDF, and no `runs/` metrics or eval JSON files are committed in git. |

---

## 7. Summary of Reported Run Results (from Presentation Deck)

From [Search Self-Play (SSP).pdf](../Search%20Self-Play%20(SSP).pdf), pp. 7–8 (300 held-out questions: 150 NQ + 150 HotpotQA, greedy decoding, Qwen2.5-3B judge):

| Metric | Step 0 | After 1 Real Update | Change |
|---|---:|---:|---:|
| Overall accuracy | 16.3% | 21.3% | +5.0 pts |
| Natural Questions (150) | 14.0% | 20.7% | +6.7 pts |
| HotpotQA (150) | 18.7% | 22.0% | +3.3 pts |
| Well-formed answer rate | 52% | 69% | +17.0 pts |

**Proposer-Verifier Funnel (149 step attempts × 8 = 1,192 proposals):**
- **Total proposals:** `1,192`
- **Passed rule filter:** `~13%` (~`155` proposals)
- **Passed RAG verification:** `1` (`0.08%` of proposals; `~0.6%` of rule-passing proposals)
- **Real gradient updates:** `1` (out of 149 step attempts!)

> **Interpretation caveat:** On 300 questions, a single binomial proportion has a 95% CI half-width of roughly `±4.5–5.0 pts`. Because `eval.py` does not save per-question verdicts or run a paired test (McNemar's test), and because well-formed rate rose +17.0 pts simultaneously, it is impossible from aggregate numbers alone to separate genuine search-skill improvement from format-adherence gains or sampling noise.

### Team Ownership (Slide 6 & 11)
- **Keshav Raj:** Proposer prompt & REINFORCE reward (`prompts.py`, `rollout.py` rule filter, `train.py` proposer reward)
- **Pranathi Taddi:** Noise-injected RAG verification & recovery gate (`rollout.py`, `judge.py`)
- **Aditya Kr. Patel:** Retriever, multi-turn search loop, Aho-Corasick & wiki-18 data pipeline (`data.py`, `retrieval.py`, `rollout.py`)
- **Sake Jaswanth:** Solver prompt, GRPO, KL penalty, LLM judge, evaluation & bootstrap CI (`prompts.py`, `train.py`, `judge.py`, `eval.py`)
- **Mentor:** Dr. Ritesh Sarkhel, CSE, IIT Kharagpur (CS60021, Spring 2026)
