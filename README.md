# 🔁 minissp

`minissp` is a standalone, single-process reimplementation of **Search Self-Play** (SSP, arXiv:2510.18821) engineered to run end-to-end on free-tier **Kaggle GPU T4×2**, with a zero-dependency **Ollama backend** for fast local prompt, rule-filter, and verifier iteration on small GPUs (e.g., 4 GB RTX 3050).

Instead of relying on static human-written QA pairs, a single LoRA policy (`Qwen/Qwen2.5-1.5B-Instruct`) alternates between **Proposer** (searches Wikipedia and writes multi-hop questions from a target answer) and **Solver** (searches and answers them), verified by a frozen 4-bit judge (`Qwen/Qwen2.5-3B-Instruct`).

---

## ⚡ Quick Start

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   pip install -e .
   ```
2. **Test the proposer & verifier locally via Ollama** (no 13 GB wiki-18 download needed):
   ```bash
   python scripts/local_ollama_bench.py --model qwen2.5:3b-instruct --n 6 --noise-docs 2
   ```
3. **Train end-to-end on Kaggle T4×2:** upload [kaggle/minissp_kaggle.ipynb](kaggle/minissp_kaggle.ipynb), run once with `MODE = "prep"` (**Accelerator: None**, 0 GPU hours), attach its output, then run with `MODE = "train"` (**Accelerator: GPU T4 x2**).

---

## ✨ Key Features

### 🧠 Multi-Hop Proposer (`v2`) & Hardened Rule Filter
Includes a worked multi-turn demo (bridge-entity construction + role-accuracy & ambiguity self-check), word-boundary and partial-token answer-leak checks, self-containment checks, dangling-pronoun rejection, empty/duplicate-search blocking, and `answer_in_docs` grounding verification.

### ✅ Calibrated RAG Verification Gate
Fixes the silent `parse_answer()` drop bug (`allow_plain=True` for untagged `Qwen2.5-3B` outputs), focuses evidence to top answer-bearing + bridge passages with truncation and tag sanitization, samples distractors corpus-wide instead of batch-only, and supports optional 2-pass shuffled-order `double_check` to catch factual/role hallucinations.

### 📈 Dual RL Optimization (GRPO + Shaped REINFORCE)
Combines solver GRPO (`n_solver=4`) with a non-negative `shaped` proposer reward ladder (`0.00` format/search fail → `0.05` rule fail → `0.15` RAG fail → `0.35` trivial/parametric leak → `0.40` unsolvable → `0.55–1.00` frontier peak at `acc=0.5`), full-batch baseline (fixing zero gradient on isolated successes), balanced per-role sequence-mean losses, and Schulman `k3` KL regularization against `disable_adapter()`.

### 🔌 Local Ollama Backend
Stdlib-only `OllamaClient` / `OllamaJudge` (`minissp/ollama_backend.py`) lets you iterate on proposer prompts, verifier rules, and eval prompts locally with zero ML library overhead before spending cloud GPU quota.

### 🛡️ Fault-Tolerant Checkpoints & Resume
Atomic tmp-stage + `os.fsync` + SHA256 manifest-verified checkpoints saved **only** on real optimizer updates (`attempt_idx` separated from `step_idx`), provenance verification on resume (`config_hash`, `index_sha`, `judge_name`), and automatic replay-buffer reset ordering.

### 📊 Statistical Evaluation Suite
Greedy solver evaluation with symmetric percentile bootstrap 95% CIs, per-source `format_valid_rate` / `avg_turns` / `acc_if_format_valid` breakdowns, saved per-question predictions, and exact two-sided McNemar's test (`--compare`).

---

## Technology Stack

### Models & RL
* **Policy:** `Qwen/Qwen2.5-1.5B-Instruct` (fp16, LoRA `r=16, α=32`, `peft`)
* **Judge / Verifier:** `Qwen/Qwen2.5-3B-Instruct` (4-bit NF4 via `bitsandbytes`, optional `--judge-device cuda:1`)
* **Optimization:** PyTorch `AdamW`, GRPO + REINFORCE, `k3` KL penalty (`β=0.01`)

### Retrieval & Data Pipeline
* `intfloat/e5-base-v2` (`sentence-transformers`) + FAISS `IndexFlatIP` with LRU query cache
* `pyahocorasick` linear-time corpus scoper with per-entity reservoir sampling
* Streaming `.jsonl` / `.jsonl.gz` / `.tar.gz` reader for `PeterJinGo/wiki-18-corpus`

### Local Testing & Compute
* Stdlib-only Ollama REST client (`urllib.request`) for 4 GB local GPUs
* Kaggle T4×2 notebook with CPU-only `MODE="prep"` (0 GPU hrs) and resumable `10.5 h` training chunks
* `pytest` test suite + `ruff` config in `pyproject.toml`

---

## 📊 Verified Results

### Local Ollama A/B Benchmark (`qwen2.5:3b-instruct`, `n=6`, `noise_docs=2`)

| Metric | Before `allow_plain=True` | `v1` (legacy, single-check) | `v2` (worked demo, 2-pass `double_check`) |
|---|---:|---:|---:|
| RAG probe (`preseed_tag=True` / `False`) | `0.000` / `0.000` | `0.833` / `0.833` | **`0.833` / `0.833`** |
| `format_valid_rate` | `0.667` (`v1`) / `1.000` (`v2`) | `0.833` | **`1.000`** |
| `hard_rule_pass_rate` | `0.667` (`v1`) / `1.000` (`v2`) | `0.500` | **`1.000`** |
| `rag_verified_rate` | `0.000` | `0.500` | **`0.500`** |

All 3 accepted `v2` questions passed with `search_ok=True` and `no_search_leak=False`; both factual/role errors were caught and rejected by `double_check`.

### Earlier Pre-Fix Run (Baseline Reference)
Reported in the project deck on 300 held-out questions (150 NQ + 150 HotpotQA, greedy decode, Qwen2.5-3B judge): overall accuracy `16.3% → 21.3%` (`+5.0 pts`) and well-formed answer rate `52% → 69%`, though the old funnel stalled at `1 / 1,192` verified proposals (root causes documented in [docs/03-bugs-and-loopholes.md](docs/03-bugs-and-loopholes.md) and [docs/04-question-maker-analysis.md](docs/04-question-maker-analysis.md)).

---

## Usage

### Prerequisites
* Python `3.10+`
* All runtime & dev dependencies live in [requirements.txt](requirements.txt)
* Optional: [Ollama](https://ollama.com) with `qwen2.5:3b-instruct` for local prompt/verifier checks
* For full RL training: Kaggle **GPU T4×2** (free tier) or any ≥16 GB CUDA GPU

### Build Data & Index (One-Time)

```bash
python -m minissp.data download --skip-wiki
python -m minissp.data scope --wiki ~/wiki-18.jsonl.gz --answer-sample 6000 --eval-sources nq,hotpotqa
python -m minissp.data freeze
python -m minissp.data build-index --out index/ --device cuda --batch-size 256
```

*(Note: raw `wiki-18.jsonl.gz` is ~13 GB compressed and can be deleted immediately after `scope`. The resulting scoped corpus + FAISS index is ~500 MB.)*

### Smoke Test, Training & Evaluation

```bash
python -m minissp.rollout --smoke --n 8 --index-dir index/
python -m minissp.eval --run-id t4-001 --step 0 --index-dir index/

python -m minissp.train --run-id t4-001 --max-steps 50 \
  --proposer-reward shaped --proposer-prompt-version v2 \
  --noise-docs 2 --double-check-rag --filter-parametric-leaks \
  --index-dir index/ --runs-root runs/

python -m minissp.eval --compare runs/t4-001/eval_step_0.json runs/t4-001/eval_step_50.json
```

### Free-Tier Kaggle Workflow

1. Run [kaggle/minissp_kaggle.ipynb](kaggle/minissp_kaggle.ipynb) with `MODE = "prep"`, **Accelerator: None**, **Internet: On** (**0 GPU hours**).
2. Attach that output via **Add Input → Your Work**, switch to `MODE = "train"` and **Accelerator: GPU T4 x2**, then **Save Version → Save & Run All (Commit)**.
3. If the session hits `TIME_BUDGET_HOURS = 10.5`, attach the training output and commit again — it automatically resumes from `runs/<RUN_ID>/latest`.

---

## Key CLI Flags

| Flag | Default | Description |
|---|---|---|
| `--run-id` | *(required)* | Experiment identifier (`runs/<run-id>/`) |
| `--judge-device` | `""` | Separate GPU for 4-bit judge (e.g. `cuda:1` on T4×2) |
| `--judge-backend` | `"hf"` | `"hf"` (4-bit transformers) or `"ollama"` (local REST) |
| `--proposer-prompt-version` | `"v2"` | `"v2"` (worked demo + bridge) or `"v1"` (legacy) |
| `--proposer-reward` | `"intermediate_difficulty"` | `"1-acc"`, `"intermediate_difficulty"`, or `"shaped"` |
| `--proposer-loss-weight` | `1.0` | Weight on proposer loss relative to solver GRPO loss |
| `--noise-docs` | `2` | Random corpus-wide distractors added during `rag_verify` |
| `--max-rag-docs` | `5` | Max focused proposer docs before adding distractors |
| `--double-check-rag` | `False` | Require 2 shuffled-order RAG solves to agree |
| `--filter-parametric-leaks` | `False` | Downweight questions solvable without searching |
| `--enforce-exact-turns` | `False` | Require `len(searches) == row["n"]` |
| `--rollout-batch-size` | `8` | Chunk size inside `run_trajectories` (avoids T4 prefill OOM) |
| `--max-doc-words` | `150` | Per-passage truncation inside `<information>` and RAG prompts |

*(Run `python -m minissp.train --help` for the full list generated automatically from `Config`.)*

---

## Project Structure

```text
minissp/                  Core package (config, prompts, data, retrieval, judge,
                          ollama_backend, rollout, train, runtime, eval)
kaggle/                   End-to-end Kaggle T4×2 notebook (prep / train / all)
scripts/                  local_ollama_bench.py (zero-download A/B tester)
docs/                     Architecture, module reference, audit, fixes & roadmap
requirements.txt          Merged runtime & dev dependencies
pyproject.toml            Packaging, ruff & pytest config
```

---

## 🔮 Future Enhancements

* Cold-start LoRA SFT warm-up (200–500 disjoint multi-hop traces) before SSP RL
* Scaling policy/judge to `Qwen2.5-3B` / `7B` when >16 GB VRAM is available
* Replacing HF re-prefill rollouts with `vLLM` / `sglang` for larger batch sizes
* Expanding held-out evaluation from 300 to 1,000+ NQ/HotpotQA questions

---

## Credits & Attribution

* Based on **Search Self-Play** (Lu et al., arXiv:2510.18821 / ICLR 2026) and the original `minissp` repository at https://github.com/pranathitaddi/minissp.git (IIT Kharagpur CS60021 team project).
* Audit fixes, `v2` proposer pipeline, `allow_plain` RAG fix, local Ollama backend, and free-tier Kaggle optimizations maintained in this fork at https://github.com/Tanmay-Patel-ap/minissp.git.
