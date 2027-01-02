# 🔁 minissp

`minissp` is a single-process reimplementation of **Search Self-Play** (arXiv:2510.18821) built around **`Qwen/Qwen2.5-3B-Instruct` (4-bit QLoRA)** on free-tier **Kaggle GPU T4×2**. It ships with a lightweight **CPU-friendly Web UI** powered by **Ollama / GGUF (`Q4_K_M`)** and **free live Wikipedia search (0 VRAM)**.

---

## ⚡ Quick Start

```bash
python build.py   # checks/installs deps, picks your model, prints Kaggle train/stop guide
python run.py     # starts the Web UI at http://127.0.0.1:8080/
```

In `build.py`, pick one of three modes:
1. **Use the pretrained 3B model** (Ollama, Hugging Face GGUF, or local `.gguf`)
2. **Use a 3B model you already trained** (local `Q4_K_M` `.gguf` or Ollama name)
3. **Fresh train on Kaggle T4×2** (prints credential setup + start/stop instructions)

---

## ✨ Key Features

### 🌐 CPU-Friendly Web UI (`build.py` + `run.py`)
Runs with Python's stdlib HTTP server and a clean single-page interface — no Gradio, Flask, or GPU required. Switch between **Solver** (ask any question) and **Proposer** (enter a target answer to generate a multi-hop question), with collapsible cards for every `<think>`, `<search>`, `<information>`, and `<answer>` / `<question>` turn.

### 🔍 Free Live Wikipedia Search (0 VRAM)
Queries English Wikipedia's public MediaWiki API with an in-memory LRU cache and tag sanitization. Works out of the box with no API key, no GPU memory, and no 500 MB local FAISS index download.

### 🧠 Hardened Self-Play Pipeline
Pairs a worked-demo multi-hop proposer prompt with strict rule filtering (answer-leak, yes/no, dangling-pronoun, self-containment, and empty/duplicate-search checks), hallucinated-`<information>` blocking, calibrated RAG verification, and a contrast-tuned shaped reward ladder that peaks at `solver_acc = 0.50`.

### 💾 Free-Tier Kaggle T4×2 Training
Trains `Qwen/Qwen2.5-3B-Instruct` in 4-bit NF4 QLoRA alongside a frozen 4-bit 3B judge using chunked cross-entropy log-probs (`MICRO_BATCH = 1`, zero OOMs), strict `model.eval()` generation alignment, and atomic SHA256-verified checkpoints that resume cleanly across sessions.

---

## 🛠 Tech Stack

- **Models & RL:** `Qwen/Qwen2.5-3B-Instruct` (4-bit NF4 QLoRA policy & frozen 4-bit judge), PyTorch, `peft`, `bitsandbytes`, GRPO + REINFORCE
- **Web UI & Search:** Python stdlib (`http.server`, `urllib.request`), **Ollama** or **`llama-cpp-python`** (`Q4_K_M` GGUF, CPU-only), **Live Wikipedia API**
- **Training Retrieval & Data:** `intfloat/e5-base-v2`, FAISS, `pyahocorasick`, `PeterJinGo/wiki-18-corpus`

---

## 📸 Results & Training Curves

Evaluated on 300 held-out questions (150 NQ + 150 HotpotQA), greedy decode, 4-bit `Qwen2.5-3B-Instruct` judge.

### `v6` — `Qwen2.5-3B-Instruct` 4-bit QLoRA (`50/50` steps, `6.12 h`, `0` OOMs)

![3B QLoRA Training Curves](screenshots/training_curves_v6_3b.png)

| Step | Overall Acc (`95% CI`) | Format Valid | NQ / HotpotQA | Avg Turns |
| ---: | :---: | :---: | :---: | :---: |
| 0 | `0.380` `[0.323, 0.433]` | `0.833` | `0.407` / `0.353` | `2.03` |
| 25 | `0.367` `[0.310, 0.423]` | **`0.997`** | `0.407` / `0.327` | `1.03` |
| 50 | **`0.403`** `[0.350, 0.457]` | **`0.997`** | **`0.447` / `0.360`** | `1.08` |

`35` fresh RAG-verified questions across `30/50` steps (`RAG | rule = 46.1%`), `0` yes/no leaks, mean proposer reward `0.086` (`0.057 → 0.100`), `5/6` automated checks passed. *(Tip: keep `--double-check-rag --noise-docs 2` enabled on future 3B runs to preserve deeper multi-hop search turns.)*

### Earlier `v5` Report — `Qwen2.5-1.5B-Instruct` (Historical Baseline)

![v5 Historical Report (1.5B fp16 LoRA)](screenshots/training_curves_v5_1.5b.png)

`50/50` steps in `3.71 h`, `6/6` checks passed, held-out accuracy **`0.223 → 0.430` (`+20.7 pp`, McNemar `p = 3.26 × 10⁻¹¹`)**, format validity **`1.000` (`300/300`)**, NQ `0.480` / HotpotQA `0.380`, `5` fresh RAG-verified questions.

---

## ⚖️ Research Paper vs. Our Model

> **Hardware Constraint Context:** Designed to run within free-tier compute (**Kaggle GPU `T4 × 2`** for training, **CPU-only** for Web UI inference). Only training trends are directly comparable to the paper, not absolute accuracy.

| Dimension | Original Paper (Lu et al., ICLR 2026) | Our Model (`minissp` `v1.0` / `v6`) |
| --- | --- | --- |
| **Policy Model** | `7B–32B` parameter models | `Qwen2.5-3B-Instruct`, 4-bit NF4 QLoRA (`r=16`, `α=32`) |
| **Judge Model** | `32B` parameter evaluator model | `Qwen2.5-3B-Instruct`, frozen 4-bit NF4 |
| **Retrieval Corpus** | Full `21M`-passage corpus | `125,164`-passage scoped `wiki-18` (training) · Live Wikipedia API, `0 VRAM` (Web UI) |
| **Batch Size / Step** | `256` trajectories per update | `batch_answers = 8`, `n_solver = 4` (`8` proposer + `32` solver rollouts) |
| **Search Depth** | `10` search turns per trajectory | `3` search turns per trajectory |
| **Hardware Scale** | Multi-GPU distributed compute cluster | Free-tier Kaggle GPU `T4 × 2` (training) · CPU-only `Q4_K_M` GGUF (inference) |

*Despite a `~2.3×–10.7×` parameter reduction (`~20×` in the earlier `v5` `1.5B` baseline) and `~168×` corpus compression (`21M → 125,164`), the closed-loop self-play RL dynamics transfer cleanly (`v5`: `22.3% → 43.0%`, `p = 3.26 × 10⁻¹¹`; `v6`: `7×` more fresh RAG-verified proposer questions `5 → 35`).*

---

## 🏋️ Train Your Own (Free Kaggle T4×2)

1. Create a free API token at `https://www.kaggle.com/settings` → **API** → **Create New Token** (save to `~/.kaggle/access_token` or `~/.kaggle/kaggle.json`) and verify your phone number so **Internet** can be enabled.
2. Upload [kaggle/minissp_kaggle.ipynb](kaggle/minissp_kaggle.ipynb), set `MODE = "prep"`, **Accelerator: None**, **Internet: On** (**0 GPU hrs**), and click **Save Version → Save & Run All**.
3. Attach that output via **Add Input → Your Work**, switch to `MODE = "train"` and **Accelerator: GPU T4 x2**, then click **Save Version → Save & Run All**.
4. **To stop anytime:** Kaggle → **Active Events** (bottom-left) → **`...`** → **Cancel / Stop Session**. Completed step checkpoints remain saved in Output.

*(For advanced CLI flags, run `python -m minissp.train --help`. Technical details and audit notes live in [docs/](docs/).)*

---

## Credits

- Based on **Search Self-Play** (Lu et al., arXiv:2510.18821 / ICLR 2026).
- Maintained in this fork at [Tanmay-Patel-ap/minissp](https://github.com/Tanmay-Patel-ap/minissp.git).
