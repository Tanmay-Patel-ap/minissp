# minissp Documentation & Technical Audit

This `docs/` folder documents the full `minissp` codebase (`https://github.com/pranathitaddi/minissp.git`), compares the `main` branch against `origin/kaggle-notebook`, cross-checks the provided presentation deck (`Search Self-Play (SSP).pdf`), catalogs every bug and loophole found in the source code, deeply analyzes the **weak proposer / question maker**, and gives concrete fixes and a prioritized roadmap.

> **v1.0 update note:** Documents `01`–`06` below capture the historical pre-`v1.0` codebase audit prior to the 3B-only refactor and CPU Web UI (`build.py`, `run.py`, `minissp/wiki_api.py`, and `minissp/ollama_backend.py`). See the root [README.md](../README.md) for current `v1.0` usage and `v6` 3B QLoRA / `v5` 1.5B results.

> **Scope note:** All analysis in these docs reflects the repository state inspected at:
> - `main` (`2c85699`, 2026-09-17) — currently checked out working tree
> - `origin/kaggle-notebook` (`6b39afe`, 2026-11-11) — 2 commits ahead of `main` (not yet merged)
> - [Search Self-Play (SSP).pdf](../Search%20Self-Play%20(SSP).pdf) — 11-slide IIT Kharagpur CS60021 presentation deck

---

## Documentation Index

| Document | Contents |
|---|---|
| [01-architecture.md](01-architecture.md) | System overview, closed-loop self-play flowcharts, model/hardware scale vs. Lu et al. (ICLR 2026), branch diffs, repo discrepancies, and reported results. |
| [02-module-reference.md](02-module-reference.md) | Complete module-by-module reference for all 9 Python modules, both notebooks, packaging files, CLI flags, metrics schema, and test suite inventory. |
| [03-bugs-and-loopholes.md](03-bugs-and-loopholes.md) | Severity-ranked catalog of 28 concrete bugs, loopholes, reward hacks, data biases, and robustness gaps with exact line references and branch status. |
| [04-question-maker-analysis.md](04-question-maker-analysis.md) | Deep dive on the weak proposer/question maker: explains the `1,192 → ~155 → 1` funnel, analyzes **both** *unambiguous specificity* and *indirect multi-hop difficulty*, provides rewritten prompts, rule-filter overhaul, verifier calibration, and proposer RL redesign. |
| [05-fixes-and-patches.md](05-fixes-and-patches.md) | Concrete, ready-to-apply fix blueprints and code patterns mapped directly to the audit findings. |
| [06-recommendations-and-roadmap.md](06-recommendations-and-roadmap.md) | Prioritized P0–P3 engineering and research roadmap, ablation matrix, diagnostic metrics to track, and paper-reference requirements. |

---

## Executive Summary

### What Already Works Well
- Clean separation across 9 small Python modules with lazy ML imports in `data.py`, `retrieval.py`, `judge.py`, `rollout.py`, and `runtime.py`.
- Solid core primitives: strict context-free tag parser, Schulman `k3` KL estimator against `disable_adapter()`, SHA256 manifest-checked checkpoints, fixed-column `MetricsWriter` with `fsync`, and deterministic seeded RNG in `rag_verify`.
- `origin/kaggle-notebook` (`a75383a`, `6b39afe`) already fixes 7 real blockers (Aho-Corasick corpus scoping, `.tar.gz` wiki-18 reading, quoted Search-R1 titles, `searchR1_` test-source prefix stripping, `--judge-device`, `model.train()` during `compute_update`, and dropping `proposer_idx` inside `ReplayBuffer.push`).

### Top 7 Findings That Break Training or Question Quality
1. **`origin/kaggle-notebook` is unmerged into `main`:** `main` still ships with broken scoping (`O(passages × entities)` regex), broken `read_test` source names, no `model.train()` in `compute_update`, and cross-step `proposer_idx` reward corruption.
2. **Proposer funnel collapse (`1 / 1,192` verified, reported in the slide deck):** caused by compounding failures — zero-shot 1.5B proposer with no complete trajectory exemplar, `max_total_tokens=2048` cutting off `n=2,3` trajectories, 13 full Wikipedia passages stuffed into a 4-bit 3B verifier, `<answer>` placed inside the **user** turn in `rag_solver_prompt`, and `"write unknown"` abstention bias.
3. **Single-success zero-gradient bug (`minissp/train.py:171, 555-561`):** `baseline_advantages([r])` returns `[0.0]`, so whenever only 1 proposer question passes verification in a step, **the proposer receives zero gradient update**.
4. **Skipped-update step corruption (`minissp/train.py:581-592, 768-779`):** skipped steps still write `ckpt/step_XXXXX/`, advance `latest`, overwrite previous step files, and append duplicate `step` rows to `metrics.jsonl`. Three skipped steps terminate the run.
5. **Broken resume adapter/optimizer binding (`minissp/train.py:747-755`):** `build_policy()` creates a `"default"` LoRA adapter and constructs `AdamW` *before* `model.load_adapter(..., adapter_name="default")`, risking stale optimizer parameter references and inconsistent adapter replacement across PEFT versions.
6. **Rule-filter & reward loopholes (`minissp/rollout.py:269-299`, `minissp/train.py:143-163`):** `rule_filter` never checks exact `n` search turns, self-containment, answer presence in `docs_seen`, or ambiguity; substring leak check false-rejects `"art"` in `"start"` while missing `"New-York"` and partial names; default `proposer_reward="1-acc"` rewards **impossible or ambiguous questions** that sneak past the verifier with `r = 1.0`.
7. **Dummy rows waste GPU & pollute metrics (`minissp/train.py:518-534, 599-620`):** `"What is the capital city of France?"` still runs `n_solver=4` multi-turn rollouts + judge calls and gets averaged into `solver_acc`, `frac_groups_nonzero_var`, and `format_valid_rate`.

---

## Verification Snapshot (Local Inspection)

| Check | Result |
|---|---|
| `pytest -q` (from README) | Fails on collection (`ModuleNotFoundError: No module named 'minissp'`) because `pyproject.toml` has no `[tool.pytest.ini_options]` `pythonpath = ["."]` and the package wasn't installed editable. |
| `python -m pytest -q --ignore=tests/test_runtime.py` (Python 3.12.10, `main`) | `99 passed, 4 skipped, 3 failed` — the 4 skips require `faiss-cpu`/`sentence-transformers`; the 3 failures and all 14 tests in `tests/test_runtime.py` require `peft`. |
| Test counts (`def test_` / parametrized cases) | `main`: 95 `def test_` (120 parametrized cases). `origin/kaggle-notebook`: adds `tests/test_data.py` (8 defs, 9 cases) + 2 defs in `tests/test_train.py` = **131** cases (matching the slide deck). |
| `hash((0, 1))` cross-process check | Same value under `PYTHONHASHSEED=1` and `PYTHONHASHSEED=2` (`-1950498447580522560`), so `(int, int)` tuple hashing is stable in Python 3.12 (though retrying a skipped `step_idx` still replays the exact same seed). |

---

## Do You Need the Original SSP Research Paper PDF?

**Short answer: Yes, if you want exact paper-faithful reproduction; no, for fixing the engineering bugs and unblocking training.**

The attached [Search Self-Play (SSP).pdf](../Search%20Self-Play%20(SSP).pdf) is your **11-slide IIT Kharagpur CS60021 project presentation deck**, *not* the original research paper (*Search Self-play: Pushing the Frontier of Agent Capability without Supervision*, Lu et al., arXiv:2510.18821 / ICLR 2026).

| What the provided deck IS enough for | What requires the original paper PDF (or `Quark-LLM/SSP` repo) |
|---|---|
| Understanding your team's design, architecture, T4 scale tradeoffs, and ownership. | Exact verbatim proposer/solver/RAG-solver/judge prompt templates (Paper Appendix D). |
| Auditing your reported results (`16.3% → 21.3%`, `1,192 → 1` funnel, 1 real update in 149 attempts). | Exact `intermediate_difficulty` reward formula (`train.py:152` marks it `# TODO [PAPER-UNCONFIRMED]`). |
| Finding all code bugs, loopholes, prompt/verifier flaws, and RL math defects in `minissp`. | Exact rule-filter thresholds (`MIN_QUESTION_WORDS`, exact turn check, copy/overlap checks, `rollout.py:42`). |
| Redesigning the proposer, verifier, and training loop to work at 1.5B scale. | Exact loss-mask tag convention (`include_tags=True/False`, `train.py:185`), exact KL/advantage normalization, and Table 3 noise-doc ablation numbers (`0/1/4/7`). |

> **Recommendation:** If your goal is strict paper fidelity (e.g., for your final report's divergence table), provide the arXiv:2510.18821 PDF (or the `Quark-LLM/SSP` reference code snippets for prompts and reward functions). For immediately fixing the bugs and weak proposer, everything needed is already in this repo and documented in `docs/03`–`docs/06`.
