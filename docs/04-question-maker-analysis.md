# 04 — Deep Dive: Why the Question Maker (Proposer) Is Weak

Your main reported flaw is:
> *"the main flau i got is the weak question maker it failed to make ambiguious questions"*

Because "ambiguous" can mean two opposite things in QA/self-play engineering, this document analyzes **both** failure modes in full so every aspect is covered:

1. **Failure Mode A — Unwanted ambiguity (likely meaning: failed to make *unambiguous* questions):** The proposer writes vague, underspecified, or pronoun-ridden questions that could fit multiple entities, so the RAG verifier or solver picks a different valid answer and rejects the question (`1,192 → ~155 → 1`).
2. **Failure Mode B — Lack of clever indirection (literal meaning: failed to make *ambiguous / indirect / hard multi-hop* questions):** The proposer writes blunt, obvious, 1-hop trivia clues that don't hide the answer behind multi-hop entity bridges or competing distractors, so the solver either guesses them from parametric memory or finds them in one trivial search.

---

## 1. Why the Funnel Collapsed: `1,192 → ~155 → 1`

From the presentation deck (`Search Self-Play (SSP).pdf`, p. 8):

```text
1,192 proposals (149 step attempts × 8)
  │
  ▼  rule_filter()         ~87% dropped (~1,037 lost!)
~155 rule-passing proposals (~13%)
  │
  ▼  rag_verify()          ~99.4% dropped (~154 lost!)
  1 verified proposal (0.08% overall!)
  │
  ▼  baseline_advantages([r]) == [0.0]   (B-06!)
  0 gradient to the proposer!
```

This is **not** a single prompt mistake — it is **6 compounding failures** stacked in series:

| Stage | What Goes Wrong Today | Exact Code Location |
|---|---|---|
| **1. Zero-shot 1.5B Proposer** | `Qwen2.5-1.5B-Instruct` receives zero complete `<think>/<search>/<information>/<question>` trajectory examples—only 3 bare final question strings. Reverse-engineering a multi-hop question from an answer while obeying strict XML tags is far harder than answering a question. | `prompts.py:48-87` |
| **2. Token Budget Kills `n=2,3`** | `max_new_tokens_per_turn=256` cuts off reasoning + question drafting; `max_total_tokens=2048` aborts **immediately after inserting `<information>`** (9 passages × ~150–180 tok + ~500 prompt tok > 2,048), guaranteeing no `<question>` tag → `format_invalid`. Attempting search #4 also terminates immediately without wrapping up. | `config.py:34-35`, `rollout.py:219-247` |
| **3. Substring Leak False-Rejects** | `norm_answer in normalize(question)` rejects valid questions whenever a short answer appears inside another word (`"art"` in `"start"`/`"party"`, `"us"` in `"famous"`). | `rollout.py:295-297` |
| **4. Missing `answer_in_docs` & `n` Checks** | Proposals that searched the wrong topic (target answer isn't even in `docs_seen`) or did only 1 search when `n=3` still waste RAG verifier calls and almost always fail. | `rollout.py:269-299` |
| **5. Brutal & Miscalibrated Verifier** | Up to **9 proposer docs + 4 noise docs = 13 full Wikipedia passages** (~2,000+ tok) are stuffed into a **4-bit 3B** verifier whose prompt ends with `<answer>` in the **user** role and explicitly encourages `<answer>unknown</answer>`. Noise comes from the same 7 batchmates (unstable, sometimes conflicting). | `prompts.py:118-139`, `judge.py:113-119`, `train.py:502-510` |
| **6. Dead Proposer Gradient** | When `len(fresh) == 1`, `baseline_advantages([r]) == [0.0]` → **zero gradient**. Rejected proposals are dropped instead of receiving `r=0` inside the baseline. And `proposer_reward="1-acc"` rewards unanswerable/ambiguous verifier false positives (`r=1.0`)! | `train.py:143-176`, `555-561` |

---

## 2. Failure Mode A: Unwanted Ambiguity (Questions Lack a Unique Answer)

### Symptoms
- *"Which movie did he direct in 1994?"* (dangling pronoun, multiple movies).
- *"Who wrote a famous novel set in Europe?"* (dozens of valid answers).
- *"What city is located near a major river?"* (underspecified constraint).
- Verifier answers something plausible but different (e.g., `"Rome"` when target was `"Milan"`), failing `is_correct`.

### Root Causes in `minissp`
1. **Abstract rule only:** `prompts.py:72` says *"it must have a single unambiguous answer"*, which is too vague for a 1.5B model without concrete bad-vs-good contrast examples.
2. **No uniqueness / self-check step:** the prompt never instructs the proposer to verify inside `<think>` *before* emitting `<question>` whether a second entity could also fit.
3. **No syntactic ambiguity filter:** `rule_filter` never checks for:
   - trailing `?`
   - leading dangling pronouns (`he`, `she`, `they`, `his`, `her`, `this film`, `that city`)
   - context references (`"the passage"`, `"above"`, `"the text"`, `"according to"`, `"search results"`)
   - answer presence in `docs_seen`
4. **Generic/low-specificity targets in `answers_toy`:** `data.py` keeps common nouns, dates, or short words that have alphabetical `"A*"`-biased passages, making unique question framing much harder than for named entities (e.g., specific people, works, places, events).
5. **No multi-answer verification check:** `rag_verify` checks only whether 1 greedy sample matches `answer` — it doesn't ask *"could another entity in these docs also answer this question?"*.

---

## 3. Failure Mode B: Weak / Too-Direct Questions (Lack of Multi-Hop Indirection)

### Symptoms
- Proposer writes 1-hop copy-paste questions paraphrased straight from the first sentence of the target's Wikipedia page (e.g., *"Which tragedy written by X about a Danish prince..."* — solvable from parametric memory or 1 trivial search).
- Proposer ignores the required `n=2` or `n=3` hops (`rule_filter` only checks `>= 1` search!).
- Partial-answer leaks pass (`"William Shakespeare"` target, question says `"Shakespeare"` or `"New-York"` for `"New York"`).
- Solver aces trivial questions (`solver_acc = 1.0`) or guesses without searching, collapsing learning signal (`frac_groups_nonzero_var → 0`).

### Root Causes in `minissp`
1. **No bridge-entity instruction:** `prompts.py` never teaches *how* to hide the target answer behind intermediate bridge facts:
   - **Hop 1:** Search target `T` → find intermediate entity `B` (e.g., collaborator, alma mater, birthplace, film, award, predecessor).
   - **Hop 2:** Search `B` → find distinctive fact `F` about `B` that does not mention `T`.
   - **Question:** Replace `B` with a unique description derived from `F`, and ask for `T`.
2. **Exact hop count not enforced:** `train.py` does not pass `row["n"]` into `rule_filter()`, so `n=3` rows degrade to 1-hop lookups.
3. **No parametric-solvability filter (no-search baseline):** `minissp` never tests whether the **policy without `<search>`** can already guess the answer! Easy parametric trivia sneaks through as "verified" questions and teaches the solver *not* to search.
4. **No partial-leak / synonym-leak guard:** punctuation variations (`New-York`), surnames (`Shakespeare`), or copy-pasting verbatim clauses from the answer passage give the answer away without forcing search.
5. **Inverted incentive under `1-acc` vs. `intermediate_difficulty`:**
   - Under `"1-acc"`, an **unanswerable / ambiguous** question that slips past the verifier gets `r = 1.0` (rewarding garbage!), while a clean challenging question with `acc = 0.5` only gets `0.5`.
   - Under `"intermediate_difficulty"` (peaking at `acc = 0.5`), the proposer is rewarded for questions right at the **solver's competence frontier** — hard enough to require genuine multi-hop search, yet unambiguous enough that 1–3 of 4 rollouts succeed!

---

## 4. Rewritten Proposer Prompt (Ready for 1.5B Scale)

Key improvements over current `minissp/prompts.py:48-87`:
1. Adds **one complete worked multi-turn trajectory** (showing `<think>`, 2 `<search>` calls, `<information>`, bridge reasoning, ambiguity self-check, and final `<question>`).
2. Teaches **bridge-entity construction** explicitly (hiding the answer behind indirect, verifiable clues rather than copying sentences).
3. Teaches **ambiguity elimination** with explicit bad → good contrast.
4. Keeps the format concise so it fits comfortably within `max_total_tokens=3072`.

```python
_PROPOSER_WORKED_EXAMPLE = """\
Example (target answer: "Ada Lovelace", required searches: 2):
<think>I need a 2-hop question whose ONLY answer is "Ada Lovelace", without naming her or copying a definition. First I will search about Ada Lovelace to find a connected entity (bridge).</think>
<search>Ada Lovelace collaborator analytical engine</search>
<information>
(Title: "Ada Lovelace") Augusta Ada King, Countess of Lovelace, worked closely with Charles Babbage on the Analytical Engine and wrote the first published algorithm.
</information>
<think>Bridge entity: Charles Babbage. Now I will search for a specific, verifiable fact about Charles Babbage that does not mention Ada Lovelace.</think>
<search>Charles Babbage Lucasian Professor Cambridge</search>
<information>
(Title: "Charles Babbage") Charles Babbage served as Lucasian Professor of Mathematics at the University of Cambridge from 1828 to 1839.
</information>
<think>Check before writing:
- Exact answer is "Ada Lovelace" (not mentioned in the question, not even "Lovelace" or "Ada").
- Uniqueness: only one mathematician wrote the first published algorithm for the Analytical Engine designed by the 1828-1839 Lucasian Professor at Cambridge.
- Self-contained: no mention of passages or search results, no pronouns like "she", ends with "?".
- Multi-hop: solver must first identify the 1828-1839 Lucasian Professor, then find who wrote the algorithm for his engine.</think>
<question>Who wrote the first published algorithm for the Analytical Engine designed by the mathematician who served as Lucasian Professor at Cambridge from 1828 to 1839?</question>
"""


def proposer_prompt_v2(answer: str, n: int, examples: str) -> str:
    turn_word = "search" if n == 1 else "searches"
    hop_hint = (
        "Find one distinctive, verifiable fact that uniquely identifies the answer."
        if n == 1 else
        f"Chain {n} connected facts: first find a bridge entity related to the answer, "
        f"then search the bridge entity to describe it indirectly without naming it or the answer."
    )
    return f"""\
You are a multi-hop question designer. Given a target answer, search the corpus and write \
ONE self-contained question whose ONLY correct answer is that target answer.

Target answer: {answer}
Required searches: {n} {turn_word}

{_PROTOCOL_BLOCK}
- End with exactly one <question>...</question> block.

Quality rules:
1. Perform exactly {n} non-empty <search>...</search> calls before writing <question>.
2. {hop_hint}
3. Unambiguous: anchor the entity type, era/year, or place so ONLY "{answer}" fits. \
Never start with vague pronouns ("he", "she", "it", "they") or ask broad questions \
("Which famous movie...", "What city near a river...").
4. Do NOT leak the answer (or any distinctive word/surname/date from it) in the question.
5. Self-contained: never mention "the passage", "the text", "above", "search results", or "document".
6. Write 12 to 45 words, ending with a single "?".
7. Inside your final <think>, verify: (a) answer is supported by retrieved docs, (b) no other \
entity fits, (c) answer is not leaked.

{_PROPOSER_WORKED_EXAMPLE}
Style examples (copy only their phrasing style, never their entities):
{examples}

Begin now with <think> for target answer "{answer}".\
"""
```

> **Note:** Keep `examples` trimmed to 2–3 short lines if `sys_question_example` is verbose, and pair with `max_total_tokens >= 3072` and passage truncation (~120–160 words/doc).

---

## 5. Upgraded Verification Pipeline (Replacing the `1/1,192` Chokepoint)

Design a **fast, staged, diagnostic funnel** where cheap deterministic checks run first, every rejection reason is logged, and the RAG verifier isn't buried under 13 un-truncated docs:

```mermaid
flowchart LR
    P["Proposer Traj"] --> G1["1. Format & Exact Turn Gate"]
    G1 --> G2["2. Leak, Pronoun & Self-Contain Gate"]
    G2 --> G3["3. Answer-in-Docs Check"]
    G3 --> G4["4. Calibrated RAG Verify (Top-K Relevant + 2-4 Noise)"]
    G4 --> G5["5. Optional: No-Search Parametric Leak Check"]
    G5 --> S["Solver GRPO (4 rollouts)"]
    S --> R["Shaped Proposer Reward"]
```

### Recommended Staged Gates
1. **Strict format + non-empty searches + exact `n` check** (during early warmup, allow `1 <= turns <= n` with a small bonus for exact `n`; tighten to `== n` once `format_valid_rate > 70%`).
2. **Hardened rule filter:**
   - Word-boundary leak check (normalized internal punctuation + diacritics stripped).
   - Partial-token leak check for multi-word answers (reject if any non-stopword token ≥ 4 chars that is a surname / capitalized content word appears verbatim, configurable to avoid over-rejecting words like `"University"` or `"City"`).
   - Self-containment regex ban (`passage`, `text above`, `search result`, `according to the (article|document|context)`).
   - Leading-pronoun ban (`\b(he|she|it|they|this|that)\b` as subject without antecedent), trailing `?`, word count `[10, 50]`.
   - Non-empty `<search>` queries (≥ 2 chars, distinct queries across turns so proposer can't copy-paste the same search 3 times!).
3. **`answer_in_docs` check:** Confirm `normalize(answer)` (or normalized word boundary) appears in at least one passage of `traj.docs_seen` before invoking the LLM verifier.
4. **Calibrated RAG verification:**
   - **Keep the evidence docs focused:** instead of stuffing all 9 docs from 3 turns + 4 noise = 13 full passages into 4-bit 3B, select the **top-3 to top-5 docs** (all docs containing `answer` plus highest-similarity docs to `question`, truncated to ~140 words each) + **`k_noise = 1` or `2` during early warmup**, ramping back to `4` once `rag_verified_rate > 15%`!
   - **Fix `rag_solver_prompt`:** put `<answer>` in the assistant prefill (not the user turn!), and soften the `"unknown"` instruction so the verifier makes its best grounded extraction when evidence exists.
   - **Global distractor pool:** sample noise docs from the **full FAISS corpus** (e.g., random IDs from `retriever.docs`), NOT just the other 7 proposals in the same batch!
   - **Optional ambiguity check (for Failure Mode A):** prompt the verifier for *brief check*: `"Could another distinct entity also be a valid answer from these documents?"` OR run **2 sampled verifier calls** with shuffled doc order — accept only if both recover `answer` (catches position sensitivity and ambiguous guesses!).
   - **Batch `rag_solve` + `is_correct`** instead of looping one by one in `train.py`.
5. **No-search parametric filter (for Failure Mode B — anti-triviality):** optionally run the 1.5B policy *without* search (greedy, 1 short turn) on verified questions — tag or downweight questions already guessed correctly without searching!

---

## 6. Redesigning the Proposer Reward & Advantage Math

### Why Current Training Gives Zero Proposer Improvement
1. When 1 proposal passes and 7 fail: `baseline_advantages([r]) = [0.0]` → **zero gradient**.
2. Invalid proposals are dropped instead of getting `r = 0.0`.
3. `1-acc` pushes the proposer toward **ambiguous/impossible** questions (`solver_acc = 0.0 → r = 1.0`).

### Recommended Reward Ladder (Non-Negative, `[0, 1]`)

Give every proposer trajectory a score so the policy smoothly climbs: **valid XML → valid searches → grounded unambiguous question → solver competence frontier**:

| Trajectory Outcome | Reward `r` | Why |
|---|---|---|
| `format_invalid` / `no_search` / empty search | `0.00` | Teaches tag protocol & tool use cleanly (never negative). |
| Format valid, failed rule filter (`answer_in_question`, too short, leak, self-contain, `answer_not_in_docs`) | `0.05` | Slightly above broken XML so format improves first without rewarding leaks. |
| Passed rule filter, failed RAG verification | `0.15` | Rewards valid grounded attempts while staying below verified questions. |
| Passed RAG verification, **trivial** (`solver_acc = 1.0` or solved without search) | `0.35` | Valid & unambiguous, but too easy to teach the solver much. |
| Passed RAG verification, **unsolvable by solver** (`solver_acc = 0.0`) | `0.40` | Still positive vs. unverified (unlike `1-acc` = `1.0`!), avoids rewarding ambiguous tricks. |
| Passed RAG verification, **competence frontier** (`solver_acc ∈ {0.25, 0.5, 0.75}`) | `0.70–1.00` (peak at `0.5`!) | Maximum signal for GRPO (guaranteed non-zero solver group variance!). |

Combined with a **batch-mean baseline over ALL `B=8` proposals** (or an EMA baseline updated across steps):
- Even if **1** question passes RAG verification and 7 fail (`[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.85]`), the single success gets **`+0.74`** advantage and the 7 failures get **`-0.11`**!
- **Add an explicit `proposer_loss_weight` (e.g., `1.0`) and normalize proposer vs. solver losses separately**, so 32 solver trajectories don't drown out 8 proposer trajectories.
- **Keep a strict ablation option** to compare this shaped reward against pure SSP (`r=0` for unverified, `r = intermediate_difficulty(acc)` for verified).

---

## 7. High-Leverage Alternative: Cold-Start SFT Before RL

At 1.5B scale, pure zero-shot RL wastes hundreds of steps just discovering XML tags and 2-hop phrasing. A **tiny, 15-minute LoRA SFT warm-start** on **200–500 multi-hop trajectories** dramatically lifts initial `rule_pass_rate` (e.g., from `13%` → `70%+`) and `rag_verified_rate`:
- Generate candidate multi-hop questions (or reverse-engineer HotpotQA/MuSiQue/2WikiMultihopQA training rows — *strictly disjoint* from `eval_toy.jsonl`!) using a stronger teacher model or programmatic search traces over `wiki-18`.
- Format strictly with `<think>`, `<search>`, `<information>`, `<question>` (masking `<information>` loss just like RL).
- Start SSP RL from that SFT adapter so the proposer *already* knows how to write unambiguous multi-hop questions before self-play begins!
- Note: if strict zero-supervision compliance matters for your course grading, keep SFT as a clearly labeled comparison arm (`ssp-zero-shot` vs. `ssp-sft-warmup`).

---

## 8. Fixing the Answer Pool (`answers_toy.jsonl`)

In `minissp/data.py`:
- Filter out low-specificity answers (common single words/stopwords, `"yes"`, `"no"`, pure single/double-digit numbers) from `answers_toy` when testing proposer quality, because turning `"two"` or `"time"` into a uniquely answerable 3-hop question is disproportionately difficult.
- Deduplicate `answers_toy` by `normalize(answer)`.
- Replace "first 20 passages" in `scope_corpus()` with **per-entity reservoir sampling** (fixed seed) so passages aren't alphabetically biased toward `"A*"` articles.
- Ensure `row["examples"]` (`sys_question_example`) is non-empty and matches the target hop count `n` when possible.

---

## 9. Live Local Ollama Benchmark Findings (`qwen2.5:3b-instruct`, RTX 3050 4 GB)

Running `scripts/local_ollama_bench.py --model qwen2.5:3b-instruct --n 6 --noise-docs 2` caught a **critical hidden bug (`B-29`)** that static reading alone had not flagged:

- **Bug discovered (`B-29`, now fixed):** `Qwen2.5-3B-Instruct` answered `rag_solver_prompt` *correctly* (`"Marie Sklodowska Curie"`, `"Marie Curie"`) **without** emitting `<answer>...</answer>` tags, so `minissp/judge.py::parse_answer()` returned `""` and **discarded 100% of correct plain-text answers** (`preseed_ab = 0.0` for both `True` and `False`)!
- **Fix applied:** `parse_answer(..., allow_plain=True)` inside `Judge.rag_solve()` and `OllamaJudge.rag_solve()` (plus a 1-line `<answer>Paris</answer>` example in `rag_solver_prompt`), keeping `allow_plain=False` as the default for strict callers.
- **Additional prompt fix:** Replaced the `"Ada Lovelace"` worked example with a fictional `"Maren Solberg"` / `"Henrik Lindholm"` demo (preventing verbatim copying on real targets) and added a role-accuracy self-check in `<think>`.

### Measured Results After Fixes (`runs/ollama_bench/summary.json`)

| Metric | Before `allow_plain=True` | After Fixes |
|---|---:|---:|
| RAG probe (`preseed_tag=False` / `True`) | `0.000` / `0.000` | **`0.833` / `0.833`** |
| `v1` `format_valid_rate` | `0.667` | `0.833` |
| `v2` `format_valid_rate` | **`1.000`** | **`1.000`** |
| `v2` `hard_rule_pass_rate` | **`1.000`** | **`1.000`** |
| `v1` `rag_verified_rate` (single-check) | `0.000` | `0.500` (3/6) |
| `v2` `rag_verified_rate` (2-pass shuffled `double_check`) | `0.000` | **`0.500`** (3/6 — rejected 3 factual/role errors!) |

On the 3 accepted `v2` questions:
- **Rosalind Franklin:** true 2-hop question via King's College London (`no_search_leak=False`, `search_ok=False` — genuine hard multi-hop).
- **Katherine Johnson:** search-requiring (`no_search_leak=False`, `search_ok=True`).
- **Guido van Rossum:** flagged `no_search_leak=True` by the parametric-leak detector (would be downweighted to `0.35` under `shaped` reward).

