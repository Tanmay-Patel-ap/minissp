from __future__ import annotations

import argparse
import json
import random
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

from minissp.prompts import (
    TAGS,
    TERMINAL_TAG_BY_ROLE,
    get_proposer_prompt,
    solver_prompt,
    wrapup_nudge,
)
from minissp.retrieval import format_information

TERMINAL_TAGS = ("answer", "question")
STOP_STRINGS = ["</search>", "</answer>", "</question>"]
MIN_QUESTION_WORDS = 8
MAX_QUESTION_WORDS = 55

_TAG_RE = re.compile(r"</?(" + "|".join(TAGS) + r")>")
_SELF_REF_RE = re.compile(
    r"\b(?:the passage|the text|above|below|search results?|the document|the article|the context|given info(?:rmation)?)\b",
    re.IGNORECASE,
)
_DANGLING_START_RE = re.compile(r"^(?:he|she|it|they|his|her|their|this|that)\b", re.IGNORECASE)
_YESNO_RE = re.compile(
    r"^(?:is|are|was|were|did|does|do|can|could|should|would|has|have|had)\b",
    re.IGNORECASE,
)
_STOPWORDS = frozenset({
    "the", "a", "an", "of", "in", "on", "at", "to", "for", "and", "or", "by",
    "new", "united", "states", "city", "county", "state", "university", "college",
    "school", "national", "international", "american", "british", "french",
    "world", "north", "south", "east", "west", "saint", "mount", "lake", "river",
})


@dataclass
class Turn:
    kind: str
    text: str
    start: int
    end: int


@dataclass
class Traj:
    text: str
    info_spans: list[tuple[int, int]] = field(default_factory=list)
    docs_seen: list[dict] = field(default_factory=list)
    turns_used: int = 0
    turns: list[Turn] = field(default_factory=list)
    format_valid: bool = False
    prompt: str = ""


def norm_strict(s: str) -> str:
    s = unicodedata.normalize("NFKD", s or "").encode("ascii", "ignore").decode("ascii")
    s = re.sub(r"[^a-z0-9\s]", " ", s.lower())
    words = s.split()
    if words and words[0] in ("a", "an", "the"):
        words = words[1:]
    return " ".join(words)


def _contains_phrase(needle: str, haystack: str) -> bool:
    return bool(needle) and re.search(r"(?<!\w)" + re.escape(needle) + r"(?!\w)", haystack) is not None


def traj_tag(traj: Traj, kind: str) -> str:
    hits = [t.text for t in traj.turns if t.kind == kind]
    return hits[-1] if hits else ""


def parse(text: str, terminal_tag: str | None = None) -> tuple[list[Turn], bool]:
    turns: list[Turn] = []
    valid = True
    pos = 0
    open_kind: str | None = None
    open_start = 0
    open_body_start = 0

    for match in _TAG_RE.finditer(text):
        kind = match.group(1)
        is_close = match.group(0).startswith("</")
        if open_kind is None:
            if text[pos:match.start()].strip():
                valid = False
            if is_close:
                valid = False
                break
            open_kind = kind
            open_start = match.start()
            open_body_start = match.end()
        else:
            if not is_close or kind != open_kind:
                valid = False
                break
            turns.append(Turn(
                kind=open_kind,
                text=text[open_body_start:match.start()].strip(),
                start=open_start,
                end=match.end(),
            ))
            open_kind = None
        pos = match.end()

    if open_kind is not None or text[pos:].strip():
        valid = False

    terminals = [t for t in turns if t.kind in TERMINAL_TAGS]
    if len(terminals) != 1 or terminals[0] is not turns[-1]:
        valid = False
    elif terminal_tag is not None and terminals[0].kind != terminal_tag:
        valid = False

    return turns, valid


def terminal_tag_for_role(role: str) -> str:
    try:
        return TERMINAL_TAG_BY_ROLE[role]
    except KeyError:
        raise ValueError(f"unknown role {role!r}; expected one of {sorted(TERMINAL_TAG_BY_ROLE)}") from None


def _has_open_tag(text: str, tag: str) -> bool:
    return text.count(f"<{tag}>") > text.count(f"</{tag}>")


def _wrapup_suffix(text: str, role: str) -> str:
    close = "</think>" if _has_open_tag(text, "think") else ""
    return close + wrapup_nudge(role)


def _last_tag_body(text: str, tag: str) -> str:
    matches = re.findall(rf"<{tag}>(.*?)</{tag}>", text, flags=re.DOTALL)
    return matches[-1].strip() if matches else ""


def run_trajectories(model, tok, retriever, prompts: list[str], role: str, cfg) -> list[Traj]:
    import torch

    terminal = terminal_tag_for_role(role)
    max_turns = cfg.max_turns_proposer if role == "proposer" else cfg.max_turns_solver
    chunk_size = max(1, int(getattr(cfg, "rollout_batch_size", 8)))
    max_doc_words = getattr(cfg, "max_doc_words", 150)

    rendered = [
        tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
        for p in prompts
    ]
    n = len(prompts)
    completions = ["<think>\n"] * n
    info_spans: list[list[tuple[int, int]]] = [[] for _ in range(n)]
    docs_seen: list[list[dict]] = [[] for _ in range(n)]
    searches_used = [0] * n
    did_wrapup = [False] * n
    done = [False] * n

    prev_padding_side = getattr(tok, "padding_side", "right")
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    was_training = bool(getattr(model, "training", False))
    if hasattr(model, "eval"):
        model.eval()

    try:
        for _ in range(max_turns + 2):
            active = [i for i in range(n) if not done[i]]
            if not active:
                break

            pending: list[tuple[int, str]] = []
            for start in range(0, len(active), chunk_size):
                sub = active[start:start + chunk_size]
                batch = tok(
                    [rendered[i] + completions[i] for i in sub],
                    return_tensors="pt", padding=True, add_special_tokens=False,
                ).to(model.device)
                with torch.no_grad():
                    out = model.generate(
                        **batch,
                        max_new_tokens=cfg.max_new_tokens_per_turn,
                        stop_strings=STOP_STRINGS,
                        tokenizer=tok,
                        do_sample=True,
                        temperature=1.0,
                        top_p=1.0,
                        use_cache=True,
                        pad_token_id=tok.pad_token_id,
                    )
                prompt_len = batch["input_ids"].shape[1]
                for i, new_text in zip(sub, tok.batch_decode(out[:, prompt_len:], skip_special_tokens=True)):
                    completions[i] += new_text
                    tail = completions[i].rstrip()
                    if tail.endswith(f"</{terminal}>"):
                        done[i] = True
                    elif tail.endswith("</search>") and searches_used[i] < max_turns and (query := _last_tag_body(completions[i], "search")):
                        searches_used[i] += 1
                        pending.append((i, query))
                    elif _has_open_tag(completions[i], terminal):
                        completions[i] += f"</{terminal}>"
                        done[i] = True
                    elif not did_wrapup[i]:
                        did_wrapup[i] = True
                        completions[i] += _wrapup_suffix(completions[i], role)
                    else:
                        done[i] = True

            if pending:
                results = retriever.search([q for _, q in pending], topk=cfg.topk)
                for (i, _), docs in zip(pending, results):
                    block = f"\n<information>\n{format_information(docs, max_words=max_doc_words)}\n</information>\n"
                    start_off = len(completions[i]) + 1
                    completions[i] += block
                    info_spans[i].append((start_off, len(completions[i]) - 1))
                    docs_seen[i].extend(docs)
                    n_tokens = len(tok(rendered[i] + completions[i], add_special_tokens=False)["input_ids"])
                    if n_tokens >= cfg.max_total_tokens - cfg.max_new_tokens_per_turn:
                        if not did_wrapup[i]:
                            did_wrapup[i] = True
                            completions[i] += _wrapup_suffix(completions[i], role)
                        else:
                            done[i] = True
    finally:
        tok.padding_side = prev_padding_side
        if was_training and hasattr(model, "train"):
            model.train()

    trajs: list[Traj] = []
    for i in range(n):
        turns, ok = parse(completions[i], terminal_tag=terminal)
        if sum(1 for t in turns if t.kind == "information") != len(info_spans[i]):
            ok = False
        trajs.append(Traj(
            text=completions[i],
            info_spans=info_spans[i],
            docs_seen=docs_seen[i],
            turns_used=searches_used[i],
            turns=turns,
            format_valid=ok,
            prompt=rendered[i],
        ))
    return trajs


def rule_filter(
    traj: Traj,
    answer: str,
    expected_n: int | None = None,
    max_question_words: int = MAX_QUESTION_WORDS,
    require_answer_in_docs: bool = False,
    allow_partial_answer_leak: bool = True,
) -> tuple[bool, str]:
    if not traj.format_valid:
        return False, "format_invalid"

    question = traj_tag(traj, "question")
    if not question:
        return False, "no_question"

    searches = [t.text.strip() for t in traj.turns if t.kind == "search"]
    if not searches:
        return False, "no_search"
    if any(len(q) < 2 for q in searches):
        return False, "empty_search"
    if len({norm_strict(q) for q in searches}) < len(searches):
        return False, "duplicate_search"
    if expected_n is not None and len(searches) != expected_n:
        return False, "wrong_search_count"

    words = question.split()
    if len(words) < MIN_QUESTION_WORDS:
        return False, "question_too_short"
    if len(words) > max_question_words:
        return False, "question_too_long"
    if not question.rstrip().endswith("?"):
        return False, "missing_qmark"
    if _SELF_REF_RE.search(question):
        return False, "not_self_contained"
    if _DANGLING_START_RE.search(question.strip()):
        return False, "dangling_pronoun"

    nq = norm_strict(question)
    na = norm_strict(answer)
    if na and _contains_phrase(na, nq):
        return False, "answer_in_question"
    if _YESNO_RE.search(question.strip()) and na not in ("yes", "no"):
        return False, "yes_no_question"

    if not allow_partial_answer_leak and na:
        tokens = na.split()
        if len(tokens) >= 2:
            distinctive = [w for w in tokens if len(w) >= 5 and w not in _STOPWORDS]
            if any(_contains_phrase(tok, nq) for tok in distinctive):
                return False, "partial_answer_leak"

    if require_answer_in_docs and na:
        docs_text = " ".join(norm_strict(f"{d.get('title', '')} {d.get('text', '')}") for d in traj.docs_seen)
        if not _contains_phrase(na, docs_text):
            return False, "answer_not_in_docs"

    return True, "ok"


def _doc_key(doc: dict) -> str:
    doc_id = doc.get("id")
    return f"id:{doc_id}" if doc_id is not None else f"tt:{doc.get('title', '')}|{doc.get('text', '')}"


def select_rag_evidence(proposer_docs: list[dict], answer: str,
                        max_evidence_docs: int | None = None) -> list[dict]:
    deduped: list[dict] = []
    seen: set[str] = set()
    for doc in proposer_docs:
        key = _doc_key(doc)
        if key not in seen:
            seen.add(key)
            deduped.append(doc)
    if max_evidence_docs is None or len(deduped) <= max_evidence_docs:
        return deduped

    na = norm_strict(answer)
    with_answer, without_answer = [], []
    for doc in deduped:
        hay = norm_strict(f"{doc.get('title', '')} {doc.get('text', '')}")
        (with_answer if na and _contains_phrase(na, hay) else without_answer).append(doc)
    without_answer.sort(key=lambda d: float(d.get("score", 0.0)), reverse=True)
    chosen = with_answer[:max_evidence_docs]
    if len(chosen) < max_evidence_docs:
        chosen.extend(without_answer[:max_evidence_docs - len(chosen)])
    return chosen


def build_rag_materials(proposer_docs: list[dict], other_docs_pool: list[dict],
                        k_noise: int, rng: random.Random,
                        answer: str | None = None,
                        max_evidence_docs: int | None = None) -> list[dict]:
    if max_evidence_docs is not None and answer is not None:
        materials = select_rag_evidence(proposer_docs, answer, max_evidence_docs)
    else:
        materials, seen_init = [], set()
        for doc in proposer_docs:
            key = _doc_key(doc)
            if key not in seen_init:
                seen_init.add(key)
                materials.append(doc)

    seen = {_doc_key(d) for d in materials}
    candidates, cand_keys = [], set()
    for doc in other_docs_pool:
        key = _doc_key(doc)
        if key not in seen and key not in cand_keys:
            cand_keys.add(key)
            candidates.append(doc)

    materials.extend(rng.sample(candidates, min(k_noise, len(candidates))))
    rng.shuffle(materials)
    return materials


def rag_verify(question: str, answer: str, proposer_docs: list[dict],
               other_docs_pool: list[dict], judge_or_policy, k_noise: int = 4,
               rng: random.Random | None = None,
               max_evidence_docs: int | None = None,
               double_check: bool = False) -> bool:
    if rng is None:
        raise ValueError("rag_verify requires an explicit random.Random for determinism")

    materials = build_rag_materials(
        proposer_docs, other_docs_pool, k_noise, rng,
        answer=answer, max_evidence_docs=max_evidence_docs,
    )
    pred = judge_or_policy.rag_solve(question, materials)
    if not pred or not pred.strip() or not judge_or_policy.is_correct(question, [answer], pred):
        return False
    if double_check:
        alt = list(materials)
        rng.shuffle(alt)
        pred2 = judge_or_policy.rag_solve(question, alt)
        return bool(pred2 and pred2.strip() and judge_or_policy.is_correct(question, [answer], pred2))
    return True


def rag_verify_batch(
    items: list[tuple[str, str, list[dict]]],
    other_docs_pool: list[dict],
    judge_or_policy,
    k_noise: int = 2,
    rng: random.Random | None = None,
    max_evidence_docs: int | None = 5,
    double_check: bool = False,
) -> list[bool]:
    if rng is None:
        raise ValueError("rag_verify_batch requires an explicit random.Random")
    if not items:
        return []

    mats = [
        build_rag_materials(docs, other_docs_pool, k_noise, rng, answer=ans, max_evidence_docs=max_evidence_docs)
        for _q, ans, docs in items
    ]
    questions = [q for q, _a, _d in items]
    targets = [[a] for _q, a, _d in items]
    verified = [False] * len(items)

    def _pass(indices: list[int], mat_list: list[list[dict]]) -> None:
        preds = judge_or_policy.rag_solve([questions[i] for i in indices], mat_list)
        live = [(i, p) for i, p in zip(indices, preds) if p and p.strip()]
        for i in indices:
            verified[i] = False
        if live:
            verdicts = judge_or_policy.is_correct(
                [questions[i] for i, _ in live],
                [targets[i] for i, _ in live],
                [p for _, p in live],
            )
            for (i, _), ok in zip(live, verdicts):
                verified[i] = bool(ok)

    _pass(list(range(len(items))), mats)
    if double_check:
        still = [i for i, ok in enumerate(verified) if ok]
        if still:
            alt_mats = []
            for i in still:
                alt = list(mats[i])
                rng.shuffle(alt)
                alt_mats.append(alt)
            _pass(still, alt_mats)
    return verified


def _read_jsonl(path: Path, limit: int | None = None) -> list[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
            if limit is not None and len(rows) >= limit:
                break
    return rows


def _print_vram(label: str) -> None:
    try:
        import torch
        if torch.cuda.is_available():
            print(f"[smoke] VRAM after {label}: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
            return
    except Exception:
        pass
    print(f"[smoke] VRAM after {label}: n/a (no CUDA)")


def _smoke(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from minissp.config import Config
    from minissp.judge import Judge
    from minissp.retrieval import Retriever

    cfg = Config(
        run_id=args.run_id,
        policy_name=args.policy_name,
        policy_4bit=args.policy_4bit,
        noise_docs=args.noise_docs,
        proposer_prompt_version=args.proposer_prompt_version,
        judge_backend=args.judge_backend,
        ollama_model=args.ollama_model,
        ollama_url=args.ollama_url,
    )
    rng = random.Random(cfg.seed)
    data_dir = Path(args.data_dir)
    index_dir = args.index_dir or str(Path(cfg.drive_root) / "index")

    tok = AutoTokenizer.from_pretrained(cfg.policy_name, padding_side="left")
    if cfg.policy_4bit and torch.cuda.is_available():
        from transformers import BitsAndBytesConfig
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )
        model = AutoModelForCausalLM.from_pretrained(
            cfg.policy_name, quantization_config=quant_config, device_map="cuda",
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            cfg.policy_name, torch_dtype=torch.float16,
            device_map="cuda" if torch.cuda.is_available() else "cpu",
        )
    model.eval()
    _print_vram("policy")

    if cfg.judge_backend == "ollama":
        from minissp.ollama_backend import OllamaJudge
        judge = OllamaJudge(model=cfg.ollama_model, base_url=cfg.ollama_url)
    else:
        judge = Judge(cfg.judge_name, device=args.judge_device or ("cuda" if torch.cuda.is_available() else "cpu")).load()
    _print_vram("judge")

    retriever = Retriever(index_dir, cfg.embed_name).load()
    _print_vram("retriever")

    eval_rows = _read_jsonl(data_dir / "eval_toy.jsonl", limit=args.n)
    answer_rows = _read_jsonl(data_dir / "answers_toy.jsonl", limit=args.n)

    solver_trajs = run_trajectories(model, tok, retriever, [solver_prompt(r["question"]) for r in eval_rows], "solver", cfg)
    proposer_trajs = run_trajectories(
        model, tok, retriever,
        [get_proposer_prompt(r["answer"], r["n"], r["examples"], version=cfg.proposer_prompt_version) for r in answer_rows],
        "proposer", cfg,
    )

    pool = retriever.sample_pool(500, seed=cfg.seed) or [d for t in proposer_trajs for d in t.docs_seen]
    reasons: dict[str, int] = {}
    rule_results, passing_idx, passing_items = [], [], []
    for i, (traj, row) in enumerate(zip(proposer_trajs, answer_rows)):
        ok, reason = rule_filter(
            traj, row["answer"],
            expected_n=row["n"] if cfg.enforce_exact_turns else None,
            require_answer_in_docs=cfg.require_answer_in_docs,
            allow_partial_answer_leak=cfg.allow_partial_answer_leak,
        )
        rule_results.append((ok, reason))
        reasons[reason] = reasons.get(reason, 0) + 1
        if ok:
            passing_idx.append(i)
            passing_items.append((traj_tag(traj, "question"), row["answer"], traj.docs_seen))

    verified_flags = rag_verify_batch(
        passing_items, pool, judge, k_noise=cfg.noise_docs, rng=rng,
        max_evidence_docs=cfg.max_rag_docs, double_check=cfg.double_check_rag,
    )
    verified_map = dict(zip(passing_idx, verified_flags))

    all_trajs = solver_trajs + proposer_trajs
    denom = max(1, len(proposer_trajs))
    prop_fvr = sum(t.format_valid for t in proposer_trajs) / denom
    solv_fvr = sum(t.format_valid for t in solver_trajs) / max(1, len(solver_trajs))
    print(f"[smoke] format_valid_rate  {sum(t.format_valid for t in all_trajs) / max(1, len(all_trajs)):.3f} (prop={prop_fvr:.3f} solv={solv_fvr:.3f})")
    print(f"[smoke] avg_search_turns   {sum(t.turns_used for t in all_trajs) / max(1, len(all_trajs)):.2f}")
    print(f"[smoke] rule_pass_rate     {len(passing_idx) / denom:.3f}  reasons={reasons}")
    print(f"[smoke] rag_verified_rate  {sum(verified_flags) / denom:.3f} (given_rule_pass={sum(verified_flags) / max(1, len(passing_idx)):.3f})")

    out_path = Path(args.out) / "samples" / "smoke.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for role, trajs in (("solver", solver_trajs), ("proposer", proposer_trajs)):
            for i, traj in enumerate(trajs):
                rec = {
                    "role": role, "prompt": traj.prompt, "text": traj.text,
                    "turns_used": traj.turns_used, "format_valid": traj.format_valid,
                    "info_spans": traj.info_spans,
                }
                if role == "proposer":
                    rec.update(rule_ok=rule_results[i][0], rule_reason=rule_results[i][1], rag_verified=verified_map.get(i, False))
                f.write(json.dumps(rec) + "\n")
    print(f"[smoke] wrote {len(all_trajs)} trajectories -> {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m minissp.rollout")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--n", type=int, default=8)
    parser.add_argument("--run-id", dest="run_id", default="smoke")
    parser.add_argument("--index-dir", dest="index_dir", default=None)
    parser.add_argument("--data-dir", dest="data_dir", default=str(Path(__file__).resolve().parent.parent / "data"))
    parser.add_argument("--out", default="runs/smoke")
    parser.add_argument("--judge-device", dest="judge_device", default="")
    parser.add_argument("--judge-backend", dest="judge_backend", default="hf", choices=["hf", "ollama"])
    parser.add_argument("--ollama-url", dest="ollama_url", default="http://localhost:11434")
    parser.add_argument("--ollama-model", dest="ollama_model", default="qwen2.5:3b-instruct")
    parser.add_argument("--proposer-prompt-version", dest="proposer_prompt_version", default="v2", choices=["v1", "v2"])
    parser.add_argument("--noise-docs", dest="noise_docs", type=int, default=2)
    parser.add_argument("--policy-name", dest="policy_name", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--policy-4bit", dest="policy_4bit", action=argparse.BooleanOptionalAction, default=False)
    args = parser.parse_args()
    if not args.smoke:
        parser.error("nothing to do; pass --smoke")
    _smoke(args)


if __name__ == "__main__":
    main()
