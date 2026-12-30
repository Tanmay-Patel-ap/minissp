from __future__ import annotations

import argparse
import gzip
import json
import random
import re
import shutil
import string
import sys
import tarfile
from collections import defaultdict
from collections.abc import Iterable, Iterator
from pathlib import Path

from minissp.runtime import sha256_file

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
TRAIN_PATH = DATA_DIR / "train.jsonl"
TEST_PATH = DATA_DIR / "test.jsonl"
CORPUS_SCOPED_PATH = DATA_DIR / "corpus_scoped.jsonl"
CORPUS_IDS_PATH = DATA_DIR / "corpus_ids.json"
ANSWERS_TOY_PATH = DATA_DIR / "answers_toy.jsonl"
EVAL_TOY_PATH = DATA_DIR / "eval_toy.jsonl"
MANIFEST_PATH = DATA_DIR / "manifest.json"

HF_TRAIN_REPO = "Quark-LLM/SSP"
HF_TRAIN_FILENAME = "train_answers_random_hop_50000_proposer.jsonl"
HF_TEST_FILENAME = "test.jsonl"
HF_WIKI_REPO = "PeterJinGo/wiki-18-corpus"
HF_WIKI_FILENAME = "wiki-18.jsonl.gz"
WIKI_PATH = Path.home() / "wiki-18.jsonl.gz"

_ARTICLES = {"a", "an", "the"}
_WORD_CHAR = re.compile(r"\w")
_GENERIC_ANSWERS = frozenset({
    "yes", "no", "true", "false", "unknown", "none", "one", "two", "three",
    "four", "five", "time", "man", "woman", "people", "world", "life", "love",
    "good", "bad", "new", "old", "red", "blue", "green", "black", "white",
})


def normalize(s: str) -> str:
    if s is None:
        return ""
    s = re.sub(r"\s+", " ", s.strip().lower().rstrip(string.punctuation + " ")).strip()
    words = s.split(" ")
    if words and words[0] in _ARTICLES:
        words = words[1:]
    return " ".join(words).strip()


def read_train(path: str | Path) -> list[dict]:
    out, dropped = [], 0
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
                n = int(row["search_turns"])
            except (json.JSONDecodeError, KeyError, ValueError, TypeError):
                dropped += 1
                continue
            answer_raw = row.get("ground_truth", "")
            norm = normalize(answer_raw)
            if not norm or len(norm) > 60 or n not in (1, 2, 3):
                dropped += 1
                continue
            out.append({"answer": answer_raw, "n": n, "examples": row.get("sys_question_example", "")})
    if dropped:
        print(f"[read_train] dropped {dropped}/{dropped + len(out)} junk rows", file=sys.stderr)
    return out


def read_test(path: str | Path) -> list[dict]:
    out, skipped = [], 0
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            try:
                question = row["extra_info"]["question"]
                targets = row["reward_model"]["ground_truth"]["target"]
                source = row["data_source"]
            except KeyError:
                skipped += 1
                continue
            if not question or not targets:
                skipped += 1
                continue
            if source.startswith("searchR1_"):
                source = source[len("searchR1_"):]
            out.append({"question": question, "targets": list(targets), "source": source})
    if skipped:
        print(f"[read_test] skipped {skipped} malformed rows", file=sys.stderr)
    return out


def _open_maybe_gz(path: str | Path):
    p = str(path)
    return (gzip.open if p.endswith(".gz") else open)(p, "rt", encoding="utf-8", errors="replace")


def _iter_text_lines(path: str | Path) -> Iterator[str]:
    p = str(path)
    if tarfile.is_tarfile(p):
        with tarfile.open(p, "r|*") as archive:
            for member in archive:
                if not (member.isfile() and member.name.endswith((".jsonl", ".json"))):
                    continue
                print(f"[iter_wiki] reading {member.name} from tar archive {p}", file=sys.stderr, flush=True)
                raw = archive.extractfile(member)
                if raw is None:
                    continue
                for bline in raw:
                    yield bline.decode("utf-8", errors="replace")
        return
    with _open_maybe_gz(p) as f:
        yield from f


def iter_wiki(path: str | Path, max_bad_lines: int = 1000) -> Iterator[dict]:
    bad = 0
    for line in _iter_text_lines(path):
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            bad += 1
            if bad > max_bad_lines:
                raise ValueError(f"{bad} unparseable lines in {path}") from None
            continue
        if not isinstance(row, dict):
            continue
        if "title" in row and "text" in row:
            yield {"id": row.get("id"), "title": row["title"], "text": row["text"]}
        elif "contents" in row:
            title, _, text = row["contents"].partition("\n")
            title = title.strip()
            if len(title) >= 2 and title[0] == '"' and title[-1] == '"':
                title = title[1:-1]
            yield {"id": row.get("id"), "title": title, "text": text}
    if bad:
        print(f"[iter_wiki] skipped {bad} unparseable lines", file=sys.stderr, flush=True)


def _whole_word_match(entity_lower: str, text_lower: str) -> bool:
    return re.search(r"(?<!\w)" + re.escape(entity_lower) + r"(?!\w)", text_lower) is not None


def _build_text_matcher(patterns: list[str], use_automaton: bool | None = None):
    if use_automaton is None:
        try:
            import ahocorasick
            use_automaton = True
        except ImportError:
            use_automaton = False

    if not use_automaton:
        return lambda text_lower: [i for i, p in enumerate(patterns) if _whole_word_match(p, text_lower)]

    import ahocorasick

    by_pattern: dict[str, list[int]] = defaultdict(list)
    for i, p in enumerate(patterns):
        by_pattern[p].append(i)
    automaton = ahocorasick.Automaton()
    for p, idxs in by_pattern.items():
        automaton.add_word(p, (len(p), tuple(idxs)))
    automaton.make_automaton()

    def match_automaton(text_lower: str) -> list[int]:
        hits: set[int] = set()
        n = len(text_lower)
        for end, (length, idxs) in automaton.iter(text_lower):
            start = end - length + 1
            if start > 0 and _WORD_CHAR.match(text_lower[start - 1]):
                continue
            if end + 1 < n and _WORD_CHAR.match(text_lower[end + 1]):
                continue
            hits.update(idxs)
        return sorted(hits)

    return match_automaton


def scope_corpus(
    wiki_stream: Iterable[dict],
    answers: set[str],
    eval_targets: set[str],
    per_entity_cap: int = 20,
    n_distractors: int = 20_000,
    seed: int = 0,
    use_automaton: bool | None = None,
) -> tuple[list[dict], dict[str, int]]:
    rng = random.Random(seed)
    entities = sorted(answers | eval_targets)
    norm_to_entities: dict[str, list[str]] = defaultdict(list)
    text_candidates: list[tuple[str, str]] = []
    for e in entities:
        norm_to_entities[normalize(e)].append(e)
        e_lower = e.strip().lower()
        if len(e_lower) >= 4 and not e_lower.isdigit():
            text_candidates.append((e_lower, e))

    entity_slots: dict[str, list[str]] = defaultdict(list)
    entity_seen: dict[str, int] = defaultdict(int)
    docs_by_key: dict[str, dict] = {}
    ref_count: dict[str, int] = defaultdict(int)
    match_text = _build_text_matcher([e for e, _ in text_candidates], use_automaton)

    distractors: list[dict] = []
    seen_distractors = 0

    def add_entity_doc(raw_entity: str, doc_key: str, passage: dict) -> None:
        slots = entity_slots[raw_entity]
        if doc_key in slots or per_entity_cap <= 0:
            return
        entity_seen[raw_entity] += 1
        if len(slots) < per_entity_cap:
            slots.append(doc_key)
            docs_by_key.setdefault(doc_key, passage)
            ref_count[doc_key] += 1
            return
        j = rng.randint(0, entity_seen[raw_entity] - 1)
        if j < per_entity_cap:
            old_key = slots[j]
            slots[j] = doc_key
            docs_by_key.setdefault(doc_key, passage)
            ref_count[doc_key] += 1
            ref_count[old_key] -= 1
            if ref_count[old_key] <= 0:
                ref_count.pop(old_key, None)
                docs_by_key.pop(old_key, None)

    for n_seen, passage in enumerate(wiki_stream, start=1):
        if n_seen % 1_000_000 == 0:
            print(f"[scope] {n_seen:,} scanned, {len(docs_by_key):,} kept", file=sys.stderr, flush=True)
        pid = passage.get("id")
        key = pid if pid is not None else f"passage:{n_seen}"
        matched = set(norm_to_entities.get(normalize(passage.get("title", "")), ()))
        for idx in match_text(passage.get("text", "").lower()):
            matched.add(text_candidates[idx][1])

        if matched:
            for raw_entity in matched:
                add_entity_doc(raw_entity, key, passage)
        else:
            seen_distractors += 1
            if len(distractors) < n_distractors:
                distractors.append(passage)
            else:
                j = rng.randint(0, seen_distractors - 1)
                if j < n_distractors:
                    distractors[j] = passage

    return list(docs_by_key.values()) + distractors, {e: len(entity_slots.get(e, ())) for e in entities}


def build_index(corpus_path: str | Path, out_dir: str | Path,
                embed_name: str = "intfloat/e5-base-v2", force: bool = False,
                batch_size: int = 128, device: str | None = None) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    index_path = out_dir / "corpus.faiss"
    docs_path = out_dir / "docs.jsonl"
    if index_path.exists() and docs_path.exists() and not force:
        print(f"[build_index] {index_path} exists; skipping (--force to rebuild)", file=sys.stderr)
        return

    import faiss
    from sentence_transformers import SentenceTransformer

    with open(corpus_path, "r", encoding="utf-8") as f:
        passages = [json.loads(line) for line in f if line.strip()]
    if not passages:
        raise ValueError(f"No passages found in {corpus_path}")

    model = SentenceTransformer(embed_name, device=device)
    texts = [f"passage: {p.get('title', '')}\n{p.get('text', '')}" for p in passages]
    embeddings = model.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                              show_progress_bar=True, convert_to_numpy=True)

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    faiss.write_index(index, str(index_path))
    with open(docs_path, "w", encoding="utf-8") as f:
        for p in passages:
            f.write(json.dumps({"id": p.get("id"), "title": p.get("title", ""), "text": p.get("text", "")}) + "\n")
    print(f"[build_index] wrote {len(passages)} passages -> {out_dir}")


def _download(args: argparse.Namespace) -> None:
    from huggingface_hub import hf_hub_download

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy(hf_hub_download(HF_TRAIN_REPO, HF_TRAIN_FILENAME, repo_type="dataset"), TRAIN_PATH)
    shutil.copy(hf_hub_download(HF_TRAIN_REPO, HF_TEST_FILENAME, repo_type="dataset"), TEST_PATH)
    print(f"[download] wrote {TRAIN_PATH} and {TEST_PATH}")
    if args.skip_wiki:
        return

    wiki_dest = Path(args.wiki_out)
    if wiki_dest.exists() and not args.force:
        print(f"[download] {wiki_dest} exists; skipping", file=sys.stderr)
        return

    wiki_src = hf_hub_download(HF_WIKI_REPO, HF_WIKI_FILENAME, repo_type="dataset")
    wiki_dest.parent.mkdir(parents=True, exist_ok=True)
    if wiki_dest.exists() or wiki_dest.is_symlink():
        wiki_dest.unlink()
    try:
        wiki_dest.symlink_to(Path(wiki_src).resolve())
    except OSError:
        shutil.copy(wiki_src, wiki_dest)
    print(f"[download] ready -> {wiki_dest}")


def _scope(args: argparse.Namespace) -> None:
    train_rows = read_train(TRAIN_PATH)
    test_rows = read_test(TEST_PATH)
    answers = {row["answer"] for row in train_rows}
    if args.answer_sample and args.answer_sample < len(answers):
        answers = set(random.Random(args.seed).sample(sorted(answers), args.answer_sample))
    if args.eval_sources:
        wanted = {s.strip() for s in args.eval_sources.split(",") if s.strip()}
        test_rows = [r for r in test_rows if r["source"] in wanted]
    eval_targets = {t for row in test_rows for t in row["targets"]}

    kept, coverage = scope_corpus(
        iter_wiki(args.wiki), answers=answers, eval_targets=eval_targets,
        per_entity_cap=args.per_entity_cap, n_distractors=args.n_distractors, seed=args.seed,
    )
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with open(CORPUS_SCOPED_PATH, "w", encoding="utf-8") as f:
        for p in kept:
            f.write(json.dumps(p) + "\n")
    with open(CORPUS_IDS_PATH, "w", encoding="utf-8") as f:
        json.dump({"ids": [p.get("id") for p in kept], "coverage": coverage}, f)
    zero_cov = sum(1 for c in coverage.values() if c == 0)
    print(f"[scope] kept {len(kept)} passages ({zero_cov}/{len(coverage)} zero-coverage entities)")


def _freeze(args: argparse.Namespace) -> None:
    with open(CORPUS_IDS_PATH, "r", encoding="utf-8") as f:
        coverage = json.load(f)["coverage"]
    train_rows = read_train(TRAIN_PATH)
    test_rows = read_test(TEST_PATH)
    rng = random.Random(args.seed)

    seen_norms: set[str] = set()
    by_n: dict[int, list[dict]] = defaultdict(list)
    for r in train_rows:
        if coverage.get(r["answer"], 0) < 3:
            continue
        norm_a = normalize(r["answer"])
        if not norm_a or norm_a in seen_norms:
            continue
        if args.filter_generic_answers and (norm_a in _GENERIC_ANSWERS or (norm_a.isdigit() and len(norm_a) <= 2)):
            continue
        seen_norms.add(norm_a)
        by_n[r["n"]].append(r)
    for bucket in by_n.values():
        rng.shuffle(bucket)

    target_total = 800
    per_bucket = target_total // 3
    answers_toy = [r for n in (1, 2, 3) for r in by_n[n][:per_bucket]]
    if len(answers_toy) < target_total:
        leftover = [r for n in (1, 2, 3) for r in by_n[n][per_bucket:]]
        rng.shuffle(leftover)
        answers_toy.extend(leftover[:target_total - len(answers_toy)])

    toy_norms = {normalize(r["answer"]) for r in answers_toy}
    by_source: dict[str, list[dict]] = defaultdict(list)
    for r in test_rows:
        if r["source"] in ("nq", "hotpotqa"):
            if any(coverage.get(t, 0) >= 1 for t in r["targets"]) and all(
                normalize(t) not in toy_norms for t in r["targets"]
            ):
                by_source[r["source"]].append(r)
    for bucket in by_source.values():
        rng.shuffle(bucket)
    eval_toy = by_source["nq"][:150] + by_source["hotpotqa"][:150]

    for path, rows in ((ANSWERS_TOY_PATH, answers_toy), (EVAL_TOY_PATH, eval_toy)):
        with open(path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    manifest = {
        "seed": args.seed,
        "answers_toy_count": len(answers_toy),
        "eval_toy_count": len(eval_toy),
        "answers_toy_sha256": sha256_file(ANSWERS_TOY_PATH),
        "eval_toy_sha256": sha256_file(EVAL_TOY_PATH),
        "corpus_ids_sha256": sha256_file(CORPUS_IDS_PATH),
    }
    with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"[freeze] answers={len(answers_toy)} eval={len(eval_toy)} -> {MANIFEST_PATH}")


def _build_index_cmd(args: argparse.Namespace) -> None:
    build_index(CORPUS_SCOPED_PATH, args.out, embed_name=args.embed_name,
                force=args.force, batch_size=args.batch_size, device=args.device)


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m minissp.data")
    sub = parser.add_subparsers(dest="command", required=True)

    p_dl = sub.add_parser("download")
    p_dl.add_argument("--skip-wiki", action="store_true")
    p_dl.add_argument("--wiki-out", dest="wiki_out", default=str(WIKI_PATH))
    p_dl.add_argument("--force", action="store_true")
    p_dl.set_defaults(func=_download)

    p_scope = sub.add_parser("scope")
    p_scope.add_argument("--wiki", default=str(WIKI_PATH))
    p_scope.add_argument("--per-entity-cap", dest="per_entity_cap", type=int, default=20)
    p_scope.add_argument("--n-distractors", dest="n_distractors", type=int, default=20_000)
    p_scope.add_argument("--seed", type=int, default=0)
    p_scope.add_argument("--answer-sample", dest="answer_sample", type=int, default=0)
    p_scope.add_argument("--eval-sources", dest="eval_sources", default="")
    p_scope.set_defaults(func=_scope)

    p_freeze = sub.add_parser("freeze")
    p_freeze.add_argument("--seed", type=int, default=0)
    p_freeze.add_argument("--no-filter-generic", dest="filter_generic_answers", action="store_false", default=True)
    p_freeze.set_defaults(func=_freeze)

    p_idx = sub.add_parser("build-index")
    p_idx.add_argument("--out", required=True)
    p_idx.add_argument("--embed-name", dest="embed_name", default="intfloat/e5-base-v2")
    p_idx.add_argument("--batch-size", dest="batch_size", type=int, default=128)
    p_idx.add_argument("--device", default=None)
    p_idx.add_argument("--force", action="store_true")
    p_idx.set_defaults(func=_build_index_cmd)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
