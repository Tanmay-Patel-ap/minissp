from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from minissp.config import Config
from minissp.judge import parse_answer
from minissp.ollama_backend import OllamaClient, OllamaJudge, run_ollama_trajectories
from minissp.prompts import get_proposer_prompt, rag_solver_prompt, solver_no_search_prompt, solver_prompt
from minissp.retrieval import format_information
from minissp.rollout import build_rag_materials, rag_verify_batch, rule_filter, traj_tag

FIXTURE_CORPUS = [
    {"id": "1", "title": "Ada Lovelace",
     "text": "Augusta Ada King, Countess of Lovelace (1815-1852), was an English mathematician who collaborated with Charles Babbage on the Analytical Engine and wrote the first published algorithm intended for a machine."},
    {"id": "2", "title": "Charles Babbage",
     "text": "Charles Babbage (1791-1871) was an English polymath who originated the concept of a digital programmable computer and served as Lucasian Professor of Mathematics at the University of Cambridge from 1828 to 1839."},
    {"id": "3", "title": "Marie Curie",
     "text": "Marie Sklodowska Curie (1867-1934) was a Polish-French physicist and chemist who discovered polonium and radium. She became the first woman to win a Nobel Prize and worked at the University of Paris with her husband Pierre Curie."},
    {"id": "4", "title": "Pierre Curie",
     "text": "Pierre Curie (1859-1906) was a French physicist who pioneered research in piezoelectricity and magnetism. In 1895 he married a fellow scientist in Paris and shared the 1903 Nobel Prize in Physics with Henri Becquerel."},
    {"id": "5", "title": "Rosalind Franklin",
     "text": "Rosalind Elsie Franklin (1920-1958) was a British chemist whose X-ray diffraction images, notably Photo 51, were critical to understanding the double-helix structure of DNA. She conducted this work at King's College London."},
    {"id": "6", "title": "Photo 51",
     "text": "Photo 51 is the nickname given to an X-ray diffraction image of crystallized DNA taken by Raymond Gosling in May 1952 while working as a PhD student under the supervision of a British chemist at King's College London."},
    {"id": "7", "title": "King's College London",
     "text": "King's College London is a public research university founded by King George IV and the Duke of Wellington in 1829 on the Strand in central London."},
    {"id": "8", "title": "Guido van Rossum",
     "text": "Guido van Rossum is a Dutch programmer best known as the creator of the Python programming language, which he began developing at Centrum Wiskunde & Informatica (CWI) in the Netherlands in 1989."},
    {"id": "9", "title": "Python (programming language)",
     "text": "Python is a high-level, general-purpose programming language first released in 1991. Its design philosophy emphasizes code readability with significant indentation, created at CWI in Amsterdam."},
    {"id": "10", "title": "Centrum Wiskunde & Informatica",
     "text": "Centrum Wiskunde & Informatica (CWI) is the national research institute for mathematics and computer science in the Netherlands, located at Amsterdam Science Park."},
    {"id": "11", "title": "Mary Shelley",
     "text": "Mary Wollstonecraft Shelley (1797-1851) was an English novelist who wrote the Gothic novel Frankenstein, published anonymously in 1818. Her mother was the philosopher Mary Wollstonecraft."},
    {"id": "12", "title": "Frankenstein",
     "text": "Frankenstein; or, The Modern Prometheus is an 1818 novel conceived during a rainy summer at Villa Diodati on Lake Geneva alongside Lord Byron and John Polidori."},
    {"id": "13", "title": "Villa Diodati",
     "text": "Villa Diodati is a mansion in Cologny overlooking Lake Geneva in Switzerland, rented by Lord Byron during the Year Without a Summer in 1816."},
    {"id": "14", "title": "Katherine Johnson",
     "text": "Katherine Johnson (1918-2020) was an American mathematician at NASA whose orbital mechanics calculations were critical to the success of John Glenn's Friendship 7 mission in 1962."},
    {"id": "15", "title": "Friendship 7",
     "text": "Friendship 7 was the Mercury-Atlas 6 spacecraft that carried John Glenn into Earth orbit on February 20, 1962, becoming the first American orbital spaceflight."},
    {"id": "16", "title": "Mount Everest",
     "text": "Mount Everest is Earth's highest mountain above sea level, located in the Mahalangur Himal sub-range of the Himalayas on the border between Nepal and Tibet."},
    {"id": "17", "title": "Pacific Ocean",
     "text": "The Pacific Ocean is the largest and deepest of Earth's five oceanic divisions, stretching from the Arctic Ocean in the north to the Southern Ocean in the south."},
    {"id": "18", "title": "Louvre",
     "text": "The Louvre Museum in Paris, France, is the world's most-visited art museum and houses the Mona Lisa by Leonardo da Vinci."},
    {"id": "19", "title": "Apollo 11",
     "text": "Apollo 11 was the American spaceflight launched by a Saturn V rocket in July 1969 that first landed humans, Neil Armstrong and Buzz Aldrin, on the Moon."},
    {"id": "20", "title": "Saturn V",
     "text": "The Saturn V was an American super heavy-lift launch vehicle developed by NASA under the direction of Wernher von Braun in Huntsville, Alabama."},
]

SEED_TARGETS = [
    {"answer": "Ada Lovelace", "n": 2, "examples": "Which composer wrote the opera performed at the theater built in 1875?"},
    {"answer": "Marie Curie", "n": 2, "examples": "Which physicist married the researcher who discovered piezoelectricity?"},
    {"answer": "Rosalind Franklin", "n": 2, "examples": "Who supervised the PhD student behind the 1952 DNA image at the Strand university?"},
    {"answer": "Guido van Rossum", "n": 2, "examples": "Who created the 1991 language developed at Amsterdam Science Park?"},
    {"answer": "Mary Shelley", "n": 2, "examples": "Who wrote the 1818 novel conceived at the Geneva mansion rented in 1816?"},
    {"answer": "Katherine Johnson", "n": 2, "examples": "Which NASA mathematician computed trajectories for the first US orbital flight?"},
]


class KeywordRetriever:
    def __init__(self, docs: list[dict]) -> None:
        self.docs = docs

    @staticmethod
    def _tokens(s: str) -> set[str]:
        return {w for w in re.findall(r"[a-z0-9]+", s.lower()) if len(w) >= 2}

    def search(self, queries: list[str], topk: int = 3) -> list[list[dict]]:
        out = []
        for q in queries:
            qtok = self._tokens(q)
            scored = sorted(
                ((2.0 * len(qtok & self._tokens(d["title"])) + len(qtok & self._tokens(d["text"])), d) for d in self.docs),
                key=lambda x: x[0], reverse=True,
            )
            out.append([{**d, "score": float(score)} for score, d in scored[:topk]])
        return out

    def sample_pool(self, n: int = 10, seed: int = 0) -> list[dict]:
        return [dict(d) for d in random.Random(seed).sample(self.docs, min(n, len(self.docs)))]


def run_arm(version: str, client: OllamaClient, judge: OllamaJudge,
            retriever: KeywordRetriever, rows: list[dict], cfg: Config,
            noise_docs: int) -> dict:
    prompts = [get_proposer_prompt(r["answer"], r["n"], r["examples"], version=version) for r in rows]
    trajs = run_ollama_trajectories(client, retriever, prompts, "proposer", cfg, temperature=0.3)
    pool = retriever.sample_pool(10, seed=0)

    reasons: dict[str, int] = {}
    passing_idx, passing_items, results = [], [], []
    legacy_pass = 0

    for i, (traj, row) in enumerate(zip(trajs, rows)):
        q_txt = traj_tag(traj, "question")
        if rule_filter(traj, row["answer"])[0]:
            legacy_pass += 1
        ok, reason = rule_filter(
            traj, row["answer"],
            expected_n=row["n"] if version == "v2" else None,
            require_answer_in_docs=True,
            allow_partial_answer_leak=False,
        )
        reasons[reason] = reasons.get(reason, 0) + 1
        if ok:
            passing_idx.append(i)
            passing_items.append((q_txt, row["answer"], traj.docs_seen))
        results.append({
            "answer": row["answer"], "n": row["n"], "turns_used": traj.turns_used,
            "format_valid": traj.format_valid, "question": q_txt,
            "rule_ok": ok, "rule_reason": reason, "rag_verified": False,
            "solver_with_search_ok": None, "parametric_leak": None, "raw_text": traj.text,
        })

    verified = rag_verify_batch(
        passing_items, pool, judge, k_noise=noise_docs, rng=random.Random(0),
        max_evidence_docs=5, double_check=(version == "v2"),
    )
    ver_indices = []
    for idx, ok in zip(passing_idx, verified):
        results[idx]["rag_verified"] = ok
        if ok:
            ver_indices.append(idx)

    if ver_indices:
        s_trajs = run_ollama_trajectories(
            client, retriever, [solver_prompt(results[i]["question"]) for i in ver_indices],
            "solver", cfg, temperature=0.0,
        )
        for i, st in zip(ver_indices, s_trajs):
            pred = traj_tag(st, "answer")
            results[i]["solver_with_search_ok"] = bool(
                pred and judge.is_correct(results[i]["question"], [results[i]["answer"]], pred)
            )
            ns_pred = parse_answer(
                client.chat(solver_no_search_prompt(results[i]["question"]), temperature=0.0, max_new_tokens=48),
                allow_plain=True,
            )
            results[i]["parametric_leak"] = bool(
                ns_pred and judge.is_correct(results[i]["question"], [results[i]["answer"]], ns_pred)
            )

    n = max(1, len(rows))
    hard_pass = len(passing_idx)
    rag_ok = len(ver_indices)
    return {
        "version": version, "noise_docs": noise_docs, "n": len(rows),
        "format_valid_rate": round(sum(r["format_valid"] for r in results) / n, 3),
        "legacy_rule_pass_rate": round(legacy_pass / n, 3),
        "hard_rule_pass_rate": round(hard_pass / n, 3),
        "rag_verified_rate": round(rag_ok / n, 3),
        "rag_pass_given_rule_pass": round(rag_ok / max(1, hard_pass), 3),
        "reasons": reasons, "samples": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="qwen2.5:3b-instruct")
    parser.add_argument("--url", default="http://localhost:11434")
    parser.add_argument("--n", type=int, default=6)
    parser.add_argument("--noise-docs", dest="noise_docs", type=int, default=2)
    parser.add_argument("--out-dir", dest="out_dir", default="runs/ollama_bench")
    args = parser.parse_args()

    cfg = Config(run_id="ollama-bench", noise_docs=args.noise_docs,
                 ollama_model=args.model, ollama_url=args.url)
    client = OllamaClient(model=args.model, base_url=args.url)
    judge = OllamaJudge(model=args.model, base_url=args.url)
    retriever = KeywordRetriever(FIXTURE_CORPUS)
    rows = SEED_TARGETS[:args.n]

    preseed_ab = {}
    for preseed in (True, False):
        hits = 0
        for row in rows:
            mats = build_rag_materials(
                retriever.search([row["answer"]], topk=2)[0],
                retriever.sample_pool(8, seed=1), args.noise_docs, random.Random(1),
            )
            q_probe = f"Who is described in the document titled {row['answer']}?"
            pred = parse_answer(
                client.chat(rag_solver_prompt(q_probe, format_information(mats, max_words=150), preseed_tag=preseed),
                            temperature=0.0, max_new_tokens=64),
                allow_plain=True,
            )
            if pred and judge.is_correct(q_probe, [row["answer"]], pred):
                hits += 1
        preseed_ab[f"preseed_tag={preseed}"] = round(hits / max(1, len(rows)), 3)

    v1 = run_arm("v1", client, judge, retriever, rows, cfg, args.noise_docs)
    v2 = run_arm("v2", client, judge, retriever, rows, cfg, args.noise_docs)
    summary = {
        "model": args.model, "preseed_ab": preseed_ab,
        "v1": {k: v for k, v in v1.items() if k != "samples"},
        "v2": {k: v for k, v in v2.items() if k != "samples"},
    }
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "v1_samples.jsonl").write_text("\n".join(json.dumps(r) for r in v1["samples"]) + "\n", encoding="utf-8")
    (out_dir / "v2_samples.jsonl").write_text("\n".join(json.dumps(r) for r in v2["samples"]) + "\n", encoding="utf-8")

    print(json.dumps(summary, indent=2))
    for s in v2["samples"]:
        print(f"[{s['rule_reason']} | rag={s['rag_verified']} | search_ok={s['solver_with_search_ok']} | no_search_leak={s['parametric_leak']}] {s['answer']} -> {s['question']}")


if __name__ == "__main__":
    main()
