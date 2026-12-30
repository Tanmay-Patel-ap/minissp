from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

from minissp.config import add_config_args, config_from_namespace
from minissp.data import EVAL_TOY_PATH
from minissp.judge import JudgeParseError
from minissp.prompts import solver_prompt
from minissp.rollout import run_trajectories, traj_tag

BOOTSTRAP_RESAMPLES = 1000
EVAL_BATCH = 16


def bootstrap_ci(values: list[float], n_resamples: int = BOOTSTRAP_RESAMPLES,
                 alpha: float = 0.05, seed: int = 0) -> tuple[float, float]:
    if not values:
        return (0.0, 0.0)
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_resamples))
    return (
        means[round((alpha / 2) * (n_resamples - 1))],
        means[round((1 - alpha / 2) * (n_resamples - 1))],
    )


def mcnemar_exact(preds_a: list[dict], preds_b: list[dict]) -> dict:
    if len(preds_a) != len(preds_b):
        raise ValueError(f"paired eval length mismatch: {len(preds_a)} vs {len(preds_b)}")
    b = sum(1 for ra, rb in zip(preds_a, preds_b) if not ra.get("correct") and rb.get("correct"))
    c = sum(1 for ra, rb in zip(preds_a, preds_b) if ra.get("correct") and not rb.get("correct"))
    n = b + c
    p_val = 1.0 if n == 0 else min(1.0, 2.0 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) * (0.5 ** n))
    return {"n_pairs": len(preds_a), "b_wrong_to_right": b, "c_right_to_wrong": c, "net": b - c, "p_value": p_val}


class _GreedyModel:
    def __init__(self, model):
        self._model = model

    def __getattr__(self, name):
        return getattr(self._model, name)

    def generate(self, *args, **kwargs):
        kwargs = dict(kwargs)
        kwargs["do_sample"] = False
        kwargs.pop("temperature", None)
        kwargs.pop("top_p", None)
        return self._model.generate(*args, **kwargs)


def run(model, tok, retriever, judge, cfg, eval_rows: list[dict],
        step: int = 0, run_dir=None, out_path=None) -> dict:
    import torch

    was_training = getattr(model, "training", False)
    if hasattr(model, "eval"):
        model.eval()
    greedy = _GreedyModel(model)

    correct: list[float] = []
    sources: list[str] = []
    per_question: list[dict] = []
    judge_errors = 0
    format_valid = 0
    total = 0

    with torch.no_grad():
        for start in range(0, len(eval_rows), EVAL_BATCH):
            chunk = eval_rows[start:start + EVAL_BATCH]
            trajs = run_trajectories(greedy, tok, retriever, [solver_prompt(r["question"]) for r in chunk], "solver", cfg)
            total += len(trajs)
            format_valid += sum(1 for t in trajs if t.format_valid)

            live = [i for i, t in enumerate(trajs) if t.format_valid and traj_tag(t, "answer").strip()]
            verdicts = {}
            if live:
                qs = [chunk[i]["question"] for i in live]
                ts = [list(chunk[i]["targets"]) for i in live]
                ps = [traj_tag(trajs[i], "answer") for i in live]
                try:
                    results = judge.is_correct(qs, ts, ps)
                except JudgeParseError:
                    results = []
                    for q, t, p in zip(qs, ts, ps):
                        try:
                            results.append(bool(judge.is_correct(q, t, p)))
                        except JudgeParseError:
                            results.append(False)
                            judge_errors += 1
                verdicts = dict(zip(live, results))

            for i, row in enumerate(chunk):
                traj = trajs[i]
                is_ok = bool(verdicts.get(i))
                src = row.get("source", "unknown")
                correct.append(1.0 if is_ok else 0.0)
                sources.append(src)
                per_question.append({
                    "index": start + i,
                    "source": src,
                    "question": row["question"],
                    "targets": list(row["targets"]),
                    "prediction": traj_tag(traj, "answer"),
                    "format_valid": bool(traj.format_valid),
                    "turns_used": int(traj.turns_used),
                    "correct": is_ok,
                })

    if was_training and hasattr(model, "train"):
        model.train()

    valid_vals = [1.0 if r["correct"] else 0.0 for r in per_question if r["format_valid"]]
    by_source = {}
    for source in sorted(set(sources)):
        rs = [r for r in per_question if r["source"] == source]
        fvs = [r for r in rs if r["format_valid"]]
        by_source[source] = {
            "n": len(rs),
            "acc": sum(1.0 if r["correct"] else 0.0 for r in rs) / max(1, len(rs)),
            "format_valid_rate": len(fvs) / max(1, len(rs)),
            "acc_if_format_valid": sum(1.0 if r["correct"] else 0.0 for r in fvs) / max(1, len(fvs)),
            "avg_turns": sum(r["turns_used"] for r in rs) / max(1, len(rs)),
        }

    lo, hi = bootstrap_ci(correct, seed=cfg.seed)
    result = {
        "step": step,
        "n": len(correct),
        "acc": sum(correct) / max(1, len(correct)),
        "acc_if_format_valid": sum(valid_vals) / max(1, len(valid_vals)),
        "ci95": [lo, hi],
        "judge_errors": judge_errors,
        "format_valid_rate": format_valid / max(1, total),
        "avg_turns": sum(r["turns_used"] for r in per_question) / max(1, total),
        "by_source": by_source,
        "predictions": per_question,
    }
    if out_path is None and run_dir is not None:
        out_path = Path(run_dir) / f"eval_step_{step}.json"
    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def _read_jsonl(path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m minissp.eval")
    add_config_args(parser)
    parser.add_argument("--step", type=int, default=0)
    parser.add_argument("--runs-root", dest="runs_root", default="runs")
    parser.add_argument("--index-dir", dest="index_dir", default=None)
    parser.add_argument("--eval-file", dest="eval_file", default=str(EVAL_TOY_PATH))
    parser.add_argument("--compare", nargs=2, metavar=("EVAL_A", "EVAL_B"))
    args = parser.parse_args(argv)

    if args.compare:
        a = json.loads(Path(args.compare[0]).read_text(encoding="utf-8"))
        b = json.loads(Path(args.compare[1]).read_text(encoding="utf-8"))
        print(json.dumps({
            "step_a": a.get("step"), "acc_a": a.get("acc"),
            "step_b": b.get("step"), "acc_b": b.get("acc"),
            "delta": b.get("acc", 0.0) - a.get("acc", 0.0),
            **mcnemar_exact(a["predictions"], b["predictions"]),
        }, indent=2))
        return

    cfg = config_from_namespace(args)
    import torch

    from minissp.judge import Judge
    from minissp.retrieval import Retriever
    from minissp.runtime import checkpoint_dir, verify_manifest
    from minissp.train import build_policy

    device = "cuda" if torch.cuda.is_available() else "cpu"
    index_dir = args.index_dir or str(Path(cfg.drive_root) / "index")
    run_dir = Path(args.runs_root) / cfg.run_id
    adapter_dir = None
    if args.step > 0:
        ckpt = checkpoint_dir(run_dir, args.step)
        verify_manifest(ckpt)
        adapter_dir = ckpt / "adapter"

    model, tok = build_policy(cfg, device=device, adapter_dir=adapter_dir, wrap_lora=(args.step > 0))
    retriever = Retriever(index_dir, cfg.embed_name).load()
    if cfg.judge_backend == "ollama":
        from minissp.ollama_backend import OllamaJudge
        judge = OllamaJudge(model=cfg.ollama_model, base_url=cfg.ollama_url)
    else:
        judge = Judge(cfg.judge_name, device=cfg.judge_device or device).load()

    result = run(model, tok, retriever, judge, cfg, _read_jsonl(args.eval_file), step=args.step, run_dir=run_dir)
    print(
        f"[eval] step {result['step']}  acc={result['acc']:.3f} "
        f"(if_valid={result['acc_if_format_valid']:.3f}) "
        f"95% CI [{result['ci95'][0]:.3f}, {result['ci95'][1]:.3f}]  "
        f"n={result['n']}  format_valid_rate={result['format_valid_rate']:.3f}"
    )


if __name__ == "__main__":
    main()
