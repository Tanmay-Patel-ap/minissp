from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

METRICS_COLUMNS: tuple[str, ...] = (
    "step", "attempt", "session_id",
    "t_propose", "t_verify", "t_solve", "t_judge", "t_update", "t_ckpt",
    "rule_pass_rate", "rag_verified_rate", "rag_pass_given_rule_pass",
    "rule_fail_reasons", "exact_turn_match_rate", "avg_question_words",
    "fresh_verified", "replay_filled", "dummy_filled",
    "solver_acc", "solver_acc_real", "proposer_mean_reward", "frac_groups_nonzero_var",
    "avg_turns_proposer", "avg_turns_solver",
    "format_valid_rate", "format_valid_proposer", "format_valid_solver",
    "proposer_samples_used", "solver_samples_used",
    "loss", "kl", "grad_norm", "skipped_update", "skip_reason", "judge_errors", "eval_acc",
)
_METRICS_KEYS = frozenset(METRICS_COLUMNS)

LATEST_NAME = "latest"
CKPT_DIRNAME = "ckpt"
MANIFEST_NAME = "manifest.json"
STATE_NAME = "state.json"
ADAPTER_DIRNAME = "adapter"
REPLAY_NAME = "replay.jsonl"
KEEP_LAST = 2
KEEP_EVERY = 10


class MetricsSchemaError(ValueError):
    pass


class ManifestError(RuntimeError):
    pass


class MetricsWriter:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def validate(row: dict) -> None:
        keys = set(row)
        missing = _METRICS_KEYS - keys
        extra = keys - _METRICS_KEYS
        if missing or extra:
            parts = []
            if missing:
                parts.append(f"missing columns {sorted(missing)}")
            if extra:
                parts.append(f"unknown columns {sorted(extra)}")
            raise MetricsSchemaError("; ".join(parts))

    def write(self, row: dict) -> None:
        self.validate(row)
        ordered = {k: row[k] for k in METRICS_COLUMNS}
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(ordered) + "\n")
            f.flush()
            os.fsync(f.fileno())

    def read_rows(self) -> list[dict]:
        if not self.path.exists():
            return []
        with open(self.path, "r", encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]

    def truncate_after(self, step: int) -> int:
        rows = self.read_rows()
        kept = [r for r in rows if r.get("step", 0) <= step]
        if len(kept) == len(rows):
            return 0
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            for r in kept:
                f.write(json.dumps(r) + "\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self.path)
        return len(rows) - len(kept)


def sha256_file(path: str | Path, chunk: int = 65536) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def atomic_write_text(path: str | Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _write_json_synced(path: Path, obj, **kwargs) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, **kwargs)
        f.flush()
        os.fsync(f.fileno())


def build_manifest(ckpt_dir: str | Path) -> dict:
    ckpt_dir = Path(ckpt_dir)
    files = {}
    for p in sorted(x for x in ckpt_dir.rglob("*") if x.is_file()):
        rel = p.relative_to(ckpt_dir).as_posix()
        if rel != MANIFEST_NAME:
            files[rel] = sha256_file(p)
    return {"files": files}


def verify_manifest(ckpt_dir: str | Path) -> None:
    ckpt_dir = Path(ckpt_dir)
    manifest_path = ckpt_dir / MANIFEST_NAME
    if not manifest_path.exists():
        raise ManifestError(f"no {MANIFEST_NAME} in {ckpt_dir}")
    with open(manifest_path, "r", encoding="utf-8") as f:
        recorded = json.load(f).get("files", {})
    actual = build_manifest(ckpt_dir)["files"]

    missing = sorted(set(recorded) - set(actual))
    unexpected = sorted(set(actual) - set(recorded))
    changed = sorted(k for k in set(recorded) & set(actual) if recorded[k] != actual[k])
    if missing or unexpected or changed:
        raise ManifestError(
            f"checkpoint {ckpt_dir} failed manifest verification: "
            f"missing={missing} unexpected={unexpected} changed={changed}"
        )


def step_dirname(step: int) -> str:
    return f"step_{step:05d}"


def ckpt_root(run_dir: str | Path) -> Path:
    return Path(run_dir) / CKPT_DIRNAME


def checkpoint_dir(run_dir: str | Path, step: int) -> Path:
    return ckpt_root(run_dir) / step_dirname(step)


def read_latest(run_dir: str | Path) -> int | None:
    path = Path(run_dir) / LATEST_NAME
    if not path.exists():
        return None
    text = path.read_text(encoding="utf-8").strip()
    return int(text) if text else None


def write_latest(run_dir: str | Path, step: int) -> None:
    atomic_write_text(Path(run_dir) / LATEST_NAME, f"{step:05d}\n")


def existing_steps(run_dir: str | Path) -> list[int]:
    root = ckpt_root(run_dir)
    if not root.exists():
        return []
    steps = []
    for p in root.iterdir():
        if p.is_dir() and p.name.startswith("step_"):
            try:
                steps.append(int(p.name[len("step_"):]))
            except ValueError:
                continue
    return sorted(steps)


def prune_checkpoints(run_dir: str | Path, keep_last: int = KEEP_LAST,
                      keep_every: int = KEEP_EVERY) -> list[int]:
    steps = existing_steps(run_dir)
    keep = set(steps[-keep_last:]) if keep_last > 0 else set()
    if keep_every > 0:
        keep |= {s for s in steps if s % keep_every == 0}
    deleted = []
    for s in steps:
        if s not in keep:
            shutil.rmtree(checkpoint_dir(run_dir, s), ignore_errors=True)
            deleted.append(s)
    return deleted


def capture_rng_state() -> dict:
    import random
    import torch

    state = {"python": random.getstate(), "torch": torch.get_rng_state()}
    try:
        import numpy as np
        state["numpy"] = np.random.get_state()
    except Exception:
        pass
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: dict) -> None:
    import random
    import torch

    if "python" in state:
        random.setstate(state["python"])
    if "torch" in state:
        torch.set_rng_state(state["torch"])
    if "numpy" in state:
        try:
            import numpy as np
            np.random.set_state(state["numpy"])
        except Exception:
            pass
    if "torch_cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def _replay_rows(replay) -> list[dict]:
    if replay is None:
        return []
    if hasattr(replay, "serialize"):
        return list(replay.serialize())
    return [
        dataclasses.asdict(item) if dataclasses.is_dataclass(item) and not isinstance(item, type) else dict(item)
        for item in replay
    ]


def save_checkpoint(run_dir: str | Path, model, optimizer, scaler,
                    rng_state: dict | None, replay, state: dict) -> Path:
    import torch

    if "step" not in state:
        raise ValueError("checkpoint state must include 'step'")
    step = int(state["step"])

    run_dir = Path(run_dir)
    ckpt_dir = checkpoint_dir(run_dir, step)
    tmp_dir = ckpt_dir.with_name(".tmp_" + ckpt_dir.name)
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    if model is not None:
        model.save_pretrained(str(tmp_dir / ADAPTER_DIRNAME))
    if optimizer is not None:
        torch.save(optimizer.state_dict(), tmp_dir / "optimizer.pt")
    if scaler is not None:
        torch.save(scaler.state_dict(), tmp_dir / "scaler.pt")
    if rng_state is not None:
        torch.save(rng_state, tmp_dir / "rng.pt")

    with open(tmp_dir / REPLAY_NAME, "w", encoding="utf-8") as f:
        for row in _replay_rows(replay):
            f.write(json.dumps(row) + "\n")
        f.flush()
        os.fsync(f.fileno())
    _write_json_synced(tmp_dir / STATE_NAME, state, indent=2, sort_keys=True, default=str)
    _write_json_synced(tmp_dir / MANIFEST_NAME, build_manifest(tmp_dir), indent=2, sort_keys=True)

    if ckpt_dir.exists():
        shutil.rmtree(ckpt_dir)
    os.replace(tmp_dir, ckpt_dir)
    write_latest(run_dir, step)
    prune_checkpoints(run_dir)
    return ckpt_dir


def resolve_checkpoint_dir(path: str | Path) -> Path:
    path = Path(path)
    if (path / MANIFEST_NAME).exists():
        return path
    step = read_latest(path)
    if step is None:
        raise FileNotFoundError(f"{path} has neither {MANIFEST_NAME} nor `{LATEST_NAME}`")
    return checkpoint_dir(path, step)


def load_checkpoint(path: str | Path, map_location: str = "cpu") -> dict:
    import torch

    ckpt_dir = resolve_checkpoint_dir(path)
    verify_manifest(ckpt_dir)
    with open(ckpt_dir / STATE_NAME, "r", encoding="utf-8") as f:
        state = json.load(f)

    replay_path = ckpt_dir / REPLAY_NAME
    replay = (
        [json.loads(line) for line in replay_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if replay_path.exists() else []
    )

    def maybe_load(name: str):
        p = ckpt_dir / name
        return torch.load(p, map_location=map_location, weights_only=False) if p.exists() else None

    adapter_dir = ckpt_dir / ADAPTER_DIRNAME
    return {
        "dir": ckpt_dir,
        "step": int(state.get("step", 0)),
        "state": state,
        "replay": replay,
        "adapter_dir": adapter_dir if adapter_dir.exists() else None,
        "optimizer": maybe_load("optimizer.pt"),
        "scaler": maybe_load("scaler.pt"),
        "rng_state": maybe_load("rng.pt"),
    }


def git_sha(repo_dir: str | Path | None = None) -> str:
    root = Path(repo_dir) if repo_dir else Path(__file__).resolve().parent.parent
    try:
        out = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"],
                             capture_output=True, text=True, timeout=10)
        return out.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def config_hash(cfg) -> str:
    payload = json.dumps(dataclasses.asdict(cfg), sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def index_sha(index_dir: str | Path) -> str:
    root = Path(index_dir)
    faiss_path = root / "corpus.faiss"
    if not faiss_path.exists():
        return "unknown"
    h = hashlib.sha256(sha256_file(faiss_path).encode("utf-8"))
    docs_path = root / "docs.jsonl"
    if docs_path.exists():
        h.update(sha256_file(docs_path).encode("utf-8"))
    return h.hexdigest()[:16]


def gpu_name() -> str:
    try:
        import torch
        if torch.cuda.is_available():
            return torch.cuda.get_device_name(0)
    except Exception:
        pass
    return "cpu"


def read_jsonl(path: str | Path, limit: int | None = None) -> list[dict]:
    rows: list[dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
            if limit is not None and len(rows) >= limit:
                break
    return rows
