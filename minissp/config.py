import argparse
import dataclasses
import typing
from dataclasses import dataclass


@dataclass
class Config:
    run_id: str
    seed: int = 0
    policy_name: str = "Qwen/Qwen2.5-1.5B-Instruct"
    policy_4bit: bool = False
    judge_name: str = "Qwen/Qwen2.5-3B-Instruct"
    embed_name: str = "intfloat/e5-base-v2"
    judge_device: str = ""
    judge_backend: str = "hf"
    ollama_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:3b-instruct"
    rag_solver: str = "judge"
    proposer_reward: str = "intermediate_difficulty"
    proposer_prompt_version: str = "v2"
    proposer_loss_weight: float = 1.0
    batch_answers: int = 8
    n_solver: int = 4
    rollout_batch_size: int = 8
    max_turns_proposer: int = 3
    max_turns_solver: int = 3
    topk: int = 3
    max_doc_words: int = 150
    max_rag_docs: int = 5
    noise_docs: int = 2
    enforce_exact_turns: bool = False
    require_answer_in_docs: bool = True
    allow_partial_answer_leak: bool = False
    filter_parametric_leaks: bool = False
    double_check_rag: bool = False
    max_empty_attempts: int = 30
    max_new_tokens_per_turn: int = 384
    max_total_tokens: int = 3072
    lora_r: int = 16
    lora_alpha: int = 32
    lr: float = 2e-5
    kl_beta: float = 0.01
    replay_reset_every: int = 10
    eval_every: int = 10
    drive_root: str = "."


def _flag_for(name: str) -> str:
    return "--" + name.replace("_", "-")


def add_config_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    hints = typing.get_type_hints(Config)
    for f in dataclasses.fields(Config):
        annotated = hints.get(f.name, str)
        kwargs: dict = {"dest": f.name, "default": None}
        if annotated is bool:
            kwargs["action"] = argparse.BooleanOptionalAction
        else:
            kwargs["type"] = annotated if annotated in (int, float, str) else str
            kwargs["metavar"] = f.name.upper()
        default = f.default if f.default is not dataclasses.MISSING else None
        kwargs["help"] = f"override Config.{f.name}" + (
            f" (default: {default!r})" if default is not None else " (required)"
        )
        parser.add_argument(_flag_for(f.name), **kwargs)
    return parser


def build_parser(prog: str | None = None) -> argparse.ArgumentParser:
    return add_config_args(argparse.ArgumentParser(prog=prog))


def config_from_namespace(args: argparse.Namespace) -> Config:
    names = {f.name for f in dataclasses.fields(Config)}
    overrides = {
        k: v for k, v in vars(args).items() if k in names and v is not None
    }
    if "run_id" not in overrides:
        raise SystemExit("--run-id is required")
    return Config(**overrides)


def parse_args(argv: list[str] | None = None, prog: str | None = None) -> Config:
    return config_from_namespace(build_parser(prog).parse_args(argv))
