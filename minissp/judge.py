from __future__ import annotations

import re

from minissp.prompts import judge_prompt, rag_solver_prompt
from minissp.retrieval import format_information

VERDICTS = {"Correct", "Wrong"}
_ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL | re.IGNORECASE)
_ANSWER_CLOSE_RE = re.compile(r"^(.*?)</answer>", re.DOTALL | re.IGNORECASE)
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_LABEL_PREFIX_RE = re.compile(r"^(?:verdict|answer)\s*:\s*", re.IGNORECASE)
_ABSTENTION_ANSWERS = frozenset({"", "unknown", "none", "n/a", "not specified", "cannot determine"})


class JudgeParseError(Exception):
    pass


def parse_verdict(text: str) -> bool:
    tokens = _LABEL_PREFIX_RE.sub("", (text or "").strip()).split()
    if not tokens:
        raise JudgeParseError("judge produced an empty completion")
    first = tokens[0].strip(".,:;!?'\"*")
    for verdict in VERDICTS:
        if first.lower() == verdict.lower():
            return verdict == "Correct"
    raise JudgeParseError(
        f"judge first token {first!r} is not one of {sorted(VERDICTS)} "
        f"(full completion: {text.strip()[:120]!r})"
    )


def parse_answer(text: str, allow_plain: bool = False) -> str:
    text = text or ""
    match = _ANSWER_RE.search(text) or _ANSWER_CLOSE_RE.search(text)
    if match:
        return match.group(1).strip()
    if allow_plain:
        cleaned = _THINK_BLOCK_RE.sub("", text).strip()
        if cleaned and "<" not in cleaned:
            first_line = cleaned.splitlines()[0].strip().strip(".")
            if 0 < len(first_line) <= 120:
                return first_line
    return ""


def build_nf4_config(double_quant: bool = True):
    import torch
    from transformers import BitsAndBytesConfig

    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=double_quant,
        bnb_4bit_compute_dtype=torch.float16,
    )


def build_judge(cfg, device: str):
    if cfg.judge_backend == "ollama":
        from minissp.ollama_backend import OllamaJudge
        return OllamaJudge(model=cfg.ollama_model, base_url=cfg.ollama_url)
    return Judge(cfg.judge_name, device=cfg.judge_device or device).load()


class Judge:
    def __init__(self, name: str = "Qwen/Qwen2.5-3B-Instruct", device: str = "cuda",
                 max_batch: int = 8) -> None:
        self.name = name
        self.device = device
        self.max_batch = max(1, int(max_batch))
        self.model = None
        self.tok = None

    def is_loaded(self) -> bool:
        return self.model is not None and self.tok is not None

    def load(self) -> Judge:
        if self.is_loaded():
            return self

        from transformers import AutoModelForCausalLM, AutoTokenizer

        quant_config = build_nf4_config(double_quant=False)
        self.tok = AutoTokenizer.from_pretrained(self.name, padding_side="left")
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            self.name,
            quantization_config=quant_config,
            device_map=self.device,
        )
        self.model.eval()
        return self

    def _render(self, prompt: str) -> str:
        return self.tok.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )

    def _generate(self, prompts: list[str], max_new_tokens: int,
                  temperature: float = 0.0) -> list[str]:
        if not self.is_loaded():
            raise RuntimeError("Judge.load() must be called before generating")
        if not prompts:
            return []

        import torch

        outputs: list[str] = []
        do_sample = temperature > 0.0
        for start in range(0, len(prompts), self.max_batch):
            chunk = prompts[start:start + self.max_batch]
            rendered = [self._render(p) for p in chunk]
            batch = self.tok(rendered, return_tensors="pt", padding=True,
                             add_special_tokens=False).to(self.model.device)
            gen_kwargs = {
                "max_new_tokens": max_new_tokens,
                "do_sample": do_sample,
                "pad_token_id": self.tok.pad_token_id,
            }
            if do_sample:
                gen_kwargs["temperature"] = temperature
            with torch.no_grad():
                out = self.model.generate(**batch, **gen_kwargs)
            prompt_len = batch["input_ids"].shape[1]
            outputs.extend(self.tok.batch_decode(out[:, prompt_len:], skip_special_tokens=True))
        return outputs

    def is_correct(self, question, targets, prediction):
        single = isinstance(question, str)
        questions = [question] if single else list(question)
        target_lists = [targets] if single else list(targets)
        predictions = [prediction] if single else list(prediction)
        if not (len(questions) == len(target_lists) == len(predictions)):
            raise ValueError(
                f"is_correct got mismatched batch sizes: {len(questions)}, "
                f"{len(target_lists)}, {len(predictions)}"
            )

        verdicts = [False] * len(questions)
        live_idx: list[int] = []
        prompts: list[str] = []
        for i, (q, t, p) in enumerate(zip(questions, target_lists, predictions)):
            if (p or "").strip().lower() in _ABSTENTION_ANSWERS:
                continue
            live_idx.append(i)
            prompts.append(judge_prompt(q, list(t), p))

        if prompts:
            for i, c in zip(live_idx, self._generate(prompts, max_new_tokens=8)):
                verdicts[i] = parse_verdict(c)
        return verdicts[0] if single else verdicts

    def rag_solve(self, question, docs, max_doc_words: int | None = 150,
                  temperature: float = 0.0):
        single = isinstance(question, str)
        questions = [question] if single else list(question)
        doc_lists = [docs] if single else list(docs)
        if len(questions) != len(doc_lists):
            raise ValueError(
                f"rag_solve got mismatched batch sizes: {len(questions)}, {len(doc_lists)}"
            )

        prompts = [
            rag_solver_prompt(q, format_information(d, max_words=max_doc_words))
            for q, d in zip(questions, doc_lists)
        ]
        completions = (
            self._generate(prompts, max_new_tokens=256, temperature=temperature)
            if temperature > 0.0
            else self._generate(prompts, max_new_tokens=256)
        )
        answers = [parse_answer(c, allow_plain=True) for c in completions]
        return answers[0] if single else answers
