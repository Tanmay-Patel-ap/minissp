from __future__ import annotations

import json
import shutil
import subprocess
import time
import urllib.error
import urllib.request

from minissp.judge import _ABSTENTION_ANSWERS, parse_answer, parse_verdict
from minissp.prompts import judge_prompt, rag_solver_prompt, wrapup_nudge
from minissp.retrieval import format_information
from minissp.rollout import STOP_STRINGS, Traj, _last_tag_body, parse, terminal_tag_for_role


def ollama_running(base_url: str = "http://localhost:11434", timeout: float = 2.0) -> bool:
    try:
        with urllib.request.urlopen(f"{base_url.rstrip('/')}/api/tags", timeout=timeout):
            return True
    except (urllib.error.URLError, TimeoutError, ValueError):
        return False


def ensure_ollama_server(base_url: str = "http://localhost:11434", timeout: float = 12.0):
    if ollama_running(base_url):
        return True, None
    exe = shutil.which("ollama")
    if not exe:
        return False, None
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    proc = subprocess.Popen(
        [exe, "serve"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=flags,
    )
    deadline = time.time() + timeout
    while time.time() < deadline:
        if ollama_running(base_url):
            return True, proc
        if proc.poll() is not None:
            return False, None
        time.sleep(0.4)
    return ollama_running(base_url), proc


class OllamaClient:
    def __init__(self, model: str = "qwen2.5:3b-instruct",
                 base_url: str = "http://localhost:11434",
                 timeout: float = 120.0) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _post(self, endpoint: str, payload: dict) -> dict:
        req = urllib.request.Request(
            f"{self.base_url}{endpoint}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f"Failed to reach Ollama at {self.base_url}: {exc}. "
                f"Ensure `ollama serve` is running and `{self.model}` is pulled."
            ) from exc

    def chat(self, prompt: str, *, temperature: float = 0.0,
             max_new_tokens: int = 256, stop: list[str] | None = None) -> str:
        options: dict = {"temperature": temperature, "num_predict": max_new_tokens}
        if stop:
            options["stop"] = stop
        body = self._post("/api/chat", {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "options": options,
        })
        return body.get("message", {}).get("content", "")

    def generate(self, prompt: str, *, temperature: float = 0.0,
                 max_new_tokens: int = 256, stop: list[str] | None = None,
                 num_ctx: int = 4096, raw: bool = True) -> str:
        options: dict = {
            "temperature": temperature,
            "num_predict": max_new_tokens,
            "num_ctx": num_ctx,
        }
        if stop:
            options["stop"] = stop
        body = self._post("/api/generate", {
            "model": self.model,
            "prompt": prompt,
            "raw": raw,
            "stream": False,
            "options": options,
        })
        return body.get("response", "")


class OllamaJudge:
    def __init__(self, model: str = "qwen2.5:3b-instruct",
                 base_url: str = "http://localhost:11434",
                 timeout: float = 120.0) -> None:
        self.name = f"ollama:{model}"
        self.client = OllamaClient(model=model, base_url=base_url, timeout=timeout)

    def load(self) -> OllamaJudge:
        return self

    def is_loaded(self) -> bool:
        return True

    def is_correct(self, question, targets, prediction):
        single = isinstance(question, str)
        questions = [question] if single else list(question)
        target_lists = [targets] if single else list(targets)
        predictions = [prediction] if single else list(prediction)
        if not (len(questions) == len(target_lists) == len(predictions)):
            raise ValueError("is_correct got mismatched batch sizes")

        verdicts: list[bool] = []
        for q, t, p in zip(questions, target_lists, predictions):
            if (p or "").strip().lower() in _ABSTENTION_ANSWERS:
                verdicts.append(False)
                continue
            out = self.client.chat(judge_prompt(q, list(t), p), temperature=0.0, max_new_tokens=8)
            verdicts.append(parse_verdict(out))
        return verdicts[0] if single else verdicts

    def rag_solve(self, question, docs, max_doc_words: int | None = 150,
                  temperature: float = 0.0):
        single = isinstance(question, str)
        questions = [question] if single else list(question)
        doc_lists = [docs] if single else list(docs)
        if len(questions) != len(doc_lists):
            raise ValueError("rag_solve got mismatched batch sizes")

        answers = [
            parse_answer(
                self.client.chat(
                    rag_solver_prompt(q, format_information(d, max_words=max_doc_words)),
                    temperature=temperature,
                    max_new_tokens=256,
                ),
                allow_plain=True,
            )
            for q, d in zip(questions, doc_lists)
        ]
        return answers[0] if single else answers


def _restore_closing_tag(chunk: str, terminal: str) -> str:
    for tag in ("search", terminal):
        if chunk.count(f"<{tag}>") > chunk.count(f"</{tag}>"):
            return f"{chunk}</{tag}>"
    return chunk


def _qwen_chat_prefix(user_prompt: str, assistant_prefill: str = "") -> str:
    return (
        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
        f"<|im_start|>user\n{user_prompt}<|im_end|>\n"
        f"<|im_start|>assistant\n{assistant_prefill}"
    )


def run_ollama_trajectories(
    client: OllamaClient,
    retriever,
    prompts: list[str],
    role: str,
    cfg,
    *,
    temperature: float = 0.7,
    prefill: str = "",
) -> list[Traj]:
    terminal = terminal_tag_for_role(role)
    max_turns = cfg.max_turns_proposer if role == "proposer" else cfg.max_turns_solver
    max_doc_words = getattr(cfg, "max_doc_words", 150)

    trajs: list[Traj] = []
    for prompt in prompts:
        completion = prefill
        info_spans: list[tuple[int, int]] = []
        docs_seen: list[dict] = []
        searches_used = 0
        did_wrapup = False

        for _ in range(max_turns + 2):
            chunk = client.generate(
                _qwen_chat_prefix(prompt, completion),
                temperature=temperature,
                max_new_tokens=cfg.max_new_tokens_per_turn,
                stop=STOP_STRINGS + ["<|im_end|>"],
                raw=True,
            )
            completion += _restore_closing_tag(chunk, terminal)
            tail = completion.rstrip()

            if tail.endswith(f"</{terminal}>"):
                break
            if tail.endswith("</search>") and searches_used < max_turns and (query := _last_tag_body(completion, "search")):
                searches_used += 1
                docs = retriever.search([query], topk=cfg.topk)[0]
                block = f"\n<information>\n{format_information(docs, max_words=max_doc_words)}\n</information>\n"
                start = len(completion) + 1
                completion += block
                info_spans.append((start, len(completion) - 1))
                docs_seen.extend(docs)
            elif not did_wrapup:
                did_wrapup = True
                completion += wrapup_nudge(role)
            else:
                break

        turns, ok = parse(completion, terminal_tag=terminal)
        if sum(1 for t in turns if t.kind == "information") != len(info_spans):
            ok = False
        trajs.append(Traj(
            text=completion,
            info_spans=info_spans,
            docs_seen=docs_seen,
            turns_used=searches_used,
            turns=turns,
            format_valid=ok,
            prompt=prompt,
        ))
    return trajs
