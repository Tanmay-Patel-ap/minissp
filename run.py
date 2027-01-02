from __future__ import annotations

import argparse
import json
import threading
import time
import urllib.parse
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from minissp.config import Config
from minissp.ollama_backend import OllamaClient, ensure_ollama_server, run_ollama_trajectories
from minissp.prompts import get_proposer_prompt, solver_prompt
from minissp.rollout import traj_tag
from minissp.wiki_api import WikiRetriever

CONFIG_PATH = Path(__file__).resolve().parent / ".minissp_ui.json"
MAX_BODY_BYTES = 64 * 1024
CSP_HEADER = (
    "default-src 'self'; script-src 'unsafe-inline'; "
    "style-src 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'"
)

HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>minissp — Qwen2.5-3B Live Wikipedia UI</title>
<style>
:root{color-scheme:dark;--bg:#0d1117;--card:#161b22;--line:#30363d;--fg:#e6edf3;--muted:#8b949e;--acc:#58a6ff;--ok:#3fb950;--warn:#d29922}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.55 system-ui,-apple-system,Segoe UI,sans-serif}
main{max-width:860px;margin:0 auto;padding:24px 16px 64px}
header{display:flex;flex-wrap:wrap;gap:10px;align-items:center;justify-content:space-between;margin-bottom:20px}
h1{margin:0;font-size:22px;letter-spacing:-.02em}
.badges{display:flex;flex-wrap:wrap;gap:8px}
.badge{font-size:12px;padding:4px 10px;border:1px solid var(--line);border-radius:999px;background:var(--card);color:var(--muted)}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:16px;margin-bottom:16px}
.row{display:flex;flex-wrap:wrap;gap:10px;align-items:center;margin-bottom:12px}
button,select,textarea{font:inherit;color:var(--fg);background:var(--bg);border:1px solid var(--line);border-radius:8px}
button{padding:8px 14px;cursor:pointer}
button.active,button.primary{background:var(--acc);color:#06101b;border-color:var(--acc);font-weight:600}
button:disabled{opacity:.55;cursor:wait}
textarea{width:100%;min-height:74px;padding:10px;resize:vertical}
select{padding:7px 10px}
.answer{font-size:18px;font-weight:600;padding:12px 14px;border-left:3px solid var(--ok);background:#0f1d14;border-radius:6px;margin-bottom:12px;white-space:pre-wrap}
.step{border:1px solid var(--line);border-radius:8px;margin-bottom:8px;overflow:hidden}
.step summary{cursor:pointer;padding:8px 12px;background:#11161d;color:var(--muted);font-size:13px;font-weight:600;list-style:none}
.step pre{margin:0;padding:10px 12px;white-space:pre-wrap;word-break:break-word;font:13px/1.5 ui-monospace,SFMono-Regular,Consolas,monospace}
.meta{font-size:12px;color:var(--muted);margin-bottom:10px}
.err{color:#f85149;font-size:13px;margin-top:8px}
</style>
</head>
<body>
<main>
  <header>
    <h1>minissp</h1>
    <div class="badges">
      <span class="badge" id="modelBadge">Loading model...</span>
      <span class="badge" id="wikiBadge">Live Wikipedia (0 VRAM)</span>
    </div>
  </header>
  <section class="card">
    <div class="row">
      <button id="solverBtn" class="active" type="button">Solver</button>
      <button id="proposerBtn" type="button">Proposer</button>
      <label class="badge">Max searches
        <select id="turns"><option>1</option><option selected>2</option><option>3</option></select>
      </label>
      <button id="runBtn" class="primary" type="button" style="margin-left:auto">Run</button>
    </div>
    <textarea id="input" placeholder="Ask a multi-hop question..."></textarea>
    <div id="err" class="err"></div>
  </section>
  <section id="out" class="card" hidden>
    <div class="meta" id="meta"></div>
    <div class="answer" id="final"></div>
    <div id="steps"></div>
  </section>
  <details class="card">
    <summary style="cursor:pointer;font-size:13px;color:var(--muted)">Switch model or stop Kaggle training</summary>
    <p style="font-size:13px;color:var(--muted);margin:10px 0 0">
      Run <code>python build.py</code> to switch between Ollama, a local GGUF (Q4_K_M), or the Kaggle 3B QLoRA training guide.
      To stop an active Kaggle run: open <strong>Active Events</strong> (bottom-left) &rarr; <strong>...</strong> &rarr; <strong>Cancel / Stop Session</strong>.
    </p>
  </details>
</main>
<script>
let role = "solver";
const solverBtn = document.getElementById("solverBtn");
const proposerBtn = document.getElementById("proposerBtn");
const inputEl = document.getElementById("input");
const runBtn = document.getElementById("runBtn");
const outEl = document.getElementById("out");
const errEl = document.getElementById("err");

function setRole(next) {
  role = next;
  solverBtn.classList.toggle("active", role === "solver");
  proposerBtn.classList.toggle("active", role === "proposer");
  inputEl.placeholder = role === "solver"
    ? "Ask a multi-hop question..."
    : "Enter a target answer (e.g. Herbert Stothart)...";
}
solverBtn.onclick = () => setRole("solver");
proposerBtn.onclick = () => setRole("proposer");

fetch("/api/info").then(r => r.json()).then(d => {
  document.getElementById("modelBadge").textContent = `${d.backend}: ${d.model}`;
  document.getElementById("wikiBadge").textContent = d.retriever;
}).catch(() => {});

runBtn.onclick = async () => {
  const text = inputEl.value.trim();
  errEl.textContent = "";
  if (!text) { errEl.textContent = "Enter a prompt first."; return; }
  runBtn.disabled = true;
  runBtn.textContent = "Running...";
  try {
    const resp = await fetch("/api/run", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({role, input: text, turns: Number(document.getElementById("turns").value)}),
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || "Request failed");
    outEl.hidden = false;
    document.getElementById("meta").textContent =
      `searches: ${data.turns_used}  |  format_valid: ${data.format_valid}  |  ${data.elapsed_s}s` +
      (data.wiki_error ? `  |  wiki_err: ${data.wiki_error}` : "");
    document.getElementById("final").textContent = data.final || "(no final tag produced)";
    const stepsEl = document.getElementById("steps");
    stepsEl.innerHTML = "";
    for (const t of data.turns) {
      const det = document.createElement("details");
      det.className = "step";
      if (t.kind === "search" || t.kind === "answer" || t.kind === "question") det.open = true;
      const sum = document.createElement("summary");
      sum.textContent = `<${t.kind}>`;
      const pre = document.createElement("pre");
      pre.textContent = t.text;
      det.appendChild(sum);
      det.appendChild(pre);
      stepsEl.appendChild(det);
    }
  } catch (e) {
    errEl.textContent = e.message;
  } finally {
    runBtn.disabled = false;
    runBtn.textContent = "Run";
  }
};
</script>
</body>
</html>
"""


class LlamaCppClient:
    def __init__(self, model_path: str, n_ctx: int = 4096) -> None:
        from llama_cpp import Llama

        self.model = model_path
        self._lock = threading.Lock()
        self._llm = Llama(model_path=model_path, n_ctx=n_ctx, n_gpu_layers=0, verbose=False)

    def generate(self, prompt: str, *, temperature: float = 0.0,
                 max_new_tokens: int = 256, stop: list[str] | None = None,
                 num_ctx: int = 4096, raw: bool = True) -> str:
        with self._lock:
            out = self._llm(
                prompt,
                max_tokens=max_new_tokens,
                temperature=temperature,
                stop=stop or [],
                echo=False,
            )
        return out["choices"][0]["text"]


class _Server(ThreadingHTTPServer):
    request_queue_size = 128
    daemon_threads = True
    allow_reuse_address = True


def _load_ui_config() -> dict:
    if not CONFIG_PATH.exists():
        raise SystemExit("Config missing. Run `python build.py` first.")
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def _make_client(ui_cfg: dict):
    if ui_cfg.get("backend") == "llamacpp":
        return LlamaCppClient(ui_cfg["model"], n_ctx=int(ui_cfg.get("n_ctx", 4096)))
    return OllamaClient(
        model=ui_cfg.get("model", "qwen2.5:3b-instruct"),
        base_url=ui_cfg.get("ollama_url", "http://localhost:11434"),
    )


def _make_handler(ui_cfg: dict, client, retriever: WikiRetriever):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args) -> None:
            return

        def _write_response(self, code: int, content_type: str, raw: bytes,
                            close: bool = False) -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", CSP_HEADER)
            if close:
                self.close_connection = True
                self.send_header("Connection", "close")
            self.end_headers()
            try:
                self.wfile.write(raw)
            except (BrokenPipeError, ConnectionResetError):
                self.close_connection = True

        def _send_json(self, code: int, payload: dict, close: bool = False) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self._write_response(code, "application/json; charset=utf-8", raw, close=close)

        def _origin_allowed(self) -> bool:
            origin = self.headers.get("Origin")
            if not origin:
                return True
            parsed = urllib.parse.urlsplit(origin)
            host = (self.headers.get("Host") or "").lower()
            return parsed.scheme in ("http", "https") and parsed.netloc.lower() == host

        def do_GET(self) -> None:
            if self.path == "/api/info":
                self._send_json(200, {
                    "backend": ui_cfg.get("backend", "ollama"),
                    "model": ui_cfg.get("model", "qwen2.5:3b-instruct"),
                    "source": ui_cfg.get("source", "pretrained"),
                    "retriever": "Live Wikipedia API (0 VRAM)",
                })
                return
            if self.path in ("/", "/index.html"):
                self._write_response(200, "text/html; charset=utf-8", HTML.encode("utf-8"))
                return
            self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            if self.path != "/api/run":
                self._send_json(404, {"error": "not found"}, close=True)
                return
            if not self._origin_allowed():
                self._send_json(403, {"error": "forbidden origin"}, close=True)
                return
            raw_len = self.headers.get("Content-Length")
            try:
                length = int(raw_len) if raw_len is not None else -1
            except ValueError:
                self._send_json(400, {"error": "invalid Content-Length"}, close=True)
                return
            if length < 0:
                self._send_json(400, {"error": "invalid Content-Length"}, close=True)
                return
            if length > MAX_BODY_BYTES:
                self._send_json(413, {"error": "request body too large"}, close=True)
                return
            try:
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                if not isinstance(body, dict):
                    raise ValueError("JSON object required")
                role = body.get("role", "solver")
                text = (body.get("input") or "").strip() if isinstance(body.get("input"), str) else ""
                turns_cap = max(1, min(3, int(body.get("turns", 2))))
            except (UnicodeDecodeError, ValueError, TypeError):
                self._send_json(400, {"error": "malformed JSON request"}, close=True)
                return
            if role not in ("solver", "proposer") or not text:
                self._send_json(400, {"error": "invalid role or empty input"})
                return
            try:
                prompt = (
                    solver_prompt(text)
                    if role == "solver"
                    else get_proposer_prompt(text, turns_cap, "", version="v2")
                )
                cfg = Config(run_id="ui", max_turns_solver=turns_cap, max_turns_proposer=turns_cap)
                t0 = time.time()
                prefill = "" if ui_cfg.get("model", "").lower() == "qwen2.5:3b-instruct" else "<think>\n"
                traj = run_ollama_trajectories(
                    client, retriever, [prompt], role, cfg, temperature=0.3, prefill=prefill,
                )[0]
                tag = "answer" if role == "solver" else "question"
                self._send_json(200, {
                    "final": traj_tag(traj, tag),
                    "turns": [{"kind": t.kind, "text": t.text} for t in traj.turns],
                    "turns_used": traj.turns_used,
                    "format_valid": traj.format_valid,
                    "elapsed_s": round(time.time() - t0, 2),
                    "wiki_error": retriever.last_error,
                })
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})

    return Handler


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python run.py")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args(argv)

    ui_cfg = _load_ui_config()
    ollama_proc = None
    if ui_cfg.get("backend", "ollama") == "ollama":
        ok, ollama_proc = ensure_ollama_server(ui_cfg.get("ollama_url", "http://localhost:11434"))
        if not ok:
            print("Warning: Ollama server not reachable. Start it with `ollama serve` or install Ollama.")
    client = _make_client(ui_cfg)
    retriever = WikiRetriever()
    server = _Server((args.host, args.port), _make_handler(ui_cfg, client, retriever))
    url = f"http://{args.host}:{args.port}/"
    print(f"minissp Web UI running at {url} ({ui_cfg.get('backend')}: {ui_cfg.get('model')})")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()
        if ollama_proc is not None and ollama_proc.poll() is None:
            ollama_proc.terminate()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
