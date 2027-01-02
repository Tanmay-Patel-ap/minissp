from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

from minissp.ollama_backend import ensure_ollama_server, ollama_running

CONFIG_PATH = Path(__file__).resolve().parent / ".minissp_ui.json"
DEFAULT_OLLAMA_MODEL = "qwen2.5:3b-instruct"
DEFAULT_OLLAMA_URL = "http://localhost:11434"
POLICY_NAME = "Qwen/Qwen2.5-3B-Instruct"

TRAIN_GUIDE = """
=== Fresh Training Guide (Qwen/Qwen2.5-3B-Instruct, 4-bit QLoRA on Kaggle T4 x2) ===
1. Get your free Kaggle API credential:
   - Open https://www.kaggle.com/settings -> API -> Create New Token.
   - Save the token to ~/.kaggle/access_token (for KGAT_... tokens)
     or ~/.kaggle/kaggle.json (for legacy username/key JSON).
   - Verify your phone number on Kaggle so Internet can be turned ON in notebooks.
2. Upload kaggle/minissp_kaggle.ipynb to Kaggle (Accelerator: None, Internet: On):
   - Set MODE = "prep" and click Save Version -> Save & Run All (CPU only, 0 GPU hrs).
3. Attach the prep output:
   - Add Input -> Your Work -> select your prep notebook version.
   - Set MODE = "train", Accelerator: GPU T4 x2, Internet: On.
   - Click Save Version -> Save & Run All (runs 50 steps of 3B QLoRA, checkpoints every step).
4. Optional CLI status check:
   - kaggle kernels status <your-username>/<your-kernel-slug>

=== How to STOP Training Anytime ===
- Web UI: open Kaggle -> click "Active Events" (bottom-left) -> click "..." next to
  the running minissp-train job -> choose "Cancel / Stop Session".
- Completed step checkpoints remain saved in Output so you can resume later by attaching
  that version as Input and running Save & Run All again.
"""


def _has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def _pip_install(*pkgs: str) -> bool:
    print(f"Installing {' '.join(pkgs)} ...")
    return subprocess.run([sys.executable, "-m", "pip", "install", *pkgs]).returncode == 0


def _kaggle_cred_present() -> bool:
    kdir = Path.home() / ".kaggle"
    return (kdir / "access_token").exists() or (kdir / "kaggle.json").exists()


def _status() -> dict[str, bool]:
    return {
        "python_3_10+": sys.version_info >= (3, 10),
        "minissp": _has_module("minissp"),
        "ollama_cli": shutil.which("ollama") is not None,
        "ollama_running": ollama_running(DEFAULT_OLLAMA_URL),
        "llama_cpp": _has_module("llama_cpp"),
        "kaggle_cli": shutil.which("kaggle") is not None,
        "kaggle_creds": _kaggle_cred_present(),
    }


def _save_config(cfg: dict) -> None:
    CONFIG_PATH.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")


def _setup_ollama(model: str, url: str = DEFAULT_OLLAMA_URL) -> dict:
    if shutil.which("ollama") is None:
        print("Ollama is not installed. Download it free at https://ollama.com/download")
        print(f"After installing, run: ollama pull {model}")
    else:
        ok, proc = ensure_ollama_server(url)
        if not ok:
            print("Could not start Ollama server automatically. Start it with: ollama serve")
        elif input(f"Pull '{model}' with Ollama now? [Y/n]: ").strip().lower() not in ("n", "no"):
            subprocess.run(["ollama", "pull", model])
        if proc is not None and proc.poll() is None:
            proc.terminate()
    return {"mode": "ollama", "backend": "ollama", "model": model, "ollama_url": url, "n_ctx": 4096}


def _setup_gguf(gguf_path: str) -> dict:
    path = Path(gguf_path).expanduser()
    if not path.exists():
        print(f"Warning: file not found yet: {path}")
    if not _has_module("llama_cpp"):
        if input("Install llama-cpp-python for CPU GGUF inference? [Y/n]: ").strip().lower() not in ("n", "no"):
            if not _pip_install("llama-cpp-python"):
                print("Install failed. You can also import this GGUF into Ollama instead.")
    return {"mode": "gguf", "backend": "llamacpp", "model": str(path), "ollama_url": DEFAULT_OLLAMA_URL, "n_ctx": 4096}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python build.py")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)

    st = _status()
    print("Environment check:")
    for key, ok in st.items():
        print(f"  [{'OK' if ok else '--'}] {key}")
    if args.check:
        return 0 if st["python_3_10+"] else 1

    if not st["python_3_10+"]:
        print("Python 3.10+ is required.")
        return 1

    if not st["minissp"]:
        if not _pip_install("-e", ".", "--no-deps"):
            print("Could not install minissp editable package.")
            return 1

    print("\nChoose how to run minissp (Qwen2.5-3B-Instruct, 0 VRAM Live Wikipedia Search):")
    print("  1) Hook into the pretrained 3B model (Ollama or HF GGUF)")
    print("  2) Use a 3B model you already trained (local .gguf or Ollama model)")
    print("  3) Fresh train your own 3B model on Kaggle T4 x2 (shows full guide + stop steps)")
    choice = input("Enter 1, 2, or 3 [1]: ").strip() or "1"

    if choice == "1":
        print("\nEnter a Hugging Face GGUF (e.g. hf.co/<user>/<repo>:Q4_K_M), a local .gguf path,")
        raw = input(f"or press Enter for Ollama '{DEFAULT_OLLAMA_MODEL}': ").strip() or DEFAULT_OLLAMA_MODEL
        cfg = _setup_gguf(raw) if raw.lower().endswith(".gguf") else _setup_ollama(raw, DEFAULT_OLLAMA_URL)
        cfg["source"] = "pretrained"
    elif choice == "2":
        kind = input("Use (a) local .gguf (Q4_K_M) file or (b) local Ollama model name? [a/b]: ").strip().lower() or "a"
        if kind == "b":
            name = input(f"Ollama model name [{DEFAULT_OLLAMA_MODEL}]: ").strip() or DEFAULT_OLLAMA_MODEL
            cfg = _setup_ollama(name, DEFAULT_OLLAMA_URL)
        else:
            path = input("Full path to your .gguf file: ").strip()
            cfg = _setup_gguf(path)
        cfg["source"] = "custom"
    elif choice == "3":
        if shutil.which("kaggle") is None:
            if input("Install kaggle CLI now? [Y/n]: ").strip().lower() not in ("n", "no"):
                _pip_install("kaggle")
        print(TRAIN_GUIDE)
        print(f"Kaggle credentials detected: {'yes' if _kaggle_cred_present() else 'no'}")
        print(f"Policy model configured: {POLICY_NAME} (4-bit QLoRA)")
        cfg = {
            "source": "train",
            "mode": "ollama",
            "backend": "ollama",
            "model": DEFAULT_OLLAMA_MODEL,
            "ollama_url": DEFAULT_OLLAMA_URL,
            "n_ctx": 4096,
        }
    else:
        print(f"Unknown choice: {choice!r}")
        return 1

    _save_config(cfg)
    print(f"\nSaved config to {CONFIG_PATH}")
    print("Setup is over! Now run `python run.py` to start the Web UI.")
    if sys.stdin.isatty():
        try:
            input("Press Enter to close...")
        except EOFError:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
