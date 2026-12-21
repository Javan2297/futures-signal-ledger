"""BPS for Futures Signal Ledger. Checks are local and never modify the strategy."""
import argparse
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
import tomllib
import urllib.request

from radon.complexity import cc_visit

ROOT = Path(__file__).resolve().parents[1]
CONFIG = tomllib.loads((ROOT / ".bps.toml").read_text())
TARGET = ROOT / CONFIG["target_file"]
SUITE = ROOT / CONFIG["test_file"]
STATE = Path(os.environ.get("BPS_HOME", Path.home() / "bps-harness"))


def check(candidate=None):
    source = candidate or TARGET
    code = source.read_text()
    compile(code, TARGET.name, "exec")
    cc = sum(block.complexity for block in cc_visit(code))
    loc = sum(bool(line.strip()) for line in code.splitlines())
    print(f"BPS | {source} | complexity {cc} | {loc} nonblank lines", flush=True)
    start = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="ledger-bps-") as tmp:
        stage = Path(tmp)
        for path in ROOT.glob("*.py"):
            shutil.copyfile(path, stage / path.name)
        (stage / TARGET.name).write_text(code)
        shutil.copytree(ROOT / "evals", stage / "evals", ignore=shutil.ignore_patterns("__pycache__"))
        env = dict(HOME=tmp, PATH=os.path.dirname(sys.executable) + os.pathsep + os.defpath,
                   DEEPEVAL_TELEMETRY_OPT_OUT="1", OTEL_TRACES_SAMPLER="always_on",
                   PYTHONNOUSERSITE="1", PYTHONPATH=tmp)
        result = subprocess.run([sys.executable, "-m", "pytest", "-q", str(SUITE.relative_to(ROOT))],
                                cwd=stage, env=env, timeout=180)
    ms = (time.perf_counter() - start) * 1000
    STATE.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(STATE / "telemetry.db") as db:
        db.execute("""CREATE TABLE IF NOT EXISTS ledger_checks
                   (timestamp REAL, repo TEXT, source TEXT, latency_ms REAL,
                    complexity INTEGER, loc INTEGER, exit_code INTEGER)""")
        db.execute("INSERT INTO ledger_checks VALUES (?,?,?,?,?,?,?)",
                   (time.time(), str(ROOT), str(source), ms, cc, loc, result.returncode))
    return result.returncode


def suggest():
    model = CONFIG["model"]
    url = "http://127.0.0.1:8080/v1"
    client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with client.open(url + "/models", timeout=3) as response:
            json.load(response)
    except OSError:
        raise SystemExit(f"Start MLX in another Terminal first: ~/bps-harness/.venv/bin/mlx_lm.server --model {model} --port 8080")
    payload = dict(model=model, temperature=0.1, max_tokens=8192, messages=[
        dict(role="system", content="Simplify this module while preserving every public API and behavior. Return the entire Python file only."),
        dict(role="user", content=TARGET.read_text())])
    request = urllib.request.Request(url + "/chat/completions", json.dumps(payload).encode(),
                                     {"Content-Type": "application/json"})
    with client.open(request, timeout=600) as response:
        choice = json.load(response)["choices"][0]
    if choice.get("finish_reason") != "stop":
        raise SystemExit("Incomplete model output discarded.")
    code = choice["message"]["content"].strip()
    if code.startswith("```"):
        code = code.partition("\n")[2].removesuffix("```").strip()
    if not code:
        raise SystemExit("Empty model output discarded.")
    compile(code, "candidate.py", "exec")
    path = STATE / f"candidate-{time.time_ns()}.py"
    path.write_text(code + "\n")
    print(f"Review {path} before running bps --candidate {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="run once (default)")
    mode.add_argument("--watch", action="store_true", help="recheck on source or test changes")
    mode.add_argument("--candidate", type=Path, help="test a reviewed local replacement in a temporary copy")
    mode.add_argument("--suggest", action="store_true", help="save a draft from a running local MLX server")
    args = parser.parse_args()
    if args.watch:
        print("Watching Ledger and evals. Press Ctrl+C to stop.", flush=True)
        last = None
        while True:
            files = [*ROOT.glob("*.py"), *SUITE.parent.rglob("*.py")]
            current = {p: p.stat().st_mtime_ns for p in files if p.exists()}
            if last != current:
                last = current
                try:
                    check()
                except (SyntaxError, OSError, subprocess.TimeoutExpired) as exc:
                    print(exc, file=sys.stderr)
            time.sleep(1)
    status = check(args.candidate)
    if not status and args.suggest:
        suggest()
    return status


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
