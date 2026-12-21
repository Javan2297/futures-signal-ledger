# Ledger checks with BPS

Use Python 3.11 or newer. From the repository root on macOS or Linux, install the test tools separately from MLX.

```sh
python3 -m venv ~/bps-harness/evals-env
~/bps-harness/evals-env/bin/python -m pip install deepeval==4.3.7 pytest==8.4.2 radon==6.0.1
~/bps-harness/evals-env/bin/python tools/bps.py --check
```

Use `--watch` for continuous checks until Ctrl+C. Each run copies the working files into a temporary directory and records results in `~/bps-harness/telemetry.db` (table `ledger_checks`). Set BPS_HOME to choose a different state directory. The suite covers the ledger module, not the separate v6 paper engine.

For optional drafts on a Metal-capable Mac with mlx-lm installed, start the server in a separate Terminal. The first launch downloads model weights.

```sh
~/bps-harness/.venv/bin/mlx_lm.server --model mlx-community/Qwen2.5-Coder-7B-Instruct-4bit --port 8080
~/bps-harness/evals-env/bin/python tools/bps.py --suggest
```

Review the saved draft before using `--candidate /path/to/draft.py`. This runs Python code with your user permissions. The temporary copy protects against accidentally overwriting the strategy and provides no security isolation. BPS never promotes, commits or pushes a draft automatically.
