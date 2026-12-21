# Dashboard source

`index.html` is the standalone Futures Signal Ledger replay dashboard (single file, no build step, no network calls). It replays a local `market_data.json` in the browser and mirrors the logic in `futures_signal_ledger.py`.

Editing this file changes the source in GitHub only. The private Cloudflare copy is a separate deployment and does not update until the file is redeployed there.
