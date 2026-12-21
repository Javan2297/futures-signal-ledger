# Futures Signal Ledger

A read-only order-flow research and backtesting strategy for the MES, MNQ, and MYM micro futures contracts. It does not connect to a broker, route orders, or execute trades.

Run `python futures_signal_ledger.py` with a verified local `market_data.json`. The script reads the observations, passes them to `run_backtest(dataset)`, and writes a local `trade_results.json`. No market data or backtest results are included.

The DeepEval suite uses hand-checked synthetic inputs to test the strategy's behavior. Passing these tests does not establish historical performance or profitability.
