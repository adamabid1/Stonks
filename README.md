```markdown
# Quant RL Trader — Starter

Purpose
- Reinforcement-learning-based daily-frequency trader covering S&P500, NASDAQ-100, and Dow 30.
- Combines technical indicators, news & sentiment, and macro signals (Fed rates, CPI, law changes).
- Backtest on historical daily data, paper-trade, then deploy live.

Highlights
- Daily frequency (easier start, lower data volume).
- Free data sources recommended: yfinance (price), NewsAPI/GDELT for news (free tiers), FinBERT for sentiment (open pretrained).
- Compatible with Alpaca for paper trading (Alpaca integrates well with various charting/broker platforms).

Structure
- data/: raw + processed (parquet)
- notebooks/: EDA + feature experiments
- src/
  - data_ingest.py
  - features.py
  - envs/trading_env.py
  - agents/sb3_agent.py
  - backtest.py
  - train.py
  - utils.py
- requirements.txt
- Dockerfile
- README.md

Next steps after initial push
1. Configure API keys (yfinance is free; you may add NewsAPI, Alpaca API keys).
2. Run data ingestion to fetch historical daily OHLCV and news.
3. Implement feature engineering and normalize features.
4. Train baseline RL agent (PPO/SAC) on a small subset (e.g., 50 tickers) then scale.
5. Backtest with realistic costs, then paper-trade with Alpaca.
```