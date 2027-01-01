# Quant Utils

**Quant Utils** is a public research portfolio: small, testable Python modules for
systematic trading *ideas* — backtests, risk, options, pairs, and market-making —
shipped with offline notebooks. It is extracted from a private research monorepo
and deliberately stripped of live brokers, runners, and ops.

> **Disclaimer.** This repository is for **research and education only**.
> Nothing here is financial advice. Nothing here is a live trading system.
> Production broker clients, order routers, and daily runners are
> **intentionally excluded** (see [`docs/SANITIZATION.md`](docs/SANITIZATION.md)).

---

## Project checklist

| # | Project | Core modules | Notebook |
|---|---------|--------------|----------|
| 1 | **Momentum breakout backtest** | [`strategies/momentum.py`](src/quant_utils/strategies/momentum.py), [`backtest/engine.py`](src/quant_utils/backtest/engine.py) | [`notebooks/01_momentum_backtest.ipynb`](notebooks/01_momentum_backtest.ipynb) |
| 2 | **Options pricing (Black–Scholes)** | [`options/black_scholes.py`](src/quant_utils/options/black_scholes.py) | [`notebooks/02_options_pricing.ipynb`](notebooks/02_options_pricing.ipynb) |
| 3 | **Volatility targeting / sizing** | [`risk/sizing.py`](src/quant_utils/risk/sizing.py), [`risk/metrics.py`](src/quant_utils/risk/metrics.py) | [`notebooks/03_volatility_targeting.ipynb`](notebooks/03_volatility_targeting.ipynb) |
| 4 | **Pairs trading** | [`pairs/`](src/quant_utils/pairs/) (cointegration, spread, signals) | [`notebooks/04_pairs_trading.ipynb`](notebooks/04_pairs_trading.ipynb) |
| 5 | **Market making** | [`microstructure/market_maker.py`](src/quant_utils/microstructure/market_maker.py) | [`notebooks/05_market_making.ipynb`](notebooks/05_market_making.ipynb) |

Synthetic sample paths live in [`quant_utils.data`](src/quant_utils/data/sample.py) — no network required.

---

## Install

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

Optional notebook extras (matplotlib / Jupyter):

```bash
pip install -e ".[dev,notebooks]"
```

---

## Run tests

```bash
pytest -q
```

CI runs the same suite on pull requests, and on pushes to `main` and `cursor/**`
([`.github/workflows/ci.yml`](.github/workflows/ci.yml)).

---

## Package layout

```
src/quant_utils/
  indicators.py      # SMA, EMA, WMA, RSI, MACD, Bollinger Bands, ATR
  backtest/          # vectorised engine + walk-forward helpers
  data/              # synthetic OHLCV, pairs, mid paths
  strategies/        # momentum / breakout signals
  risk/              # Sharpe, drawdown, VaR, vol targeting, Kelly
  options/           # Black–Scholes price, Greeks, IV
  pairs/             # Engle–Granger, z-score pairs strategy
  microstructure/    # inventory-aware MM simulator
notebooks/           # one demo per project (offline)
docs/SANITIZATION.md # what was excluded from the private monorepo
tests/               # pytest coverage for public APIs
```

---

## Design notes

- **Offline first** — demos and tests use seeded synthetic data.
- **Look-ahead aware** — backtests lag signals by one bar; costs are explicit.
- **Thin surface** — public `__init__` exports keep notebook imports short.
- **No broker code** — if you need live execution, build it elsewhere.

---

## License

MIT — see [`LICENSE`](LICENSE).

## Repo conventions

Same operating setup as the other midnightodyssey repos:

- `AGENTS.md` — agent rules and dependency direction
- `.github/pull_request_template.md` — PR checklist
- `.github/workflows/ci.yml` — pytest on 3.10 / 3.12 / 3.14
- `.github/workflows/update-open-prs-from-main.yml` — refresh open PR branches after `main` moves
- `.github/dependabot.yml` — weekly Actions + pip updates
- Merge settings: merge commit + rebase only; delete branch on merge

