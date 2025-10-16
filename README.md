# algo-pca-pls-linear (BTCUSDT-first)

A lean, production-minded MVP for a crypto trading research pipeline that:
- builds features (returns, vol, a few RSIs),
- reduces dimensionality via **PLS** (or **PCA**) fit on training-only windows,
- fits **ElasticNet** (regression) or **Logistic** (classification),
- picks **cost-aware thresholds** on a validation slice,
- **walk-forward** evaluates on test data,
- simulates P&L with conservative **crypto taker** costs,
- and produces **interactive Plotly** charts (candlestick Sep–Oct 2025 + equity curve via **vectorbt**).

> Default parallelization: `n_workers=1`, `blas_threads=6`. You can override from CLI.

---

## 0) MVP vs. Full Version

### ✅ MVP — implemented now
- **Data**: Binance OHLCV via `scripts/download_ohlcv_binance.py` → CSV.
- **Features**: multi-horizon log returns, EWMA vol, RSI(6/14/21).  
- **Targets**: k-ahead log returns (regression).
- **Transforms**: Rolling standardization (fit on training), **PLS** or **IncrementalPCA** (choose in config).
- **Models**: **ElasticNet** (regression) or **Logistic** (classification; scaffolding in place).
- **Validation**: Simple time splits; threshold selection on validation with **fees** and **slippage**.
- **Costs**: taker-style `slippage_bps=5`, `commission_bps=10` (configurable).
- **Backtest**: vectorized simulator; write summary metrics and CSVs.
- **Plots**: Plotly candlestick (Sep–Oct 2025) with signals; vectorbt equity curve.

### 🧭 Full Version — roadmap (not in MVP)
- Data extensions: funding rates, open interest, taker buy/sell volume, basis; REST fetchers for derivatives data.
- **Purged K-Fold with embargo** using label horizons; **PBO** / CSCV.
- **Meta-labeling** via triple-barrier classification.
- **Slippage model** responsive to spread/vol/volume.
- **Live trading** adapters (e.g., QuantConnect / CCXT).
- **GPU** preprocessing via RAPIDS (cuDF/cuML) when scale warrants.
- richer reports, drift diagnostics, and experiment tracking.

Each Python stub is tagged with **“MVP – to be developed at this stage”** or **“NON MVP – to be developed at later stage”** inside the code so you (or Codex) can focus.

---

## 1) Folder Structure

algo-pca-pls-linear/
├─ README.md
├─ requirements.txt
├─ .env.example
├─ config/
│ ├─ config.yaml
│ ├─ data.yaml
│ ├─ model.yaml
│ ├─ cv.yaml
│ ├─ costs.yaml
│ └─ runtime.yaml
├─ scripts/
│ ├─ run_all.sh
│ └─ download_ohlcv_binance.py
├─ src/
│ ├─ cli.py
│ ├─ main_train.py
│ ├─ main_backtest.py
│ ├─ main_report.py
│ ├─ utils/...
│ ├─ data/...
│ ├─ features/...
│ ├─ labels/...
│ ├─ transforms/...
│ ├─ models/...
│ ├─ cv/...
│ ├─ costs/...
│ ├─ backtest/...
│ └─ evaluation/...
├─ evaluation/
│ ├─ reports/
│ ├─ artifacts/
│ ├─ charts/
│ └─ trades/
└─ data/ # created by downloader


---

## 2) Installation

```bash
# from repo root
python -m venv .venv
source .venv/bin/activate             # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

Python: 3.10–3.11 recommended.  
OS: Linux/macOS. (Windows works; sed -i in run_all.sh may need adaptation.)

## 3) Configuration (YAML)

`config/costs.yaml`

```yaml
slippage_bps: 5
commission_bps: 10
```

`config/runtime.yaml`

```yaml
seed: 42
blas_threads: 6
n_workers: 1
log_level: INFO
```

`config/model.yaml`

```yaml
reducer: pls          # pls | pca
n_components: 6
horizon: 6            # k bars ahead
vol_span: 20
elasticnet:
  alpha: 0.001
  l1_ratio: 0.1
logistic:
  C: 1.0
  penalty: l2
```

`config/cv.yaml`

```yaml
train: "365d"
valid: "90d"
test:  "30d"
step:  "30d"
embargo: "3d"
```

`config/data.yaml`

```yaml
symbol: BTCUSDT
bar: "1h"
start: "2024-06-10"
end:   "2025-10-16"
cache: "evaluation/artifacts/cache"
na_policy: "ffill"
source: "csv"
csv_path: "data/BTCUSDT3600_Jun2024_Oct2025.csv"   # run_all.sh updates this line
```

`config/config.yaml`

```yaml
include:
  - data.yaml
  - model.yaml
  - cv.yaml
  - costs.yaml
  - runtime.yaml
```

## 4) End-to-End Run

The script will:

1. Download Binance OHLCV → data/*.csv.
2. Inject the new CSV path into config/data.yaml.
3. Train: fit scaler + PLS/PCA + ElasticNet on walk-forward folds, save artifacts.
4. Backtest: pick thresholds on validation, simulate costs, write reports.
5. Report: print the latest summary.

```bash
bash scripts/run_all.sh
```

Defaults inside the script:

- `SYMBOL=BTCUSDT`
- `INTERVAL=3600` (1h)
- `START=2024-06-10`
- `END=2025-10-16`
- `BLAS_THREADS=6`
- `N_WORKERS=1`
- `CONFIG=config/config.yaml`

Override by exporting env vars before running, e.g.:

```bash
SYMBOL=ETHUSDT START=2025-01-01 END=2025-10-16 bash scripts/run_all.sh
```

## 5) Outputs

- `evaluation/reports/summary.json` – final equity, Sharpe (hourly), max DD.
- `evaluation/reports/trades.csv` – per-step ledger (weights, raw, costs, net).
- `evaluation/reports/equity_curve.csv` – cumulative equity time series.

Interactive charts (generated in-memory):

- Candlestick (Sep–Oct 2025) with buy/sell markers (Plotly).
- Equity curve (vectorbt; Plotly backend).

To persist charts as HTML, uncomment the `.write_html(...)` lines in `src/evaluation/plots.py` or `src/main_backtest.py`.

## 6) Plotting Stack

- Plotly: interactive web graphs (candles & lines). Output format: `application/vnd.plotly.v1+json`.
- vectorbt: uses Plotly internally; we use it to plot the equity curve quickly.
- qf helper: `qf.candlestick(df, signals, entry_trades=True)` stub provided.

## 7) Parallelization & BLAS

Default: `n_workers=1` (process-level) and `blas_threads=6` (intra-op).

To avoid oversubscription, usually pick one:

- `blas_threads=6`, `n_workers=1`, or
- `blas_threads=1`, `n_workers=6` (implement the multiprocessing branch in `utils/parallel.py` first).

You can set `--blas-threads` and `--n-workers` on the CLI (via `src/cli.py`).

## 8) Notes & Limitations

- This is research software. It does not place trades.
- Costs are conservative taker-style; real fills vary with market state.
- The candlestick window is fixed to 2025-09-01 → 2025-10-16 in `main_backtest.py`.
- For live trading, risk controls, exchange outages, funding flows, and slippage dynamics must be modeled more deeply.

## 9) Troubleshooting

- If vectorbt install fails: ensure a modern pip and platform wheels for numba/llvmlite.
- If charts don’t show in your environment, call `.write_html(...)` to disk and open in a browser.
- If CPU shows idle: try `blas_threads=1`, `n_workers=6` and implement the multiprocessing TODO in `utils/parallel.py`.
