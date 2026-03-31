# ETHUSDT LSTM Strategy

This project trains an LSTM-based classifier on ETH/USDT OHLCV data and backtests a probability-driven trading strategy against a Buy & Hold baseline.

The repository includes:

- `ETHUSDT_Strategy.py`: the main end-to-end training and backtesting script
- `ETHUSDT_Strategy.ipynb`: notebook version of the same pipeline with step-by-step explanations
- `ETHUSDT.csv`: input market data
- `ETHUSDT_trades_test.csv`: exported trade log from the test backtest
- `ETHUSDT_Strategy_Result.png`: equity curve and drawdown chart
- `ETHUSDT_Trade_Markers.png`: candlestick chart with buy/sell markers

## Overview

The pipeline does the following:

1. Load ETH/USDT OHLCV data from CSV.
2. Generate normalized technical features from price, volume, and candle structure.
3. Create 3-class labels: `short`, `hold`, `long`.
4. Split the data into train / validation / test using time order.
5. Standardize features using only the training split.
6. Create rolling sequences for the LSTM.
7. Train a 2-layer LSTM classifier with early stopping.
8. Select the trading probability threshold on the validation set.
9. Backtest on the test set and compare with Buy & Hold.
10. Export plots and a trade log.

## Data Format

The script expects `ETHUSDT.csv` with at least these columns:

- `timestamp`
- `open`
- `high`
- `low`
- `close`
- `volume`

Rows are sorted by `timestamp` before feature engineering.

## Features

The current feature set is built from raw OHLCV data only:

- `bb_width`
- `dist_ema200`
- `log_ret`
- `macd_hist_norm`
- `rsi_norm`
- `vol_rel`
- `vol_change`
- `body_ratio`
- `close_loc`

## Model

The model is:

- `LSTM(64, return_sequences=True)`
- `Dropout(0.2)`
- `LSTM(32)`
- `Dropout(0.2)`
- `Dense(16, relu)`
- `Dense(3, softmax)`

Labels are encoded as:

- `-1` = short
- `0` = hold
- `1` = long

## Current Trading Logic

The backtest uses model probabilities from the previous bar to avoid look-ahead bias.

Current behavior:

- Buy when `P(long) > signal_proba_threshold`
- Exit when `P(short) > signal_proba_threshold`
- Optionally require a confidence gap between `P(long)` and `P(short)`
- Force-close any open position on the final bar (`EOD`)
- Apply fees on both entry and exit
- Use `position_fraction * current_equity` for position sizing

Important note:

- The model predicts 3 classes (`short / hold / long`), but the current execution logic is long-only. `P(short)` is used as an exit signal, not to open a short position.

## Default Configuration

The main script currently uses:

- `H = 2`
- `WINDOW = 8`
- `LABEL_RETURN_THRESHOLD = 0.0025`
- `SIGNAL_THRESHOLD_GRID = [0.45]`
- `MIN_TRADES_VAL = 4`
- `GAP = WINDOW`
- `PURGE = H`
- `TRAIN_STRIDE = H`
- `EVAL_STRIDE = 1`
- `CONFIDENCE_MARGIN = 0.2`
- `TRADING_FEE = 0.0005`
- `POSITION_FRACTION = 1.0`
- `INITIAL_CAPITAL = 1000`

## Installation

Install the main dependencies with:

```bash
python3 -m pip install -r requirements.txt
```

The script also attempts to install `scikit-learn` and `tensorflow` automatically if they are missing.

## Run

To run the full pipeline:

```bash
python3 ETHUSDT_Strategy.py
```

This will:

- train the model
- select the validation threshold
- run the test backtest
- print summary statistics
- save charts and the trade log

## Outputs

After running the script, you should get:

- `ETHUSDT_trades_test.csv`: test-set trade log
- `ETHUSDT_Strategy_Result.png`: equity curve and drawdown comparison
- `ETHUSDT_Trade_Markers.png`: candlestick chart with entries and exits

## Notebook

If you prefer an interactive workflow, open:

```bash
ETHUSDT_Strategy.ipynb
```

The notebook mirrors the Python script and breaks the process into separate cells for:

- configuration
- feature engineering
- labeling
- splitting and scaling
- sequence creation
- model training
- threshold selection
- backtesting
- reporting and plotting

## Notes

- Data splitting is time-based; there is no shuffle.
- `StandardScaler` is fit only on the training set.
- Validation threshold selection is currently effectively fixed because the grid contains a single value: `0.45`.
- Buy & Hold is computed on the same test segment for comparison.
