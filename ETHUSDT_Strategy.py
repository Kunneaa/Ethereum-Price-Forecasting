"""
ETHUSDT LSTM Strategy
=====================================
Exported from ETHUSDT_Strategy.ipynb
"""
import os
import importlib
import subprocess
import random
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

os.environ.setdefault("PYTHONHASHSEED", "42")
os.environ.setdefault("TF_DETERMINISTIC_OPS", "1")

# ==================== SETUP ====================
def ensure(package, import_name=None):
    name = import_name or package
    try:
        importlib.import_module(name)
    except ImportError:
       
        subprocess.check_call([sys.executable, '-m', 'pip', '-q', 'install', package])

ensure('scikit-learn', 'sklearn')
ensure('tensorflow', 'tensorflow')

import tensorflow as tf
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.utils import to_categorical

pd.set_option('display.max_columns', 50)
plt.style.use('seaborn-v0_8')

def generate_optimized_features(df):
    """
    Generate optimized features using only OHLCV + timestamp with relative scaling.
    """
    df = df.copy()
    epsilon = 1e-9

    # Price dynamics
    df['log_ret'] = np.log(df['close'] / df['close'].shift(1))

    # Trend strength
    df['ema_200'] = df['close'].ewm(span=200, adjust=False).mean()
    df['dist_ema200'] = (df['close'] - df['ema_200']) / (df['ema_200'] + epsilon)

    # Momentum
    delta = df['close'].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1/14, min_periods=14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1/14, min_periods=14, adjust=False).mean()
    rs = avg_gain / (avg_loss + epsilon)
    rsi_raw = 100 - (100 / (1 + rs))
    df['rsi_norm'] = (rsi_raw - 50) / 50.0

    ema12 = df['close'].ewm(span=12, adjust=False).mean()
    ema26 = df['close'].ewm(span=26, adjust=False).mean()
    macd_line = ema12 - ema26
    signal_line = macd_line.ewm(span=9, adjust=False).mean()
    hist = macd_line - signal_line
    df['macd_hist_norm'] = hist / (df['close'] + epsilon)

    # Volatility
    bb_mid = df['close'].rolling(window=20).mean()
    bb_std = df['close'].rolling(window=20).std()
    df['bb_width'] = (2 * bb_std) / (bb_mid + epsilon)

    # Volume force
    df['vol_change'] = np.log(df['volume'] / (df['volume'].shift(1) + epsilon) + epsilon)
    vol_ma20 = df['volume'].rolling(window=20).mean()
    df['vol_rel'] = df['volume'] / (vol_ma20 + epsilon)

    # Candle micro-structure
    total_range = df['high'] - df['low']
    body = (df['close'] - df['open']).abs()
    df['body_ratio'] = body / (total_range + epsilon)
    df['close_loc'] = (df['close'] - df['low']) / (total_range + epsilon)

    return df


# ==================== BACKTEST METRICS ====================
def annualized_return(r, ann_factor=365*24*2):
    if len(r) == 0:
        return np.nan
    return (1 + r).prod() ** (ann_factor / len(r)) - 1


def sharpe_ratio(r, ann_factor=365*24*2):
    if r.std() == 0:
        return np.nan
    return np.sqrt(ann_factor) * r.mean() / r.std()


def max_drawdown(equity_curve):
    peak = equity_curve.cummax()
    dd = equity_curve / peak - 1
    return dd.min()


def set_global_determinism(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    try:
        tf.keras.utils.set_random_seed(seed)
    except Exception:
        pass
    try:
        tf.config.experimental.enable_op_determinism()
    except Exception:
        pass


def total_return_from_bar_returns(r):
    r = pd.Series(r, dtype=float)
    if len(r) == 0:
        return np.nan
    return (1 + r).prod() - 1


def select_threshold_on_validation(
    val_prices,
    val_returns,
    val_proba,
    confidence_margin,
    fee,
    position_fraction,
    threshold_grid,
    min_trades=5,
):
    bh_val = pd.Series(val_returns).iloc[1:].reset_index(drop=True)
    bh_total_ret = total_return_from_bar_returns(bh_val)
    best = None

    for th in threshold_grid:
        strat_ret, details = simple_backtest_with_trend(
            val_prices,
            val_proba,
            signal_proba_threshold=th,
            confidence_margin=confidence_margin,
            fee=fee,
            position_fraction=position_fraction,
            return_details=True,
        )
        trades = int(details["buy_entries"])
        strat_total_ret = total_return_from_bar_returns(strat_ret)
        sh = sharpe_ratio(strat_ret)
        alpha_vs_bh = strat_total_ret - bh_total_ret if np.isfinite(strat_total_ret) and np.isfinite(bh_total_ret) else -np.inf
        trade_ok = 1 if trades >= min_trades else 0
        score = (
            trade_ok,
            alpha_vs_bh,
            sh if np.isfinite(sh) else -1e9,
            trades,
            strat_total_ret if np.isfinite(strat_total_ret) else -np.inf,
        )
        if (best is None) or (score > best["score"]):
            best = {
                "threshold": float(th),
                "val_trades": trades,
                "val_total_ret": strat_total_ret,
                "val_bh_total_ret": bh_total_ret,
                "val_alpha_vs_bh": alpha_vs_bh,
                "val_sharpe": sh,
                "score": score,
            }
    return best


def simple_backtest_with_trend(
    prices,
    predictions,
    signal_proba_threshold=0.55,
    confidence_margin=0.0,
    fee=0.0005,
    position_fraction=1.0,
    return_details=False,
):
    
    prices = np.asarray(prices, dtype=float)
    predictions = np.asarray(predictions, dtype=float)
    if predictions.ndim != 2 or predictions.shape[1] < 3:
        raise ValueError("predictions must be 2D with at least 3 columns: [short, hold, long].")
    signal_proba_threshold = float(signal_proba_threshold)
    if not (0.0 < signal_proba_threshold < 1.0):
        raise ValueError("signal_proba_threshold must be in (0, 1).")
    confidence_margin = float(confidence_margin)
    if not (0.0 <= confidence_margin < 1.0):
        raise ValueError("confidence_margin must be in [0, 1).")

    n = min(len(prices),len(predictions))
    if n <= 1:
        empty = pd.Series(dtype=float)
        if return_details:
            return empty, {
                "positions": np.array([], dtype=int),
                "trades": [],
                "buy_entries": 0,
                "sell_exits": 0,
                "exit_signal": 0,
                "exit_eod": 0,
            }
        return empty

    position_fraction = float(position_fraction)
    if (not np.isfinite(position_fraction)) or position_fraction <= 0:
        raise ValueError("position_fraction must be a positive finite number.")

    strat_returns = []
    positions = []
    trades = []

    in_position = False
    units = 0.0
    entry_notional = 0.0
    entry_fee_paid = 0.0
    entry_idx = None
    entry_price = np.nan
    equity = 1.0

    buy_entries = 0
    sell_exits = 0
    exit_signal = 0
    exit_eod = 0

    def _charge_fee(notional):
        return fee * notional

    for i in range(n - 1):
        equity_before_bar = equity
        price_i = prices[i]
        if i == 0:
            buy_signal = False
            sell_signal = False
        else:
            short_prob, _, long_prob = predictions[i - 1]
            buy_signal = np.isfinite(long_prob) and (long_prob > signal_proba_threshold)
            sell_signal = np.isfinite(short_prob) and (short_prob > signal_proba_threshold)
            if confidence_margin > 0 and np.isfinite(long_prob) and np.isfinite(short_prob):
                buy_signal = buy_signal and ((long_prob - short_prob) >= confidence_margin)
                sell_signal = sell_signal and ((short_prob - long_prob) >= confidence_margin)

            if buy_signal and sell_signal:
                buy_signal = long_prob >= short_prob
                sell_signal = short_prob > long_prob

        if (not in_position) and buy_signal:
            entry_notional = equity * position_fraction
            if (not np.isfinite(entry_notional)) or entry_notional <= 0:
                strat_returns.append(0.0)
                positions.append(0)
                continue
            if (not np.isfinite(price_i)) or price_i <= 0:
                strat_returns.append(0.0)
                positions.append(0)
                continue
            units = entry_notional / price_i
            entry_fee_paid = _charge_fee(entry_notional)
            equity -= entry_fee_paid
            entry_idx = i
            entry_price = price_i
            in_position = True
            buy_entries += 1

        elif in_position and np.isfinite(entry_price) and np.isfinite(price_i):
            if sell_signal:
                exit_notional = units * price_i
                exit_fee_paid = _charge_fee(exit_notional)
                equity -= exit_fee_paid
                pnl = exit_notional - entry_notional
                trades.append({
                    "size": position_fraction,
                    "entry_idx": entry_idx,
                    "exit_idx": i,
                    "entry_price": entry_price,
                    "exit_price": price_i,
                    "pnl": pnl,
                    "net_pnl": pnl - entry_fee_paid - exit_fee_paid,
                    "bars_held": i - entry_idx if entry_idx is not None else 0,
                    "exit_reason": "SignalSell",
                })
                exit_signal += 1
                sell_exits += 1
                in_position = False
                units = 0.0
                entry_notional = 0.0
                entry_fee_paid = 0.0
                entry_idx = None
                entry_price = np.nan

        next_price = prices[i + 1]
        if in_position and units > 0 and np.isfinite(price_i) and np.isfinite(next_price):
            equity += units * (next_price - price_i)

        if i == n - 2 and in_position and units > 0 and entry_idx is not None and np.isfinite(entry_price):
            final_price = next_price
            exit_notional = units * final_price
            exit_fee_paid = _charge_fee(exit_notional)
            equity -= exit_fee_paid
            pnl_eod = exit_notional - entry_notional
            trades.append({
                "size": position_fraction,
                "entry_idx": entry_idx,
                "exit_idx": i + 1,
                "entry_price": entry_price,
                "exit_price": final_price,
                "pnl": pnl_eod,
                "net_pnl": pnl_eod - entry_fee_paid - exit_fee_paid,
                "bars_held": (i + 1) - entry_idx,
                "exit_reason": "EOD",
            })
            exit_eod += 1
            sell_exits += 1
            in_position = False
            units = 0.0
            entry_notional = 0.0
            entry_fee_paid = 0.0
            entry_idx = None
            entry_price = np.nan

        if equity_before_bar > 0 and np.isfinite(equity_before_bar) and np.isfinite(equity):
            bar_ret = equity / equity_before_bar - 1
        else:
            bar_ret = 0.0

        strat_returns.append(bar_ret)
        positions.append(1 if in_position else 0)

    strat_returns = pd.Series(strat_returns, dtype=float)

    if return_details:
        details = {
            "positions": np.array(positions, dtype=int),
            "trades": trades,
            "buy_entries": buy_entries,
            "sell_exits": sell_exits,
            "exit_signal": exit_signal,
            "exit_eod": exit_eod,
        }
        return strat_returns, details

    return strat_returns
# ==================== MAIN ====================
def main():
    # ===== CONFIG =====
    set_global_determinism(42)
    tf.keras.backend.clear_session()

    H = 2 # Horizon: 2 bars = 60 minutes
    WINDOW = 8 # 4 hours
    LABEL_RETURN_THRESHOLD = 0.0025  # return threshold used to create y labels (e.g. 0.0025 = 0.25%)
    SIGNAL_THRESHOLD_GRID = np.array([0.45])  # fixed from best sweep result
    MIN_TRADES_VAL = 4
    GAP = WINDOW  # buffer between splits to reduce leakage
    PURGE = H  # purge label leakage because future_ret uses shift(-H)
    TRAIN_STRIDE = H  # reduce excessive overlap in train sequences
    EVAL_STRIDE = 1  # keep full time coverage for val/test backtests
    CONFIDENCE_MARGIN = 0.2 # margin between P(long) and P(short) (0..1)
    TRADING_FEE = 0.0005  # 0.05% per entry/exit
    POSITION_FRACTION = 1.0  # Fraction of current equity allocated per position (compounding)
    INITIAL_CAPITAL = 1000  # USDT

    if not (0.0 < LABEL_RETURN_THRESHOLD < 1.0):
        raise ValueError("LABEL_RETURN_THRESHOLD must be in (0, 1), e.g. 0.0025 for 0.25%.")
    if len(SIGNAL_THRESHOLD_GRID) == 0:
        raise ValueError("SIGNAL_THRESHOLD_GRID is empty.")
    if (np.min(SIGNAL_THRESHOLD_GRID) <= 0.0) or (np.max(SIGNAL_THRESHOLD_GRID) >= 1.0):
        raise ValueError("SIGNAL_THRESHOLD_GRID values must be in (0, 1).")
    if not (0.0 <= CONFIDENCE_MARGIN < 1.0):
        raise ValueError("CONFIDENCE_MARGIN must be in [0, 1).")
    
    # ===== LOAD DATA =====
    print("=" * 70)
    print("📂 LOADING DATA")
    print("=" * 70)
    
    path = 'ETHUSDT.csv'
    df = pd.read_csv(path)
    _df = df.copy()
    _df['timestamp'] = pd.to_datetime(_df['timestamp'])
    _df = _df.sort_values('timestamp').reset_index(drop=True)
    
    print(f"Data shape: {_df.shape}")
    print(f"Date range: {_df['timestamp'].iloc[0]} → {_df['timestamp'].iloc[-1]}")
    
    # ===== FEATURE ENGINEERING =====
    print("\n" + "=" * 70)
    print("📊 FEATURE ENGINEERING")
    print("=" * 70)
    
    _df = generate_optimized_features(_df)

    _df['ret'] = _df['close'].pct_change().fillna(0)
    
    print("✅ Features created")
    
    # ===== CREATE LABELS =====
    _df['future_ret'] = _df['close'].shift(-H) / _df['close'] - 1
    _df['label'] = 0
    _df.loc[_df['future_ret'] > LABEL_RETURN_THRESHOLD, 'label'] = 1
    _df.loc[_df['future_ret'] < -LABEL_RETURN_THRESHOLD, 'label'] = -1
    
    # Features for the LSTM
    feature_cols = [
        'bb_width',
        'dist_ema200',
        'log_ret',
        'macd_hist_norm',
        'rsi_norm',
        'vol_rel',
        'vol_change',
        'body_ratio',
        'close_loc',
    ]

    base_cols = [
        'timestamp', 'open', 'close', 'high', 'low', 'label',
        'ema_200',
        'bb_width',
        'ret',
        'dist_ema200', 'vol_rel', 'close_loc', 'body_ratio'
    ]
    selected_cols = list(dict.fromkeys(base_cols + feature_cols))
    data = (
        _df[selected_cols + ['future_ret']]
        .dropna()
        .drop(columns=['future_ret'])
        .reset_index(drop=True)
    )
    
    print(f"\nData size after dropna: {data.shape}")
    print(f"\nLabel distribution:")
    print(data['label'].value_counts().sort_index())
    
    # ===== TRAIN/VAL/TEST SPLIT =====
    n = len(data)
    train_end = int(n * 0.7)
    val_end = int(n * 0.85)

    train_stop = train_end - PURGE
    val_start = train_end + GAP
    val_stop = val_end - PURGE
    test_start = val_end + GAP

    train_df = data.iloc[:train_stop]
    val_df = data.iloc[val_start:val_stop]
    test_df = data.iloc[test_start:]

    if min(len(train_df), len(val_df), len(test_df)) <= WINDOW:
        raise ValueError(
            f"Split does not have enough data after purge/gap. "
            f"train={len(train_df)}, val={len(val_df)}, test={len(test_df)}, window={WINDOW}"
        )
    
    print(f"\nTrain: {train_df.shape}, Val: {val_df.shape}, Test: {test_df.shape}")
    print(f"Split config: GAP={GAP}, PURGE={PURGE}, TRAIN_STRIDE={TRAIN_STRIDE}, EVAL_STRIDE={EVAL_STRIDE}")
    
    # ===== STANDARDIZE =====
    scaler = StandardScaler()
    X_train_raw = train_df[feature_cols].values
    X_val_raw = val_df[feature_cols].values
    X_test_raw = test_df[feature_cols].values
    
    scaler.fit(X_train_raw)
    X_train_scaled = scaler.transform(X_train_raw)
    X_val_scaled = scaler.transform(X_val_raw)
    X_test_scaled = scaler.transform(X_test_raw)
    
    # ===== CREATE SEQUENCES =====
    def make_sequences(features, labels, window, stride=1):
        X, y = [], []
        for i in range(window - 1, len(features), stride):
            X.append(features[i - window + 1:i + 1])
            y.append(labels[i])
        return np.array(X), np.array(y)
    
    X_train, y_train = make_sequences(X_train_scaled, train_df['label'].values, WINDOW, stride=TRAIN_STRIDE)
    X_val, y_val = make_sequences(X_val_scaled, val_df['label'].values, WINDOW, stride=EVAL_STRIDE)
    X_test, _ = make_sequences(X_test_scaled, test_df['label'].values, WINDOW, stride=EVAL_STRIDE)
    
    print(f"\nSequence shapes: Train {X_train.shape}, Val {X_val.shape}, Test {X_test.shape}")
    
    # ===== BUILD LSTM MODEL =====
    print("\n" + "=" * 70)
    print("🧠 BUILDING LSTM MODEL")
    print("=" * 70)
    
    y_train_cat = to_categorical(y_train + 1, num_classes=3)
    y_val_cat = to_categorical(y_val + 1, num_classes=3)

    model = Sequential([
        LSTM(64, return_sequences=True, input_shape=(WINDOW, X_train.shape[2])),
        Dropout(0.2),
        LSTM(32),
        Dropout(0.2),
        Dense(16, activation='relu'),
        Dense(3, activation='softmax')
    ])
    
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    model.summary()
    
    # ===== TRAIN =====
    print("\n" + "=" * 70)
    print("🚀 TRAINING")
    print("=" * 70)
    
    early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
    
    model.fit(
        X_train, y_train_cat,
        validation_data=(X_val, y_val_cat),
        epochs=30,
        batch_size=128,
        callbacks=[early_stop],
        shuffle=False,
        verbose=1
    )
    
    # ===== DECISION PARAMS (VALIDATION-SELECTION) =====
    print("\n" + "=" * 70)
    print("⚙️ SELECTING DECISION PARAMS ON VALIDATION")
    print("=" * 70)

    val_proba = model.predict(X_val, verbose=0)
    val_prices = val_df['close'].iloc[WINDOW-1:].values
    val_returns = val_df['ret'].iloc[WINDOW-1:].fillna(0).values

    test_proba = model.predict(X_test, verbose=0)
    test_prices = test_df['close'].iloc[WINDOW-1:].values
    test_returns = test_df['ret'].iloc[WINDOW-1:].fillna(0).values

    threshold_pick = select_threshold_on_validation(
        val_prices=val_prices,
        val_returns=val_returns,
        val_proba=val_proba,
        confidence_margin=CONFIDENCE_MARGIN,
        fee=TRADING_FEE,
        position_fraction=POSITION_FRACTION,
        threshold_grid=SIGNAL_THRESHOLD_GRID,
        min_trades=MIN_TRADES_VAL,
    )
    if threshold_pick is None:
        raise RuntimeError("Failed to select signal threshold from validation set.")

    best_signal_threshold = threshold_pick["threshold"]

    print(
        f"Using signal_proba_threshold={best_signal_threshold:.3f}, "
        f"confidence_margin={CONFIDENCE_MARGIN:.3f}, position_fraction={POSITION_FRACTION:.2f}"
    )
    print(
        f"Validation pick: trades={threshold_pick['val_trades']}, "
        f"strategy_return={threshold_pick['val_total_ret']*100:.2f}%, "
        f"buyhold_return={threshold_pick['val_bh_total_ret']*100:.2f}%, "
        f"alpha={threshold_pick['val_alpha_vs_bh']*100:.2f}%"
    )
    if np.isfinite(threshold_pick["val_alpha_vs_bh"]) and threshold_pick["val_alpha_vs_bh"] < 0:
        print("⚠️ Validation alpha is negative: the strategy has not outperformed Buy & Hold on the validation set.")

    # ===== BACKTEST ON TEST SET =====
    print("\n" + "=" * 70)
    print("📊 BACKTEST ON TEST SET")
    print("=" * 70)
    
    strat_ret, bt_details = simple_backtest_with_trend(
        test_prices,
        test_proba,
        signal_proba_threshold=best_signal_threshold,
        confidence_margin=CONFIDENCE_MARGIN,
        fee=TRADING_FEE,
        position_fraction=POSITION_FRACTION,
        return_details=True,
    )
    trades = bt_details['trades']
    equity = (1 + strat_ret).cumprod()

    trades_df = pd.DataFrame(trades)
    if not trades_df.empty:
        trades_df['pnl_pct_initial'] = trades_df['pnl'] * 100
        trades_df['net_pnl_pct_initial'] = trades_df['net_pnl'] * 100
        trades_df.to_csv('ETHUSDT_trades_test.csv', index=False)
        print("\n📜 TRADE LOG (TEST) — saved to ETHUSDT_trades_test.csv")
        print(trades_df.head(10).to_string(index=False))
        if len(trades_df) > 10:
            print("...")
            print(trades_df.tail(10).to_string(index=False))
    else:
        print("\n📜 TRADE LOG (TEST): No closed trades")
    
    metrics = {
        'Sharpe': sharpe_ratio(strat_ret),
        'Annualized Return': annualized_return(strat_ret),
        'Max Drawdown': max_drawdown(equity),
    }
    
    # Buy & Hold
    bh_ret = pd.Series(test_returns)
    bh_ret = bh_ret.iloc[1:].reset_index(drop=True)
    equity_bh = (1 + bh_ret).cumprod()
    bh_metrics = {
        'Sharpe': sharpe_ratio(bh_ret),
        'Annualized Return': annualized_return(bh_ret),
        'Max Drawdown': max_drawdown(equity_bh)
    }
    
    # ===== RESULTS =====
    print("\n" + "=" * 70)
    print("📈 RESULTS")
    print("=" * 70)
    
    equity_1k = INITIAL_CAPITAL * np.insert(equity.values, 0, 1.0)
    equity_bh_1k = INITIAL_CAPITAL * np.insert(equity_bh.values, 0, 1.0)
    
    print(f"\n🔹 LSTM Buy/Sell (no EMA filter):")
    print(f"   Entry: Buy when P(long) > signal_proba_threshold")
    print(f"   Exit: Sell when P(short) > signal_proba_threshold")
    print(f"   Trading fee: 0.05% per entry/exit")
    print(f"   Final capital: ${equity_1k[-1]:,.2f}")
    print(f"   Profit: ${equity_1k[-1] - INITIAL_CAPITAL:,.2f} ({(equity_1k[-1]/INITIAL_CAPITAL - 1)*100:.2f}%)")
    print(f"   Max Drawdown: {max_drawdown(pd.Series(equity_1k))*100:.2f}%")
    print(f"   Sharpe Ratio: {metrics['Sharpe']:.4f}")
    print(f"   Annualized Return: {metrics['Annualized Return']*100:.2f}%")
    
    print(f"\n🔹 Buy & Hold:")
    print(f"   Final capital: ${equity_bh_1k[-1]:,.2f}")
    print(f"   Profit: ${equity_bh_1k[-1] - INITIAL_CAPITAL:,.2f} ({(equity_bh_1k[-1]/INITIAL_CAPITAL - 1)*100:.2f}%)")
    print(f"   Sharpe Ratio: {bh_metrics['Sharpe']:.4f}")
    
    # ===== PLOT =====
    _, axes = plt.subplots(2, 1, figsize=(14, 10))
    
    axes[0].plot(equity_1k, label='LSTM Buy/Sell', color='blue', linewidth=1.5)
    axes[0].plot(equity_bh_1k, label='Buy & Hold', color='green', alpha=0.7, linewidth=1.2)
    axes[0].axhline(INITIAL_CAPITAL, color='black', linestyle='--', alpha=0.5, label=f'Initial capital: ${INITIAL_CAPITAL:,}')
    axes[0].set_xlabel('Bars')
    axes[0].set_ylabel('Capital (USDT)')
    axes[0].set_title('📈 Equity Curves: LSTM Buy/Sell vs Buy & Hold', fontsize=14, fontweight='bold')
    axes[0].legend(loc='best')
    axes[0].grid(True, alpha=0.3)
    
    def calculate_drawdown(equity):
        peak = pd.Series(equity).cummax()
        dd = (equity - peak) / peak * 100
        return dd
    
    dd_strat = calculate_drawdown(equity_1k)
    dd_bh = calculate_drawdown(equity_bh_1k)
    
    axes[1].fill_between(range(len(dd_strat)), dd_strat, 0, alpha=0.5, color='blue', label='LSTM Signal Drawdown')
    axes[1].fill_between(range(len(dd_bh)), dd_bh, 0, alpha=0.5, color='green', label='Buy & Hold Drawdown')
    axes[1].set_xlabel('Bars')
    axes[1].set_ylabel('Drawdown (%)')
    axes[1].set_title('📉 Drawdown Comparison', fontsize=14, fontweight='bold')
    axes[1].legend(loc='best')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('ETHUSDT_Strategy_Result.png', dpi=150)
    plt.show()

    # ===== CANDLESTICK CHART WITH BUY/SELL MARKERS =====
    plot_timestamps = test_df['timestamp'].iloc[WINDOW-1:].reset_index(drop=True)
    plot_open = test_df['open'].iloc[WINDOW-1:].reset_index(drop=True)
    plot_high = test_df['high'].iloc[WINDOW-1:].reset_index(drop=True)
    plot_low = test_df['low'].iloc[WINDOW-1:].reset_index(drop=True)
    plot_close = test_df['close'].iloc[WINDOW-1:].reset_index(drop=True)
    plot_ema200 = test_df['ema_200'].shift(1).iloc[WINDOW-1:].reset_index(drop=True)

    buy_entry_idx = []
    sell_exit_idx = []
    eod_exit_idx = []

    for t in trades:
        buy_entry_idx.append(int(t['entry_idx']))
        if t['exit_reason'] == 'SignalSell':
            sell_exit_idx.append(int(t['exit_idx']))
        elif t['exit_reason'] == 'EOD':
            eod_exit_idx.append(int(t['exit_idx']))

    def keep_valid_indices(indices, n_points):
        return [i for i in indices if 0 <= i < n_points]

    n_points = len(plot_close)
    buy_entry_idx = keep_valid_indices(buy_entry_idx, n_points)
    sell_exit_idx = keep_valid_indices(sell_exit_idx, n_points)
    eod_exit_idx = keep_valid_indices(eod_exit_idx, n_points)

    fig_price, ax_price = plt.subplots(figsize=(16, 9))
    x_vals = mdates.date2num(pd.to_datetime(plot_timestamps))
    candle_width = 0.015

    for x, o, h, l, c in zip(x_vals, plot_open, plot_high, plot_low, plot_close):
        color = 'green' if c >= o else 'red'
        ax_price.vlines(x, l, h, color=color, linewidth=0.8, alpha=0.9)
        body_bottom = min(o, c)
        body_height = abs(c - o)
        if body_height == 0:
            body_height = max(abs(c) * 1e-6, 1e-6)
        rect = plt.Rectangle(
            (x - candle_width / 2, body_bottom),
            candle_width,
            body_height,
            facecolor=color,
            edgecolor=color,
            alpha=0.85,
        )
        ax_price.add_patch(rect)

    ax_price.plot(
        x_vals,
        plot_ema200.values,
        color='purple',
        linewidth=1.2,
        alpha=0.9,
        label='EMA200 (ref only)',
        zorder=2,
    )

    if buy_entry_idx:
        ax_price.scatter(
            x_vals[buy_entry_idx],
            plot_close.iloc[buy_entry_idx],
            marker='^',
            s=70,
            color='blue',
            label='Buy',
            zorder=3,
        )
    if sell_exit_idx:
        ax_price.scatter(
            x_vals[sell_exit_idx],
            plot_close.iloc[sell_exit_idx],
            marker='v',
            s=70,
            color='black',
            label='Sell',
            zorder=3,
        )
    if eod_exit_idx:
        ax_price.scatter(
            x_vals[eod_exit_idx],
            plot_close.iloc[eod_exit_idx],
            marker='D',
            s=55,
            color='orange',
            label='EOD Sell',
            zorder=3,
        )

    ax_price.set_title('ETHUSDT Candlestick with LSTM Buy/Sell', fontsize=13, fontweight='bold')
    ax_price.set_xlabel('Time')
    ax_price.set_ylabel('Price')
    ax_price.grid(True, alpha=0.3)
    ax_price.legend(loc='best')
    ax_price.xaxis_date()
    ax_price.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d %H:%M'))
    fig_price.autofmt_xdate()

    plt.tight_layout()
    plt.savefig('ETHUSDT_Trade_Markers.png', dpi=150)
    plt.show()
    
    # ===== TRADE STATISTICS =====
    print("\n" + "=" * 70)
    print("📊 TRADE STATISTICS")
    print("=" * 70)
    
    positions = bt_details['positions']
    
    # Position distribution
    print(f"\n📈 POSITION DISTRIBUTION:")
    print(f"   In-position bars: {(positions == 1).sum()} ({(positions == 1).mean()*100:.1f}%)")
    print(f"   Cash bars: {(positions == 0).sum()} ({(positions == 0).mean()*100:.1f}%)")
    
    print(f"\n📍 ENTRY/EXIT COUNTS:")
    print(f"   Buy Entry: {bt_details['buy_entries']}")
    print(f"   Sell Exit (LSTM signal): {bt_details['exit_signal']}")
    print(f"   Sell Exit (end of test): {bt_details['exit_eod']}")
    
    if trades:
        roundtrip_df = trades_df.copy()
        winning = roundtrip_df[roundtrip_df['net_pnl'] > 0]
        losing = roundtrip_df[roundtrip_df['net_pnl'] <= 0]

        avg_net_pnl = np.mean(roundtrip_df['net_pnl']) * 100
        avg_bars = np.mean(roundtrip_df['bars_held'])
        
        print(f"\n📊 TRADE SUMMARY:")
        print(f"   Total closed positions: {len(roundtrip_df)}")
        print(f"   Winners (after fees): {len(winning)} ({len(winning)/len(roundtrip_df)*100:.1f}%)")
        print(f"   Losers (after fees): {len(losing)} ({len(losing)/len(roundtrip_df)*100:.1f}%)")
        print(f"   Buy->Sell trades: {len(roundtrip_df)}")
        print(f"   Avg Net PnL/trade: {avg_net_pnl:.3f}%")
        print(f"   Avg holding: {avg_bars:.1f} bars ({avg_bars*0.5:.1f} hours)")
    else:
        print("\n📊 TRADE SUMMARY:")
        print("   No closed trades during the test period.")
    
    # ===== SUMMARY TABLE =====
    print("\n" + "=" * 80)
    print("📋 SUMMARY TABLE")
    print("=" * 80)
    
    summary_df = pd.DataFrame({
        'Strategy': ['LSTM Buy/Sell', 'Buy & Hold'],
        'Starting Capital': [f'${INITIAL_CAPITAL:,}'] * 2,
        'Ending Capital': [f'${equity_1k[-1]:,.2f}', f'${equity_bh_1k[-1]:,.2f}'],
        'Return (%)': [f'{(equity_1k[-1]/INITIAL_CAPITAL-1)*100:.2f}%',
                       f'{(equity_bh_1k[-1]/INITIAL_CAPITAL-1)*100:.2f}%'],
        'Sharpe': [f'{metrics["Sharpe"]:.3f}', f'{bh_metrics["Sharpe"]:.3f}'],
        'Ann. Return': [f'{metrics["Annualized Return"]*100:.2f}%', 
                        f'{bh_metrics["Annualized Return"]*100:.2f}%'],
        'Max DD (%)': [f'{min(dd_strat):.2f}%', f'{min(dd_bh):.2f}%'],
    })
    print(summary_df.to_string(index=False))

    print(f"\n📌 Configuration:")
    print(f"   - Label return threshold: {LABEL_RETURN_THRESHOLD:.4f} ({LABEL_RETURN_THRESHOLD*100:.2f}%)")
    print(f"   - Signal probability threshold: {best_signal_threshold:.2f}")
    print(f"   - Threshold selection: validation alpha vs Buy&Hold, min trades={MIN_TRADES_VAL}, grid={list(np.round(SIGNAL_THRESHOLD_GRID, 2))}")
    print(f"   - Confidence margin: {CONFIDENCE_MARGIN:.2f}")
    print(f"   - Trading Fee: 0.05% per entry/exit (0.1% round-trip)")
    print(f"   - Position sizing: {POSITION_FRACTION:.2f} x current equity per trade (compounding)")
    print(f"   - Buy: P(long) > signal_proba_threshold")
    print(f"   - Sell: P(short) > signal_proba_threshold")
    print(f"   - LSTM features: {feature_cols}")
    print(f"   - LSTM: 64→32 units, Window={WINDOW} bars")
    
    print("\n" + "=" * 70)
    print("✅ DONE! Plots saved to ETHUSDT_Strategy_Result.png and ETHUSDT_Trade_Markers.png")
    print("=" * 70)


if __name__ == "__main__":
    main()
