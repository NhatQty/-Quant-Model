"""
Quant Trading Engine — CSV-in, backtest-out
Educational research prototype; NOT financial advice.

Required CSV columns:
timestamp, open, high, low, close, volume

Run:
    python quant_engine.py --csv data.csv
Optional:
    python quant_engine.py --csv data.csv --initial-capital 10000 --risk 0.01 --fee 0.0005

Assumptions:
- Signals are calculated from completed candles.
- Orders enter at the NEXT candle's open (reduces look-ahead bias).
- One position at a time; long and short are both allowed.
- SL/TP are ATR-based.
- If SL and TP are both touched in the same candle, stop-loss is assumed first
  (conservative assumption with OHLC-only data).
- Position size targets a fraction of equity at risk based on stop distance.
- Fees are charged on entry and exit notional; slippage is a configurable
  percentage of price.
- This is a bar-based prototype. It does not model funding, borrow costs,
  liquidation, spread dynamics, partial fills, or exchange-specific rules.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = ["timestamp", "open", "high", "low", "close", "volume"]

# Kolom sinyal dan label tampilannya, dipakai untuk vote & laporan entry.
SIGNAL_LABELS: list[tuple[str, str]] = [
    ("sig_vwap", "Session VWAP"),
    ("sig_zscore", "Z-Score"),
    ("sig_std_channel", "Std Channel"),
    ("sig_atr_channel", "ATR Channel"),
    ("sig_sma_atr_formula", "SMA12+ATR"),
]
SIGNAL_COLS = [col for col, _ in SIGNAL_LABELS]
VOTE_THRESHOLD = 3


def load_market_data(csv_path: str) -> pd.DataFrame:
    """Read and validate OHLCV data from CSV."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"CSV tidak ditemukan: {path.resolve()}")

    df = pd.read_csv(path)
    df.columns = [str(c).strip().lower() for c in df.columns]

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            f"Kolom CSV kurang: {missing}\n"
            f"Kolom wajib: {REQUIRED_COLUMNS}"
        )

    df = df[REQUIRED_COLUMNS].copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")

    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=REQUIRED_COLUMNS)
    df = df.sort_values("timestamp").drop_duplicates("timestamp", keep="last")
    df = df.reset_index(drop=True)

    if len(df) < 60:
        raise ValueError(
            f"Data hanya {len(df)} candle. Gunakan minimal 60 candle; "
            "lebih banyak data biasanya lebih berguna."
        )

    if (df[["open", "high", "low", "close"]] <= 0).any().any():
        raise ValueError("Harga OHLC harus lebih besar dari 0.")
    if (df["volume"] < 0).any():
        raise ValueError("Volume tidak boleh negatif.")
    if (df["high"] < df["low"]).any():
        raise ValueError("Ditemukan candle dengan high < low.")
    if (df["high"] < df[["open", "close"]].max(axis=1)).any():
        raise ValueError("Ada candle dengan high lebih rendah dari open/close.")
    if (df["low"] > df[["open", "close"]].min(axis=1)).any():
        raise ValueError("Ada candle dengan low lebih tinggi dari open/close.")

    return df


def calculate_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Wilder-style ATR approximation using a rolling mean of true range."""
    previous_close = df["close"].shift(1)
    true_range = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - previous_close).abs(),
            (df["low"] - previous_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return true_range.rolling(period, min_periods=period).mean()


def make_direction(price: pd.Series, lower: pd.Series, upper: pd.Series) -> pd.Series:
    """Mean-reversion band signal: +1 BUY, -1 SELL, 0 NEUTRAL."""
    signal = pd.Series(0, index=price.index, dtype="int64")
    signal.loc[price < lower] = 1
    signal.loc[price > upper] = -1
    return signal


def build_strategy_signals(
    df: pd.DataFrame,
    z_window: int = 50,
    channel_window: int = 20,
    atr_period: int = 14,
    z_threshold: float = 2.0,
    std_multiplier: float = 2.0,
    atr_channel_multiple: float = 1.5,
    fuel: float = 1.0,
    formula_multiple: float = 1.5,
) -> pd.DataFrame:
    """
    Five agreed methods:
      1. Session VWAP (directional: close above VWAP = BUY; below = SELL)
      2. Rolling Z-Score (mean reversion at +/- threshold)
      3. Standard Deviation Channel (mean reversion at +/- 2 std)
      4. ATR Channel (mean reversion around rolling mean +/- ATR multiple)
      5. SMA(12) +/- (ATR * Fuel * Multiple)

    These are explicit starter rules, not validated profitable strategies.
    """
    result = df.copy()
    result["atr"] = calculate_atr(result, atr_period)

    # Session VWAP: reset each calendar date. Typical price is (H + L + C) / 3.
    typical_price = (result["high"] + result["low"] + result["close"]) / 3.0
    session_key = result["timestamp"].dt.date
    cumulative_pv = (typical_price * result["volume"]).groupby(session_key).cumsum()
    cumulative_volume = result["volume"].groupby(session_key).cumsum().replace(0, np.nan)
    result["vwap"] = cumulative_pv / cumulative_volume

    # Z-Score uses only trailing rolling statistics, not full-sample statistics.
    z_mean = result["close"].rolling(z_window, min_periods=z_window).mean()
    z_std = result["close"].rolling(z_window, min_periods=z_window).std(ddof=0)
    result["z_score"] = (result["close"] - z_mean) / z_std.replace(0, np.nan)
    result["sig_zscore"] = 0
    result.loc[result["z_score"] <= -z_threshold, "sig_zscore"] = 1
    result.loc[result["z_score"] >= z_threshold, "sig_zscore"] = -1

    # Standard Deviation Channel.
    sd_mean = result["close"].rolling(
        channel_window, min_periods=channel_window
    ).mean()
    sd_std = result["close"].rolling(
        channel_window, min_periods=channel_window
    ).std(ddof=0)
    result["std_lower"] = sd_mean - std_multiplier * sd_std
    result["std_upper"] = sd_mean + std_multiplier * sd_std
    result["sig_std_channel"] = make_direction(
        result["close"], result["std_lower"], result["std_upper"]
    )

    # ATR Channel around a rolling price mean.
    atr_mean = result["close"].rolling(
        channel_window, min_periods=channel_window
    ).mean()
    result["atr_channel_lower"] = atr_mean - atr_channel_multiple * result["atr"]
    result["atr_channel_upper"] = atr_mean + atr_channel_multiple * result["atr"]
    result["sig_atr_channel"] = make_direction(
        result["close"], result["atr_channel_lower"], result["atr_channel_upper"]
    )

    # Agreed formula: Price = SMA(12) +/- (ATR * Fuel * Multiple).
    result["sma12"] = result["close"].rolling(12, min_periods=12).mean()
    band_distance = result["atr"] * fuel * formula_multiple
    result["formula_lower"] = result["sma12"] - band_distance
    result["formula_upper"] = result["sma12"] + band_distance
    result["sig_sma_atr_formula"] = make_direction(
        result["close"], result["formula_lower"], result["formula_upper"]
    )

    # VWAP is used as a directional vote. If price equals VWAP, it is neutral.
    result["sig_vwap"] = 0
    result.loc[result["close"] > result["vwap"], "sig_vwap"] = 1
    result.loc[result["close"] < result["vwap"], "sig_vwap"] = -1

    result["buy_votes"] = (result[SIGNAL_COLS] == 1).sum(axis=1)
    result["sell_votes"] = (result[SIGNAL_COLS] == -1).sum(axis=1)
    result["signal"] = 0
    result.loc[result["buy_votes"] >= VOTE_THRESHOLD, "signal"] = 1
    result.loc[result["sell_votes"] >= VOTE_THRESHOLD, "signal"] = -1

    # Avoid trades until all relevant rolling calculations are available.
    ready = result[
        ["atr", "vwap", "z_score", "std_lower", "std_upper",
         "atr_channel_lower", "atr_channel_upper", "formula_lower", "formula_upper"]
    ].notna().all(axis=1)
    result.loc[~ready, "signal"] = 0
    return result


def run_backtest(
    df: pd.DataFrame,
    initial_capital: float = 10_000.0,
    risk_fraction: float = 0.01,
    stop_atr_multiple: float = 1.5,
    target_atr_multiple: float = 3.0,
    fee_rate: float = 0.0005,
    slippage_rate: float = 0.0002,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    One-position-at-a-time OHLC backtest.
    Signal at bar t is executed at bar t+1 open.
    """
    if initial_capital <= 0:
        raise ValueError("Initial capital harus > 0.")
    if not (0 < risk_fraction <= 0.05):
        raise ValueError("Risk per trade harus di antara 0 dan 5% (0 < risk <= 0.05).")
    if stop_atr_multiple <= 0 or target_atr_multiple <= 0:
        raise ValueError("ATR multiplier SL/TP harus > 0.")
    if fee_rate < 0 or slippage_rate < 0:
        raise ValueError("Fee dan slippage tidak boleh negatif.")

    data = df.copy().reset_index(drop=True)
    cash = float(initial_capital)
    position = None
    trades = []
    equity_rows = []

    for i in range(len(data)):
        row = data.iloc[i]
        timestamp = row["timestamp"]
        opened_this_bar = False

        # First, test any existing position against this candle's high/low.
        if position is not None:
            side = position["side"]
            stop = position["stop"]
            target = position["target"]
            exit_price = None
            exit_reason = None

            if side == 1:
                stop_hit = row["low"] <= stop
                target_hit = row["high"] >= target
                if stop_hit:  # Conservative if both hit within the same OHLC candle.
                    exit_price, exit_reason = stop, "STOP_LOSS"
                elif target_hit:
                    exit_price, exit_reason = target, "TAKE_PROFIT"
            else:
                stop_hit = row["high"] >= stop
                target_hit = row["low"] <= target
                if stop_hit:
                    exit_price, exit_reason = stop, "STOP_LOSS"
                elif target_hit:
                    exit_price, exit_reason = target, "TAKE_PROFIT"

            # Close at end of dataset if no SL/TP was hit.
            if exit_price is None and i == len(data) - 1:
                exit_price, exit_reason = row["close"], "END_OF_DATA"

            if exit_price is not None:
                # Slippage worsens execution: lower exit for long, higher for short.
                fill_exit = exit_price * (1 - slippage_rate if side == 1 else 1 + slippage_rate)
                gross_pnl = side * (fill_exit - position["entry_price"]) * position["qty"]
                exit_fee = abs(fill_exit * position["qty"]) * fee_rate
                net_pnl = gross_pnl - exit_fee
                cash += net_pnl
                trades.append({
                    "entry_time": position["entry_time"],
                    "exit_time": timestamp,
                    "side": "LONG" if side == 1 else "SHORT",
                    "entry_price": position["entry_price"],
                    "exit_price": fill_exit,
                    "quantity": position["qty"],
                    "stop_loss": position["stop"],
                    "take_profit": position["target"],
                    "gross_pnl": gross_pnl,
                    "entry_fee": position["entry_fee"],
                    "exit_fee": exit_fee,
                    "net_pnl": net_pnl - position["entry_fee"],
                    "return_on_initial_risk_pct": (
                        (net_pnl - position["entry_fee"]) / position["initial_risk"] * 100
                        if position["initial_risk"] > 0 else np.nan
                    ),
                    "exit_reason": exit_reason,
                    "signal_time": position["signal_time"],
                    "atr_at_signal": position["atr_at_signal"],
                    "stop_distance": position["stop_distance"],
                    "target_distance": position["target_distance"],
                    "risk_amount": position["risk_amount"],
                    "equity_at_entry": position["equity_at_entry"],
                    "buy_votes": position["buy_votes"],
                    "sell_votes": position["sell_votes"],
                    **{
                        col: position[col]
                        for col in SIGNAL_COLS
                        if col in position
                    },
                })
                position = None

        # A signal from the previous completed candle is executed at this bar's open.
        if position is None and i > 0:
            previous = data.iloc[i - 1]
            direction = int(previous["signal"])
            atr_at_signal = previous["atr"]

            if direction != 0 and pd.notna(atr_at_signal) and atr_at_signal > 0 and cash > 0:
                raw_entry = float(row["open"])
                entry_price = raw_entry * (
                    1 + slippage_rate if direction == 1 else 1 - slippage_rate
                )
                stop_distance = float(atr_at_signal) * stop_atr_multiple
                target_distance = float(atr_at_signal) * target_atr_multiple
                risk_budget = cash * risk_fraction
                qty = risk_budget / stop_distance

                if direction == 1:
                    stop_price = entry_price - stop_distance
                    target_price = entry_price + target_distance
                else:
                    stop_price = entry_price + stop_distance
                    target_price = entry_price - target_distance

                entry_fee = abs(entry_price * qty) * fee_rate
                equity_at_entry = cash
                # Entry fee is immediately deducted from cash.
                cash -= entry_fee
                position = {
                    "side": direction,
                    "entry_time": timestamp,
                    "entry_price": entry_price,
                    "qty": qty,
                    "stop": stop_price,
                    "target": target_price,
                    "entry_fee": entry_fee,
                    "initial_risk": stop_distance * qty,
                    # Konteks penentuan entry (dari candle sinyal sebelumnya).
                    "signal_time": previous["timestamp"],
                    "atr_at_signal": float(atr_at_signal),
                    "stop_distance": stop_distance,
                    "target_distance": target_distance,
                    "risk_amount": risk_budget,
                    "equity_at_entry": equity_at_entry,
                    "buy_votes": (
                        int(previous["buy_votes"]) if "buy_votes" in data.columns else np.nan
                    ),
                    "sell_votes": (
                        int(previous["sell_votes"]) if "sell_votes" in data.columns else np.nan
                    ),
                    **{
                        col: int(previous[col])
                        for col in SIGNAL_COLS
                        if col in data.columns
                    },
                }
                opened_this_bar = True

        # Mark-to-market equity at candle close, including unrealized PnL.
        equity = cash
        if position is not None:
            side = position["side"]
            mark = float(row["close"])
            equity += side * (mark - position["entry_price"]) * position["qty"]
        equity_rows.append({
            "timestamp": timestamp,
            "cash": cash,
            "equity": equity,
            "position": (
                "LONG" if position and position["side"] == 1
                else "SHORT" if position else "FLAT"
            ),
            "signal": int(row["signal"]),
            "buy_votes": int(row["buy_votes"]),
            "sell_votes": int(row["sell_votes"]),
        })

    equity_df = pd.DataFrame(equity_rows)
    trades_df = pd.DataFrame(trades)
    return equity_df, trades_df


def calculate_metrics(
    equity_df: pd.DataFrame,
    trades_df: pd.DataFrame,
    initial_capital: float,
) -> dict:
    """Calculate common performance metrics from marked-to-market equity."""
    equity = equity_df["equity"].astype(float)
    final_equity = float(equity.iloc[-1])
    total_return = final_equity / initial_capital - 1.0

    bar_returns = equity.pct_change().replace([np.inf, -np.inf], np.nan).dropna()
    volatility = bar_returns.std(ddof=1) if len(bar_returns) > 1 else np.nan
    sharpe = (
        float(np.sqrt(len(bar_returns)) * bar_returns.mean() / volatility)
        if pd.notna(volatility) and volatility > 0 else np.nan
    )

    running_peak = equity.cummax()
    drawdown = equity / running_peak - 1.0
    max_drawdown = float(drawdown.min()) if len(drawdown) else np.nan

    start_time = pd.to_datetime(equity_df["timestamp"].iloc[0])
    end_time = pd.to_datetime(equity_df["timestamp"].iloc[-1])
    elapsed_seconds = max((end_time - start_time).total_seconds(), 0)
    elapsed_years = elapsed_seconds / (365.25 * 24 * 60 * 60)
    cagr = (
        (final_equity / initial_capital) ** (1 / elapsed_years) - 1
        if elapsed_years > 0 and final_equity > 0 else np.nan
    )

    if len(trades_df):
        wins = int((trades_df["net_pnl"] > 0).sum())
        win_rate = wins / len(trades_df)
        gross_profit = float(trades_df.loc[trades_df["net_pnl"] > 0, "net_pnl"].sum())
        gross_loss = float(-trades_df.loc[trades_df["net_pnl"] < 0, "net_pnl"].sum())
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else np.nan
        net_trade_pnl = float(trades_df["net_pnl"].sum())
    else:
        wins = 0
        win_rate = np.nan
        profit_factor = np.nan
        net_trade_pnl = 0.0

    return {
        "Initial Capital": initial_capital,
        "Final Equity": final_equity,
        "Net Profit": final_equity - initial_capital,
        "Total Return (%)": total_return * 100,
        "Number of Trades": int(len(trades_df)),
        "Winning Trades": wins,
        "Win Rate (%)": win_rate * 100 if pd.notna(win_rate) else np.nan,
        "Profit Factor": profit_factor,
        "Sharpe Ratio (bar-based annualization)": sharpe,
        "Max Drawdown (%)": max_drawdown * 100 if pd.notna(max_drawdown) else np.nan,
        "CAGR (%)": cagr * 100 if pd.notna(cagr) else np.nan,
        "Sum Net Trade PnL": net_trade_pnl,
    }


REPORT_WIDTH = 76
LABEL_WIDTH = 44

REPORT_SECTIONS: list[tuple[str, list[tuple[str, str]]]] = [
    ("EQUITY", [
        ("Initial Capital", "money"),
        ("Final Equity", "money"),
        ("Net Profit", "money"),
        ("Total Return (%)", "pct"),
        ("CAGR (%)", "pct"),
    ]),
    ("TRADES", [
        ("Number of Trades", "int"),
        ("Winning Trades", "int"),
        ("Win Rate (%)", "pct"),
        ("Profit Factor", "ratio"),
        ("Sum Net Trade PnL", "money"),
    ]),
    ("RISK", [
        ("Max Drawdown (%)", "pct"),
        ("Sharpe Ratio (bar-based annualization)", "ratio"),
    ]),
]

ANSI = {"pos": "\x1b[32m", "neg": "\x1b[31m", "dim": "\x1b[2m", "reset": "\x1b[0m"}


def supports_color() -> bool:
    """True hanya bila output ke konsol dan ANSI bisa dirender."""
    if not sys.stdout.isatty():
        return False
    if sys.platform != "win32":
        return True
    try:
        import ctypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetStdHandle.argtypes = [ctypes.c_uint32]
        kernel32.GetStdHandle.restype = ctypes.c_void_p
        kernel32.GetConsoleMode.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32),
        ]
        kernel32.GetConsoleMode.restype = ctypes.c_int
        kernel32.SetConsoleMode.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        kernel32.SetConsoleMode.restype = ctypes.c_int

        handle = kernel32.GetStdHandle(0xFFFFFFF6)  # STD_OUTPUT_HANDLE (-11)
        mode = ctypes.c_uint32()
        if not kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            return False
        # ENABLE_VIRTUAL_TERMINAL_PROCESSING
        return bool(kernel32.SetConsoleMode(handle, mode.value | 0x0004))
    except Exception:
        return False


def format_value(value, kind: str) -> str:
    """Format satu metrik sesuai jenisnya."""
    try:
        if value is None or pd.isna(value):
            return "N/A"
    except (TypeError, ValueError):
        return "N/A"

    if kind == "int":
        return f"{int(value):,}"
    if kind == "money":
        return f"{float(value):,.2f}"
    if kind == "pct":
        return f"{float(value):,.2f} %"
    return f"{float(value):,.4f}"


def signed_format(value, kind: str) -> tuple[str, str]:
    """Kembalikan (teks, warna) untuk nilai yang perlu ditandai +/-."""
    text = format_value(value, kind)
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return text, ""
    if numeric > 0:
        return text, ANSI["pos"]
    if numeric < 0:
        return text, ANSI["neg"]
    return text, ""


def build_report_lines(metrics: dict, color: bool = False) -> list[str]:
    """Susun laporan backtest berkelompok, rapi, dan konsisten."""
    bar = "=" * REPORT_WIDTH
    thin = "-" * (REPORT_WIDTH - 2)
    lines = [bar, " QUANT TRADING ENGINE - BACKTEST REPORT".ljust(REPORT_WIDTH), bar]

    for section, items in REPORT_SECTIONS:
        lines.append("")
        lines.append(f" {section}")
        lines.append(f" {thin}")
        for key, kind in items:
            value = metrics.get(key, np.nan)
            text, hue = signed_format(value, kind)
            if color and hue and not pd.isna(value):
                text = f"{hue}{text}{ANSI['reset']}"
            lines.append(f"   {key:<{LABEL_WIDTH - 3}}: {text}")

    lines.append("")
    lines.append(bar)
    return lines


def build_trade_lines(trades_df: pd.DataFrame, color: bool = False) -> list[str]:
    """Tabel trade yang ringkas dan mudah dipindai."""
    if trades_df is None or len(trades_df) == 0:
        return ["   (tidak ada trade pada run ini)"]

    header = (
        f"   {'#':>2}  {'SIDE':<5}  {'ENTRY TIME':<16}  {'EXIT TIME':<16}  "
        f"{'ENTRY PX':>9}  {'EXIT PX':>9}  {'NET PNL':>10}  {'R %':>8}  {'REASON'}"
    )
    lines = [header, f"   {'-' * (len(header) - 3)}"]

    entry_times = pd.to_datetime(trades_df["entry_time"])
    exit_times = pd.to_datetime(trades_df["exit_time"])

    for n, (_, row) in enumerate(trades_df.iterrows(), start=1):
        net = float(row["net_pnl"])
        r_pct = float(row["return_on_initial_risk_pct"])
        net_text = f"{net:,.2f}"
        r_text = f"{r_pct:,.2f}"
        hue = ANSI["pos"] if net > 0 else ANSI["neg"] if net < 0 else ""
        net_cell = f"{net_text:>10}"
        if color and hue:
            net_cell = f"{hue}{net_cell}{ANSI['reset']}"
        lines.append(
            f"   {n:>2}  {row['side']:<5}  "
            f"{entry_times.iloc[n - 1].strftime('%Y-%m-%d %H:%M'):<16}  "
            f"{exit_times.iloc[n - 1].strftime('%Y-%m-%d %H:%M'):<16}  "
            f"{float(row['entry_price']):>9.2f}  {float(row['exit_price']):>9.2f}  "
            f"{net_cell}  {r_text:>8}  {row['exit_reason']}"
        )
    return lines


def fmt_ts(value) -> str:
    """Format timestamp laporan; '-' bila kosong/tidak valid."""
    try:
        ts = pd.to_datetime(value)
        return "-" if pd.isna(ts) else ts.strftime("%Y-%m-%d %H:%M")
    except (TypeError, ValueError):
        return "-"


def wrap_items(items: list[str], width: int, indent: str = "") -> list[str]:
    """Gabung item dengan ' | ', lalu bungkus agar muat di `width`."""
    lines: list[str] = []
    current = ""
    for item in items:
        candidate = f"{current} | {item}" if current else item
        if current and len(indent) + len(candidate) > width:
            lines.append(current)
            current = item
        else:
            current = candidate
    if current:
        lines.append(current)
    return lines


def build_entry_lines(trades_df: pd.DataFrame, color: bool = False) -> list[str]:
    """Rincian bagaimana tiap entry ditentukan (sinyal, vote, sizing, level)."""
    if trades_df is None or len(trades_df) == 0:
        return ["   (tidak ada trade pada run ini)"]

    lines: list[str] = []

    for n, (_, row) in enumerate(trades_df.iterrows(), start=1):
        side = str(row["side"])
        side_text = side
        if color:
            hue = ANSI["pos"] if side == "LONG" else ANSI["neg"]
            side_text = f"{hue}{side}{ANSI['reset']}"

        lines.append(
            f"   {n}. {side_text}  |  sinyal {fmt_ts(row.get('signal_time'))}"
            f"  ->  entry {fmt_ts(row['entry_time'])} (open candle)"
        )

        buy = row.get("buy_votes", np.nan)
        sell = row.get("sell_votes", np.nan)
        if pd.notna(buy) and pd.notna(sell):
            lines.append(
                f"      Trigger   : {int(buy)} BUY / {int(sell)} SELL"
                f" dari {len(SIGNAL_LABELS)} metode (butuh {VOTE_THRESHOLD} vote)"
            )

        votes = []
        for col, label in SIGNAL_LABELS:
            if col in row.index and pd.notna(row[col]):
                value = int(row[col])
                mark = "BUY" if value == 1 else "SELL" if value == -1 else "-"
                votes.append(f"{label}: {mark}")
        if votes:
            vote_prefix = " " * 18
            wrapped = wrap_items(votes, REPORT_WIDTH, indent=vote_prefix)
            lines.append(f"      Vote      : {wrapped[0]}")
            lines.extend(f"{vote_prefix}{item}" for item in wrapped[1:])

        atr = row.get("atr_at_signal", np.nan)
        if pd.notna(atr) and pd.notna(row.get("stop_distance", np.nan)):
            lines.append(
                f"      ATR       : {float(atr):,.2f}"
                f"  ->  jarak SL {float(row['stop_distance']):,.2f}"
                f" | TP {float(row['target_distance']):,.2f}"
            )

        qty = float(row["quantity"])
        entry_px = float(row["entry_price"])
        lines.append(
            f"      Posisi    : {qty:,.2f} unit @ {entry_px:,.2f}"
            f"  (notional {abs(qty * entry_px):,.2f})"
        )

        risk = row.get("risk_amount", np.nan)
        equity = row.get("equity_at_entry", np.nan)
        if pd.notna(risk) and pd.notna(equity) and float(equity) > 0:
            pct = float(risk) / float(equity) * 100
            lines.append(
                f"      Risk      : {float(risk):,.2f}"
                f" ({pct:,.2f}% dari equity {float(equity):,.2f})"
            )

        lines.append(
            f"      Level     : SL {float(row['stop_loss']):,.2f}"
            f" | TP {float(row['take_profit']):,.2f}"
        )

        net = float(row["net_pnl"])
        net_text = f"{net:+,.2f}"
        if color and net != 0:
            hue = ANSI["pos"] if net > 0 else ANSI["neg"]
            net_text = f"{hue}{net_text}{ANSI['reset']}"
        lines.append(
            f"      Exit      : {fmt_ts(row['exit_time'])}"
            f" @ {float(row['exit_price']):,.2f}"
            f"  {row['exit_reason']}  net {net_text}"
        )
        lines.append("")

    if lines and lines[-1] == "":
        lines.pop()
    return lines


def build_full_report(
    metrics: dict, trades_df: pd.DataFrame, color: bool = False
) -> list[str]:
    """Laporan lengkap: metrik + daftar trade + rincian penentuan entry."""
    report = build_report_lines(metrics, color=color)
    report.pop()
    report += [
        "",
        " TRADE LIST",
        f" {'-' * (REPORT_WIDTH - 2)}",
        *build_trade_lines(trades_df, color=color),
        "",
        " ENTRY DETAIL - bagaimana entry ditentukan",
        f" {'-' * (REPORT_WIDTH - 2)}",
        *build_entry_lines(trades_df, color=color),
        "",
        "=" * REPORT_WIDTH,
    ]
    return report


def save_outputs(
    data_with_signals: pd.DataFrame,
    equity_df: pd.DataFrame,
    trades_df: pd.DataFrame,
    metrics: dict,
    output_dir: str,
) -> None:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    data_with_signals.to_csv(out / "signals.csv", index=False)
    equity_df.to_csv(out / "equity_curve.csv", index=False)
    trades_df.to_csv(out / "trades.csv", index=False)

    report = build_full_report(metrics, trades_df, color=False)
    (out / "summary.txt").write_text("\n".join(report), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="CSV Quant Trading Engine")
    parser.add_argument("--csv", required=True, help="Path ke file market CSV")
    parser.add_argument("--output", default="quant_output", help="Folder hasil output")
    parser.add_argument("--initial-capital", type=float, default=10_000.0)
    parser.add_argument("--risk", type=float, default=0.01, help="Risk per trade, contoh 0.01 = 1%%")
    parser.add_argument("--fee", type=float, default=0.0005, help="Fee per side, contoh 0.0005 = 0.05%%")
    parser.add_argument("--slippage", type=float, default=0.0002, help="Slippage per side, contoh 0.0002 = 0.02%%")
    parser.add_argument("--sl-atr", type=float, default=1.5, help="Stop loss ATR multiple")
    parser.add_argument("--tp-atr", type=float, default=3.0, help="Take profit ATR multiple")
    args = parser.parse_args()

    try:
        market = load_market_data(args.csv)
        analyzed = build_strategy_signals(market)
        equity_df, trades_df = run_backtest(
            analyzed,
            initial_capital=args.initial_capital,
            risk_fraction=args.risk,
            stop_atr_multiple=args.sl_atr,
            target_atr_multiple=args.tp_atr,
            fee_rate=args.fee,
            slippage_rate=args.slippage,
        )
        metrics = calculate_metrics(equity_df, trades_df, args.initial_capital)
        save_outputs(analyzed, equity_df, trades_df, metrics, args.output)

        color = supports_color()
        print()
        print(f"  CSV           : {Path(args.csv).resolve()}")
        print(f"  Candle        : {len(analyzed):,}")
        print(f"  Trade         : {len(trades_df)}")
        print(f"  Output folder : {Path(args.output).resolve()}")
        print()
        for line in build_full_report(metrics, trades_df, color=color):
            print(line)
        print()
        print("  File hasil: signals.csv, trades.csv, equity_curve.csv, summary.txt")
        print()
    except Exception as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
