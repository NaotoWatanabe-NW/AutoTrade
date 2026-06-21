import pandas as pd
from .strategy.base import BaseStrategy
from .metrics import calc_metrics

ATR_PERIOD_DEFAULT   = 14
DEFAULT_POSITION_PCT = 0.1   # 10%
DEFAULT_LEVERAGE     = 1.0


def _calc_atr(df: pd.DataFrame, period: int) -> pd.Series:
    hl = df["High"] - df["Low"]
    hc = (df["High"] - df["Close"].shift()).abs()
    lc = (df["Low"]  - df["Close"].shift()).abs()
    tr = pd.concat([hl, hc, lc], axis=1).max(axis=1)
    return tr.rolling(period).mean()


def _atr_position_pct(atr_series: pd.Series, idx: int, median_atr: float, base_pct: float) -> float:
    """
    ATR ベースのポジションサイズ。
    ボラティリティが低い(安定相場) → 係数 > 1 → 大きめポジション
    ボラティリティが高い(荒れ相場) → 係数 < 1 → 小さめポジション
    係数は 0.5〜2.0 でクランプ。
    """
    current = float(atr_series.iloc[idx])
    if pd.isna(current) or current <= 0 or median_atr <= 0:
        return base_pct
    factor = min(2.0, max(0.5, median_atr / current))
    return base_pct * factor


def _make_trade(
    direction: int,
    entry_price: float,
    exit_price: float,
    entry_capital: float,
    pos_pct: float,
    leverage: float,
    entry_date: str,
    exit_date: str,
) -> dict:
    margin          = entry_capital * pos_pct          # 証拠金 (保証金)
    notional        = margin * leverage                # レバレッジ後の実取引額
    units           = notional / entry_price           # 取引数量 (基軸通貨)
    pnl_pct_raw     = (exit_price - entry_price) / entry_price * direction
    pnl             = notional * pnl_pct_raw

    # 強制ロスカット: 損失が証拠金を超える場合は証拠金を全損で打ち切る
    if pnl < -margin:
        pnl     = -margin
        pnl_pct_raw = -pos_pct  # 実際の損失率に補正

    return {
        "entry_date":        entry_date,
        "exit_date":         exit_date,
        "direction":         "Long" if direction == 1 else "Short",
        "entry_price":       round(entry_price, 4),
        "exit_price":        round(exit_price, 4),
        "units":             round(units, 2),
        "margin":            round(margin, 0),
        "notional":          round(notional, 0),
        "leverage":          leverage,
        "position_size_pct": round(pos_pct * 100, 1),
        "pnl":               round(pnl, 2),
        "pnl_pct":           round(pnl_pct_raw * 100, 3),
    }


def run_backtest(
    df: pd.DataFrame,
    strategy: BaseStrategy,
    initial_capital: float = 1_000_000.0,
    sizing_method: str = "fixed",          # "fixed" | "atr"
    atr_period: int = ATR_PERIOD_DEFAULT,
    base_position_pct: float = DEFAULT_POSITION_PCT,  # 証拠金割合 (0.01〜1.0)
    leverage: float = DEFAULT_LEVERAGE,               # レバレッジ倍率
) -> dict:
    signals    = strategy.generate_signals(df)
    atr_series = _calc_atr(df, atr_period)
    median_atr = float(atr_series.median()) if sizing_method == "atr" else 0.0

    sl_atr_mult = strategy.sl_atr_mult
    tp_atr_mult = strategy.tp_atr_mult
    use_sl_tp   = sl_atr_mult > 0 or tp_atr_mult > 0

    capital        = initial_capital
    position       = 0
    entry_price    = 0.0
    entry_idx      = 0
    entry_capital  = initial_capital
    entry_pos_pct  = base_position_pct
    sl_price       = 0.0
    tp_price       = 0.0
    trades         = []
    equity_records = []

    for i in range(len(df)):
        bar_time = df.index[i]
        high     = float(df["High"].iloc[i])
        low      = float(df["Low"].iloc[i])
        close    = float(df["Close"].iloc[i])
        sig      = int(signals.iloc[i])

        # ---- SL/TP チェック (シグナル処理より先) ----
        if use_sl_tp and position != 0 and entry_price > 0:
            exit_sl_tp: float | None = None
            if position == 1:
                if sl_atr_mult > 0 and sl_price > 0 and low <= sl_price:
                    exit_sl_tp = sl_price
                elif tp_atr_mult > 0 and tp_price > 0 and high >= tp_price:
                    exit_sl_tp = tp_price
            else:
                if sl_atr_mult > 0 and sl_price > 0 and high >= sl_price:
                    exit_sl_tp = sl_price
                elif tp_atr_mult > 0 and tp_price > 0 and low <= tp_price:
                    exit_sl_tp = tp_price

            if exit_sl_tp is not None:
                trade = _make_trade(
                    direction=position,
                    entry_price=entry_price,
                    exit_price=exit_sl_tp,
                    entry_capital=entry_capital,
                    pos_pct=entry_pos_pct,
                    leverage=leverage,
                    entry_date=str(df.index[entry_idx]),
                    exit_date=str(bar_time),
                )
                capital += trade["pnl"]
                trades.append(trade)
                position    = 0
                entry_price = 0.0
                sl_price    = 0.0
                tp_price    = 0.0
                sig = 0  # 同バー内での再エントリーを抑制

        # ---- シグナルベース処理 ----
        if sig != position:
            # 既存ポジションを決済
            if position != 0 and entry_price > 0:
                trade = _make_trade(
                    direction=position,
                    entry_price=entry_price,
                    exit_price=close,
                    entry_capital=entry_capital,
                    pos_pct=entry_pos_pct,
                    leverage=leverage,
                    entry_date=str(df.index[entry_idx]),
                    exit_date=str(bar_time),
                )
                capital += trade["pnl"]
                trades.append(trade)

            # 新規ポジションをオープン
            if sig != 0:
                entry_price   = close
                entry_idx     = i
                entry_capital = capital
                entry_pos_pct = (
                    _atr_position_pct(atr_series, i, median_atr, base_position_pct)
                    if sizing_method == "atr"
                    else base_position_pct
                )
                if use_sl_tp:
                    atr_val = float(atr_series.iloc[i])
                    if not pd.isna(atr_val) and atr_val > 0:
                        if sig == 1:
                            sl_price = (entry_price - sl_atr_mult * atr_val) if sl_atr_mult > 0 else 0.0
                            tp_price = (entry_price + tp_atr_mult * atr_val) if tp_atr_mult > 0 else 0.0
                        else:
                            sl_price = (entry_price + sl_atr_mult * atr_val) if sl_atr_mult > 0 else 0.0
                            tp_price = (entry_price - tp_atr_mult * atr_val) if tp_atr_mult > 0 else 0.0
                    else:
                        sl_price = 0.0
                        tp_price = 0.0
            else:
                entry_price = 0.0
                sl_price    = 0.0
                tp_price    = 0.0

        position = sig
        equity_records.append((bar_time, round(capital, 2)))

    # 最終バーで未決済ポジションを強制決済
    if position != 0 and entry_price > 0 and len(df) > 0:
        last_close = float(df["Close"].iloc[-1])
        trade = _make_trade(
            direction=position,
            entry_price=entry_price,
            exit_price=last_close,
            entry_capital=entry_capital,
            pos_pct=entry_pos_pct,
            leverage=leverage,
            entry_date=str(df.index[entry_idx]),
            exit_date=str(df.index[-1]),
        )
        capital += trade["pnl"]
        trades.append(trade)
        equity_records[-1] = (equity_records[-1][0], round(capital, 2))

    equity_series = pd.Series(
        [v for _, v in equity_records],
        index=pd.DatetimeIndex([t for t, _ in equity_records]),
    )
    daily_equity = equity_series.resample("D").last().dropna()
    equity_curve = [
        {"date": str(ts.date()), "equity": val}
        for ts, val in zip(daily_equity.index, daily_equity.values)
    ]

    return {
        "strategy":     strategy.name,
        "metrics":      calc_metrics(equity_series, trades, initial_capital),
        "equity_curve": equity_curve,
        "trades":       trades,
    }
