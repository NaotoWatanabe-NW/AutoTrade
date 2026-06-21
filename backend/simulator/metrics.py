import numpy as np
import pandas as pd


def calc_metrics(equity_series: pd.Series, trades: list, initial_capital: float) -> dict:
    if equity_series.empty or len(equity_series) < 2:
        return _empty_metrics()

    # 日次リターンに集約してシャープレシオを計算
    daily = equity_series.resample("D").last().dropna()
    daily_returns = daily.pct_change().dropna()

    sharpe = 0.0
    if daily_returns.std() > 0:
        sharpe = float(daily_returns.mean() / daily_returns.std() * np.sqrt(252))

    # 最大ドローダウン
    running_max = equity_series.cummax()
    drawdown = (equity_series - running_max) / running_max
    max_drawdown = float(drawdown.min() * 100)

    # 損益統計
    total_return = float((equity_series.iloc[-1] - initial_capital) / initial_capital * 100)
    n_trades = len(trades)
    if n_trades == 0:
        return {
            "total_return_pct": round(total_return, 2),
            "sharpe_ratio": round(sharpe, 3),
            "max_drawdown_pct": round(max_drawdown, 2),
            "n_trades": 0,
            "win_rate_pct": 0.0,
            "profit_factor": 0.0,
        }

    wins  = [t["pnl"] for t in trades if t["pnl"] > 0]
    loses = [t["pnl"] for t in trades if t["pnl"] <= 0]
    win_rate = len(wins) / n_trades * 100
    gross_profit = sum(wins) if wins else 0.0
    gross_loss   = abs(sum(loses)) if loses else 0.0
    # gross_loss=0 (全勝) のとき inf は JSON 非対応なので上限値を使う
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else 999.999

    return {
        "total_return_pct": round(total_return, 2),
        "sharpe_ratio": round(sharpe, 3),
        "max_drawdown_pct": round(max_drawdown, 2),
        "n_trades": n_trades,
        "win_rate_pct": round(win_rate, 1),
        "profit_factor": round(profit_factor, 3),
    }


def _empty_metrics() -> dict:
    return {
        "total_return_pct": 0.0,
        "sharpe_ratio": 0.0,
        "max_drawdown_pct": 0.0,
        "n_trades": 0,
        "win_rate_pct": 0.0,
        "profit_factor": 0.0,
    }
