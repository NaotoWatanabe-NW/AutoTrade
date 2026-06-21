from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from typing import Any
from typing import Literal

from simulator.data_fetcher import fetch_ohlcv, PAIR_SYMBOLS, VALID_INTERVALS
from simulator.strategy import STRATEGIES
from simulator.backtest_engine import run_backtest

router = APIRouter(prefix="/api/backtest", tags=["backtest"])


class StrategyConfig(BaseModel):
    key: str
    params: dict[str, Any] = {}


class BacktestRequest(BaseModel):
    strategies: list[StrategyConfig]
    pair: str = "USD_JPY"
    interval: str = "1h"
    start: str = Field(..., examples=["2025-01-01"])
    end: str   = Field(..., examples=["2025-12-31"])
    initial_capital: float = 1_000_000.0
    sizing_method: Literal["fixed", "atr"] = "fixed"
    atr_period: int = 14
    base_position_pct: float = Field(default=0.1,  ge=0.01, le=1.0)   # 証拠金割合 1〜100%
    leverage: float           = Field(default=1.0,  ge=1.0,  le=1000.0)  # レバレッジ倍率


@router.get("/strategies")
def list_strategies():
    """利用可能な戦略とそのパラメータスキーマを返す。"""
    return [
        {"key": key, "name": cls().name, "param_schema": cls().param_schema}
        for key, cls in STRATEGIES.items()
    ]


@router.get("/pairs")
def list_pairs():
    return {"pairs": list(PAIR_SYMBOLS.keys()), "intervals": VALID_INTERVALS}


@router.post("/run")
def run(req: BacktestRequest):
    if not req.strategies:
        raise HTTPException(status_code=400, detail="strategies is empty")

    try:
        df = fetch_ohlcv(req.pair, req.interval, req.start, req.end)
    except (ValueError, RuntimeError) as e:
        raise HTTPException(status_code=400, detail=str(e))

    # チャート用の日次レートデータ (全戦略共通)
    daily_close = df["Close"].resample("D").last().dropna()
    price_data = [
        {"date": str(ts.date()), "close": round(float(v), 4)}
        for ts, v in zip(daily_close.index, daily_close.values)
    ]

    results = []
    for cfg in req.strategies:
        cls = STRATEGIES.get(cfg.key)
        if cls is None:
            raise HTTPException(status_code=400, detail=f"Unknown strategy: {cfg.key}")
        try:
            strategy = cls(**cfg.params)
        except TypeError as e:
            raise HTTPException(status_code=400, detail=f"Invalid params for {cfg.key}: {e}")

        result = run_backtest(
            df, strategy, req.initial_capital,
            sizing_method=req.sizing_method,
            atr_period=req.atr_period,
            base_position_pct=req.base_position_pct,
            leverage=req.leverage,
        )
        results.append(result)

    return {"results": results, "price_data": price_data}
