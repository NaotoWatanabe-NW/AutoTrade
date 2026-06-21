"""発注エンジンのドメインモデルとブローカー抽象 (spec_06)。

Broker はブローカー非依存の最小契約。ペーパー/OANDA/MT5 が同一 IF を実装する。
"""
from dataclasses import dataclass
from datetime import datetime
from enum import Enum, IntEnum
from typing import Protocol


class Side(IntEnum):
    LONG = 1
    SHORT = -1

    @property
    def sign(self) -> int:
        return int(self.value)

    @property
    def opposite(self) -> "Side":
        return Side.SHORT if self is Side.LONG else Side.LONG


class ExitReason(str, Enum):
    SL = "sl"
    TP = "tp"
    TIME = "time"


@dataclass
class Bar:
    """1本のローソク。エンジン/ブローカーが価格進行に使う。"""
    time: datetime
    open: float
    high: float
    low: float
    close: float


@dataclass
class Position:
    id: int
    pair: str
    side: Side
    units: float
    entry_price: float
    sl: float
    tp: float
    open_time: datetime


@dataclass
class ClosedTrade:
    position_id: int
    pair: str
    side: Side
    units: float
    entry_price: float
    exit_price: float
    open_time: datetime
    close_time: datetime
    pnl: float
    reason: ExitReason


class Broker(Protocol):
    def get_balance(self) -> float: ...

    def open_bracket(
        self,
        pair: str,
        side: Side,
        units: float,
        entry_price: float,
        sl_price: float,
        tp_price: float,
        open_time: datetime,
    ) -> Position: ...

    def close_position(
        self, position_id: int, price: float, time: datetime, reason: ExitReason
    ) -> ClosedTrade: ...

    def list_open_positions(self, pair: str | None = None) -> list[Position]: ...

    def on_bar(self, pair: str, bar: Bar) -> list[ClosedTrade]:
        """バーへ前進し、SL/TP に到達したポジションを約定・クローズして返す。"""
        ...
