"""ポジションサイズ計算（リスク定率 = 2%ルール）(spec_06)。

1トレードで失う額を口座残高の一定割合に抑える。SL までの距離からロット(units)を逆算する。
"""


def calc_position_units(
    balance: float,
    risk_pct: float,
    entry_price: float,
    sl_price: float,
    *,
    quote_to_account: float = 1.0,
    min_units: float = 0.0,
) -> float:
    """リスク定率に基づく建玉 units を返す。

    units = (balance × risk_pct) / (|entry - sl| × quote_to_account)

    - quote_to_account: クォート通貨建ての損失を口座通貨へ換算する係数（既定 1.0）。
    - SL距離 0・残高<=0 は 0 を返す。risk_pct が (0,1] 外なら ValueError。
    """
    if not (0 < risk_pct <= 1):
        raise ValueError(f"risk_pct must be in (0, 1], got {risk_pct}")
    if balance <= 0:
        return 0.0
    sl_distance = abs(entry_price - sl_price)
    if sl_distance <= 0 or quote_to_account <= 0:
        return 0.0

    risk_amount = balance * risk_pct
    units = risk_amount / (sl_distance * quote_to_account)
    return max(min_units, units)
