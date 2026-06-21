from abc import ABC, abstractmethod
import pandas as pd


class BaseStrategy(ABC):
    @property
    @abstractmethod
    def name(self) -> str:
        pass

    @property
    @abstractmethod
    def param_schema(self) -> dict:
        """UI向けパラメータ定義。型・デフォルト値・範囲を含む。"""
        pass

    @abstractmethod
    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        """
        各バーのポジション指示を返す。
        1: ロング, -1: ショート, 0: フラット
        """
        pass

    @property
    def sl_atr_mult(self) -> float:
        """ATR ベースの SL 倍率。0 = 無効。"""
        return 0.0

    @property
    def tp_atr_mult(self) -> float:
        """ATR ベースの TP 倍率。0 = 無効。"""
        return 0.0
