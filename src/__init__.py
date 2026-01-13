"""Paquete de Análisis de Opciones."""

from .broker import Broker, OptionData
from .greeks import ManualGreeksCalculator, QuantLibGreeksCalculator, GreeksResult
from .strategies import LongStraddleStrategy, StraddleParameters, StraddlePosition, run_long_straddle
from .backtest import (
    LongStraddleBacktest, BacktestConfig, BacktestResults, StraddleTrade,
    run_backtest, run_backtest_from_broker
)
from .main import main, run_greeks_comparison, run_long_straddle_strategy, run_straddle_backtest

__all__ = [
    # Broker
    "Broker",
    "OptionData",
    # Griegas
    "ManualGreeksCalculator",
    "QuantLibGreeksCalculator",
    "GreeksResult",
    # Estrategias
    "LongStraddleStrategy",
    "StraddleParameters",
    "StraddlePosition",
    "run_long_straddle",
    # Backtest
    "LongStraddleBacktest",
    "BacktestConfig",
    "BacktestResults",
    "StraddleTrade",
    "run_backtest",
    "run_backtest_from_broker",
    # Puntos de entrada principales
    "main",
    "run_greeks_comparison",
    "run_long_straddle_strategy",
    "run_straddle_backtest",
]
