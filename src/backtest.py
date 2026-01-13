"""
Módulo de Backtesting para Estrategias de Opciones
==================================================

Este módulo proporciona capacidades de backtesting para la estrategia Long Straddle.
Dado que no podemos obtener cadenas de opciones históricas de IBKR para opciones vencidas,
utilizamos precios teóricos de opciones americanas calculados a partir de datos históricos del subyacente.

Características Principales:
- Cálculo de volatilidad histórica a partir de retornos del subyacente
- Pricing de opciones americanas usando QuantLib (aproximación Bjerksund-Stensland)
- Seguimiento de P&L y métricas de rendimiento
- Parámetros configurables (años de lookback, objetivos DTE, triggers de roll)
"""

import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Optional, List, Dict, Tuple
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from greeks import ManualGreeksCalculator, QuantLibGreeksCalculator


# =============================================================================
# CONFIGURACIÓN DEL BACKTEST
# =============================================================================

@dataclass
class BacktestConfig:
    """
    Configuración para el backtest de Long Straddle.

    Atributos:
        lookback_years: Número de años para el backtest (por defecto: 4)
        target_dte: Días objetivo hasta vencimiento en la entrada (por defecto: 37, medio de 30-45)
        exit_dte: Salir cuando DTE alcance este valor (por defecto: 7, mantener cerca del vencimiento)
        vol_lookback_days: Días para calcular volatilidad histórica (por defecto: 21)
        risk_free_rate: Tasa libre de riesgo anual (por defecto: 4.5%)
        dividend_yield: Rendimiento de dividendos anual para SPY (por defecto: 1.3%)
        entry_frequency_days: Días entre nuevas entradas (por defecto: 30, mensual)
        contract_multiplier: Multiplicador del contrato de opciones (por defecto: 100)
        initial_capital: Capital inicial para el backtest (por defecto: $100,000)
        symbol: Símbolo del subyacente (por defecto: SPY)
        vol_floor: Volatilidad mínima a usar (por defecto: 0.10 = 10%)
        vol_cap: Volatilidad máxima a usar (por defecto: 0.60 = 60%) - previene picos extremos
        use_entry_vol_for_exit: Si es True, usar IV de entrada para precio de salida (más estable)
    """
    lookback_years: int = 4
    target_dte: int = 37  # Medio del rango 30-45
    exit_dte: int = 7     # Salida 1 semana antes de vencimiento
    vol_lookback_days: int = 21  # ~1 mes de días de trading
    risk_free_rate: float = 0.045
    dividend_yield: float = 0.013
    entry_frequency_days: int = 30  # Entradas mensuales
    contract_multiplier: int = 100
    initial_capital: float = 100_000.0
    symbol: str = "SPY"
    vol_floor: float = 0.10   # Volatilidad mínima 10%
    vol_cap: float = 0.60     # Volatilidad máxima 60% (previene entradas extremas)
    use_entry_vol_for_exit: bool = False  # True = pricing más estable

    def __repr__(self) -> str:
        return (
            f"BacktestConfig(\n"
            f"  lookback_years={self.lookback_years}, target_dte={self.target_dte},\n"
            f"  exit_dte={self.exit_dte}, vol_lookback={self.vol_lookback_days} days,\n"
            f"  entry_freq={self.entry_frequency_days} days, r={self.risk_free_rate:.2%}, q={self.dividend_yield:.2%},\n"
            f"  vol_range=[{self.vol_floor:.0%}, {self.vol_cap:.0%}], use_entry_vol_exit={self.use_entry_vol_for_exit}\n"
            f")"
        )


@dataclass
class DeltaHedgedBacktestConfig(BacktestConfig):
    """
    Configuración para el backtest de Long Straddle con cobertura Delta.

    Extiende BacktestConfig con parámetros de cobertura delta.

    Atributos Adicionales:
        delta_threshold: Rebalancear cuando |delta| exceda este valor (por defecto: 0.1)
        rebalance_frequency: Frecuencia de verificación/rebalanceo (por defecto: 'daily')
        transaction_cost_bps: Costo de transacción en puntos básicos (por defecto: 5 = 0.05%)
        min_rebalance_interval: Días mínimos entre rebalanceos (por defecto: 7)
    """
    delta_threshold: float = 0.5  # Rebalancear cuando |delta| > 0.1
    rebalance_frequency: str = 'daily'  # 'daily', 'continuous' (cada punto de datos)
    transaction_cost_bps: float = 0  # 5 bps = 0.05% por lado
    min_rebalance_interval: int = 3  # Mínimo 3 días entre rebalanceos

    def __repr__(self) -> str:
        base = super().__repr__().rstrip(')')
        return (
            f"{base},\n"
            f"  delta_threshold={self.delta_threshold:.2f}, "
            f"rebalance_freq={self.rebalance_frequency},\n"
            f"  transaction_cost={self.transaction_cost_bps}bps, "
            f"min_rebalance_interval={self.min_rebalance_interval}d\n"
            f")"
        )


@dataclass
class StraddleTrade:
    """
    Representa una única operación Long Straddle en el backtest.
    """
    # Información de entrada
    entry_date: datetime
    entry_spot: float
    strike: float
    expiry_date: datetime
    entry_dte: int

    # Precios de entrada (teóricos)
    entry_call_price: float
    entry_put_price: float
    entry_total_premium: float

    # Volatilidad de entrada
    entry_iv: float

    # Información de salida (se llena cuando se cierra)
    exit_date: Optional[datetime] = None
    exit_spot: Optional[float] = None
    exit_dte: Optional[int] = None

    # Precios de salida
    exit_call_price: Optional[float] = None
    exit_put_price: Optional[float] = None
    exit_total_value: Optional[float] = None

    # P&L
    pnl: Optional[float] = None
    pnl_pct: Optional[float] = None

    # Estado
    is_closed: bool = False
    close_reason: str = ""  # "DTE_TRIGGER", "EXPIRY", "END_OF_DATA"

    def __repr__(self) -> str:
        status = "OPEN" if not self.is_closed else f"CLOSED ({self.close_reason})"
        pnl_str = f"${self.pnl:+.2f}" if self.pnl is not None else "N/A"
        return (
            f"StraddleTrade({self.entry_date.strftime('%Y-%m-%d')}, "
            f"K={self.strike:.0f}, premium=${self.entry_total_premium:.2f}, "
            f"P&L={pnl_str}, {status})"
        )


@dataclass
class RebalanceEvent:
    """
    Representa un único evento de rebalanceo de cobertura delta.
    """
    date: datetime
    spot: float
    delta: float
    old_hedge_shares: float
    new_hedge_shares: float
    adjustment: float  # Acciones compradas/vendidas (positivo = compra, negativo = venta)
    transaction_cost: float
    hedge_pnl: float  # P&L de este rebalanceo

    def __repr__(self) -> str:
        action = "BUY" if self.adjustment > 0 else "SELL"
        return (
            f"Rebalance({self.date.strftime('%Y-%m-%d')}, "
            f"{action} {abs(self.adjustment):.0f} shares @ ${self.spot:.2f}, "
            f"P&L=${self.hedge_pnl:+.2f})"
        )


@dataclass
class DeltaHedgedStraddleTrade(StraddleTrade):
    """
    Representa una operación Delta-Hedged Long Straddle en el backtest.

    Extiende StraddleTrade con seguimiento y historial de rebalanceos de cobertura.
    """
    # Parámetros de cobertura delta
    delta_threshold: float = 0.05
    contract_multiplier: int = 100

    # Seguimiento de cobertura
    current_hedge_shares: float = 0.0
    initial_hedge_shares: float = 0.0
    rebalance_history: List[RebalanceEvent] = field(default_factory=list)

    # Seguimiento de P&L de cobertura (Mark-to-Market)
    hedge_pnl: float = 0.0
    transaction_costs: float = 0.0
    num_rebalances: int = 0

    # Seguimiento del último rebalanceo
    last_rebalance_date: Optional[datetime] = None
    last_spot_price: float = 0.0  # Para cálculo de P&L MtM

    def total_pnl(self) -> Optional[float]:
        """Calcular P&L total incluyendo cobertura (en dólares)."""
        if self.pnl is None:
            return None
        # P&L de opciones: por acción × multiplicador (ej., $5/acción × 100 = $500)
        # El P&L de cobertura y transaction_costs ya están en dólares
        return (self.pnl * self.contract_multiplier) + self.hedge_pnl - self.transaction_costs

    def __repr__(self) -> str:
        status = "OPEN" if not self.is_closed else f"CLOSED ({self.close_reason})"
        if self.is_closed and self.pnl is not None:
            total = self.total_pnl()
            pnl_str = (
                f"Options=${self.pnl:+.2f}, "
                f"Hedge=${self.hedge_pnl:+.2f}, "
                f"Costs=${self.transaction_costs:.2f}, "
                f"Total=${total:+.2f}"
            )
        else:
            pnl_str = "N/A"

        return (
            f"DeltaHedgedTrade({self.entry_date.strftime('%Y-%m-%d')}, "
            f"K={self.strike:.0f}, premium=${self.entry_total_premium:.2f}, "
            f"rebalances={self.num_rebalances}, {pnl_str}, {status})"
        )


@dataclass 
class BacktestResults:
    """
    Contenedor para resultados y métricas de rendimiento del backtest.
    """
    config: BacktestConfig
    trades: List[StraddleTrade]
    
    # Métricas de rendimiento
    total_pnl: float = 0.0
    total_return_pct: float = 0.0
    num_trades: int = 0
    num_winners: int = 0
    num_losers: int = 0
    win_rate: float = 0.0
    avg_pnl_per_trade: float = 0.0
    avg_winner: float = 0.0
    avg_loser: float = 0.0
    max_profit: float = 0.0
    max_loss: float = 0.0
    profit_factor: float = 0.0

    # Datos de series temporales
    equity_curve: Optional[pd.Series] = None
    drawdown_series: Optional[pd.Series] = None
    max_drawdown: float = 0.0
    max_drawdown_pct: float = 0.0
    
    def __repr__(self) -> str:
        return (
            f"BacktestResults(\n"
            f"  Total P&L: ${self.total_pnl:,.2f} ({self.total_return_pct:+.2%})\n"
            f"  Trades: {self.num_trades} (Win Rate: {self.win_rate:.1%})\n"
            f"  Avg P&L/Trade: ${self.avg_pnl_per_trade:.2f}\n"
            f"  Max Drawdown: ${self.max_drawdown:,.2f} ({self.max_drawdown_pct:.2%})\n"
            f")"
        )


# =============================================================================
# MOTOR DE BACKTEST
# =============================================================================

class LongStraddleBacktest:
    """
    Motor de backtesting para la estrategia Long Straddle.

    Utiliza precios históricos del subyacente y valoración de opciones americanas (QuantLib)
    para simular operaciones de straddle durante un período histórico.

    Estrategia:
    - Entrar Long Straddle ATM cada N días
    - Salir cuando DTE alcance el trigger o al vencimiento
    - Seguimiento de P&L y métricas de rendimiento

    Modelo de Valoración:
    - Opciones americanas usando aproximación Bjerksund-Stensland de QuantLib
    - Las opciones de SPY son de estilo americano y permiten ejercicio anticipado
    - Esto proporciona valoración más precisa que Black-Scholes europeo

    Ejemplo:
        >>> config = BacktestConfig(lookback_years=4, target_dte=37)
        >>> backtest = LongStraddleBacktest(config)
        >>> results = backtest.run(historical_data)
        >>> backtest.display_results(results)
        >>> backtest.plot_results(results)
    """

    def __init__(self, config: Optional[BacktestConfig] = None):
        """
        Inicializar el motor de backtesting.

        Args:
            config: Configuración del backtest (usa valores por defecto si None)
        """
        self.config = config or BacktestConfig()
        self.bs_calc = ManualGreeksCalculator()  # Mantenido por compatibilidad
        self.ql_calc = QuantLibGreeksCalculator()  # Pricing de opciones americanas
        
    def run(self, historical_data: pd.DataFrame) -> BacktestResults:
        """
        Ejecutar el backtest en datos históricos.
        
        Args:
            historical_data: DataFrame con columnas ['date', 'close'] o 
                            DatetimeIndex con columna 'close'
                            
        Returns:
            BacktestResults con todas las operaciones y métricas de rendimiento
        """
        print(f"\n{'='*70}")
        print("BACKTEST DE LONG STRADDLE")
        print(f"{'='*70}")
        print(f"\n{self.config}")

        # Preparar datos
        df = self._prepare_data(historical_data)

        if df is None or len(df) < self.config.vol_lookback_days + self.config.target_dte:
            print("ERROR: Datos históricos insuficientes para backtest")
            return BacktestResults(config=self.config, trades=[])

        print(f"\nRango de datos: {df.index[0].strftime('%Y-%m-%d')} a {df.index[-1].strftime('%Y-%m-%d')}")
        print(f"Total de días de trading: {len(df)}")

        # Calcular volatilidad histórica para todas las fechas
        df['returns'] = df['close'].pct_change()
        df['hist_vol'] = df['returns'].rolling(
            window=self.config.vol_lookback_days
        ).std() * np.sqrt(252)  # Anualizada

        # Ejecutar la simulación
        trades = self._simulate_trades(df)

        # Calcular métricas de rendimiento
        results = self._calculate_metrics(trades)
        
        return results
    
    def _prepare_data(self, df: pd.DataFrame) -> Optional[pd.DataFrame]:
        """Preparar y validar datos históricos."""
        if df is None or df.empty:
            return None
        
        # Asegurar que tenemos un índice datetime
        if 'date' in df.columns:
            df = df.set_index('date')

        if not isinstance(df.index, pd.DatetimeIndex):
            try:
                df.index = pd.to_datetime(df.index)
            except Exception as e:
                print(f"Error al convertir índice a datetime: {e}")
                return None

        # Asegurar que tenemos una columna 'close'
        if 'close' not in df.columns:
            print("ERROR: Los datos históricos deben tener columna 'close'")
            return None

        # Ordenar por fecha
        df = df.sort_index()

        # Remover cualquier cierre NaN
        df = df.dropna(subset=['close'])
        
        return df
    
    def _simulate_trades(self, df: pd.DataFrame) -> List[StraddleTrade]:
        """
        Simular operaciones de straddle durante el período histórico.
        
        Lógica de entrada:
        - Cada entry_frequency_days, entrar en una nueva straddle
        - Usar el spot actual como strike (ATM)
        - Calcular precios teóricos usando volatilidad histórica
        
        Lógica de salida:
        - Salir cuando DTE alcance exit_dte (por defecto: 7 días antes del vencimiento)
        - O al vencimiento si no se ha activado antes
        """
        trades = []
        open_trades = []
        
        # Comenzar después de tener suficientes datos para el cálculo de volatilidad
        start_idx = self.config.vol_lookback_days + 10
        
        last_entry_date = None
        
        print(f"\nSimulando operaciones...")

        for i in range(start_idx, len(df)):
            current_date = df.index[i]
            current_spot = df['close'].iloc[i]
            raw_vol = df['hist_vol'].iloc[i]
            
            if not np.isfinite(raw_vol) or raw_vol <= 0:
                continue
            
            # Aplicar piso y techo de volatilidad
            current_vol = np.clip(raw_vol, self.config.vol_floor, self.config.vol_cap)

            # Verificar si debemos entrar en una nueva operación
            should_enter = False
            if last_entry_date is None:
                should_enter = True
            else:
                days_since_entry = (current_date - last_entry_date).days
                if days_since_entry >= self.config.entry_frequency_days:
                    should_enter = True
            
            if should_enter:
                # Crear nueva operación de straddle
                trade = self._enter_trade(
                    current_date, current_spot, current_vol
                )
                if trade:
                    trades.append(trade)
                    open_trades.append(trade)
                    last_entry_date = current_date
            
            # Verificar operaciones abiertas para salida
            still_open = []
            for trade in open_trades:
                days_to_expiry = (trade.expiry_date - current_date).days

                # Condiciones de salida
                should_exit = False
                exit_reason = ""
                
                if days_to_expiry <= self.config.exit_dte:
                    should_exit = True
                    exit_reason = "DTE_TRIGGER"
                elif days_to_expiry <= 0:
                    should_exit = True
                    exit_reason = "EXPIRY"
                
                if should_exit:
                    # Usar volatilidad de entrada o actual según configuración
                    exit_vol = trade.entry_iv if self.config.use_entry_vol_for_exit else current_vol
                    self._exit_trade(trade, current_date, current_spot, 
                                    days_to_expiry, exit_vol, exit_reason)
                else:
                    still_open.append(trade)
            
            open_trades = still_open
        
        # Cerrar cualquier operación abierta restante al final de los datos
        last_date = df.index[-1]
        last_spot = df['close'].iloc[-1]
        raw_last_vol = df['hist_vol'].iloc[-1]
        last_vol = np.clip(raw_last_vol, self.config.vol_floor, self.config.vol_cap) \
                   if np.isfinite(raw_last_vol) else self.config.vol_floor
        
        for trade in open_trades:
            days_to_expiry = max(0, (trade.expiry_date - last_date).days)
            exit_vol = trade.entry_iv if self.config.use_entry_vol_for_exit else last_vol
            self._exit_trade(trade, last_date, last_spot, 
                            days_to_expiry, exit_vol, "END_OF_DATA")
        
        print(f"  Total de operaciones ejecutadas: {len(trades)}")
        
        return trades
    
    def _enter_trade(
        self, 
        date: datetime, 
        spot: float, 
        vol: float
    ) -> Optional[StraddleTrade]:
        """
        Entrar en una nueva posición Long Straddle.
        
        Args:
            date: Fecha de entrada
            spot: Precio actual del spot
            vol: Volatilidad histórica actual (anualizada)
            
        Returns:
            StraddleTrade objeto o None si la posición falla
        """
        # Strike ATM (redondear al dólar más cercano para SPY)
        strike = round(spot)

        # Calcular fecha de vencimiento
        expiry_date = date + timedelta(days=self.config.target_dte)

        # Tiempo hasta vencimiento en años
        T = self.config.target_dte / 365.0

        # Calcular precios teóricos de opciones usando pricing americano (QuantLib)
        call_price = self.ql_calc.american_option_price(
            S=spot, K=strike, T=T,
            r=self.config.risk_free_rate,
            q=self.config.dividend_yield,
            sigma=vol, right="C"
        )

        put_price = self.ql_calc.american_option_price(
            S=spot, K=strike, T=T,
            r=self.config.risk_free_rate,
            q=self.config.dividend_yield,
            sigma=vol, right="P"
        )
        
        if not (np.isfinite(call_price) and np.isfinite(put_price)):
            return None
        
        if call_price <= 0 or put_price <= 0:
            return None
        
        total_premium = call_price + put_price
        
        return StraddleTrade(
            entry_date=date,
            entry_spot=spot,
            strike=strike,
            expiry_date=expiry_date,
            entry_dte=self.config.target_dte,
            entry_call_price=call_price,
            entry_put_price=put_price,
            entry_total_premium=total_premium,
            entry_iv=vol
        )
    
    def _exit_trade(
        self,
        trade: StraddleTrade,
        date: datetime,
        spot: float,
        dte: int,
        vol: float,
        reason: str
    ) -> None:
        """
        Salir de una posición existente y calcular P&L.
        
        Al vencimiento (o muy cerca), usar valor intrínseco.
        Antes del vencimiento, usar valor teórico de Black-Scholes.
        """
        trade.exit_date = date
        trade.exit_spot = spot
        trade.exit_dte = max(0, dte)
        trade.close_reason = reason
        
        if dte <= 1:
            # Al vencimiento: usar valor intrínseco
            call_value = max(0, spot - trade.strike)
            put_value = max(0, trade.strike - spot)
        else:
            # Antes del vencimiento: usar pricing americano (QuantLib)
            T = dte / 365.0
            call_value = self.ql_calc.american_option_price(
                S=spot, K=trade.strike, T=T,
                r=self.config.risk_free_rate,
                q=self.config.dividend_yield,
                sigma=vol, right="C"
            )
            put_value = self.ql_calc.american_option_price(
                S=spot, K=trade.strike, T=T,
                r=self.config.risk_free_rate,
                q=self.config.dividend_yield,
                sigma=vol, right="P"
            )

            # Asegurar valores no negativos (usar valor intrínseco si falla el pricing)
            call_value = max(0, call_value) if np.isfinite(call_value) else max(0, spot - trade.strike)
            put_value = max(0, put_value) if np.isfinite(put_value) else max(0, trade.strike - spot)

        trade.exit_call_price = call_value
        trade.exit_put_price = put_value
        trade.exit_total_value = call_value + put_value

        # P&L = Valor de Salida - Prima de Entrada (por acción)
        trade.pnl = (trade.exit_total_value - trade.entry_total_premium)
        trade.pnl_pct = trade.pnl / trade.entry_total_premium if trade.entry_total_premium > 0 else 0
        
        trade.is_closed = True
    
    def _calculate_metrics(self, trades: List[StraddleTrade]) -> BacktestResults:
        """Calcular métricas de rendimiento desde las operaciones."""
        results = BacktestResults(config=self.config, trades=trades)
        
        if not trades:
            return results
        
        closed_trades = [t for t in trades if t.is_closed and t.pnl is not None]
        
        if not closed_trades:
            return results
        
        results.num_trades = len(closed_trades)
        
        # Cálculos de P&L (por contrato = multiplicado por 100)
        pnls = [t.pnl * self.config.contract_multiplier for t in closed_trades]
        
        results.total_pnl = sum(pnls)
        results.total_return_pct = results.total_pnl / self.config.initial_capital
        results.avg_pnl_per_trade = np.mean(pnls)
        
        # Ganadoras vs Perdedoras
        winners = [p for p in pnls if p > 0]
        losers = [p for p in pnls if p <= 0]
        
        results.num_winners = len(winners)
        results.num_losers = len(losers)
        results.win_rate = results.num_winners / results.num_trades if results.num_trades > 0 else 0
        
        results.avg_winner = np.mean(winners) if winners else 0
        results.avg_loser = np.mean(losers) if losers else 0
        results.max_profit = max(pnls) if pnls else 0
        results.max_loss = min(pnls) if pnls else 0
        
        # Factor de Beneficio
        gross_profit = sum(winners) if winners else 0
        gross_loss = abs(sum(losers)) if losers else 0
        results.profit_factor = gross_profit / gross_loss if gross_loss > 0 else float('inf')
        
        # Curva de capital y drawdown
        dates = [t.exit_date for t in closed_trades]
        cumulative_pnl = np.cumsum(pnls)
        equity = self.config.initial_capital + cumulative_pnl
        
        results.equity_curve = pd.Series(equity, index=dates)
        
        # Calcular drawdown
        running_max = np.maximum.accumulate(equity)
        drawdown = equity - running_max
        results.drawdown_series = pd.Series(drawdown, index=dates)
        results.max_drawdown = abs(min(drawdown))
        results.max_drawdown_pct = results.max_drawdown / self.config.initial_capital
        
        return results
    
    def display_results(self, results: BacktestResults) -> None:
        """Mostrar resultados del backtest formateados."""
        print(f"\n{'='*80}")
        print("RESULTADOS DEL BACKTEST: ESTRATEGIA LONG STRADDLE")
        print(f"{'='*80}")
        
        print(f"\nRESUMEN DE RENDIMIENTO:")
        print(f"  Período: {results.config.lookback_years} años")
        print(f"  Capital Inicial: ${results.config.initial_capital:,.2f}")
        print(f"  Capital Final: ${results.config.initial_capital + results.total_pnl:,.2f}")
        print(f"  P&L Total: ${results.total_pnl:,.2f} ({results.total_return_pct:+.2%})")
        
        print(f"\nESTADÍSTICAS DE OPERACIONES:")
        print(f"  Total de Operaciones: {results.num_trades}")
        print(f"  Ganadoras: {results.num_winners} ({results.win_rate:.1%})")
        print(f"  Perdedoras: {results.num_losers} ({1-results.win_rate:.1%})")
        print(f"  P&L Promedio por Operación: ${results.avg_pnl_per_trade:.2f}")
        
        print(f"\nDESGLOSE DE P&L:")
        print(f"  Ganancia Promedio: ${results.avg_winner:.2f}")
        print(f"  Pérdida Promedio: ${results.avg_loser:.2f}")
        print(f"  Máxima Ganancia: ${results.max_profit:.2f}")
        print(f"  Máxima Pérdida: ${results.max_loss:.2f}")
        print(f"  Factor de Beneficio: {results.profit_factor:.2f}")
        
        print(f"\nMÉTRICAS DE RIESGO:")
        print(f"  Máximo Drawdown: ${results.max_drawdown:,.2f} ({results.max_drawdown_pct:.2%})")
        
        # Imprimir operaciones recientes
        print(f"\nOPERACIONES RECIENTES (últimas 10):")
        print("-" * 90)
        print(f"{'Fecha Entrada':<12} {'Fecha Salida':<12} {'Strike':>7} {'Entrada $':>9} "
              f"{'Salida $':>9} {'P&L':>10} {'P&L %':>8} {'Razón':<12}")
        print("-" * 90)
        
        for trade in results.trades[-10:]:
            if trade.is_closed:
                pnl_contract = trade.pnl * self.config.contract_multiplier
                print(
                    f"{trade.entry_date.strftime('%Y-%m-%d'):<12} "
                    f"{trade.exit_date.strftime('%Y-%m-%d'):<12} "
                    f"${trade.strike:>6.0f} "
                    f"${trade.entry_total_premium * 100:>8.0f} "
                    f"${trade.exit_total_value * 100:>8.0f} "
                    f"${pnl_contract:>+9.0f} "
                    f"{trade.pnl_pct:>+7.1%} "
                    f"{trade.close_reason:<12}"
                )
    
    def plot_results(self, results: BacktestResults) -> None:
        """Crear gráficos de visualización para resultados del backtest."""
        if not results.trades or results.equity_curve is None:
            print("No data to plot")
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle(
            f"Resultados del Backtest: ESTRATEGIA LONG STRADDLE\n"
            f"{self.config.symbol} | {results.config.lookback_years} Years | "
            f"DTE: {results.config.target_dte} → {results.config.exit_dte}",
            fontsize=14, fontweight='bold'
        )
        
        # 1. Curva de Capital
        ax1 = axes[0, 0]
        ax1.plot(results.equity_curve.index, results.equity_curve.values, 
                 'b-', linewidth=2, label='Equity')
        ax1.axhline(y=self.config.initial_capital, color='gray', 
                   linestyle='--', label='Initial Capital')
        ax1.fill_between(results.equity_curve.index, 
                        self.config.initial_capital,
                        results.equity_curve.values,
                        where=results.equity_curve.values >= self.config.initial_capital,
                        color='green', alpha=0.3)
        ax1.fill_between(results.equity_curve.index,
                        self.config.initial_capital,
                        results.equity_curve.values,
                        where=results.equity_curve.values < self.config.initial_capital,
                        color='red', alpha=0.3)
        ax1.set_xlabel('Date')
        ax1.set_ylabel('Portfolio Value ($)')
        ax1.set_title('Equity Curve')
        ax1.legend(loc='upper left')
        ax1.grid(True, alpha=0.3)
        
        # 2. Drawdown
        ax2 = axes[0, 1]
        ax2.fill_between(results.drawdown_series.index, 0, 
                        results.drawdown_series.values, color='red', alpha=0.5)
        ax2.set_xlabel('Date')
        ax2.set_ylabel('Drawdown ($)')
        ax2.set_title(f'Drawdown (Max: ${results.max_drawdown:,.0f})')
        ax2.grid(True, alpha=0.3)
        
        # 3. Distribución de P&L de Operaciones
        ax3 = axes[1, 0]
        pnls = [t.pnl * self.config.contract_multiplier for t in results.trades if t.is_closed]
        colors = ['green' if p > 0 else 'red' for p in pnls]
        ax3.bar(range(len(pnls)), pnls, color=colors, alpha=0.7)
        ax3.axhline(y=0, color='black', linewidth=1)
        ax3.axhline(y=np.mean(pnls), color='blue', linestyle='--', 
                   label=f'Avg: ${np.mean(pnls):.0f}')
        ax3.set_xlabel('Operación #')
        ax3.set_ylabel('P&L ($)')
        ax3.set_title('Distribución de P&L de Operaciones')
        ax3.legend()
        ax3.grid(True, alpha=0.3, axis='y')
        
        # 4. Retornos Mensuales
        ax4 = axes[1, 1]
        if len(results.equity_curve) > 1:
            # Usar 'ME' (fin de mes) en lugar del obsoleto 'M'
            monthly_equity = results.equity_curve.resample('ME').last()
            monthly_returns = monthly_equity.pct_change(fill_method=None).dropna()
            if len(monthly_returns) > 0:
                colors = ['green' if r > 0 else 'red' for r in monthly_returns.values]
                bars = ax4.bar(monthly_returns.index, monthly_returns.values * 100, 
                              color=colors, alpha=0.7, width=20)
                ax4.axhline(y=0, color='black', linewidth=1)
                ax4.set_xlabel('Mes')
                ax4.set_ylabel('Retorno (%)')
                ax4.set_title('Retornos Mensuales')
                ax4.grid(True, alpha=0.3, axis='y')
                plt.setp(ax4.xaxis.get_majorticklabels(), rotation=45, ha='right')
        
        plt.tight_layout()
        plt.show()


# =============================================================================
# MOTOR DE BACKTEST CON COBERTURA DELTA
# =============================================================================

@dataclass
class DeltaHedgedBacktestResults(BacktestResults):
    """
    Contenedor para resultados del backtest de cobertura delta.

    Extiende BacktestResults con métricas específicas de cobertura.
    """
    # Métricas específicas de cobertura
    total_hedge_pnl: float = 0.0
    total_transaction_costs: float = 0.0
    total_options_pnl: float = 0.0
    total_rebalances: int = 0
    avg_rebalances_per_trade: float = 0.0

    def __repr__(self) -> str:
        return (
            f"DeltaHedgedBacktestResults(\n"
            f"  P&L Total: ${self.total_pnl:,.2f} ({self.total_return_pct:+.2%})\n"
            f"    P&L Opciones: ${self.total_options_pnl:,.2f}\n"
            f"    P&L Cobertura: ${self.total_hedge_pnl:,.2f}\n"
            f"    Costos Transacción: ${self.total_transaction_costs:,.2f}\n"
            f"  Operaciones: {self.num_trades} (Tasa Éxito: {self.win_rate:.1%})\n"
            f"  Rebalanceos Totales: {self.total_rebalances} (Prom: {self.avg_rebalances_per_trade:.1f}/operación)\n"
            f"  P&L Prom/Operación: ${self.avg_pnl_per_trade:.2f}\n"
            f"  Drawdown Máximo: ${self.max_drawdown:,.2f} ({self.max_drawdown_pct:.2%})\n"
            f")"
        )


class DeltaHedgedBacktest(LongStraddleBacktest):
    """
    Motor de backtesting para la estrategia Long Straddle con Cobertura Delta.

    Extiende LongStraddleBacktest con lógica de cobertura delta y rebalanceo.

    Diferencias Clave vs Vanilla:
    - Establece cobertura inicial al entrar
    - Monitorea delta durante todo el período de tenencia
    - Rebalancea cuando delta excede el umbral
    - Rastrea P&L de cobertura y costos de transacción por separado
    - P&L Final = P&L Opciones + P&L Cobertura - Costos Transacción

    Ejemplo:
        >>> config = DeltaHedgedBacktestConfig(
        ...     lookback_years=4, target_dte=37,
        ...     delta_threshold=0.05, transaction_cost_bps=5.0
        ... )
        >>> backtest = DeltaHedgedBacktest(config)
        >>> results = backtest.run(historical_data)
        >>> backtest.display_results(results)
    """

    def __init__(self, config: Optional[DeltaHedgedBacktestConfig] = None):
        """
        Inicializar el motor de backtesting de cobertura delta.

        Args:
            config: DeltaHedgedBacktestConfig (usa valores por defecto si None)
        """
        if config is None:
            config = DeltaHedgedBacktestConfig()
        super().__init__(config)
        self.config: DeltaHedgedBacktestConfig = config

    def _calculate_delta(
        self,
        spot: float,
        strike: float,
        T: float,
        vol: float,
        right: str
    ) -> float:
        """
        Calcular delta de opción usando pricing de opciones americanas.

        Usa QuantLib para obtener delta de opción americano preciso.

        Args:
            spot: Precio actual del spot
            strike: Precio de ejercicio
            T: Tiempo hasta el vencimiento en años
            vol: Volatilidad
            right: 'C' para call, 'P' para put

        Returns:
            Valor de delta
        """
        if T <= 0 or vol <= 0:
            # Al vencimiento, usar delta intrínseco
            if right == 'C':
                return 1.0 if spot > strike else 0.0
            else:
                return -1.0 if spot < strike else 0.0

        try:
            # Pricear la opción para obtener Griegas
            price = self.ql_calc.american_option_price(
                S=spot, K=strike, T=T,
                r=self.config.risk_free_rate,
                q=self.config.dividend_yield,
                sigma=vol, right=right
            )

            if not np.isfinite(price):
                # Alternativa: usar delta BS manual
                greeks = self.bs_calc.calculate_greeks_with_vol(
                    S=spot, K=strike, T=T,
                    r=self.config.risk_free_rate,
                    q=self.config.dividend_yield,
                    sigma=vol, right=right
                )
                return greeks.delta

            # Para opciones americanas, podemos usar delta Black-Scholes como aproximación
            # (delta no cambia significativamente entre americana y europea)
            greeks = self.bs_calc.calculate_greeks_with_vol(
                S=spot, K=strike, T=T,
                r=self.config.risk_free_rate,
                q=self.config.dividend_yield,
                sigma=vol, right=right
            )
            return greeks.delta

        except Exception:
            return 0.0

    def _calculate_net_delta(
        self,
        spot: float,
        strike: float,
        T: float,
        vol: float
    ) -> float:
        """
        Calcular delta neto del straddle (call + put).

        Args:
            spot: Precio actual del spot
            strike: Precio de ejercicio
            T: Tiempo hasta el vencimiento en años
            vol: Volatilidad

        Returns:
            Delta neto (delta de call + delta de put)
        """
        call_delta = self._calculate_delta(spot, strike, T, vol, 'C')
        put_delta = self._calculate_delta(spot, strike, T, vol, 'P')
        return call_delta + put_delta

    def _rebalance_hedge(
        self,
        trade: DeltaHedgedStraddleTrade,
        date: datetime,
        spot: float,
        dte: int,
        vol: float
    ) -> None:
        """
        Rebalancear la cobertura si delta excede el umbral.

        Usa contabilidad Mark-to-Market (MtM):
        - Calcular P&L en acciones mantenidas desde el último rebalanceo
        - Acumular en total hedge_pnl
        - Actualizar posición si delta excede el umbral

        Args:
            trade: Operación delta-hedged actual
            date: Fecha actual
            spot: Precio actual del spot
            dte: Días hasta el vencimiento
            vol: Volatilidad actual
        """
        # Verificar intervalo mínimo de rebalanceo
        if (trade.last_rebalance_date is not None and
            (date - trade.last_rebalance_date).days < self.config.min_rebalance_interval):
            return

        # 1. MARK-TO-MARKET: Calcular P&L sobre acciones mantenidas desde último rebalanceo
        # Esto captura la ganancia/pérdida del "gamma scalping"
        price_change = spot - trade.last_spot_price
        interval_pnl = trade.current_hedge_shares * price_change

        # Acumular en el P&L total de cobertura
        trade.hedge_pnl += interval_pnl

        # Calcular delta neto actual
        T = dte / 365.0
        net_delta = self._calculate_net_delta(spot, trade.strike, T, vol)

        # Verificar si se necesita rebalanceo
        if abs(net_delta) <= self.config.delta_threshold:
            # Incluso si no operamos, actualizar la línea base para el próximo intervalo
            trade.last_spot_price = spot
            trade.last_rebalance_date = date
            return  # Dentro del umbral, no se necesita rebalanceo

        # Calcular nueva cobertura requerida
        new_hedge_shares = -net_delta * self.config.contract_multiplier
        old_hedge_shares = trade.current_hedge_shares
        adjustment = new_hedge_shares - old_hedge_shares

        if abs(adjustment) < 0.01:  # Menos de 0.01 acción, omitir
            trade.last_spot_price = spot
            trade.last_rebalance_date = date
            return

        # Calcular costo de transacción (spread bid-ask)
        transaction_cost = abs(adjustment) * spot * (self.config.transaction_cost_bps / 10000.0)

        # Crear evento de rebalanceo
        event = RebalanceEvent(
            date=date,
            spot=spot,
            delta=net_delta,
            old_hedge_shares=old_hedge_shares,
            new_hedge_shares=new_hedge_shares,
            adjustment=adjustment,
            transaction_cost=transaction_cost,
            hedge_pnl=interval_pnl  # Almacenar el P&L de este intervalo para registro
        )

        # Actualizar estado de la operación
        trade.current_hedge_shares = new_hedge_shares
        trade.rebalance_history.append(event)
        trade.transaction_costs += transaction_cost
        trade.num_rebalances += 1
        trade.last_rebalance_date = date
        trade.last_spot_price = spot  # CRÍTICO: Reiniciar línea base para próximo intervalo

    def _enter_trade(
        self,
        date: datetime,
        spot: float,
        vol: float
    ) -> Optional[DeltaHedgedStraddleTrade]:
        """
        Entrar en una nueva operación delta-hedged straddle.

        Similar a vanilla, pero establece cobertura inicial.

        Args:
            date: Fecha de entrada
            spot: Precio del spot en la entrada
            vol: Volatilidad histórica en la entrada

        Returns:
            DeltaHedgedStraddleTrade o None si la entrada falla
        """
        # Usar lógica de clase padre para pricing de opciones
        vanilla_trade = super()._enter_trade(date, spot, vol)
        if vanilla_trade is None:
            return None

        # Calcular delta inicial
        T = self.config.target_dte / 365.0
        net_delta = self._calculate_net_delta(spot, vanilla_trade.strike, T, vol)

        # Calcular cobertura inicial
        initial_hedge_shares = -net_delta * self.config.contract_multiplier

        # Calcular costo de transacción inicial
        initial_transaction_cost = abs(initial_hedge_shares) * spot * (
            self.config.transaction_cost_bps / 10000.0
        )

        # Crear operación con cobertura delta
        hedged_trade = DeltaHedgedStraddleTrade(
            entry_date=vanilla_trade.entry_date,
            entry_spot=vanilla_trade.entry_spot,
            strike=vanilla_trade.strike,
            expiry_date=vanilla_trade.expiry_date,
            entry_dte=vanilla_trade.entry_dte,
            entry_call_price=vanilla_trade.entry_call_price,
            entry_put_price=vanilla_trade.entry_put_price,
            entry_total_premium=vanilla_trade.entry_total_premium,
            entry_iv=vanilla_trade.entry_iv,
            delta_threshold=self.config.delta_threshold,
            contract_multiplier=self.config.contract_multiplier,
            current_hedge_shares=initial_hedge_shares,
            initial_hedge_shares=initial_hedge_shares,
            transaction_costs=initial_transaction_cost,
            num_rebalances=1,  # Cobertura inicial cuenta como primer rebalanceo
            last_rebalance_date=date,
            last_spot_price=spot,  # Inicializar para seguimiento MtM
            hedge_pnl=0.0  # Comenzar con P&L de cobertura en cero
        )

        # Registrar cobertura inicial como primer evento de rebalanceo
        initial_event = RebalanceEvent(
            date=date,
            spot=spot,
            delta=net_delta,
            old_hedge_shares=0.0,
            new_hedge_shares=initial_hedge_shares,
            adjustment=initial_hedge_shares,
            transaction_cost=initial_transaction_cost,
            hedge_pnl=0.0
        )
        hedged_trade.rebalance_history.append(initial_event)

        return hedged_trade

    def _exit_trade(
        self,
        trade: DeltaHedgedStraddleTrade,
        date: datetime,
        spot: float,
        dte: int,
        vol: float,
        reason: str
    ) -> None:
        """
        Salir de una operación delta-hedged y calcular P&L final.

        Usa contabilidad Mark-to-Market (MtM) para P&L de cobertura:
        - Captura P&L desde el último rebalanceo hasta la salida
        - hedge_pnl ya acumulado desde rebalanceos anteriores

        Args:
            trade: Operación a salir
            date: Fecha de salida
            spot: Precio del spot en la salida
            dte: Días hasta el vencimiento en la salida
            vol: Volatilidad en la salida
            reason: Razón de cierre
        """
        # 1. Calcular P&L de opciones usando lógica de clase padre
        super()._exit_trade(trade, date, spot, dte, vol, reason)

        # 2. Calcular P&L final de la pata de cobertura (MtM)
        # Capturar el movimiento desde el último rebalanceo hasta ahora (salida)
        if trade.current_hedge_shares != 0:
            # Calcular P&L desde el último rebalanceo
            price_change = spot - trade.last_spot_price
            final_interval_pnl = trade.current_hedge_shares * price_change

            # Agregar al P&L acumulado de cobertura
            trade.hedge_pnl += final_interval_pnl

            # Agregar costo de cerrar las acciones restantes
            close_cost = abs(trade.current_hedge_shares) * spot * (
                self.config.transaction_cost_bps / 10000.0
            )
            trade.transaction_costs += close_cost

            # Reiniciar posición (conceptualmente cerrada)
            trade.current_hedge_shares = 0

        # Actualizar P&L final para incluir cobertura
        trade.pnl = trade.pnl  # P&L de opciones (ya calculado por clase padre)
        # El método total_pnl combinará opciones + cobertura - costos

    def run(self, historical_data: pd.DataFrame) -> DeltaHedgedBacktestResults:
        """
        Ejecutar el backtest delta-hedged sobre datos históricos.

        Similar al run() de la clase padre pero con cobertura delta y rebalanceo.

        Args:
            historical_data: DataFrame con precios 'close' y DatetimeIndex

        Returns:
            DeltaHedgedBacktestResults con operaciones y métricas de rendimiento
        """
        print(f"\n{'='*70}")
        print(f"DELTA-HEDGED LONG STRADDLE BACKTEST")
        print(f"{'='*70}")
        print(f"Configuration: {self.config}")

        # Prepare data (same as parent)
        df = self._prepare_data(historical_data)

        if df is None or len(df) == 0:
            print("ERROR: No hay datos válidos después de la preparación")
            return DeltaHedgedBacktestResults(config=self.config, trades=[])

        # Calcular volatilidad histórica para todas las fechas
        df['returns'] = df['close'].pct_change()
        df['hist_vol'] = df['returns'].rolling(
            window=self.config.vol_lookback_days
        ).std() * np.sqrt(252)  # Annualized
        
        # Drop rows with NaN volatility
        df = df.dropna(subset=['hist_vol'])
        
        if len(df) == 0:
            print("ERROR: No hay datos válidos después del cálculo de volatilidad")
            return DeltaHedgedBacktestResults(config=self.config, trades=[])

        print(f"\nData prepared: {len(df)} days from {df.index[0].date()} to {df.index[-1].date()}")

        # Ejecutar backtest con cobertura delta
        trades: List[DeltaHedgedStraddleTrade] = []
        open_trades: List[DeltaHedgedStraddleTrade] = []

        last_entry_date = None
        entry_count = 0

        for current_date, row in df.iterrows():
            spot = row['close']
            vol = row['hist_vol']

            # Process each open trade (check for rebalancing and exit)
            for trade in list(open_trades):  # Create copy to allow removal
                dte = (trade.expiry_date - current_date).days

                # Check rebalancing (daily or at specific intervals)
                if self.config.rebalance_frequency == 'daily':
                    self._rebalance_hedge(trade, current_date, spot, dte, vol)
                elif self.config.rebalance_frequency == 'continuous':
                    self._rebalance_hedge(trade, current_date, spot, dte, vol)

                # Check exit conditions
                should_exit = False
                exit_reason = ""

                if dte <= self.config.exit_dte:
                    should_exit = True
                    exit_reason = "DTE_TRIGGER"
                elif dte <= 1:
                    should_exit = True
                    exit_reason = "EXPIRY"

                if should_exit:
                    vol_to_use = trade.entry_iv if self.config.use_entry_vol_for_exit else vol
                    vol_to_use = np.clip(vol_to_use, self.config.vol_floor, self.config.vol_cap)

                    self._exit_trade(trade, current_date, spot, dte, vol_to_use, exit_reason)
                    open_trades.remove(trade)
                    trades.append(trade)

            # Check for new entry
            if last_entry_date is None:
                days_since_entry = float('inf')
            else:
                days_since_entry = (current_date - last_entry_date).days

            if days_since_entry >= self.config.entry_frequency_days:
                # Enter new trade
                new_trade = self._enter_trade(current_date, spot, vol)
                if new_trade is not None:
                    open_trades.append(new_trade)
                    last_entry_date = current_date
                    entry_count += 1

        # Cerrar cualquier operación abierta restante al final de los datos
        for trade in open_trades:
            final_date = df.index[-1]
            final_spot = df['close'].iloc[-1]
            final_vol = df['hist_vol'].iloc[-1]
            dte = (trade.expiry_date - final_date).days

            self._exit_trade(trade, final_date, final_spot, dte, final_vol, "END_OF_DATA")
            trades.append(trade)

        print(f"\nBacktest completado: {len(trades)} operaciones, {entry_count} entradas realizadas")

        # Calcular métricas
        results = self._calculate_metrics(trades)

        return results

    def _calculate_metrics(self, trades: List[DeltaHedgedStraddleTrade]) -> DeltaHedgedBacktestResults:
        """
        Calcular métricas de rendimiento desde operaciones delta-hedged.

        Extiende métricas padre con cálculos específicos de cobertura.

        Args:
            trades: Lista de operaciones delta-hedged completadas

        Returns:
            DeltaHedgedBacktestResults con todas las métricas
        """
        results = DeltaHedgedBacktestResults(config=self.config, trades=trades)

        if not trades:
            return results

        results.num_trades = len(trades)

        # Calcular componentes de P&L
        options_pnl_list = []
        hedge_pnl_list = []
        transaction_costs_list = []
        total_pnl_list = []

        for trade in trades:
            if trade.pnl is not None:
                # Options P&L: por acción × multiplicador (ej., $5/acción × 100 = $500)
                options_pnl = trade.pnl * self.config.contract_multiplier
                # Hedge P&L: ya en dólares (acciones × cambio de precio)
                hedge_pnl = trade.hedge_pnl
                # Transaction costs: ya en dólares
                transaction_costs = trade.transaction_costs
                # Total P&L: suma de componentes (todos en dólares ahora)
                total_pnl = options_pnl + hedge_pnl - transaction_costs

                options_pnl_list.append(options_pnl)
                hedge_pnl_list.append(hedge_pnl)
                transaction_costs_list.append(transaction_costs)
                total_pnl_list.append(total_pnl)

        # Métricas agregadas
        results.total_options_pnl = sum(options_pnl_list)
        results.total_hedge_pnl = sum(hedge_pnl_list)
        results.total_transaction_costs = sum(transaction_costs_list)
        results.total_pnl = results.total_options_pnl + results.total_hedge_pnl - results.total_transaction_costs

        results.total_return_pct = results.total_pnl / self.config.initial_capital

        # Estadísticas de rebalanceo
        results.total_rebalances = sum(t.num_rebalances for t in trades)
        results.avg_rebalances_per_trade = results.total_rebalances / results.num_trades if results.num_trades > 0 else 0.0

        # Estadísticas de ganadores/perdedores
        winners = [p for p in total_pnl_list if p > 0]
        losers = [p for p in total_pnl_list if p < 0]

        results.num_winners = len(winners)
        results.num_losers = len(losers)
        results.win_rate = results.num_winners / results.num_trades if results.num_trades > 0 else 0.0

        results.avg_pnl_per_trade = results.total_pnl / results.num_trades if results.num_trades > 0 else 0.0
        results.avg_winner = sum(winners) / len(winners) if winners else 0.0
        results.avg_loser = sum(losers) / len(losers) if losers else 0.0

        results.max_profit = max(total_pnl_list) if total_pnl_list else 0.0
        results.max_loss = min(total_pnl_list) if total_pnl_list else 0.0

        # Factor de beneficio
        gross_profit = sum(winners) if winners else 0.0
        gross_loss = abs(sum(losers)) if losers else 0.0
        results.profit_factor = gross_profit / gross_loss if gross_loss > 0 else float('inf')

        # Curva de capital
        equity_values = [self.config.initial_capital]
        for pnl in total_pnl_list:
            equity_values.append(equity_values[-1] + pnl)

        # Crear serie de capital indexada por fechas de salida de operaciones
        equity_dates = [trades[0].entry_date] + [t.exit_date for t in trades]
        results.equity_curve = pd.Series(equity_values, index=equity_dates)

        # Calcular drawdown
        cummax = results.equity_curve.cummax()
        drawdown = results.equity_curve - cummax
        results.drawdown_series = drawdown
        results.max_drawdown = abs(drawdown.min())
        peak = cummax[drawdown.idxmin()]
        results.max_drawdown_pct = results.max_drawdown / peak if peak > 0 else 0.0

        return results

    def display_results(self, results: DeltaHedgedBacktestResults) -> None:
        """Mostrar resultados del backtest delta-hedged."""
        print(f"\n{'='*80}")
        print(f"RESULTADOS DEL BACKTEST DELTA-HEDGED")
        print(f"{'='*80}")

        print(f"\n RENDIMIENTO:")
        print(f"  Capital Inicial: ${results.config.initial_capital:,.2f}")
        print(f"  Capital Final: ${results.config.initial_capital + results.total_pnl:,.2f}")
        print(f"  P&L Total: ${results.total_pnl:,.2f} ({results.total_return_pct:+.2%})")
        print(f"    └─ P&L Opciones: ${results.total_options_pnl:,.2f}")
        print(f"    └─ P&L Cobertura: ${results.total_hedge_pnl:,.2f}")
        print(f"    └─ Costos de Transacción: -${results.total_transaction_costs:,.2f}")

        print(f"\nESTADÍSTICAS DE OPERACIONES:")
        print(f"  Total de Operaciones: {results.num_trades}")
        print(f"  Ganadoras: {results.num_winners} ({results.win_rate:.1%})")
        print(f"  Perdedoras: {results.num_losers} ({1-results.win_rate:.1%})")
        print(f"  P&L Promedio por Operación: ${results.avg_pnl_per_trade:.2f}")

        print(f"\nESTADÍSTICAS DE REBALANCEO:")
        print(f"  Total de Rebalanceos: {results.total_rebalances}")
        print(f"  Promedio Rebalanceos/Operación: {results.avg_rebalances_per_trade:.1f}")
        print(f"  Costo Promedio por Rebalanceo: ${results.total_transaction_costs/results.total_rebalances:.2f}")

        print(f"\nDESGLOSE DEL P&L TOTAL:")
        print(f"  Ganancia Promedio: ${results.avg_winner:.2f}")
        print(f"  Pérdida Promedio: ${results.avg_loser:.2f}")
        print(f"  Ganancia Máxima: ${results.max_profit:.2f}")
        print(f"  Pérdida Máxima: ${results.max_loss:.2f}")
        print(f"  Factor de Beneficio: {results.profit_factor:.2f}")

        print(f"\nMÉTRICAS DE RIESGO:")
        print(f"  Drawdown Máximo: ${results.max_drawdown:,.2f} ({results.max_drawdown_pct:.2%})")

        # Imprimir operaciones recientes
        print(f"\nOPERACIONES RECIENTES (últimas 5):")
        print("-" * 100)
        print(f"{'Entrada':<12} {'Salida':<12} {'Strike':>7} {'Prima $':>8} "
              f"{'Salida $':>8} {'P&L Opt':>9} {'P&L Cob':>9} {'Costos':>8} {'Total':>10} {'#Reb':>5}")
        print("-" * 100)

        for trade in results.trades[-5:]:
            if trade.is_closed:
                opt_pnl = trade.pnl * 100  # P&L de opciones por contrato
                hedge_pnl = trade.hedge_pnl  # P&L de cobertura ya en dólares
                costs = trade.transaction_costs  # Costos de transacción ya en dólares
                total_pnl = opt_pnl + hedge_pnl - costs  # Total correcto

                print(
                    f"{trade.entry_date.strftime('%Y-%m-%d'):<12} "
                    f"{trade.exit_date.strftime('%Y-%m-%d'):<12} "
                    f"${trade.strike:>6.0f} "
                    f"${trade.entry_total_premium*100:>7.0f} "
                    f"${trade.exit_total_value*100:>7.0f} "
                    f"${opt_pnl:>+8.0f} "
                    f"${hedge_pnl:>+8.0f} "
                    f"${costs:>7.0f} "
                    f"${total_pnl:>+9.0f} "
                    f"{trade.num_rebalances:>5d}"
                )


# =============================================================================
# FUNCIONES DE CONVENIENCIA
# =============================================================================

def run_backtest(
    historical_data: pd.DataFrame,
    lookback_years: int = 4,
    target_dte: int = 37,
    exit_dte: int = 7,
    entry_frequency_days: int = 30,
    risk_free_rate: float = 0.045,
    dividend_yield: float = 0.013,
    initial_capital: float = 100_000.0,
    vol_floor: float = 0.10,
    vol_cap: float = 0.60,
    use_entry_vol_for_exit: bool = False,
    show_plot: bool = True
) -> BacktestResults:
    """
    Ejecuta un backtest de Long Straddle con parámetros configurables.

    Utiliza precios de opciones americanas (QuantLib Bjerksund-Stensland) para mayor precisión.

    Args:
        historical_data: DataFrame con precios 'close' (DatetimeIndex)
        lookback_years: Número de años para el backtest
        target_dte: Días hasta vencimiento en la entrada
        exit_dte: Días hasta vencimiento en la salida
        entry_frequency_days: Días entre entradas
        risk_free_rate: Tasa libre de riesgo anual
        dividend_yield: Rendimiento de dividendos anual
        initial_capital: Capital inicial
        vol_floor: Volatilidad mínima (por defecto: 10%)
        vol_cap: Volatilidad máxima (por defecto: 60%)
        use_entry_vol_for_exit: Usar vol de entrada para precio de salida (por defecto: False)
        show_plot: Si mostrar gráficos

    Returns:
        BacktestResults con todas las operaciones y métricas

    Example:
        >>> from broker import Broker
        >>> with Broker() as broker:
        ...     data = broker.get_stock("SPY", duration="5 Y")
        >>> results = run_backtest(data, lookback_years=4)
    """
    config = BacktestConfig(
        lookback_years=lookback_years,
        target_dte=target_dte,
        exit_dte=exit_dte,
        entry_frequency_days=entry_frequency_days,
        risk_free_rate=risk_free_rate,
        dividend_yield=dividend_yield,
        initial_capital=initial_capital,
        vol_floor=vol_floor,
        vol_cap=vol_cap,
        use_entry_vol_for_exit=use_entry_vol_for_exit
    )
    
    backtest = LongStraddleBacktest(config)
    results = backtest.run(historical_data)
    
    backtest.display_results(results)
    
    if show_plot:
        backtest.plot_results(results)
    
    return results


def run_backtest_from_broker(
    lookback_years: int = 4,
    target_dte: int = 37,
    exit_dte: int = 7,
    entry_frequency_days: int = 30,
    risk_free_rate: float = 0.045,
    dividend_yield: float = 0.013,
    initial_capital: float = 100_000.0,
    symbol: str = "SPY",
    vol_floor: float = 0.10,
    vol_cap: float = 0.60,
    use_entry_vol_for_exit: bool = False,
    show_plot: bool = True
) -> Optional[BacktestResults]:
    """
    Ejecuta backtest obteniendo datos directamente de IBKR.

    Este es el punto de entrada principal para ejecutar un backtest.

    Utiliza precios de opciones americanas (QuantLib Bjerksund-Stensland) para mayor precisión
    ya que las opciones de SPY son de estilo americano y permiten ejercicio anticipado.

    Args:
        lookback_years: Número de años para el backtest (por defecto: 4)
        target_dte: Días hasta vencimiento en la entrada (por defecto: 37)
        exit_dte: Días hasta vencimiento en la salida (por defecto: 7)
        entry_frequency_days: Días entre entradas (por defecto: 30)
        risk_free_rate: Tasa libre de riesgo anual (por defecto: 4.5%)
        dividend_yield: Rendimiento de dividendos anual (por defecto: 1.3%)
        initial_capital: Capital inicial (por defecto: $100,000)
        symbol: Símbolo del subyacente (por defecto: SPY)
        vol_floor: Volatilidad mínima (por defecto: 10%)
        vol_cap: Volatilidad máxima (por defecto: 60%) - previene precios extremos
        use_entry_vol_for_exit: Si es True, usa vol de entrada para precio de salida (por defecto: False)
        show_plot: Si mostrar gráficos (por defecto: True)

    Returns:
        BacktestResults o None si falló la obtención de datos

    Example:
        >>> results = run_backtest_from_broker(
        ...     lookback_years=4,
        ...     target_dte=37,
        ...     vol_cap=0.50  # Limita a 50% vol
        ... )
        >>> print(f"P&L Total: ${results.total_pnl:,.2f}")
    """
    print("""
╔══════════════════════════════════════════════════════════════════════╗
║               BACKTEST ESTRATEGIA LONG STRADDLE                      ║
║                                                                      ║
║  Usando precios de opciones americanas (QuantLib) de datos históricos║
║  Simula entrada periódica con triggers de salida basados en DTE      ║
╚══════════════════════════════════════════════════════════════════════╝
    """)
    
    from broker import Broker
    
    # Need extra data for volatility calculation
    data_years = lookback_years + 1
    duration_str = f"{data_years} Y"
    
    print(f"Obteniendo {data_years} años de datos históricos de {symbol}...")
    
    try:
        with Broker() as broker:
            historical_data = broker.get_stock(symbol, duration=duration_str)
            
            if historical_data is None or historical_data.empty:
                print("ERROR: No se pudieron obtener datos históricos")
                return None
            
            print(f"  Retrieved {len(historical_data)} days of data")
            risk_free_rate = broker.get_risk_free_rate_yahoo()
            # Ejecutar el backtest
            results = run_backtest(
                historical_data=historical_data,
                lookback_years=lookback_years,
                target_dte=target_dte,
                exit_dte=exit_dte,
                entry_frequency_days=entry_frequency_days,
                risk_free_rate=risk_free_rate,
                dividend_yield=dividend_yield,
                initial_capital=initial_capital,
                vol_floor=vol_floor,
                vol_cap=vol_cap,
                use_entry_vol_for_exit=use_entry_vol_for_exit,
                show_plot=show_plot
            )
            
            return results
            
    except Exception as e:
        print(f"ERROR ejecutando backtest: {e}")
        import traceback
        traceback.print_exc()
        return None


def run_delta_hedged_backtest_from_broker(
    lookback_years: int = 4,
    target_dte: int = 37,
    exit_dte: int = 7,
    entry_frequency_days: int = 30,
    risk_free_rate: float = 0.045,
    dividend_yield: float = 0.013,
    initial_capital: float = 100_000.0,
    symbol: str = "SPY",
    vol_floor: float = 0.10,
    vol_cap: float = 0.60,
    delta_threshold: float = 0.05,
    transaction_cost_bps: float = 5.0,
    rebalance_frequency: str = 'daily',
    use_entry_vol_for_exit: bool = False,
    show_plot: bool = True
) -> Optional[DeltaHedgedBacktestResults]:
    """
    Ejecuta un backtest con cobertura delta obteniendo datos directamente de IBKR.

    Este es el punto de entrada principal para ejecutar un backtest con cobertura delta.

    Utiliza precios de opciones americanas con cobertura delta y rebalanceo.

    Args:
        lookback_years: Número de años para el backtest (por defecto: 4)
        target_dte: Días hasta vencimiento en la entrada (por defecto: 37)
        exit_dte: Días hasta vencimiento en la salida (por defecto: 7)
        entry_frequency_days: Días entre entradas (por defecto: 30)
        risk_free_rate: Tasa libre de riesgo anual (por defecto: 4.5%)
        dividend_yield: Rendimiento de dividendos anual (por defecto: 1.3%)
        initial_capital: Capital inicial (por defecto: $100,000)
        symbol: Símbolo del subyacente (por defecto: SPY)
        vol_floor: Volatilidad mínima (por defecto: 10%)
        vol_cap: Volatilidad máxima (por defecto: 60%)
        delta_threshold: Rebalancear cuando |delta| exceda este valor (por defecto: 0.05)
        transaction_cost_bps: Costo de transacción en puntos básicos (por defecto: 5 bps)
        rebalance_frequency: Frecuencia de rebalanceo (por defecto: 'daily')
        use_entry_vol_for_exit: Si es True, usar vol de entrada para precio de salida (por defecto: False)
        show_plot: Si mostrar gráficos (por defecto: True)

    Returns:
        DeltaHedgedBacktestResults o None si falla la obtención de datos

    Example:
        >>> results = run_delta_hedged_backtest_from_broker(
        ...     lookback_years=4,
        ...     target_dte=37,
        ...     delta_threshold=0.05
        ... )
        >>> print(f"P&L Total: ${results.total_pnl:,.2f}")
        >>> print(f"P&L Cobertura: ${results.total_hedge_pnl:,.2f}")
    """
    print("""
╔══════════════════════════════════════════════════════════════════════╗
║        BACKTEST STRADDLE LARGO CON COBERTURA DELTA (desde IBKR)      ║
║                                                                      ║
║  Usando precios de opciones americanas con cobertura delta          ║
║  Rastrea P&L de cobertura y costos de transacción por separado      ║
╚══════════════════════════════════════════════════════════════════════╝
    """)

    from broker import Broker

    # Necesita datos adicionales para el cálculo de volatilidad
    lookback_buffer_years = lookback_years + 1

    config = DeltaHedgedBacktestConfig(
        lookback_years=lookback_years,
        target_dte=target_dte,
        exit_dte=exit_dte,
        entry_frequency_days=entry_frequency_days,
        risk_free_rate=risk_free_rate,
        dividend_yield=dividend_yield,
        initial_capital=initial_capital,
        symbol=symbol,
        vol_floor=vol_floor,
        vol_cap=vol_cap,
        use_entry_vol_for_exit=use_entry_vol_for_exit,
        delta_threshold=delta_threshold,
        transaction_cost_bps=transaction_cost_bps,
        rebalance_frequency=rebalance_frequency
    )

    print(f"\nObteniendo datos históricos para {symbol}...")

    try:
        with Broker() as broker:
            stock_data = broker.get_stock(
                symbol=symbol,
                duration=f"{lookback_buffer_years} Y"
            )

            if stock_data is None or len(stock_data) == 0:
                print("ERROR: No se recibieron datos históricos del broker")
                return None

            print(f"Data received: {len(stock_data)} days")

            # Ejecutar backtest con cobertura delta
            backtest = DeltaHedgedBacktest(config)
            results = backtest.run(stock_data)

            backtest.display_results(results)

            if show_plot:
                # Usar método de clase padre para gráficos (misma estructura)
                super(DeltaHedgedBacktest, backtest).plot_results(results)

            return results

    except Exception as e:
        print(f"ERROR ejecutando backtest con cobertura delta: {e}")
        import traceback
        traceback.print_exc()
        return None
