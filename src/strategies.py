"""
Módulo de Estrategias de Opciones
=================================

Este módulo implementa varias estrategias de opciones usando los módulos broker y greeks.

Estrategias implementadas:
1. Long Straddle - Comprar Call + Comprar Put al mismo strike (se beneficia de la volatilidad)
2. Delta Hedged Straddle - Comprar Call + Comprar Put al mismo strike y cubrir delta con acciones
3. Delta Neutralization Study - Compara tres enfoques de neutralización de delta:
   - Sin cobertura (straddle vanilla)
   - Cobertura con acciones
   - Cobertura con opción
"""

import math
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional, List, Dict, Tuple
import numpy as np

from broker import Broker, OptionData
from greeks import ManualGreeksCalculator, QuantLibGreeksCalculator, GreeksResult


# =============================================================================
# PARÁMETROS DE ESTRATEGIA (Configurables)
# =============================================================================

@dataclass
class StraddleParameters:
    """
    Parámetros de configuración para la Estrategia Long Straddle.
    
    Atributos:
        symbol: Símbolo del subyacente (por defecto: SPY)
        target_dte_min: Días mínimos hasta el vencimiento (por defecto: 30)
        target_dte_max: Días máximos hasta el vencimiento (por defecto: 45)
        roll_trigger_dte: Rodar posición cuando DTE < este valor (por defecto: 18)
        risk_free_rate: Tasa libre de riesgo anual (por defecto: 3.5%)
        dividend_yield: Rendimiento de dividendos anual (por defecto: 1.3%)
        hedge_threshold: Umbral de delta para rebalanceo (por defecto: 0.05)
        num_contracts: Número de contratos straddle (por defecto: 1)
    """
    symbol: str = "SPY"
    target_dte_min: int = 30
    target_dte_max: int = 45
    roll_trigger_dte: int = 18
    risk_free_rate: float = 0.035
    dividend_yield: float = 0.013
    hedge_threshold: float = 0.05
    num_contracts: int = 1
    
    def __repr__(self) -> str:
        return (
            f"StraddleParameters(\n"
            f"  symbol={self.symbol}, DTE={self.target_dte_min}-{self.target_dte_max},\n"
            f"  roll_trigger={self.roll_trigger_dte}, r={self.risk_free_rate:.2%}, q={self.dividend_yield:.2%}\n"
            f")"
        )


@dataclass
class StraddlePosition:
    """
    Representa una posición Long Straddle.
    
    Un Long Straddle consiste en:
    - Comprar 1 Call al strike K
    - Comprar 1 Put al strike K (mismo vencimiento)
    
    Beneficio cuando el subyacente se mueve significativamente en cualquier dirección.
    Pérdida limitada a la prima total pagada.
    """
    # Detalles de la posición
    symbol: str
    strike: float
    expiry: str
    
    # Datos de la opción
    call_price: float
    put_price: float
    call_bid: float = 0.0
    call_ask: float = 0.0
    put_bid: float = 0.0
    put_ask: float = 0.0
    
    # Métricas combinadas
    total_premium: float = 0.0
    
    # Griegas de diferentes fuentes
    # Griegas de IBKR
    call_iv_ibkr: float = float("nan")
    put_iv_ibkr: float = float("nan")
    call_delta_ibkr: float = float("nan")
    put_delta_ibkr: float = float("nan")

    # Griegas Manuales (Black-Scholes)
    call_greeks_manual: Optional[GreeksResult] = None
    put_greeks_manual: Optional[GreeksResult] = None

    # Griegas de QuantLib
    call_greeks_ql: Optional[GreeksResult] = None
    put_greeks_ql: Optional[GreeksResult] = None

    # Griegas combinadas del Straddle (usando QuantLib como principal)
    net_delta: float = float("nan")
    net_gamma: float = float("nan")
    net_vega: float = float("nan")
    net_theta: float = float("nan")
    net_rho: float = float("nan")

    # Precios teóricos (usando QuantLib como principal)
    call_theo_manual: float = float("nan")
    put_theo_manual: float = float("nan")
    call_theo_ql: float = float("nan")
    put_theo_ql: float = float("nan")

    # Contexto del mercado
    spot_price: float = 0.0
    time_to_expiry: float = 0.0
    dte: int = 0
    
    def __post_init__(self):
        """Calcular campos derivados."""
        self.total_premium = self.call_price + self.put_price
    
    def breakeven_upper(self) -> float:
        """Punto de equilibrio superior = Strike + Prima Total"""
        return self.strike + self.total_premium
    
    def breakeven_lower(self) -> float:
        """Punto de equilibrio inferior = Strike - Prima Total"""
        return self.strike - self.total_premium
    
    def max_loss(self) -> float:
        """Pérdida máxima = Prima Total pagada (si spot = strike al vencimiento)"""
        return self.total_premium
    
    def profit_at_price(self, price: float) -> float:
        """
        Calcular P&L a un precio de subyacente dado al vencimiento.
        
        Args:
            price: Precio de subyacente al vencimiento
            
        Returns:
            Beneficio/Pérdida por acción (multiplicar por 100 para por contrato)
        """
        call_payoff = max(0, price - self.strike)
        put_payoff = max(0, self.strike - price)
        return call_payoff + put_payoff - self.total_premium


class LongStraddleStrategy:
    """
    Implementación de la Estrategia Long Straddle.
    
    Un Long Straddle consiste en:
    - Comprar una opción Call al strike K
    - Comprar una opción Put al strike K (mismo vencimiento)
    
    Characteristics:
    - Delta ≈ 0 cuando ATM (neutral a dirección)
    - Gamma > 0 (beneficios de grandes movimientos)
    - Vega > 0 (beneficios de aumento de IV)
    - Theta < 0 (pérdida por paso del tiempo)
    
    Mejor usado cuando se espera alta volatilidad pero se desconoce la dirección.
    """
    
    def __init__(self, params: Optional[StraddleParameters] = None):
        """
        Inicializar la Estrategia Long Straddle.
        
        Args:
            params: Parámetros de la estrategia (usa valores por defecto si None)
        """
        self.params = params or StraddleParameters()
        self.manual_calc = ManualGreeksCalculator()
        self.ql_calc = QuantLibGreeksCalculator()
        
    def build_straddle(self, broker: Broker) -> Optional[StraddlePosition]:
        """
        Construir una posición Long Straddle usando datos de mercado del broker.
        
        Encuentra el strike ATM y construye el straddle con análisis completo de griegas.
        
        Args:
            broker: Instancia conectada del broker
            
        Returns:
            StraddlePosition con todas las griegas calculadas, o None si falla
        """
        print(f"\n{'='*70}")
        print(f"CONSTRUYENDO LONG STRADDLE EN {self.params.symbol}")
        print(f"{'='*70}")
        print(f"DTE Objetivo: {self.params.target_dte_min}-{self.params.target_dte_max} días")
        print(f"Tasa libre de riesgo: {self.params.risk_free_rate:.2%}")
        print(f"Rendimiento de dividendos: {self.params.dividend_yield:.2%}")
        
        # Obtener precio spot
        spot = broker.get_spot_price(self.params.symbol)
        if not math.isfinite(spot) or spot <= 0:
            print("ERROR: No se pudo obtener el precio spot")
            return None

        print(f"\nPrecio Spot: ${spot:.2f}")
        
        # Obtener parámetros de la cadena de opciones
        expirations, strikes, multiplier, trading_class = \
            broker.get_options_chain_params(self.params.symbol)
        
        # Seleccionar vencimiento en el rango DTE objetivo
        expiry = self._select_expiry(
            expirations, 
            self.params.target_dte_min, 
            self.params.target_dte_max
        )
        
        if not expiry:
            print("ERROR: No se encontró vencimiento adecuado en el rango DTE objetivo")
            return None

        dte = self._calculate_dte(expiry)
        T = dte / 365.0

        print(f"Vencimiento seleccionado: {expiry} ({dte} DTE)")

        # Encontrar strike ATM
        atm_strike = self._find_atm_strike(spot, strikes)
        print(f"Strike ATM seleccionado: ${atm_strike:.2f}")
        
        # Obtener datos de la opción para el straddle
        spot_new, options = broker.get_options_with_greeks(
            symbol=self.params.symbol,
            expiry=expiry,
            strikes=[atm_strike],
            timeout_s=5.0
        )
        
        if len(options) < 2:
            print("ERROR: No se pudieron obtener datos de Call o Put")
            return None

        # Separar Call y Put
        call_opt = next((o for o in options if o.right == "C"), None)
        put_opt = next((o for o in options if o.right == "P"), None)

        if not call_opt or not put_opt:
            print("ERROR: Faltan datos de opción Call o Put")
            return None

        print(f"\nPrecios de Opciones:")
        print(f"  Call: ${call_opt.price:.2f} (bid: ${call_opt.bid:.2f}, ask: ${call_opt.ask:.2f})")
        print(f"  Put:  ${put_opt.price:.2f} (bid: ${put_opt.bid:.2f}, ask: ${put_opt.ask:.2f})")
        
        # Calcular rendimiento de dividendos implícito desde Put-Call Parity
        implied_q = broker.calculate_implied_q(
            S=spot, K=atm_strike, T=T, r=self.params.risk_free_rate,
            priceC=call_opt.price, priceP=put_opt.price
        )
        
        # Sanity check: use implied_q if reasonable, otherwise use default
        if implied_q < -0.05 or implied_q > 0.10 or not math.isfinite(implied_q):
            print(f"  [Advertencia] Implied q={implied_q:.2%} fuera de rango, usando default {self.params.dividend_yield:.2%}")
            q_to_use = self.params.dividend_yield
        else:
            print(f"  [Implied q] Usando q={implied_q:.2%} (default era {self.params.dividend_yield:.2%})")
            q_to_use = implied_q
        
        # Calcular Griegas usando todos los métodos con q implícito
        call_manual = self.manual_calc.calculate_greeks(
            call_opt.price, spot, atm_strike, T,
            self.params.risk_free_rate, q_to_use, "C"
        )
        put_manual = self.manual_calc.calculate_greeks(
            put_opt.price, spot, atm_strike, T,
            self.params.risk_free_rate, q_to_use, "P"
        )
        
        call_ql = self.ql_calc.calculate_greeks_with_expiry(
            call_opt.price, spot, atm_strike, expiry,
            self.params.risk_free_rate, q_to_use, "C"
        )
        put_ql = self.ql_calc.calculate_greeks_with_expiry(
            put_opt.price, spot, atm_strike, expiry,
            self.params.risk_free_rate, q_to_use, "P"
        )
        
        # Construir posición
        position = StraddlePosition(
            symbol=self.params.symbol,
            strike=atm_strike,
            expiry=expiry,
            call_price=call_opt.price,
            put_price=put_opt.price,
            call_bid=call_opt.bid,
            call_ask=call_opt.ask,
            put_bid=put_opt.bid,
            put_ask=put_opt.ask,
            # IBKR Greeks
            call_iv_ibkr=call_opt.iv,
            put_iv_ibkr=put_opt.iv,
            call_delta_ibkr=call_opt.delta,
            put_delta_ibkr=put_opt.delta,
            # Manual Greeks
            call_greeks_manual=call_manual,
            put_greeks_manual=put_manual,
            # Griegas QuantLib
            call_greeks_ql=call_ql,
            put_greeks_ql=put_ql,
            # Theoretical prices
            call_theo_manual=call_manual.theoretical_price,
            put_theo_manual=put_manual.theoretical_price,
            call_theo_ql=call_ql.theoretical_price,
            put_theo_ql=put_ql.theoretical_price,
            # Market context
            spot_price=spot,
            time_to_expiry=T,
            dte=dte,
        )
        
        # Calcular Griegas combinadas (usando QuantLib como principal)
        position.net_delta = call_ql.delta + put_ql.delta
        position.net_gamma = call_ql.gamma + put_ql.gamma
        position.net_vega = call_ql.vega + put_ql.vega
        position.net_theta = call_ql.theta + put_ql.theta
        position.net_rho = call_ql.rho + put_ql.rho
        
        return position
    
    def _select_expiry(
        self, 
        expirations: List[str], 
        min_dte: int, 
        max_dte: int
    ) -> Optional[str]:
        """Seleccionar vencimiento dentro del rango DTE objetivo."""
        today = datetime.now()
        
        valid_expiries = []
        for exp in expirations:
            exp_date = datetime.strptime(exp, "%Y%m%d")
            dte = (exp_date - today).days
            if min_dte <= dte <= max_dte:
                valid_expiries.append((exp, dte))
        
        if not valid_expiries:
            # Fallback: encontrar el más cercano al medio del rango
            target = (min_dte + max_dte) // 2
            closest = min(expirations, key=lambda e: abs(self._calculate_dte(e) - target))
            if self._calculate_dte(closest) > 0:
                return closest
            return None
        
        # Devolver el más cercano al objetivo (medio del rango)
        target = (min_dte + max_dte) // 2
        return min(valid_expiries, key=lambda x: abs(x[1] - target))[0]
    
    def _calculate_dte(self, expiry: str) -> int:
        """Calcular días hasta el vencimiento."""
        exp_date = datetime.strptime(expiry, "%Y%m%d")
        return max(0, (exp_date - datetime.now()).days)
    
    def _find_atm_strike(self, spot: float, strikes: List[float]) -> float:
        """Encontrar el strike más cercano al spot (ATM)."""
        return min(strikes, key=lambda k: abs(k - spot))
    
    def display_position(self, position: StraddlePosition) -> None:
        """Mostrar información detallada de la posición."""
        print(f"\n{'='*80}")
        print(f"RESUMEN DE POSICION LONG STRADDLE")
        print(f"{'='*80}")
        
        print(f"\n DETALLES DE LA POSICION:")
        print(f"  Simbolo: {position.symbol}")
        print(f"  Strike: ${position.strike:.2f}")
        print(f"  Vencimiento: {position.expiry} ({position.dte} DTE)")
        print(f"  Spot:   ${position.spot_price:.2f}")
        
        print(f"\n PRIMA Y COSTO:")
        print(f"  Prima Call: ${position.call_price:.2f}")
        print(f"  Prima Put:  ${position.put_price:.2f}")
        print(f"  Costo Total:   ${position.total_premium:.2f} por accion")
        print(f"  Costo Contrato: ${position.total_premium * 100:.2f} (x100 multiplicador)")
        
        print(f"\n PUNTOS DE EQUILIBRIO:")
        print(f"  Equilibrio Superior: ${position.breakeven_upper():.2f} (+{position.breakeven_upper() - position.spot_price:.2f} desde spot)")
        print(f"  Equilibrio Inferior: ${position.breakeven_lower():.2f} ({position.breakeven_lower() - position.spot_price:.2f} desde spot)")
        print(f"  Perdida Maxima: ${position.max_loss():.2f} (si spot = strike al vencimiento)")
        
        print(f"\n GRIEGAS COMBINADAS (QuantLib Americanas):")
        print(f"  Delta Neto: {position.net_delta:+.4f} (sensibilidad direccional)")
        print(f"  Gamma Neto: {position.net_gamma:.4f} (convexidad - beneficia de movimientos)")
        print(f"  Vega Neto:  {position.net_vega:.4f} (sensibilidad a volatilidad)")
        print(f"  Theta Neto: {position.net_theta:.4f} (decaimiento temporal diario)")
        print(f"  Rho Neto:   {position.net_rho:.4f} (sensibilidad a tasas)")
        
        # Greeks comparison table
        print(f"\n COMPARACION DE GRIEGAS (Call / Put):")
        print("-" * 80)
        print(f"{'Fuente':<12} | {'IV Call':>8} {'IV Put':>8} | {'Delta C':>8} {'Delta P':>8} | {'Delta N':>8}")
        print("-" * 80)
        
        # IBKR
        if math.isfinite(position.call_iv_ibkr):
            print(f"{'IBKR':<12} | {position.call_iv_ibkr:>7.2%} {position.put_iv_ibkr:>7.2%} | "
                  f"{position.call_delta_ibkr:>8.4f} {position.put_delta_ibkr:>8.4f} | "
                  f"{position.call_delta_ibkr + position.put_delta_ibkr:>+8.4f}")
        
        # Manual
        if position.call_greeks_manual:
            call_m = position.call_greeks_manual
            put_m = position.put_greeks_manual
            print(f"{'Manual (BS)':<12} | {call_m.iv:>7.2%} {put_m.iv:>7.2%} | "
                  f"{call_m.delta:>8.4f} {put_m.delta:>8.4f} | "
                  f"{call_m.delta + put_m.delta:>+8.4f}")
        
        # QuantLib
        if position.call_greeks_ql:
            call_q = position.call_greeks_ql
            put_q = position.put_greeks_ql
            print(f"{'QuantLib':<12} | {call_q.iv:>7.2%} {put_q.iv:>7.2%} | "
                  f"{call_q.delta:>8.4f} {put_q.delta:>8.4f} | "
                  f"{call_q.delta + put_q.delta:>+8.4f}")
        
        # Theoretical prices
        print(f"\n COMPARACION DE PRECIOS TEORICOS:")
        print("-" * 60)
        print(f"{'':15} | {'Call':>10} {'Put':>10} {'Total':>10}")
        print("-" * 60)
        print(f"{'Precio Mercado':<15} | ${position.call_price:>9.2f} ${position.put_price:>9.2f} ${position.total_premium:>9.2f}")
        if math.isfinite(position.call_theo_manual):
            theo_total_m = position.call_theo_manual + position.put_theo_manual
            print(f"{'Teorico (Manual)':<15} | ${position.call_theo_manual:>9.2f} ${position.put_theo_manual:>9.2f} ${theo_total_m:>9.2f}")
        if math.isfinite(position.call_theo_ql):
            theo_total_q = position.call_theo_ql + position.put_theo_ql
            print(f"{'Teorico (QuantLib)':<15} | ${position.call_theo_ql:>9.2f} ${position.put_theo_ql:>9.2f} ${theo_total_q:>9.2f}")
        
        # Strategy interpretation
        print(f"\n INTERPRETACION DE ESTRATEGIA:")
        delta_status = "NEUTRAL" if abs(position.net_delta) < 0.1 else ("ALCISTA" if position.net_delta > 0 else "BAJISTA")
        print(f"  • Estado Delta: {delta_status} (|Delta| = {abs(position.net_delta):.4f})")
        print(f"  • Costo Theta Diario: ${abs(position.net_theta) * 100:.2f} por contrato")
        print(f"  • Exposicion Vega: ${position.net_vega * 100:.2f} por 1% aumento IV")
        
        # Profit/Loss scenarios
        print(f"\n ESCENARIOS P&L AL VENCIMIENTO:")
        scenarios = [
            ("Spot sin cambio", position.spot_price),
            ("Spot +5%", position.spot_price * 1.05),
            ("Spot -5%", position.spot_price * 0.95),
            ("Spot +10%", position.spot_price * 1.10),
            ("Spot -10%", position.spot_price * 0.90),
        ]
        
        for desc, price in scenarios:
            pnl = position.profit_at_price(price)
            pnl_pct = (pnl / position.total_premium) * 100
            status = "✅" if pnl > 0 else "❌"
            print(f"  {status} {desc:<16} (${price:.2f}): P&L = ${pnl:>+7.2f} ({pnl_pct:>+6.1f}%)")
    
    def plot_payoff(self, position: StraddlePosition) -> None:
        """
        Graficar el diagrama P&L al vencimiento.
        
        Args:
            position: StraddlePosition a graficar
        """
        import matplotlib.pyplot as plt
        
        # Rango de precios: ±20% desde el spot
        prices = np.linspace(position.spot_price * 0.8, position.spot_price * 1.2, 200)
        pnl = [position.profit_at_price(p) * 100 for p in prices]  # Por contrato
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        # Línea P&L
        ax.plot(prices, pnl, 'b-', linewidth=2, label='P&L at Expiry')
        
        # Línea cero
        ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
        
        # Spot actual
        ax.axvline(x=position.spot_price, color='green', linestyle='--', 
                   linewidth=1.5, label=f'Spot: ${position.spot_price:.2f}')
        
        # Strike seleccionado
        ax.axvline(x=position.strike, color='purple', linestyle=':', 
                   linewidth=1.5, label=f'Strike: ${position.strike:.2f}')
        
        # Puntos de equilibrio
        ax.axvline(x=position.breakeven_upper(), color='red', linestyle='--', 
                   alpha=0.7, label=f'Upper BE: ${position.breakeven_upper():.2f}')
        ax.axvline(x=position.breakeven_lower(), color='red', linestyle='--', 
                   alpha=0.7, label=f'Lower BE: ${position.breakeven_lower():.2f}')
        
        # Punto de máxima pérdida
        ax.scatter([position.strike], [-position.max_loss() * 100], 
                   color='red', s=100, zorder=5, label=f'Max Loss: ${position.max_loss() * 100:.0f}')
        
        # Rellenar áreas de ganancia/pérdida
        ax.fill_between(prices, pnl, 0, where=[p > 0 for p in pnl], 
                        color='green', alpha=0.2, label='Profit Zone')
        ax.fill_between(prices, pnl, 0, where=[p <= 0 for p in pnl], 
                        color='red', alpha=0.2, label='Loss Zone')
        
        ax.set_xlabel('Precio del subyacente al vencimiento', fontsize=12)
        ax.set_ylabel('Ganancia/Pérdida por contrato ($)', fontsize=12)
        ax.set_title(f'Diagrama de Payoff Long Straddle: {position.symbol} @ ${position.strike:.0f}\n'
                     f'Premium: ${position.total_premium:.2f} | DTE: {position.dte}', fontsize=14)
        ax.legend(loc='upper right', fontsize=9)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()


def run_long_straddle(
    target_dte_min: int = 30,
    target_dte_max: int = 45,
    risk_free_rate: float = 0.045,
    dividend_yield: float = 0.013,
    symbol: str = "SPY",
    show_plot: bool = True
) -> Optional[StraddlePosition]:
    """
    Ejecutar la estrategia Long Straddle.

    Este es el punto de entrada principal para la estrategia.

    Args:
        target_dte_min: Días mínimos hasta el vencimiento
        target_dte_max: Días máximos hasta el vencimiento
        risk_free_rate: Tasa libre de riesgo anual
        dividend_yield: Rendimiento de dividendos anual
        symbol: Símbolo del subyacente
        show_plot: Si mostrar el diagrama de payoff

    Returns:
        StraddlePosition si es exitoso, None en caso contrario

    Example:
        >>> position = run_long_straddle(target_dte_min=30, target_dte_max=45)
        >>> print(f"Prima Total: ${position.total_premium:.2f}")
    """
    print("""
╔══════════════════════════════════════════════════════════════════════╗
║                    ESTRATEGIA LONG STRADDLE                          ║
║                                                                      ║
║  Estrategia: Comprar Call + Comprar Put al strike ATM               ║
║  Perspectiva: Esperando alta volatilidad, dirección incierta        ║
║  Riesgo:     Limitado a la prima total pagada                       ║
║  Recompensa: Ilimitada al alza, grande a la baja                    ║
╚══════════════════════════════════════════════════════════════════════╝
    """)

    # Configurar parámetros
    params = StraddleParameters(
        symbol=symbol,
        target_dte_min=target_dte_min,
        target_dte_max=target_dte_max,
        risk_free_rate=risk_free_rate,
        dividend_yield=dividend_yield,
    )

    print(f"Parámetros: {params}")

    # Inicializar estrategia
    strategy = LongStraddleStrategy(params)

    # Conectar al broker y construir posición
    with Broker() as broker:
        position = strategy.build_straddle(broker)

        if position:
            strategy.display_position(position)

            if show_plot:
                strategy.plot_payoff(position)

            return position
        else:
            print("\nError al construir posición straddle")
            return None


# =============================================================================
# DELTA-HEDGED LONG STRADDLE STRATEGY
# =============================================================================

@dataclass
class DeltaHedgedStraddlePosition(StraddlePosition):
    """
    Representa una posición Long Straddle con Cobertura Delta.

    Un Long Straddle con Cobertura Delta consiste en:
    - Long 1 Call en el strike K
    - Long 1 Put en el strike K (misma expiración)
    - Short/Long acciones del subyacente para neutralizar delta

    La posición se rebalancea cuando delta excede un umbral.
    Esto aísla la ganancia/pérdida de volatilidad de la ganancia/pérdida direccional.
    """
    # Parámetros de cobertura
    delta_threshold: float = 0.05  # Rebalancear cuando |delta| > umbral
    hedge_shares: float = 0.0  # Posición de cobertura actual (negativa = short)
    hedge_cost: float = 0.0  # Costo de establecer la cobertura

    # Historial de rebalanceo
    num_rebalances: int = 0
    total_hedge_cost: float = 0.0

    def is_delta_neutral(self) -> bool:
        """Verificar si la posición está dentro del umbral de delta."""
        return abs(self.net_delta) <= self.delta_threshold

    def required_hedge_shares(self, contract_multiplier: int = 100) -> float:
        """
        Calcular las acciones requeridas para neutralizar delta.

        Delta representa la sensibilidad por acción, pero las opciones tienen multiplicador.
        Para 1 contrato straddle: hedge_shares = -net_delta * multiplicador

        Args:
            contract_multiplier: Multiplicador del contrato de opciones (por defecto: 100)

        Returns:
            Número de acciones a mantener (negativa = posición corta)
        """
        return -self.net_delta * contract_multiplier

    def hedge_pnl(self, new_spot: float, old_spot: Optional[float] = None) -> float:
        """
        Calcular P&L de la posición de cobertura.

        Args:
            new_spot: Precio spot actual
            old_spot: Precio spot anterior (usa spot_price de la posición si None)

        Returns:
            P&L de la cobertura (positivo = ganancia)
        """
        if old_spot is None:
            old_spot = self.spot_price

        if self.hedge_shares == 0:
            return 0.0

        # P&L = shares * (new_price - old_price)
        # Acciones negativas (corto) ganancia cuando el precio cae
        return self.hedge_shares * (new_spot - old_spot)


class DeltaHedgedStraddleStrategy(LongStraddleStrategy):
    """
    Implementación de la Estrategia Long Straddle con Cobertura Delta.

    Extiende el Long Straddle vanilla agregando cobertura delta:
    - Monitorea delta neto del straddle
    - Cubre tomando posición opuesta en el subyacente
    - Rebalancea cuando delta excede el umbral

    Esta estrategia aísla la exposición a volatilidad de la exposición direccional.

    Diferencias Clave vs Vanilla:
    - Mantiene neutralidad delta a través del rebalanceo
    - El P&L principal proviene de gamma (volatilidad) y theta (decaimiento temporal)
    - Requiere más gestión activa y costos de transacción

    """

    def __init__(
        self,
        params: Optional[StraddleParameters] = None,
        delta_threshold: float = 0.05,
        contract_multiplier: int = 100
    ):
        """
        Inicializar la Estrategia Long Straddle con Cobertura Delta.

        Args:
            params: Parámetros de la estrategia (usa valores por defecto si None)
            delta_threshold: Rebalancear cuando |delta| excede este valor (por defecto: 0.05)
            contract_multiplier: Multiplicador del contrato de opciones (por defecto: 100)
        """
        super().__init__(params)
        self.delta_threshold = delta_threshold
        self.contract_multiplier = contract_multiplier

    def build_delta_hedged_straddle(self, broker: Broker) -> Optional[DeltaHedgedStraddlePosition]:
        """
        Construir una posición Long Straddle con Cobertura Delta usando datos del broker.

        Construye el straddle y inmediatamente cubre para neutralizar delta.

        Args:
            broker: Instancia de Broker conectada

        Returns:
            DeltaHedgedStraddlePosition con cobertura inicial, o None si falla
        """
        print(f"\n{'='*70}")
        print(f"CONSTRUYENDO LONG STRADDLE CON COBERTURA DELTA EN {self.params.symbol}")
        print(f"{'='*70}")
        print(f"DTE objetivo: {self.params.target_dte_min}-{self.params.target_dte_max} días")
        print(f"Umbral de Delta: ±{self.delta_threshold:.2f}")
        print(f"Tasa libre de riesgo: {self.params.risk_free_rate:.2%}")
        print(f"Rendimiento de dividendos: {self.params.dividend_yield:.2%}")

        # Construir el straddle vanilla primero
        spot = broker.get_spot_price(self.params.symbol)
        if not math.isfinite(spot) or spot <= 0:
            print("ERROR: No se pudo obtener el precio spot")
            return None

        print(f"\nPrecio Spot: ${spot:.2f}")

        # Obtener parámetros de la cadena de opciones
        expirations, strikes, multiplier, trading_class = \
            broker.get_options_chain_params(self.params.symbol)

        # Seleccionar vencimiento en el rango DTE objetivo
        expiry = self._select_expiry(
            expirations,
            self.params.target_dte_min,
            self.params.target_dte_max
        )

        if not expiry:
            print("ERROR: No se encontró vencimiento en el rango DTE objetivo")
            return None

        dte = self._calculate_dte(expiry)
        T = dte / 365.0

        print(f"Vencimiento seleccionado: {expiry} ({dte} DTE)")

        # Find ATM strike
        atm_strike = self._find_atm_strike(spot, strikes)
        print(f"Strike ATM: ${atm_strike:.2f}")

        # Get option data for the straddle
        spot_new, options = broker.get_options_with_greeks(
            symbol=self.params.symbol,
            expiry=expiry,
            strikes=[atm_strike],
            timeout_s=5.0
        )

        if len(options) < 2:
            print("ERROR: No se pudieron obtener datos de Call y Put")
            return None

        # Separate Call and Put
        call_opt = next((o for o in options if o.right == "C"), None)
        put_opt = next((o for o in options if o.right == "P"), None)

        if not call_opt or not put_opt:
            print("ERROR: Faltan datos de opción Call o Put")
            return None

        print(f"\nPrecios de las Opciones:")
        print(f"  Call: ${call_opt.price:.2f} (bid: ${call_opt.bid:.2f}, ask: ${call_opt.ask:.2f})")
        print(f"  Put:  ${put_opt.price:.2f} (bid: ${put_opt.bid:.2f}, ask: ${put_opt.ask:.2f})")

        # Calcular rendimiento de dividendos implícito desde Put-Call Parity
        implied_q = broker.calculate_implied_q(
            S=spot, K=atm_strike, T=T, r=self.params.risk_free_rate,
            priceC=call_opt.price, priceP=put_opt.price
        )

        # Verificar si el rendimiento de dividendos implícito es razonable, de lo contrario usar el default
        if implied_q < -0.05 or implied_q > 0.20 or not math.isfinite(implied_q):
            print(f"  [Advertencia] Implied q={implied_q:.2%} fuera de rango, usando default {self.params.dividend_yield:.2%}")
            q_to_use = self.params.dividend_yield
        else:
            print(f"  [Rendimiento de dividendos implícito] Usando q={implied_q:.2%} (default era {self.params.dividend_yield:.2%})")
            q_to_use = implied_q

        # Calcular Griegas usando todos los métodos con rendimiento de dividendos implícito
        call_manual = self.manual_calc.calculate_greeks(
            call_opt.price, spot, atm_strike, T,
            self.params.risk_free_rate, q_to_use, "C"
        )
        put_manual = self.manual_calc.calculate_greeks(
            put_opt.price, spot, atm_strike, T,
            self.params.risk_free_rate, q_to_use, "P"
        )

        call_ql = self.ql_calc.calculate_greeks_with_expiry(
            call_opt.price, spot, atm_strike, expiry,
            self.params.risk_free_rate, q_to_use, "C"
        )
        put_ql = self.ql_calc.calculate_greeks_with_expiry(
            put_opt.price, spot, atm_strike, expiry,
            self.params.risk_free_rate, q_to_use, "P"
        )

        # Construir posición con cobertura delta
        position = DeltaHedgedStraddlePosition(
            symbol=self.params.symbol,
            strike=atm_strike,
            expiry=expiry,
            call_price=call_opt.price,
            put_price=put_opt.price,
            call_bid=call_opt.bid,
            call_ask=call_opt.ask,
            put_bid=put_opt.bid,
            put_ask=put_opt.ask,
            # IBKR Greeks
            call_iv_ibkr=call_opt.iv,
            put_iv_ibkr=put_opt.iv,
            call_delta_ibkr=call_opt.delta,
            put_delta_ibkr=put_opt.delta,
            # Manual Greeks
            call_greeks_manual=call_manual,
            put_greeks_manual=put_manual,
            # Griegas QuantLib
            call_greeks_ql=call_ql,
            put_greeks_ql=put_ql,
            # Theoretical prices
            call_theo_manual=call_manual.theoretical_price,
            put_theo_manual=put_manual.theoretical_price,
            call_theo_ql=call_ql.theoretical_price,
            put_theo_ql=put_ql.theoretical_price,
            # Market context
            spot_price=spot,
            time_to_expiry=T,
            dte=dte,
            # Delta hedging parameters
            delta_threshold=self.delta_threshold,
        )

        # Calcular Griegas combinadas
        position.net_delta = call_ql.delta + put_ql.delta
        position.net_gamma = call_ql.gamma + put_ql.gamma
        position.net_vega = call_ql.vega + put_ql.vega
        position.net_theta = call_ql.theta + put_ql.theta
        position.net_rho = call_ql.rho + put_ql.rho

        # Establecer cobertura inicial
        position.hedge_shares = position.required_hedge_shares(self.contract_multiplier)
        position.hedge_cost = abs(position.hedge_shares) * spot
        position.total_hedge_cost = position.hedge_cost
        position.num_rebalances = 1  # Cobertura inicial cuenta como primer rebalanceo

        return position

    def display_position(self, position: DeltaHedgedStraddlePosition) -> None:
        """Mostrar información detallada de la posición con cobertura delta."""
        print(f"\n{'='*80}")
        print(f"RESUMEN DE POSICION LONG STRADDLE CON COBERTURA DELTA")
        print(f"{'='*80}")

        print(f"\nDETALLES DE LA POSICION:")
        print(f"  Simbolo: {position.symbol}")
        print(f"  Strike: ${position.strike:.2f}")
        print(f"  Vencimiento: {position.expiry} ({position.dte} DTE)")
        print(f"  Spot:   ${position.spot_price:.2f}")

        print(f"\nPRIMA Y COSTO:")
        print(f"  Prima Call: ${position.call_price:.2f}")
        print(f"  Prima Put:  ${position.put_price:.2f}")
        print(f"  Costo Total Opciones: ${position.total_premium:.2f} por accion")
        print(f"  Costo del Contrato: ${position.total_premium * 100:.2f} (x100 multiplicador)")

        print(f"\nCOBERTURA DELTA:")
        hedge_direction = "CORTO" if position.hedge_shares < 0 else "LARGO"
        print(f"  Delta Neto (Opciones): {position.net_delta:+.4f}")
        print(f"  Umbral Delta: ±{position.delta_threshold:.4f}")
        print(f"  Posicion de Cobertura: {hedge_direction} {abs(position.hedge_shares):.0f} acciones")
        print(f"  Nocional de Cobertura: ${position.hedge_cost:,.2f}")
        print(f"  Delta Despues de Cobertura: ≈ 0.00 (neutralizado)")
        print(f"  Rebalanceos: {position.num_rebalances}")

        print(f"\nGRIEGAS (Solo Opciones - QuantLib Americano):")
        print(f"  Delta Neto: {position.net_delta:+.4f} (cubierto a ≈0)")
        print(f"  Gamma Neto: {position.net_gamma:.4f} (convexidad - ganancia por movimientos)")
        print(f"  Vega Neto:  {position.net_vega:.4f} (sensibilidad a volatilidad)")
        print(f"  Theta Neto: {position.net_theta:.4f} (decaimiento temporal diario)")
        print(f"  Rho Neto:   {position.net_rho:.4f} (sensibilidad a tasas)")

        # Greeks comparison table
        print(f"\nCOMPARACION DE GRIEGAS (Call / Put):")
        print("-" * 80)
        print(f"{'Fuente':<12} | {'IV Call':>8} {'IV Put':>8} | {'Delta C':>8} {'Delta P':>8} | {'Delta N':>8}")
        print("-" * 80)

        # IBKR
        if math.isfinite(position.call_iv_ibkr):
            print(f"{'IBKR':<12} | {position.call_iv_ibkr:>7.2%} {position.put_iv_ibkr:>7.2%} | "
                  f"{position.call_delta_ibkr:>8.4f} {position.put_delta_ibkr:>8.4f} | "
                  f"{position.call_delta_ibkr + position.put_delta_ibkr:>+8.4f}")

        # Manual
        if position.call_greeks_manual:
            call_m = position.call_greeks_manual
            put_m = position.put_greeks_manual
            print(f"{'Manual (BS)':<12} | {call_m.iv:>7.2%} {put_m.iv:>7.2%} | "
                  f"{call_m.delta:>8.4f} {put_m.delta:>8.4f} | "
                  f"{call_m.delta + put_m.delta:>+8.4f}")

        # QuantLib
        if position.call_greeks_ql:
            call_q = position.call_greeks_ql
            put_q = position.put_greeks_ql
            print(f"{'QuantLib':<12} | {call_q.iv:>7.2%} {put_q.iv:>7.2%} | "
                  f"{call_q.delta:>8.4f} {put_q.delta:>8.4f} | "
                  f"{call_q.delta + put_q.delta:>+8.4f}")

        # Theoretical prices
        print(f"\nCOMPARACION DE PRECIOS TEORICOS:")
        print("-" * 60)
        print(f"{'':15} | {'Call':>10} {'Put':>10} {'Total':>10}")
        print("-" * 60)
        print(f"{'Precio Mercado':<15} | ${position.call_price:>9.2f} ${position.put_price:>9.2f} ${position.total_premium:>9.2f}")
        if math.isfinite(position.call_theo_manual):
            theo_total_m = position.call_theo_manual + position.put_theo_manual
            print(f"{'Teorico (Manual)':<15} | ${position.call_theo_manual:>9.2f} ${position.put_theo_manual:>9.2f} ${theo_total_m:>9.2f}")
        if math.isfinite(position.call_theo_ql):
            theo_total_q = position.call_theo_ql + position.put_theo_ql
            print(f"{'Teorico (QuantLib)':<15} | ${position.call_theo_ql:>9.2f} ${position.put_theo_ql:>9.2f} ${theo_total_q:>9.2f}")

        # Strategy interpretation
        print(f"\nINTERPRETACION DE ESTRATEGIA CON COBERTURA DELTA:")
        print(f"  • Estado de Posicion: DELTA-NEUTRAL (cubierto)")
        print(f"  • Exposicion Principal: GAMMA (ganancias por volatilidad)")
        print(f"  • Costo Theta Diario: ${abs(position.net_theta) * 100:.2f} por contrato")
        print(f"  • Exposicion Vega: ${position.net_vega * 100:.2f} por aumento de 1% en IV")
        print(f"  • Riesgo Direccional: NEUTRALIZADO mediante cobertura de {abs(position.hedge_shares):.0f} acciones")

        print(f"\nDIFERENCIAS CLAVE CON STRADDLE VANILLA:")
        print(f"  ✓ Neutralidad delta mantenida (vanilla tiene exposicion delta)")
        print(f"  ✓ Aisla P&L de volatilidad del P&L direccional")
        print(f"  ✓ Ganancias por gamma (comprar bajo, vender alto)")
        print(f"  ✗ Requiere rebalanceo activo (costos de transaccion)")
        print(f"  ✗ Mas complejo de gestionar")


def run_delta_hedged_straddle(
    target_dte_min: int = 30,
    target_dte_max: int = 45,
    risk_free_rate: float = 0.045,
    dividend_yield: float = 0.013,
    symbol: str = "SPY",
    delta_threshold: float = 0.05,
    show_plot: bool = False
) -> Optional[DeltaHedgedStraddlePosition]:
    """
    Ejecutar la estrategia Long Straddle con Cobertura Delta.

    Este es el punto de entrada principal para la estrategia con cobertura delta.

    Args:
        target_dte_min: Días mínimos hasta el vencimiento
        target_dte_max: Días máximos hasta el vencimiento
        risk_free_rate: Tasa libre de riesgo anual
        dividend_yield: Rendimiento de dividendos anual
        symbol: Símbolo del subyacente
        delta_threshold: Rebalancear cuando |delta| exceda este valor (por defecto: 0.05)
        show_plot: Si mostrar el diagrama de payoff (no aplicable para posiciones cubiertas)

    Returns:
        DeltaHedgedStraddlePosition si es exitoso, None en caso contrario
    """
    print("""
╔══════════════════════════════════════════════════════════════════════╗
║           ESTRATEGIA LONG STRADDLE CON COBERTURA DELTA               ║
║                                                                      ║
║  Estrategia: Comprar Call + Comprar Put ATM, cubrir delta neutral   ║
║  Perspectiva: Beneficio de volatilidad (gamma), no dirección        ║
║  Riesgo:     Decaimiento temporal (theta) + costos de rebalanceo    ║
║  Recompensa: Ganancias cuando vol realizada > vol implícita         ║
╚══════════════════════════════════════════════════════════════════════╝
    """)

    # Configurar parámetros
    params = StraddleParameters(
        symbol=symbol,
        target_dte_min=target_dte_min,
        target_dte_max=target_dte_max,
        risk_free_rate=risk_free_rate,
        dividend_yield=dividend_yield,
    )

    print(f"Parámetros: {params}")
    print(f"Umbral Delta: ±{delta_threshold:.2f}")

    # Inicializar estrategia
    strategy = DeltaHedgedStraddleStrategy(
        params=params,
        delta_threshold=delta_threshold
    )

    # Conectar al broker y construir posición
    with Broker() as broker:
        position = strategy.build_delta_hedged_straddle(broker)

        if position:
            strategy.display_position(position)

            # Nota: El diagrama de payoff no es muy significativo para posiciones cubiertas
            # porque cambia a medida que el subyacente se mueve y rebalanceamos
            if show_plot:
                print("\n[Nota: El diagrama de payoff para posiciones cubiertas es dinámico")
                print(" y cambia con el rebalanceo. Saltando gráfico estático.]")

            return position
        else:
            print("\nFallo al construir posición con cobertura delta")
            return None


# =============================================================================
# OPTION-HEDGED DELTA NEUTRALIZATION COMPARISON
# =============================================================================

@dataclass
class OptionHedgeInfo:
    """Información sobre la opción usada para cubrir delta."""
    strike: float
    price: float
    bid: float
    ask: float
    quantity: float  # Número de contratos (puede ser fraccional para análisis teórico)

    # Griegas de la opción de cobertura
    iv: float = float("nan")
    delta: float = float("nan")
    gamma: float = float("nan")
    vega: float = float("nan")
    theta: float = float("nan")
    rho: float = float("nan")

    # Contribución total al portafolio (cantidad * griegas)
    total_delta: float = 0.0
    total_gamma: float = 0.0
    total_vega: float = 0.0
    total_theta: float = 0.0
    total_rho: float = 0.0


@dataclass
class DeltaHedgingComparison:
    """
    Comparación de tres enfoques de cobertura delta:
    1. Sin cobertura (straddle vanilla)
    2. Cobertura con acciones del subyacente
    3. Cobertura con otra opción
    """
    symbol: str
    spot_price: float
    straddle_strike: float
    expiry: str
    dte: int

    # Griegas del straddle antes de la cobertura
    straddle_call_greeks: GreeksResult = None
    straddle_put_greeks: GreeksResult = None

    # Método 1: Sin cobertura
    no_hedge_delta: float = 0.0
    no_hedge_gamma: float = 0.0
    no_hedge_vega: float = 0.0
    no_hedge_theta: float = 0.0

    # Método 2: Cobertura con acciones del subyacente
    stock_hedge_shares: float = 0.0
    stock_hedge_cost: float = 0.0
    stock_hedged_delta: float = 0.0
    stock_hedged_gamma: float = 0.0  # Same as no_hedge (stock has no gamma)
    stock_hedged_vega: float = 0.0   # Same as no_hedge (stock has no vega)
    stock_hedged_theta: float = 0.0  # Same as no_hedge (stock has no theta)

    # Method 3: Hedge with option
    option_hedge: Optional[OptionHedgeInfo] = None
    option_hedged_delta: float = 0.0
    option_hedged_gamma: float = 0.0  # DIFFERENT! Option has gamma
    option_hedged_vega: float = 0.0   # DIFFERENT! Option has vega
    option_hedged_theta: float = 0.0  # DIFFERENT! Option has theta
    option_hedged_rho: float = 0.0


def compare_delta_hedging_methods(
    target_dte_min: int = 30,
    target_dte_max: int = 45,
    risk_free_rate: float = 0.045,
    dividend_yield: float = 0.013,
    symbol: str = "SPY",
    hedge_strike_offset: float = 0.05  # OTM offset for hedge option (5% OTM)
) -> Optional[DeltaHedgingComparison]:
    """
    Comparar tres métodos de cobertura delta para un long straddle:

    1. SIN COBERTURA (Straddle Vanilla)
       - Delta expuesto
       - Exposición completa a gamma, vega, theta

    2. COBERTURA CON ACCIONES
       - Delta neutralizado
       - Gamma, vega, theta SIN CAMBIOS (las acciones no tienen estas griegas)

    3. COBERTURA CON OPCIÓN
       - Delta neutralizado
       - Gamma, vega, theta MODIFICADOS (la opción contribuye a estas griegas!)

    Esto demuestra que la cobertura con opciones cambia TODAS las griegas,
    no solo delta.

    Args:
        target_dte_min: Días mínimos hasta el vencimiento
        target_dte_max: Días máximos hasta el vencimiento
        risk_free_rate: Tasa libre de riesgo anual
        dividend_yield: Rendimiento de dividendos anual
        symbol: Símbolo del subyacente
        hedge_strike_offset: Offset del strike para la opción de cobertura (fracción del spot)
                            ej., 0.05 = 5% OTM call para cobertura corta

    Returns:
        DeltaHedgingComparison con análisis detallado

    """
    print(f"\n{'='*90}")
    print("COMPARANDO MÉTODOS DE COBERTURA DELTA: ACCIONES vs OPCIONES")
    print(f"{'='*90}")
    print("\nDemostrando cómo la cobertura con OPCIONES afecta Gamma, Vega y Theta")
    print("a diferencia de la cobertura con ACCIONES que solo afecta Delta.\n")

    params = StraddleParameters(
        symbol=symbol,
        target_dte_min=target_dte_min,
        target_dte_max=target_dte_max,
        risk_free_rate=risk_free_rate,
        dividend_yield=dividend_yield,
    )

    manual_calc = ManualGreeksCalculator()
    ql_calc = QuantLibGreeksCalculator()

    with Broker() as broker:
        # Get spot price
        spot = broker.get_spot_price(symbol)
        if not math.isfinite(spot) or spot <= 0:
            print("ERROR: No se pudo obtener el precio spot")
            return None

        print(f"Precio Spot: ${spot:.2f}")

        # Obtener cadena de opciones
        expirations, strikes, _, _ = broker.get_options_chain_params(symbol)

        # Seleccionar vencimiento
        strategy = LongStraddleStrategy(params)
        expiry = strategy._select_expiry(expirations, target_dte_min, target_dte_max)
        if not expiry:
            print("ERROR: No se encontró vencimiento adecuado")
            return None

        dte = strategy._calculate_dte(expiry)
        T = dte / 365.0
        print(f"Vencimiento Seleccionado: {expiry} ({dte} DTE)")

        # Encontrar strike ATM para el straddle
        atm_strike = strategy._find_atm_strike(spot, strikes)
        print(f"Strike ATM (Straddle): ${atm_strike:.2f}")

        # Calcular strike objetivo para la opción de cobertura
        target_hedge_strike = atm_strike * (1 + hedge_strike_offset)

        # Obtener opciones disponibles en un rango amplio para encontrar strikes OTM válidos
        print("\nObteniendo opciones disponibles para el vencimiento seleccionado...")
        # Obtener strikes OTM (por encima de ATM)
        otm_strikes = [k for k in strikes if k > atm_strike]
        # Seleccionar un rango de strikes para consultar (hasta 10 strikes OTM)
        query_strikes = sorted(otm_strikes)[:10]
        # También incluir el strike ATM para el straddle
        query_strikes = [atm_strike] + query_strikes

        _, all_options = broker.get_options_with_greeks(
            symbol=symbol,
            expiry=expiry,
            strikes=query_strikes,
            timeout_s=5.0
        )

        if not all_options:
            print("ERROR: No se pudieron obtener datos de opciones")
            return None

        # Separar opciones del straddle
        call_straddle = next((o for o in all_options if o.right == "C" and o.strike == atm_strike), None)
        put_straddle = next((o for o in all_options if o.right == "P" and o.strike == atm_strike), None)

        if not call_straddle or not put_straddle:
            print("ERROR: No se pudieron obtener datos del straddle ATM")
            return None

        print(f"Strike ATM (Straddle): ${atm_strike:.2f}")

        # Encontrar la opción de cobertura OTM más cercana al strike objetivo
        otm_calls = [o for o in all_options if o.right == "C" and o.strike > atm_strike]
        if not otm_calls:
            print("ERROR: No se encontraron calls OTM disponibles para cobertura")
            return None

        # Seleccionar la call OTM más cercana al strike objetivo
        call_hedge = min(otm_calls, key=lambda o: abs(o.strike - target_hedge_strike))
        actual_offset = (call_hedge.strike - atm_strike) / atm_strike
        print(f"OTM Strike (Hedge): ${call_hedge.strike:.2f} ({actual_offset:.1%} OTM, objetivo: {hedge_strike_offset:.1%})")

        # Calcular rendimiento de dividendos implícito
        implied_q = broker.calculate_implied_q(
            S=spot, K=atm_strike, T=T, r=risk_free_rate,
            priceC=call_straddle.price, priceP=put_straddle.price
        )
        if implied_q < -0.05 or implied_q > 0.10 or not math.isfinite(implied_q):
            q_to_use = dividend_yield
        else:
            q_to_use = implied_q

        print(f"Usando rendimiento de dividendos: {q_to_use:.2%}")

        # Calcular griegas para las patas del straddle
        call_strad_greeks = ql_calc.calculate_greeks_with_expiry(
            call_straddle.price, spot, atm_strike, expiry, risk_free_rate, q_to_use, "C"
        )
        put_strad_greeks = ql_calc.calculate_greeks_with_expiry(
            put_straddle.price, spot, atm_strike, expiry, risk_free_rate, q_to_use, "P"
        )

        # Calcular griegas para la opción de cobertura
        call_hedge_greeks = ql_calc.calculate_greeks_with_expiry(
            call_hedge.price, spot, call_hedge.strike, expiry, risk_free_rate, q_to_use, "C"
        )

        # MÉTODO 1: Sin cobertura
        no_hedge_delta = call_strad_greeks.delta + put_strad_greeks.delta
        no_hedge_gamma = call_strad_greeks.gamma + put_strad_greeks.gamma
        no_hedge_vega = call_strad_greeks.vega + put_strad_greeks.vega
        no_hedge_theta = call_strad_greeks.theta + put_strad_greeks.theta

        # MÉTODO 2: Cobertura con acciones
        # Delta of stock = 1.0 per share
        # Para neutralizar: shares = -straddle_delta * 100 (multiplicador de contrato)
        stock_hedge_shares = -no_hedge_delta * 100
        stock_hedge_cost = abs(stock_hedge_shares) * spot
        stock_hedged_delta = no_hedge_delta + (stock_hedge_shares / 100) * 1.0
        # Stock has NO gamma, vega, theta
        stock_hedged_gamma = no_hedge_gamma
        stock_hedged_vega = no_hedge_vega
        stock_hedged_theta = no_hedge_theta

        # MÉTODO 3: Cobertura con opción
        # Se necesita vender suficientes opciones de cobertura para neutralizar delta
        # hedge_quantity * hedge_delta = -straddle_delta
        # Para 1 contrato de straddle (100 acciones): hedge_quantity * hedge_delta * 100 = -straddle_delta * 100
        hedge_quantity = -no_hedge_delta / call_hedge_greeks.delta if call_hedge_greeks.delta != 0 else 0

        option_hedge_info = OptionHedgeInfo(
            strike=call_hedge.strike,
            price=call_hedge.price,
            bid=call_hedge.bid,
            ask=call_hedge.ask,
            quantity=hedge_quantity,
            iv=call_hedge_greeks.iv,
            delta=call_hedge_greeks.delta,
            gamma=call_hedge_greeks.gamma,
            vega=call_hedge_greeks.vega,
            theta=call_hedge_greeks.theta,
            rho=call_hedge_greeks.rho,
            # Contribución total
            total_delta=hedge_quantity * call_hedge_greeks.delta,
            total_gamma=hedge_quantity * call_hedge_greeks.gamma,
            total_vega=hedge_quantity * call_hedge_greeks.vega,
            total_theta=hedge_quantity * call_hedge_greeks.theta,
            total_rho=hedge_quantity * call_hedge_greeks.rho,
        )

        option_hedged_delta = no_hedge_delta + option_hedge_info.total_delta
        option_hedged_gamma = no_hedge_gamma + option_hedge_info.total_gamma
        option_hedged_vega = no_hedge_vega + option_hedge_info.total_vega
        option_hedged_theta = no_hedge_theta + option_hedge_info.total_theta
        option_hedged_rho = (call_strad_greeks.rho + put_strad_greeks.rho +
                             option_hedge_info.total_rho)

        # Construir comparación
        comparison = DeltaHedgingComparison(
            symbol=symbol,
            spot_price=spot,
            straddle_strike=atm_strike,
            expiry=expiry,
            dte=dte,
            straddle_call_greeks=call_strad_greeks,
            straddle_put_greeks=put_strad_greeks,
            # Método 1
            no_hedge_delta=no_hedge_delta,
            no_hedge_gamma=no_hedge_gamma,
            no_hedge_vega=no_hedge_vega,
            no_hedge_theta=no_hedge_theta,
            # Método 2
            stock_hedge_shares=stock_hedge_shares,
            stock_hedge_cost=stock_hedge_cost,
            stock_hedged_delta=stock_hedged_delta,
            stock_hedged_gamma=stock_hedged_gamma,
            stock_hedged_vega=stock_hedged_vega,
            stock_hedged_theta=stock_hedged_theta,
            # Método 3
            option_hedge=option_hedge_info,
            option_hedged_delta=option_hedged_delta,
            option_hedged_gamma=option_hedged_gamma,
            option_hedged_vega=option_hedged_vega,
            option_hedged_theta=option_hedged_theta,
            option_hedged_rho=option_hedged_rho,
        )

        # Mostrar resultados
        _display_hedging_comparison(comparison)

        return comparison


def _display_hedging_comparison(comp: DeltaHedgingComparison) -> None:
    """Mostrar comparación detallada de métodos de cobertura."""
    print(f"\n{'='*90}")
    print("RESULTADOS DE COMPARACIÓN DE COBERTURA DELTA")
    print(f"{'='*90}")

    print(f"\nCONFIGURACIÓN DE POSICIÓN:")
    print(f"  Símbolo: {comp.symbol}")
    print(f"  Spot: ${comp.spot_price:.2f}")
    print(f"  Strike Straddle: ${comp.straddle_strike:.2f}")
    print(f"  Vencimiento: {comp.expiry} ({comp.dte} DTE)")

    print(f"\nGRIEGAS DEL STRADDLE (Antes de Cobertura):")
    print(f"  Call: Δ={comp.straddle_call_greeks.delta:+.4f}, "
          f"Γ={comp.straddle_call_greeks.gamma:.4f}, "
          f"V={comp.straddle_call_greeks.vega:.4f}, "
          f"Θ={comp.straddle_call_greeks.theta:.4f}")
    print(f"  Put:  Δ={comp.straddle_put_greeks.delta:+.4f}, "
          f"Γ={comp.straddle_put_greeks.gamma:.4f}, "
          f"V={comp.straddle_put_greeks.vega:.4f}, "
          f"Θ={comp.straddle_put_greeks.theta:.4f}")
    print(f"  NETO: Δ={comp.no_hedge_delta:+.4f}, "
          f"Γ={comp.no_hedge_gamma:.4f}, "
          f"V={comp.no_hedge_vega:.4f}, "
          f"Θ={comp.no_hedge_theta:.4f}")

    print(f"\n{'='*90}")
    print("COMPARACIÓN DE TRES MÉTODOS")
    print(f"{'='*90}")

    # Encabezado de tabla
    print(f"\n{'Método':<25} | {'Delta':>10} | {'Gamma':>10} | {'Vega':>10} | {'Theta':>10}")
    print("-" * 90)

    # Método 1: Sin cobertura
    print(f"{'1. SIN COBERTURA (Vanilla)':<25} | {comp.no_hedge_delta:>+10.4f} | "
          f"{comp.no_hedge_gamma:>10.4f} | {comp.no_hedge_vega:>10.4f} | "
          f"{comp.no_hedge_theta:>10.4f}")

    # Método 2: Cobertura con acciones
    print(f"{'2. COBERTURA CON ACCIONES':<25} | {comp.stock_hedged_delta:>+10.4f} | "
          f"{comp.stock_hedged_gamma:>10.4f} | {comp.stock_hedged_vega:>10.4f} | "
          f"{comp.stock_hedged_theta:>10.4f}")
    print(f"  └─ Cobertura: {comp.stock_hedge_shares:+.0f} acciones @ ${comp.spot_price:.2f} = ${comp.stock_hedge_cost:,.2f}")

    # Método 3: Cobertura con opción
    print(f"{'3. COBERTURA CON OPCIÓN':<25} | {comp.option_hedged_delta:>+10.4f} | "
          f"{comp.option_hedged_gamma:>10.4f} | {comp.option_hedged_vega:>10.4f} | "
          f"{comp.option_hedged_theta:>10.4f}")
    if comp.option_hedge:
        hedge_direction = "SHORT" if comp.option_hedge.quantity < 0 else "LONG"
        print(f"  └─ Cobertura: {hedge_direction} {abs(comp.option_hedge.quantity):.2f} Call K={comp.option_hedge.strike:.0f}")
        print(f"     @ ${comp.option_hedge.price:.2f} = ${abs(comp.option_hedge.quantity * comp.option_hedge.price * 100):,.2f}")
        print(f"     Griegas Opción: Δ={comp.option_hedge.delta:.4f}, "
              f"Γ={comp.option_hedge.gamma:.4f}, "
              f"V={comp.option_hedge.vega:.4f}, "
              f"Θ={comp.option_hedge.theta:.4f}")

    print(f"\n{'='*90}")
    print("ANÁLISIS CLAVE")
    print(f"{'='*90}")

    print("\nDELTA (Δ) - Exposición Direccional:")
    print(f"  • Sin Cobertura:      {comp.no_hedge_delta:+.4f} (expuesto a dirección)")
    print(f"  • Cobertura Acciones: {comp.stock_hedged_delta:+.4f} (NEUTRALIZADO ≈ 0)")
    print(f"  • Cobertura Opción:   {comp.option_hedged_delta:+.4f} (NEUTRALIZADO ≈ 0)")
    print("  → Ambos métodos de cobertura neutralizan delta exitosamente!")

    print("\nGAMMA (Γ) - Convexidad / Sensibilidad a Volatilidad:")
    print(f"  • Sin Cobertura:      {comp.no_hedge_gamma:.4f}")
    print(f"  • Cobertura Acciones: {comp.stock_hedged_gamma:.4f} (SIN CAMBIO - acciones NO tienen gamma)")
    print(f"  • Cobertura Opción:   {comp.option_hedged_gamma:.4f} (MODIFICADO - opción tiene gamma!)")

    gamma_change = comp.option_hedged_gamma - comp.no_hedge_gamma
    gamma_pct = (gamma_change / comp.no_hedge_gamma * 100) if comp.no_hedge_gamma != 0 else 0
    print(f"  → Cobertura con opción CAMBIA gamma en {gamma_change:+.4f} ({gamma_pct:+.1f}%)")
    print(f"  → Cobertura con acciones mantiene gamma sin cambios!")

    print("\nVEGA (ν) - Sensibilidad a IV:")
    print(f"  • Sin Cobertura:      {comp.no_hedge_vega:.4f}")
    print(f"  • Cobertura Acciones: {comp.stock_hedged_vega:.4f} (SIN CAMBIO - acciones NO tienen vega)")
    print(f"  • Cobertura Opción:   {comp.option_hedged_vega:.4f} (MODIFICADO - opción tiene vega!)")

    vega_change = comp.option_hedged_vega - comp.no_hedge_vega
    vega_pct = (vega_change / comp.no_hedge_vega * 100) if comp.no_hedge_vega != 0 else 0
    print(f"  → Cobertura con opción CAMBIA vega en {vega_change:+.4f} ({vega_pct:+.1f}%)")
    print(f"  → Cobertura con acciones mantiene vega sin cambios!")

    print("\nTHETA (Θ) - Decaimiento Temporal:")
    print(f"  • Sin Cobertura:      {comp.no_hedge_theta:.4f} (por día)")
    print(f"  • Cobertura Acciones: {comp.stock_hedged_theta:.4f} (SIN CAMBIO - acciones NO tienen theta)")
    print(f"  • Cobertura Opción:   {comp.option_hedged_theta:.4f} (MODIFICADO - opción tiene theta!)")

    theta_change = comp.option_hedged_theta - comp.no_hedge_theta
    theta_pct = (theta_change / comp.no_hedge_theta * 100) if comp.no_hedge_theta != 0 else 0
    print(f"  → Cobertura con opción CAMBIA theta en {theta_change:+.4f} ({theta_pct:+.1f}%)")
    print(f"  → Cobertura con acciones mantiene theta sin cambios!")

    print(f"\n{'='*90}")
    print("CONCLUSIÓN")
    print(f"{'='*90}")
    print("""
┌─────────────────────────────────────────────────────────────────────────────┐
│  COBERTURA CON ACCIONES:                                                    │
│    ✓ Neutraliza Delta (riesgo direccional)                                 │
│    ✓ Preserva exposición a Gamma, Vega, Theta                              │
│    → Juego puro de volatilidad                                              │
│                                                                              │
│  COBERTURA CON OPCIÓN:                                                      │
│    ✓ Neutraliza Delta (riesgo direccional)                                 │
│    ✗ TAMBIÉN modifica exposición a Gamma, Vega, Theta                      │
│    → Cambia el perfil de riesgo más allá de solo la dirección!              │
│                                                                              │
│  CONCLUSIÓN CLAVE:                                                          │
│    Las coberturas con opciones afectan TODAS las griegas, no solo Delta.    │
│    Esto es porque las opciones mismas tienen Gamma, Vega y Theta.           │
│    Las coberturas con acciones solo afectan Delta (acciones no tienen       │
│    griegas de orden superior).                                              │
└─────────────────────────────────────────────────────────────────────────────┘
    """)


def run_delta_neutralization_comparison(
    target_dte_min: int = 30,
    target_dte_max: int = 45,
    risk_free_rate: float = 0.045,
    dividend_yield: float = 0.013,
    symbol: str = "SPY",
    hedge_strike_offset: float = 0.05
) -> Optional[DeltaHedgingComparison]:
    """
    Ejecuta comparación de cobertura delta con acciones vs opción.

    Demuestra punto 5 del ejercicio:
    "Ver cómo se puede neutralizar Delta con otra opción y qué implica
     para Gamma, Vega y Theta."

    Args:
        target_dte_min: Días mínimos hasta vencimiento (por defecto: 30)
        target_dte_max: Días máximos hasta vencimiento (por defecto: 45)
        risk_free_rate: Tasa libre de riesgo anual (por defecto: 4.5%)
        dividend_yield: Rendimiento de dividendos anual (por defecto: 1.3%)
        symbol: Símbolo del subyacente (por defecto: SPY)
        hedge_strike_offset: Offset de strike para opción de cobertura (por defecto: 5% OTM)

    Returns:
        DeltaHedgingComparison con análisis completo

    Example:
        >>> comparison = run_delta_neutralization_comparison()
        >>> print(f"Gamma con cobertura acciones: {comparison.stock_hedged_gamma:.4f}")
        >>> print(f"Gamma con cobertura opción: {comparison.option_hedged_gamma:.4f}")
    """
    print("""
╔══════════════════════════════════════════════════════════════════════════════╗
║                   NEUTRALIZACIÓN DELTA: ACCIONES vs OPCIÓN                   ║
║                                                                              ║
║  Punto 5: Ver cómo se puede neutralizar Delta con otra opción               ║
║           y qué implica para Gamma, Vega y Theta                            ║
║                                                                              ║
║  Este análisis compara TRES enfoques:                                       ║
║    1. Sin cobertura (straddle vanilla - delta expuesto)                     ║
║    2. Cobertura con ACCIONES (delta neutral, gamma/vega/theta sin cambios)  ║
║    3. Cobertura con OPCIÓN (delta neutral, pero gamma/vega/theta MODIFICADO)║
╚══════════════════════════════════════════════════════════════════════════════╝
    """)

    return compare_delta_hedging_methods(
        target_dte_min=target_dte_min,
        target_dte_max=target_dte_max,
        risk_free_rate=risk_free_rate,
        dividend_yield=dividend_yield,
        symbol=symbol,
        hedge_strike_offset=hedge_strike_offset
    )

