"""
Comparación de Griegas: IBKR vs Manual (BS) vs QuantLib

Este script compara las Griegas de tres fuentes:
1. IBKR (modelGreeks del broker) - puede no estar disponible con suscripción gratuita
2. Manual (fórmulas Black-Scholes Europeas)
3. QuantLib (opción Americana - Bjerksund-Stensland)
"""

from broker import Broker, OptionData
from greeks import ManualGreeksCalculator, QuantLibGreeksCalculator, GreeksResult
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from typing import List, Tuple, Optional

# Parámetros por defecto
RISK_FREE_RATE = 0.035  # ~3.5% (tasa libre de riesgo aproximada)
DIVIDEND_YIELD = 0.013  # ~1.3% yield de dividendos de SPY


def display_stock(stock: pd.DataFrame):
    """Muestra los precios históricos de las acciones."""
    plt.figure(figsize=(10, 6))
    plt.plot(stock.index, stock['close'], label='Precio de cierre')
    plt.title('Precio de cierre histórico')
    plt.xlabel('Fecha')
    plt.ylabel('Precio')
    plt.legend()
    plt.show()


def run_stock_analysis():
    """Ejecuta el análisis histórico de la acción."""
    with Broker() as broker:
        stock = broker.get_stock(duration="10 Y")
        display_stock(stock)


def calculate_greeks_comparison(
    options: List[OptionData],
    spot: float,
    r: float,
    q: float,
    T: float,
    expiry_str: str
) -> pd.DataFrame:
    """
    Calcula las griegas usando los tres métodos.
    
    Sources:
    1. IBKR - desde modelGreeks del broker (puede ser NaN con suscripción gratuita)
    2. Manual - fórmulas Black-Scholes Europeas
    3. QuantLib - opción Americana (Bjerksund-Stensland)
    
    Args:
        options: Lista de OptionData desde el broker
        spot: Precio spot actual
        r: Tasa libre de riesgo
        q: Yield de dividendos
        T: Tiempo hasta el vencimiento (años)
        expiry_str: Fecha de vencimiento en formato 'YYYYMMDD'
        
    Returns:
        DataFrame con la comparación de todas las griegas
    """
    manual_calc = ManualGreeksCalculator()
    ql_calc = QuantLibGreeksCalculator()
    
    results = []
    
    for opt in options:
        if opt.price <= 0 or not np.isfinite(opt.price):
            print(f"  Skipping {opt.right}{opt.strike:.0f}: no valid price")
            continue
        
        right = opt.right
        K = opt.strike
        price = opt.price
        
        # 1. IBKR Greeks (from broker's modelGreeks)
        # Nota: Rho nunca es proporcionado por IBKR
        
        # 2. Manual (Black-Scholes European) calculation
        manual_result = manual_calc.calculate_greeks(price, spot, K, T, r, q, right)
        
        # 3. QuantLib (American option) calculation
        ql_result = ql_calc.calculate_greeks_with_expiry(price, spot, K, expiry_str, r, q, right)
        
        results.append({
            "Strike": K,
            "Right": right,
            "Price": price,  # Precio de mercado desde el broker
            # Griegas IBKR (desde el broker)
            "IV_IBKR": opt.iv,
            "Delta_IBKR": opt.delta,
            "Gamma_IBKR": opt.gamma,
            "Vega_IBKR": opt.vega,
            "Theta_IBKR": opt.theta,
            "Rho_IBKR": opt.rho,  # Siempre NaN desde IBKR
            # Griegas Manual (Black-Scholes Europeas) + Precio Teórico
            "IV_Manual": manual_result.iv,
            "Delta_Manual": manual_result.delta,
            "Gamma_Manual": manual_result.gamma,
            "Vega_Manual": manual_result.vega,
            "Theta_Manual": manual_result.theta,
            "Rho_Manual": manual_result.rho,
            "TheoPrice_Manual": manual_result.theoretical_price,
            # Griegas QuantLib (opción Americana) + Precio Teórico
            "IV_QL": ql_result.iv,
            "Delta_QL": ql_result.delta,
            "Gamma_QL": ql_result.gamma,
            "Vega_QL": ql_result.vega,
            "Theta_QL": ql_result.theta,
            "Rho_QL": ql_result.rho,
            "TheoPrice_QL": ql_result.theoretical_price,
        })
    
    return pd.DataFrame(results)


def plot_greeks_comparison(df: pd.DataFrame, spot: float, expiry: str):
    """
    Crea gráficos de comparación para todas las griegas en las tres fuentes.
    
    Args:
        df: DataFrame con datos de comparación de griegas
        spot: Precio spot actual
        expiry: Fecha de vencimiento en formato 'YYYYMMDD'
    """
    # Separar por tipo de opción
    df_calls = df[df["Right"] == "C"].sort_values("Strike")
    df_puts = df[df["Right"] == "P"].sort_values("Strike")
    
    # Definir las griegas a plotear
    greeks = ["IV", "Delta", "Gamma", "Vega", "Theta", "Rho"]
    
    # Colores
    colors = {
        "IBKR": "#FF6B6B",    # Rojo - Broker
        "Manual": "#4ECDC4",  # Teal - Black-Scholes Europeas
        "QL": "#45B7D1"       # Azul - QuantLib Americana
    }
    
    fig, axes = plt.subplots(3, 2, figsize=(14, 12))
    fig.suptitle(
        f"Comparación de Griegas: IBKR vs Manual (BS) vs QuantLib\n"
        f"SPY Options - Expiry: {expiry} | Spot: ${spot:.2f}",
        fontsize=14, fontweight='bold'
    )
    
    for idx, greek in enumerate(greeks):
        ax = axes[idx // 2, idx % 2]
        
        # Plotear para calls (líneas sólidas)
        for method, color in colors.items():
            col_name = f"{greek}_{method}"
            if col_name in df_calls.columns and not df_calls.empty:
                data = df_calls[col_name].values
                strikes = df_calls["Strike"].values
                valid_mask = np.isfinite(data)
                if valid_mask.any():
                    marker = 'o' if method == "IBKR" else ('s' if method == "Manual" else '^')
                    linestyle = '--' if method == "IBKR" else '-'
                    ax.plot(
                        strikes[valid_mask], data[valid_mask],
                        label=f"Call {method}", color=color,
                        linestyle=linestyle, marker=marker, markersize=5, alpha=0.8, linewidth=2
                    )
        
        # Plotear para puts (líneas punteadas)
        for method, color in colors.items():
            col_name = f"{greek}_{method}"
            if col_name in df_puts.columns and not df_puts.empty:
                data = df_puts[col_name].values
                strikes = df_puts["Strike"].values
                valid_mask = np.isfinite(data)
                if valid_mask.any():
                    ax.plot(
                        strikes[valid_mask], data[valid_mask],
                        label=f"Put {method}", color=color,
                        linestyle=':', marker='x', markersize=5, alpha=0.6, linewidth=1.5
                    )
        
        # Añadir línea vertical en el spot
        ax.axvline(x=spot, color='gray', linestyle='--', alpha=0.5, linewidth=2, label='Spot')
        
        ax.set_xlabel("Strike", fontsize=10)
        ax.set_ylabel(greek, fontsize=10)
        ax.set_title(greek, fontsize=12, fontweight='bold')
        ax.legend(loc='best', fontsize=7)
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()


def plot_greeks_differences(df: pd.DataFrame, spot: float, expiry: str):
    """
    Plotea las diferencias entre los métodos de cálculo.
    """
    df_calls = df[df["Right"] == "C"].sort_values("Strike").copy()
    
    if df_calls.empty:
        print("No hay datos de opciones de calls para plotear diferencias")
        return
    
    greeks = ["IV", "Delta", "Gamma", "Vega", "Theta", "Rho"]
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    fig.suptitle(
        f"Diferencias de Griegas (Calls): Comparando Métodos de Cálculo\n"
        f"Opciones SPY - Vencimiento: {expiry} | Spot: ${spot:.2f}",
        fontsize=14, fontweight='bold'
    )
    
    for idx, greek in enumerate(greeks):
        ax = axes[idx // 3, idx % 3]
        strikes = df_calls["Strike"].values
        
        ibkr_col = f"{greek}_IBKR"
        manual_col = f"{greek}_Manual"
        ql_col = f"{greek}_QL"
        
        width = 0.25
        x = np.arange(len(strikes))
        
        # QL - Manual (siempre disponible)
        if manual_col in df_calls.columns and ql_col in df_calls.columns:
            diff_ql_manual = df_calls[ql_col] - df_calls[manual_col]
            valid = np.isfinite(diff_ql_manual)
            if valid.any():
                ax.bar(x[valid], diff_ql_manual[valid], width, 
                       label='QL - Manual', color='#96CEB4', alpha=0.8)
        
        # Manual - IBKR (si IBKR está disponible)
        if ibkr_col in df_calls.columns and manual_col in df_calls.columns:
            diff_manual_ibkr = df_calls[manual_col] - df_calls[ibkr_col]
            valid = np.isfinite(diff_manual_ibkr)
            if valid.any():
                ax.bar(x[valid] - width, diff_manual_ibkr[valid], width,
                       label='Manual - IBKR', color='#4ECDC4', alpha=0.8)
        
        # QL - IBKR (si IBKR está disponible)
        if ibkr_col in df_calls.columns and ql_col in df_calls.columns:
            diff_ql_ibkr = df_calls[ql_col] - df_calls[ibkr_col]
            valid = np.isfinite(diff_ql_ibkr)
            if valid.any():
                ax.bar(x[valid] + width, diff_ql_ibkr[valid], width,
                       label='QL - IBKR', color='#45B7D1', alpha=0.8)
        
        ax.axhline(y=0, color='black', linestyle='-', linewidth=1)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{s:.0f}" for s in strikes], fontsize=8)
        ax.set_xlabel("Strike", fontsize=10)
        ax.set_ylabel(f"Δ{greek}", fontsize=10)
        ax.set_title(f"{greek} Differences", fontsize=11, fontweight='bold')
        ax.legend(loc='best', fontsize=7)
        ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.show()


def print_comparison_table(df: pd.DataFrame, has_ibkr_greeks: bool):
    """
    Imprime la tabla de comparación formateada.
    Includes theoretical price comparison.
    """
    print("\n" + "=" * 110)
    print("COMPARACIÓN DE GREEKS Y PRECIO TEÓRICO: IBKR vs Manual (BS) vs QuantLib")
    print("=" * 110)
    
    if not has_ibkr_greeks:
        print("\n⚠️  Griegas IBKR NO disponibles (requiere suscripción paga)")
        print("    Comparando Manual (Black-Scholes Europeas) vs QuantLib (Americanas) solo\n")
    else:
        print("\n✓ Griegas IBKR disponibles desde el broker\n")
    
    for right in ["C", "P"]:
        opt_type = "CALLS" if right == "C" else "PUTS"
        df_filtered = df[df["Right"] == right].sort_values("Strike")
        
        if df_filtered.empty:
            continue
        
        print(f"\n{'='*100}")
        print(f" {opt_type}")
        print(f"{'='*100}")
        
        for _, row in df_filtered.iterrows():
            mkt_price = row['Price']
            theo_manual = row.get('TheoPrice_Manual', float('nan'))
            theo_ql = row.get('TheoPrice_QL', float('nan'))
            
            # Price comparison section
            print(f"\n Strike: {row['Strike']:.0f}")
            print("-" * 100)
            print(f" COMPARACIÓN DE PRECIOS:")
            print(f"   Precio de Mercado:     ${mkt_price:.2f}")
            if np.isfinite(theo_manual):
                diff_manual = theo_manual - mkt_price
                print(f"   Teórico (Manual BS): ${theo_manual:.2f}  (dif: {diff_manual:+.2f})")
            if np.isfinite(theo_ql):
                diff_ql = theo_ql - mkt_price
                print(f"   Teórico (QuantLib):  ${theo_ql:.2f}  (dif: {diff_ql:+.2f})")
            
            print()
            
            # Greeks header
            print(f"{'Fuente':<12} | {'IV':>8} | {'Delta':>7} | {'Gamma':>7} | {'Vega':>7} | {'Theta':>7} | {'Rho':>7}")
            print("-" * 80)
            
            # Format functions
            def fmt_iv(x): return f"{x:.2%}" if np.isfinite(x) else "N/A"
            def fmt_greek(x): return f"{x:.4f}" if np.isfinite(x) else "N/A"
            
            # IBKR row (if available)
            if has_ibkr_greeks:
                ibkr_iv = row["IV_IBKR"]
                ibkr_delta = row["Delta_IBKR"]
                ibkr_gamma = row["Gamma_IBKR"]
                ibkr_vega = row["Vega_IBKR"]
                ibkr_theta = row["Theta_IBKR"]
                
                # Teacher's note: IBKR doesn't provide Rho
                rho_str = "N/A"
                
                print(f"{'IBKR':<12} | {fmt_iv(ibkr_iv):>8} | {fmt_greek(ibkr_delta):>7} | "
                      f"{fmt_greek(ibkr_gamma):>7} | {fmt_greek(ibkr_vega):>7} | "
                      f"{fmt_greek(ibkr_theta):>7} | {rho_str:>7}")
            
            # Manual row
            print(f"{'Manual (BS)':<12} | {fmt_iv(row['IV_Manual']):>8} | {fmt_greek(row['Delta_Manual']):>7} | "
                  f"{fmt_greek(row['Gamma_Manual']):>7} | {fmt_greek(row['Vega_Manual']):>7} | "
                  f"{fmt_greek(row['Theta_Manual']):>7} | {fmt_greek(row['Rho_Manual']):>7}")
            
            # QuantLib row
            print(f"{'QuantLib':<12} | {fmt_iv(row['IV_QL']):>8} | {fmt_greek(row['Delta_QL']):>7} | "
                  f"{fmt_greek(row['Gamma_QL']):>7} | {fmt_greek(row['Vega_QL']):>7} | "
                  f"{fmt_greek(row['Theta_QL']):>7} | {fmt_greek(row['Rho_QL']):>7}")


def run_greeks_comparison(
    target_dte: int = 30,
    num_strikes: int = 5,
    r: float = RISK_FREE_RATE,
    q: float = DIVIDEND_YIELD
) -> Optional[pd.DataFrame]:
    """
    Ejecuta la comparación completa de griegas: IBKR vs Manual (BS) vs QuantLib.
    
    Args:
        target_dte: Días objetivo hasta el vencimiento
        num_strikes: Número de strikes alrededor del ATM
        r: Tasa libre de riesgo
        q: Yield de dividendos
        
    Returns:
        DataFrame con los resultados de la comparación
    """
    print("=" * 70)
    print("COMPARACIÓN DE GREEKS: IBKR vs Manual (BS) vs QuantLib")
    print("=" * 70)
    print("\nManual: Fórmulas Black-Scholes Europeas")
    print("QuantLib: Opción Americana (Bjerksund-Stensland)")
    
    with Broker() as broker:
        print(f"\nConectado a Interactive Brokers")
        print(f"Parámetros: r={r:.2%}, q={q:.2%}, dte_objetivo={target_dte}, num_strikes={num_strikes}")

        # Obtener opciones con greeks del broker
        print("\nObteniendo datos de opciones del broker...")
        spot, options = broker.get_options_with_greeks(
            target_dte=target_dte,
            num_strikes=num_strikes
        )
        
        if not options:
            print("¡No se recibieron datos de opciones del broker!")
            return None
        
        expiry = options[0].expiry
        T = broker.calculate_time_to_expiry(expiry)
        
        # Verificar si se obtuvieron griegas del broker
        has_ibkr_greeks = any(
            np.isfinite(opt.iv) and opt.iv > 0 
            for opt in options
        )
        
        print(f"\n{'='*50}")
        print(f"Precio Spot: ${spot:.2f}")
        print(f"Vencimiento: {expiry}")
        print(f"Tiempo hasta el vencimiento: {T:.4f} años ({T*365:.0f} días)")
        print(f"Opciones obtenidas: {len(options)}")
        print(f"Griegas IBKR disponibles: {'YES' if has_ibkr_greeks else 'NO'}")
        print(f"{'='*50}")
        
        # Mostrar datos de opciones crudos del broker
        print("\nDatos de opciones del broker:")
        print("-" * 60)
        for opt in options:
            price_str = f"${opt.price:.2f}" if opt.price > 0 else "NO PRICE"
            iv_str = f"IV={opt.iv:.2%}" if np.isfinite(opt.iv) else "IV=N/A"
            print(f"  {opt.right}{opt.strike:.0f}: {price_str}, {iv_str}")
        
        # Calcular rendimiento de dividendos implícito desde ATM call/put pair usando Put-Call Parity
        atm_strike = min(set(o.strike for o in options), key=lambda k: abs(k - spot))
        atm_call = next((o for o in options if o.right == "C" and o.strike == atm_strike and o.price > 0), None)
        atm_put = next((o for o in options if o.right == "P" and o.strike == atm_strike and o.price > 0), None)
        
        q_to_use = q
        if atm_call and atm_put:
            implied_q = broker.calculate_implied_q(
                S=spot, K=atm_strike, T=T, r=r,
                priceC=atm_call.price, priceP=atm_put.price
            )

            if -0.05 < implied_q < 0.20 and np.isfinite(implied_q):
                print(f"\n  [Rendimiento de dividendos implícito] ATM K={atm_strike}, Call={atm_call.price:.2f}, Put={atm_put.price:.2f} → q={implied_q:.2%}")
                q_to_use = implied_q
            else:
                print(f"\n  [Warning] Rendimiento de dividendos implícito={implied_q:.2%} fuera de rango, usando default q={q:.2%}")
        else:
            print(f"\n  [Warning] No se encontró par ATM, usando default q={q:.2%}")
        
        # Calculate comparison with implied q
        print("\nCalculando griegas con todos los métodos...")
        df_comparison = calculate_greeks_comparison(
            options, spot, r, q_to_use, T, expiry
        )
        
        if df_comparison.empty:
            print("\nNo hay opciones válidas con precios para comparar!")
            return None
        
        # Imprimir tabla
        print_comparison_table(df_comparison, has_ibkr_greeks)
        
        # Plot comparisons
        print("\nGenerando gráficos de comparación de griegas...")
        plot_greeks_comparison(df_comparison, spot, expiry)
        plot_greeks_differences(df_comparison, spot, expiry)
        
        return df_comparison


def run_long_straddle_strategy(
    target_dte_min: int = 30,
    target_dte_max: int = 45,
    risk_free_rate: float = 0.045,
    dividend_yield: float = 0.013,
    symbol: str = "SPY",
    show_plot: bool = True
):
    """
    Ejecuta la estrategia Long Straddle (VANILLA - sin cobertura).

    Un Long Straddle involucra:
    - Comprar una Call en el strike ATM
    - Comprar una Put en el strike ATM (misma expiración)

    Genera ganancias cuando el subyacente se mueve significativamente en cualquier dirección.
    Pérdida limitada a la prima total pagada.

    Args:
        target_dte_min: Días mínimos hasta expiración (por defecto: 30)
        target_dte_max: Días máximos hasta expiración (por defecto: 45)
        risk_free_rate: Tasa libre de riesgo anual (por defecto: 4.5%)
        dividend_yield: Rendimiento de dividendos anual para SPY (por defecto: 1.3%)
        symbol: Símbolo del subyacente (por defecto: SPY)
        show_plot: Si mostrar el diagrama de payoff

    Returns:
        StraddlePosition si es exitoso, None en caso contrario
        
    """
    from strategies import run_long_straddle

    return run_long_straddle(
        target_dte_min=target_dte_min,
        target_dte_max=target_dte_max,
        risk_free_rate=risk_free_rate,
        dividend_yield=dividend_yield,
        symbol=symbol,
        show_plot=show_plot
    )


def run_delta_hedged_straddle_strategy(
    target_dte_min: int = 30,
    target_dte_max: int = 45,
    risk_free_rate: float = 0.045,
    dividend_yield: float = 0.013,
    symbol: str = "SPY",
    delta_threshold: float = 0.05,
    show_plot: bool = False
):
    """
    Ejecuta la estrategia Long Straddle con Cobertura Delta.

    Un Long Straddle con Cobertura Delta involucra:
    - Comprar una Call en el strike ATM
    - Comprar una Put en el strike ATM (misma expiración)
    - Cubrir delta vendiendo/comprando acciones del subyacente
    - Rebalancear cuando delta excede el umbral

    Genera ganancias de la volatilidad (gamma) mientras neutraliza el riesgo direccional.

    Args:
        target_dte_min: Días mínimos hasta expiración (por defecto: 30)
        target_dte_max: Días máximos hasta expiración (por defecto: 45)
        risk_free_rate: Tasa libre de riesgo anual (por defecto: 4.5%)
        dividend_yield: Rendimiento de dividendos anual para SPY (por defecto: 1.3%)
        symbol: Símbolo del subyacente (por defecto: SPY)
        delta_threshold: Rebalancear cuando |delta| excede esto (por defecto: 0.05)
        show_plot: Si mostrar el diagrama de payoff (no aplicable)

    Returns:
        DeltaHedgedStraddlePosition si es exitoso, None en caso contrario

    """
    from strategies import run_delta_hedged_straddle

    return run_delta_hedged_straddle(
        target_dte_min=target_dte_min,
        target_dte_max=target_dte_max,
        risk_free_rate=risk_free_rate,
        dividend_yield=dividend_yield,
        symbol=symbol,
        delta_threshold=delta_threshold,
        show_plot=show_plot
    )


def run_straddle_backtest(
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
):
    """
    Ejecutar un backtest de la estrategia Long Straddle (VANILLA - sin cobertura).

    Dado que no podemos obtener cadenas de opciones históricas de IBKR para opciones vencidas,
    esto utiliza precios teóricos de opciones americanas calculados a partir de datos históricos del spot.

    Estrategia:
    - Entrar Long Straddle ATM cada `entry_frequency_days` días
    - Salir cuando DTE alcance `exit_dte` o al vencimiento
    - Calcular P&L usando precios teóricos de opciones

    Args:
        lookback_years: Número de años para el backtest (por defecto: 4)
        target_dte: Días hasta el vencimiento en la entrada (por defecto: 37)
        exit_dte: Días hasta el vencimiento en la salida (por defecto: 7)
        entry_frequency_days: Días entre entradas (por defecto: 30, mensual)
        risk_free_rate: Tasa libre de riesgo anual (por defecto: 4.5%)
        dividend_yield: Rendimiento de dividendos anual (por defecto: 1.3%)
        initial_capital: Capital inicial (por defecto: $100,000)
        symbol: Símbolo del subyacente (por defecto: SPY)
        vol_floor: Volatilidad mínima (por defecto: 10%)
        vol_cap: Volatilidad máxima para prevenir precios extremos (por defecto: 60%)
        use_entry_vol_for_exit: Usar IV de entrada para precios de salida (por defecto: False)
        show_plot: Si mostrar gráficos (por defecto: True)

    Returns:
        BacktestResults con todos los trades y métricas de rendimiento

    """
    from backtest import run_backtest_from_broker

    return run_backtest_from_broker(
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
        show_plot=show_plot
    )


def run_delta_hedged_backtest(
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
):
    """
    Ejecutar un backtest de la estrategia Long Straddle con cobertura Delta.

    Similar al backtest vanilla pero con cobertura delta y rebalanceo.

    Estrategia:
    - Entrar ATM Long Straddle cada `entry_frequency_days` días
    - Establecer cobertura inicial para neutralizar delta
    - Rebalancear cuando delta exceda el umbral
    - Rastrear P&L de cobertura y costos de transacción por separado
    - Salir cuando DTE alcance `exit_dte` o al vencimiento

    Args:
        lookback_years: Número de años para backtest (por defecto: 4)
        target_dte: Días hasta vencimiento en entrada (por defecto: 37)
        exit_dte: Días hasta vencimiento en salida (por defecto: 7)
        entry_frequency_days: Días entre entradas (por defecto: 30, mensual)
        risk_free_rate: Tasa libre de riesgo anual (por defecto: 4.5%)
        dividend_yield: Rendimiento de dividendos anual (por defecto: 1.3%)
        initial_capital: Capital inicial (por defecto: $100,000)
        symbol: Símbolo del subyacente (por defecto: SPY)
        vol_floor: Volatilidad mínima (por defecto: 10%)
        vol_cap: Volatilidad máxima (por defecto: 60%)
        delta_threshold: Rebalancear cuando |delta| exceda esto (por defecto: 0.05)
        transaction_cost_bps: Costo de transacción en puntos básicos (por defecto: 5 bps)
        rebalance_frequency: Frecuencia de rebalanceo 'daily' o 'continuous' (por defecto: 'daily')
        use_entry_vol_for_exit: Usar IV de entrada para precios de salida (por defecto: False)
        show_plot: Si mostrar gráficos (por defecto: True)

    Returns:
        DeltaHedgedBacktestResults con todos los trades y métricas de rendimiento

    """
    from backtest import run_delta_hedged_backtest_from_broker

    return run_delta_hedged_backtest_from_broker(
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
        delta_threshold=delta_threshold,
        transaction_cost_bps=transaction_cost_bps,
        rebalance_frequency=rebalance_frequency,
        use_entry_vol_for_exit=use_entry_vol_for_exit,
        show_plot=show_plot
    )


def run_legging_risk_analysis(
    symbol: str = "SPY",
    target_dte: int = 30,
    risk_free_rate: float = 0.045,
    dividend_yield: float = 0.013
):
    """
    Analizar el riesgo de legging al ejecutar un straddle como piernas separadas vs combo.
    
    El riesgo de legging ocurre cuando:
    - Se ejecutan la call y put como órdenes separadas
    - El precio del subyacente se mueve entre ejecuciones
    - Esto cambia el costo de la segunda pierna
    
    Args:
        symbol: Símbolo del subyacente (por defecto: SPY)
        target_dte: Días objetivo hasta vencimiento (por defecto: 30)
        risk_free_rate: Tasa libre de riesgo anual (por defecto: 4.5%)
        dividend_yield: Rendimiento de dividendos anual (por defecto: 1.3%)
        
    Returns:
        LeggingRiskAnalysis con métricas detalladas
    
    """
    from broker import Broker
    
    with Broker() as broker:
        broker.run_legging_risk_comparison(
            symbol=symbol,
            target_dte=target_dte,
            r=risk_free_rate,
            q=dividend_yield
        )
        
        return broker.analyze_legging_risk(
            symbol=symbol,
            target_dte=target_dte,
            r=risk_free_rate,
            q=dividend_yield
        )


def run_straddle_order_combo(
    symbol: str = "SPY",
    target_dte: int = 30,
    quantity: int = 1,
    use_market_order: bool = False
):
    """
    Ejecutar un straddle como orden COMBO (orden atómica única).
    
    Este es el método RECOMENDADO para la ejecución de straddles porque:
    - Sin riesgo de legging
    - Ejecución atómica (todo o nada)
    - A menudo obtiene mejores fills
    
    USA PAPER TRADING - ¡Asegúrate de que TWS esté conectado a la cuenta de papel!
    
    Args:
        symbol: Símbolo del subyacente (por defecto: SPY)
        target_dte: Días objetivo hasta vencimiento (por defecto: 30)
        quantity: Número de straddles (por defecto: 1)
        use_market_order: Usar orden de mercado en lugar de límite (por defecto: False)
        
    Returns:
        StraddleOrderResult con detalles de ejecución
        
    """
    from broker import Broker
    
    with Broker() as broker:
        print("=" * 60)
        print("ORDEN STRADDLE: COMBO (Ejecución Atómica)")
        print("=" * 60)
        
        # Obtener precio spot y seleccionar strike/vencimiento
        spot = broker.get_spot_price(symbol)
        expirations, strikes, _, _ = broker.get_options_chain_params(symbol)
        expiry = broker.pick_expiry(expirations, target_dte)
        strike = min(strikes, key=lambda k: abs(k - spot))
        
        print(f"\nDetalles de la Orden:")
        print(f"  Símbolo: {symbol}")
        print(f"  Spot: ${spot:.2f}")
        print(f"  Strike (ATM): ${strike:.0f}")
        print(f"  Vencimiento: {expiry}")
        print(f"  Cantidad: {quantity}")
        print(f"  Tipo de Orden: {'MERCADO' if use_market_order else 'LÍMITE'}")
        
        print("\nColocando orden COMBO...")
        result = broker.place_combo_straddle_order(
            symbol=symbol,
            expiry=expiry,
            strike=strike,
            quantity=quantity,
            order_type="MKT" if use_market_order else "LMT"
        )
        
        print(f"\nResultado: {result}")
        return result


def run_straddle_order_legs(
    symbol: str = "SPY",
    target_dte: int = 30,
    quantity: int = 1,
    use_market_order: bool = False
):
    """
    Ejecuta un straddle como órdenes de PATAS SEPARADAS (call y put independientemente).
    
    ADVERTENCIA: ¡Esto tiene RIESGO DE LEGGING! El subyacente puede moverse entre ejecuciones.
    
    Usa esto solo cuando:
    - Las órdenes combo no estén soportadas
    - Quieras controlar los precios de las patas individuales
    - Aceptes el riesgo de legging
    
    USA PAPER TRADING - ¡Asegúrate de que TWS esté conectado a la cuenta de papel!
    
    Args:
        symbol: Símbolo del subyacente (por defecto: SPY)
        target_dte: Días objetivo hasta vencimiento (por defecto: 30)
        quantity: Número de contratos por pata (por defecto: 1)
        use_market_order: Usar orden de mercado en lugar de límite (por defecto: False)
        
    Returns:
        StraddleOrderResult con detalles de ejecución y slippage de legging
        
    """
    from broker import Broker
    
    with Broker() as broker:
        print("=" * 60)
        print("ORDEN STRADDLE: PATAS SEPARADAS (¡Riesgo de Legging!)")
        print("=" * 60)
        
        # Obtener spot y seleccionar strike/vencimiento
        spot = broker.get_spot_price(symbol)
        expirations, strikes, _, _ = broker.get_options_chain_params(symbol)
        expiry = broker.pick_expiry(expirations, target_dte)
        strike = min(strikes, key=lambda k: abs(k - spot))
        
        print(f"\nDetalles de la Orden:")
        print(f"  Símbolo: {symbol}")
        print(f"  Spot: ${spot:.2f}")
        print(f"  Strike (ATM): ${strike:.0f}")
        print(f"  Vencimiento: {expiry}")
        print(f"  Cantidad por pata: {quantity}")
        print(f"  Tipo de Orden: {'MERCADO' if use_market_order else 'LÍMITE'}")
        
        print("\n⚠️  ADVERTENCIA: Colocando órdenes como PATAS SEPARADAS")
        print("    Esto tiene RIESGO DE LEGGING - ¡el precio puede cambiar entre ejecuciones!")
        
        print("\nColocando orden CALL primero...")
        result = broker.place_leg_straddle_orders(
            symbol=symbol,
            expiry=expiry,
            strike=strike,
            quantity=quantity,
            order_type="MKT" if use_market_order else "LMT"
        )
        
        print(f"\nResultado: {result}")
        
        if result.success:
            print(f"\n  Call filled: ${result.call_result.filled_price:.2f}")
            print(f"  Put filled:  ${result.put_result.filled_price:.2f}")
            print(f"  Legging Slippage: ${result.legging_slippage:.2f}/contract")
        
        return result


def compare_combo_vs_legs_execution(
    symbol: str = "SPY",
    target_dte: int = 30
):
    """
    Compara el costo teórico de ejecutar un straddle como:
    1. ORDEN COMBO (ejecución atómica, sin riesgo de legging)
    2. ORDEN PATAS SEPARADAS (separadas, con riesgo de legging)

    Esto NO coloca órdenes reales, solo analiza los datos del mercado.

    Args:
        symbol: Símbolo del subyacente (por defecto: SPY)
        target_dte: Días objetivo hasta vencimiento (por defecto: 30)

    Returns:
        LeggingRiskAnalysis con comparación
    """
    from broker import Broker

    print("=" * 80)
    print("COMPARACIÓN DE EJECUCIÓN: COMBO vs PATAS SEPARADAS")
    print("=" * 80)

    with Broker() as broker:
        analysis = broker.analyze_legging_risk(
            symbol=symbol,
            target_dte=target_dte
        )

        print(f"\n{'='*60}")
        print("COMPARACIÓN DE MÉTODOS DE EJECUCIÓN")
        print(f"{'='*60}")

        straddle_price = analysis.call_price + analysis.put_price

        print(f"\nStraddle en {analysis.symbol} K={analysis.strike:.0f} Exp={analysis.expiry}")
        print(f"  Precio: ${straddle_price:.2f}/acción (${straddle_price*100:.2f}/contrato)")
        print(f"  IV Promedio: {analysis.avg_iv:.1%}")
        print(f"  Delta del Straddle: {analysis.straddle_delta:.4f}")

        print(f"\n1. ORDEN COMBO (Recomendada):")
        print(f"   Ejecución esperada: ${straddle_price:.2f}/acción")
        print(f"   Riesgo de Legging: $0.00 (ejecución atómica)")
        print(f"   Costo total: ${straddle_price*100:.2f}/contrato")

        print(f"\n2. PATAS SEPARADAS:")
        print(f"   Ejecución esperada: ${straddle_price:.2f}/acción")
        print(f"   Riesgo de Legging (mejor caso):    ${analysis.legging_risk_best:.2f}/contrato")
        print(f"   Riesgo de Legging (esperado):      ${analysis.legging_risk_expected:.2f}/contrato")
        print(f"   Riesgo de Legging (peor caso):     ${analysis.legging_risk_worst:.2f}/contrato")
        print(f"   Rango de costo: ${straddle_price*100:.2f} - ${straddle_price*100 + analysis.legging_risk_worst:.2f}/contrato")

        print(f"\n   AHORRO Potencial con COMBO: hasta ${analysis.legging_risk_worst:.2f}/contrato")

        print(f"\n{'='*60}")
        print(f"RECOMENDACIÓN: {analysis.recommended_method}")
        print(f"{'='*60}")
        print(f"\n{analysis.risk_summary}")

        return analysis


def run_delta_neutralization_study(
    symbol: str = "SPY",
    target_dte_min: int = 30,
    target_dte_max: int = 45,
    risk_free_rate: float = 0.035,
    dividend_yield: float = 0.013,
    hedge_strike_offset: float = 0.05
):
    """
    Estudia la neutralización de delta con cobertura de opciones vs acciones.

    Esto demuestra el punto 5 del ejercicio:
    "Ver cómo se puede neutralizar Delta con otra opción y qué implica
     para Gamma, Vega y Theta."

    Compara tres enfoques:
    1. Sin cobertura (straddle vanilla)
    2. Cobertura con acciones (delta neutral, gamma/vega/theta sin cambios)
    3. Cobertura con opción (delta neutral, pero gamma/vega/theta modificados)

    Args:
        symbol: Símbolo del subyacente (por defecto: SPY)
        target_dte_min: Días mínimos hasta el vencimiento (por defecto: 30)
        target_dte_max: Días máximos hasta el vencimiento (por defecto: 45)
        risk_free_rate: Tasa libre de riesgo anual (por defecto: 4.5%)
        dividend_yield: Rendimiento de dividendos anual (por defecto: 1.3%)
        hedge_strike_offset: Desplazamiento del strike para la opción de cobertura (por defecto: 5% OTM)

    Returns:
        DeltaHedgingComparison con análisis completo

    """
    from strategies import run_delta_neutralization_comparison

    return run_delta_neutralization_comparison(
        target_dte_min=target_dte_min,
        target_dte_max=target_dte_max,
        risk_free_rate=risk_free_rate,
        dividend_yield=dividend_yield,
        symbol=symbol,
        hedge_strike_offset=hedge_strike_offset
    )


def main():
    """Punto de entrada principal - ejecuta la comparación de griegas por defecto."""
    run_long_straddle_strategy()


if __name__ == "__main__":
    plt.style.use('seaborn-v0_8-whitegrid')
    
    # =========================================================================
    # Elige qué análisis ejecutar (descomenta el que quieras):
    # =========================================================================
    
    # 1. Comparación de griegas - Comparar BS Manual vs QuantLib vs IBKR
    # run_greeks_comparison()
    
    # 2. Análisis histórico de acciones
    # run_stock_analysis()
    
    # 3. Estrategia Long Straddle (en vivo) - Datos de mercado actuales
    # run_long_straddle_strategy(
    #     target_dte_min=30,       # Días mínimos hasta vencimiento
    #     target_dte_max=45,       # Días máximos hasta vencimiento
    #     risk_free_rate=0.045,    # Tasa anual ~4.5%
    #     dividend_yield=0.013,    # Rendimiento dividendos SPY ~1.3%
    #     symbol="SPY",            # Símbolo del subyacente
    #     show_plot=True           # Mostrar diagrama de payoff
    # )
    
    # 4. BACKTEST Long Straddle - Análisis histórico de P&L
    # run_straddle_backtest(
    #     lookback_years=5,              # Años para backtest
    #     target_dte=37,                 # DTE al entrar (medio del rango 30-45)
    #     exit_dte=7,                    # DTE al salir (1 semana antes del vencimiento)
    #     entry_frequency_days=30,       # Entrar mensualmente
    #     risk_free_rate=0.045,          # Tasa anual ~4.5%
    #     dividend_yield=0.013,          # Rendimiento dividendos SPY ~1.3%
    #     initial_capital=100_000,       # Capital inicial
    #     symbol="SPY",                  # Símbolo del subyacente
    #     vol_floor=0.10,                # Vol mínima 10% (evita precios irrealmente bajos)
    #     vol_cap=0.60,                  # Vol máxima 60% (evita picos extremos)
    #     use_entry_vol_for_exit=False,  # True = más estable, False = más realista
    #     show_plot=True                 # Mostrar gráficos de rendimiento
    # )

    # 5. BACKTEST Straddle con Cobertura Delta - Comparar con vanilla
    # run_delta_hedged_backtest(
    #     lookback_years=5,              # Años para backtest
    #     target_dte=37,                 # DTE al entrar
    #     exit_dte=7,                    # DTE al salir
    #     entry_frequency_days=30,       # Entrar mensualmente
    #     risk_free_rate=0.035,          # Tasa anual ~4.5%
    #     dividend_yield=0.013,          # Rendimiento dividendos SPY ~1.3%
    #     initial_capital=100_000,       # Capital inicial
    #     symbol="SPY",                  # Símbolo del subyacente
    #     vol_floor=0.10,                # Vol mínima 10%
    #     vol_cap=0.60,                  # Vol máxima 60%
    #     delta_threshold=0.05,          # Rebalancear cuando |delta| > 0.05
    #     transaction_cost_bps=5.0,      # Costo de transacción 5 bps
    #     rebalance_frequency='daily',   # Rebalancear diariamente
    #     use_entry_vol_for_exit=False,  # True = más estable, False = más realista
    #     show_plot=True                 # Mostrar gráficos de rendimiento
    # )
    
    # =========================================================================
    # 6. ANÁLISIS DE RIESGO DE LEGGING - Analizar combo vs ejecución por patas (POR DEFECTO)
    # =========================================================================
    # Esto analiza el riesgo de ejecutar un straddle como órdenes separadas
    # vs una sola orden combo. Útil para entender el riesgo de ejecución.

    # run_legging_risk_analysis(
    #     symbol="SPY",            # Símbolo del subyacente
    #     target_dte=30,           # Días objetivo hasta vencimiento
    #     risk_free_rate=0.035,    # Tasa anual ~4.5%
    #     dividend_yield=0.013     # Rendimiento dividendos SPY ~1.3%
    # )

    # =========================================================================
    # 7. COMPARACIÓN DE NEUTRALIZACIÓN DELTA: COBERTURA CON ACCIONES vs OPCIONES
    # =========================================================================
    # Demuestra el punto 5 del ejercicio:
    # "Ver cómo se puede neutralizar Delta con otra opción y qué implica
    #  para Gamma, Vega y Theta."
    #
    # Compara TRES enfoques:
    # 1. Sin cobertura (straddle vanilla - delta expuesto)
    # 2. Cobertura con ACCIONES (delta neutral, gamma/vega/theta sin cambios)
    # 3. Cobertura con OPCIÓN (delta neutral, pero gamma/vega/theta MODIFICADOS)
    #
    # INSIGHT CLAVE: Cuando cubres con una opción, neutralizas delta PERO
    # también cambias gamma, vega y theta porque las opciones tienen estas griegas.
    # Con cobertura de acciones, solo se afecta delta (las acciones no tienen griegas de orden superior).

    run_delta_neutralization_study(
        symbol="SPY",              # Símbolo del subyacente
        target_dte_min=30,         # Días mínimos hasta vencimiento
        target_dte_max=45,         # Días máximos hasta vencimiento
        risk_free_rate=RISK_FREE_RATE,      # Tasa anual ~3.5%
        dividend_yield=0.013,      # Rendimiento dividendos SPY ~1.3%
        hedge_strike_offset=0.05   # 5% OTM para opción de cobertura
    )

    # =========================================================================
    # 8. COLOCAR ÓRDENES (Paper Trading) - Descomenta para ejecutar
    # =========================================================================
    # ¡ADVERTENCIA: Estas colocarán órdenes REALES en tu cuenta de paper trading!
    # ¡Asegúrate de que TWS esté conectado a PAPER trading, no en vivo!

    # Opción A: Ejecutar como COMBO (recomendado - sin riesgo de legging)
    # run_straddle_order_combo(
    #     symbol="SPY",
    #     target_dte=30,
    #     quantity=1,
    #     use_market_order=False  # False = orden límite al mid
    # )

    # Opción B: Ejecutar como PATAS SEPARADAS (¡tiene riesgo de legging!)
    # run_straddle_order_legs(
    #     symbol="SPY",
    #     target_dte=30,
    #     quantity=1,
    #     use_market_order=False  # False = orden límite al mid
    # )

    # Opción C: Comparar métodos de ejecución (no se colocan órdenes)
    # compare_combo_vs_legs_execution(
    #     symbol="SPY",
    #     target_dte=30
    # )