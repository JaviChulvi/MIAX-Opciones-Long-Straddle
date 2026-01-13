# MIAX - Opciones Long Straddle

**Autor:** Javier Chulvi Bernad
**Proyecto:** Módulo 2: Introducción a los Sistemas Financieros - Taller Derivados

## Descripción

Sistema de análisis y trading de opciones sobre SPY que implementa la estrategia Long Straddle. El proyecto incluye cálculo de griegas, backtesting histórico y conexión con Interactive Brokers para ejecución de órdenes.

Una estrategia Long Straddle consiste en comprar simultáneamente un Call y un Put al mismo strike, beneficiándose de movimientos de alta volatilidad en el subyacente.

## Estructura del Proyecto - `/src`

### `broker.py`

Gestión de la conexión con Interactive Brokers (IBKR):

- Conexión y autenticación con IBKR
- Obtención de datos de mercado en tiempo real
- Recuperación de cadenas de opciones
- Ejecución de órdenes (combo y legs separadas)
- Análisis de riesgo de legging (slippage entre ejecución de patas)
- Integración con Yahoo Finance para datos históricos

### `greeks.py`

Cálculo de las griegas de opciones (Delta, Gamma, Vega, Theta, Rho):

- **ManualGreeksCalculator**: Implementación manual usando fórmulas de Black-Scholes para opciones europeas
- **QuantLibGreeksCalculator**: Cálculo usando QuantLib para opciones americanas (modelo Bjerksund-Stensland)
- Interfaz común para comparar ambos métodos

### `strategies.py`

Implementación de estrategias de opciones:

- **Long Straddle**: Compra de Call + Put al mismo strike ATM
- **Delta Hedged Straddle**: Straddle con cobertura delta usando acciones
- **Delta Neutralization Study**: Comparación de diferentes métodos de neutralización de delta
- Gestión de posiciones y parámetros configurables (DTE, roll triggers, etc.)

### `backtest.py`

Sistema de backtesting histórico:

- Simulación de estrategia Long Straddle sobre datos históricos
- Cálculo de volatilidad implícita histórica
- Pricing teórico de opciones americanas usando QuantLib
- Métricas de rendimiento (P&L, Sharpe ratio, drawdown)
- Visualización de resultados

### `main.py`

Punto de entrada principal del programa:

- **Comparación de griegas**: IBKR vs Manual vs QuantLib
- **Ejecución de estrategia Long Straddle** en tiempo real
- **Backtesting histórico** de la estrategia
- Análisis y visualización de resultados
