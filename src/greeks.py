"""
Módulo de Cálculo de Griegas
============================

Este módulo proporciona dos enfoques para calcular las griegas de opciones:
1. ManualGreeksCalculator - Cálculos manuales basados en Black-Scholes
2. QuantLibGreeksCalculator - Cálculos de la librería QuantLib (soporta opciones americanas)

Ambas clases implementan una interfaz común para facilitar la comparación.
"""

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional, Literal

import QuantLib as ql


OptionRight = Literal["C", "P"]


@dataclass
class GreeksResult:
    """
    Contenedor para los resultados de las griegas de opciones.
    
    Attributes:
        iv: Volatilidad implícita (anualizada)
        delta: Sensibilidad del precio a cambios en el precio del subyacente
        gamma: Sensibilidad del delta a cambios en el precio del subyacente
        vega: Sensibilidad del precio a cambios de 1% en la volatilidad
        theta: Decaimiento temporal por día
        rho: Sensibilidad del precio a cambios de 1% en la tasa libre de riesgo
        theoretical_price: Precio teórico calculado usando el modelo
        method: Método de cálculo usado ('manual' o 'quantlib')
    """
    iv: float = float("nan")
    delta: float = float("nan")
    gamma: float = float("nan")
    vega: float = float("nan")
    theta: float = float("nan")
    rho: float = float("nan")
    theoretical_price: float = float("nan")
    method: str = ""
    
    def to_dict(self) -> dict:
        """Convertir a diccionario."""
        return {
            "iv": self.iv,
            "delta": self.delta,
            "gamma": self.gamma,
            "vega": self.vega,
            "theta": self.theta,
            "rho": self.rho,
            "theoretical_price": self.theoretical_price,
            "method": self.method
        }
    
    def __repr__(self) -> str:
        return (
            f"GreeksResult(method={self.method!r}, iv={self.iv:.4f}, "
            f"delta={self.delta:.4f}, gamma={self.gamma:.6f}, "
            f"vega={self.vega:.4f}, theta={self.theta:.4f}, rho={self.rho:.4f}, "
            f"theo_price={self.theoretical_price:.4f})"
        )


class GreeksCalculator(ABC):
    """Clase abstracta base para calculadoras de griegas."""
    
    @abstractmethod
    def calculate_greeks(
        self,
        price: float,
        S: float,
        K: float,
        T: float,
        r: float,
        q: float,
        right: OptionRight
    ) -> GreeksResult:
        """
        Calcular las griegas de opciones.
        
        Args:
            price: Precio de mercado de la opción
            S: Precio spot del subyacente
            K: Precio de ejercicio
            T: Tiempo hasta el vencimiento (en años)
            r: Tasa libre de riesgo (anualizada)
            q: Yield de dividendos (anualizado)
            right: Tipo de opción - 'C' para Call, 'P' para Put
            
        Returns:
            GreeksResult conteniendo todas las griegas calculadas
        """
        pass
    
    @staticmethod
    def norm_cdf(x: float) -> float:
        """Función de distribución acumulada normal estándar."""
        return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))
    
    @staticmethod
    def norm_pdf(x: float) -> float:
        """Función de densidad de probabilidad normal estándar."""
        return (1.0 / math.sqrt(2.0 * math.pi)) * math.exp(-0.5 * x * x)


class ManualGreeksCalculator(GreeksCalculator):
    """
    Calculadora de griegas Black-Scholes manual.
    
    Calcula las griegas de opciones europeas usando fórmulas cerradas de Black-Scholes-Merton.
    
    """
    
    def __init__(self):
        self.method_name = "manual"
    
    def calculate_greeks(
        self,
        price: float,
        S: float,
        K: float,
        T: float,
        r: float,
        q: float,
        right: OptionRight
    ) -> GreeksResult:
        """
        Calcula las griegas de opciones europeas usando el modelo Black-Scholes-Merton.
        
        Args:
            price: Precio de mercado de la opción (usado para el cálculo de IV)
            S: Precio spot del subyacente
            K: Precio de ejercicio
            T: Tiempo hasta el vencimiento (en años)
            r: Tasa libre de riesgo (anualizada)
            q: Yield de dividendos (anualizado)
            right: Tipo de opción - 'C' para Call, 'P' para Put
            
        Returns:
            GreeksResult conteniendo todas las griegas calculadas
        """
        result = GreeksResult(method=self.method_name)
        
        # Validar las entradas
        if S <= 0 or K <= 0 or T <= 0:
            return result

        # Calcular volatilidad implícita desde el precio de mercado
        sigma = self._implied_vol_bisect(price, S, K, T, r, q, right)

        if not math.isfinite(sigma) or sigma <= 0:
            return result

        result.iv = sigma

        # Calcular Griegas con la volatilidad implícita
        greeks = self._bs_greeks(S, K, T, r, q, sigma, right)
        result.delta = greeks["delta"]
        result.gamma = greeks["gamma"]
        result.vega = greeks["vega"]
        result.theta = greeks["theta"]
        result.rho = greeks["rho"]

        # Calcular precio teórico usando fórmula BS con la vol implícita
        result.theoretical_price = self.bs_price(S, K, T, r, q, sigma, right)
        
        return result
    
    def calculate_greeks_with_vol(
        self,
        S: float,
        K: float,
        T: float,
        r: float,
        q: float,
        sigma: float,
        right: OptionRight
    ) -> GreeksResult:
        """
        Calcula las griegas usando una volatilidad dada (sin cálculo de IV).
        
        Args:
            S: Precio spot del subyacente
            K: Precio de ejercicio
            T: Tiempo hasta el vencimiento (en años)
            r: Tasa libre de riesgo (anualizada)
            q: Yield de dividendos (anualizado)
            sigma: Volatilidad (anualizada)
            right: Tipo de opción - 'C' para Call, 'P' para Put
            
        Returns:
            GreeksResult conteniendo todas las griegas calculadas
        """
        result = GreeksResult(method=self.method_name)
        
        if S <= 0 or K <= 0 or T <= 0 or sigma <= 0:
            return result
        
        result.iv = sigma
        greeks = self._bs_greeks(S, K, T, r, q, sigma, right)
        result.delta = greeks["delta"]
        result.gamma = greeks["gamma"]
        result.vega = greeks["vega"]
        result.theta = greeks["theta"]
        result.rho = greeks["rho"]
        
        # Calcular precio teórico
        result.theoretical_price = self.bs_price(S, K, T, r, q, sigma, right)
        
        return result
    
    def _bs_greeks(
        self,
        S: float,
        K: float,
        T: float,
        r: float,
        q: float,
        sigma: float,
        right: OptionRight
    ) -> dict:
        """
        Calcula todas las griegas de Black-Scholes.
        
        Theta: Decaimiento temporal por día (dividido por 365)
        Rho: Sensibilidad a cambios en la tasa libre de riesgo (por cambio de 1%)
        Vega: Sensibilidad a cambios en la volatilidad (por cambio de 1%)
        """
        d1 = (math.log(S / K) + (r - q + 0.5 * sigma ** 2) * T) / (sigma * math.sqrt(T))
        d2 = d1 - sigma * math.sqrt(T)
        
        nd1 = self.norm_cdf(d1)
        n_d1 = self.norm_pdf(d1)
        
        eqT = math.exp(-q * T)  # Factor de descuento para dividendos
        erT = math.exp(-r * T)  # Factor de descuento para la tasa libre de riesgo
        sqrtT = math.sqrt(T)

        # Gamma es igual para calls y puts
        gamma = (eqT * n_d1) / (S * sigma * sqrtT)

        # Vega es igual para calls y puts (por cambio de 1% en vol)
        vega = (S * eqT * n_d1 * sqrtT) / 100.0
        
        if right == "C":
            nd2 = self.norm_cdf(d2)
            delta = eqT * nd1
            
            # Theta para Call (por día)
            theta = (
                -(S * eqT * n_d1 * sigma) / (2 * sqrtT)
                - r * K * erT * nd2
                + q * S * eqT * nd1
            ) / 365.0

            # Rho para Call (por cambio de 1% en tasa)
            rho = (K * T * erT * nd2) / 100.0
        else:
            n_md2 = self.norm_cdf(-d2)
            nd1_neg = self.norm_cdf(-d1)
            delta = eqT * (nd1 - 1.0)
            
            # Theta para Put (por día)
            theta = (
                -(S * eqT * n_d1 * sigma) / (2 * sqrtT)
                + r * K * erT * n_md2
                - q * S * eqT * nd1_neg
            ) / 365.0

            # Rho para Put (por cambio de 1% en tasa)
            rho = (-K * T * erT * n_md2) / 100.0
        
        return {
            "delta": delta,
            "gamma": gamma,
            "vega": vega,
            "theta": theta,
            "rho": rho
        }
    
    def _implied_vol_bisect(
        self,
        price: float,
        S: float,
        K: float,
        T: float,
        r: float,
        q: float,
        right: OptionRight,
        tol: float = 1e-4,
        max_iter: int = 50
    ) -> float:
        """
        Calcula la volatilidad implícita usando el método de bisección.
        
        Args:
            price: Precio de mercado de la opción
            S: Precio spot del subyacente
            K: Precio de ejercicio
            T: Tiempo hasta el vencimiento (en años)
            r: Tasa libre de riesgo (anualizada)
            q: Yield de dividendos (anualizado)
            right: Tipo de opción - 'C' para Call, 'P' para Put
            tol: Tolerancia para la convergencia
            max_iter: Máximo de iteraciones
            
        Returns:
            Volatilidad implícita o NaN si no se encuentra
        """
        if price <= 0:
            return float("nan")
        
        def price_bs(sigma: float) -> float:
            """Calcula el precio de la opción de Black-Scholes."""
            d1 = (math.log(S / K) + (r - q + 0.5 * sigma ** 2) * T) / (sigma * math.sqrt(T))
            d2 = d1 - sigma * math.sqrt(T)
            
            if right == "C":
                return (
                    math.exp(-q * T) * S * self.norm_cdf(d1)
                    - math.exp(-r * T) * K * self.norm_cdf(d2)
                )
            else:
                return (
                    math.exp(-r * T) * K * self.norm_cdf(-d2)
                    - math.exp(-q * T) * S * self.norm_cdf(-d1)
                )
        
        lo, hi = 1e-4, 4.0
        
        for _ in range(max_iter):
            mid = (lo + hi) / 2
            p = price_bs(mid)
            
            if abs(p - price) < tol:
                return mid
            
            if p > price:
                hi = mid
            else:
                lo = mid
        
        return (lo + hi) / 2
    
    def bs_price(
        self,
        S: float,
        K: float,
        T: float,
        r: float,
        q: float,
        sigma: float,
        right: OptionRight
    ) -> float:
        """
        Calcula el precio de la opción de Black-Scholes.
        
        Args:
            S: Precio spot del subyacente
            K: Precio de ejercicio
            T: Tiempo hasta el vencimiento (en años)
            r: Tasa libre de riesgo (anualizada)
            q: Yield de dividendos (anualizado)
            sigma: Volatilidad (anualizada)
            right: Tipo de opción - 'C' para Call, 'P' para Put
            
        Returns:
            Precio de la opción
        """
        if S <= 0 or K <= 0 or T <= 0 or sigma <= 0:
            return float("nan")
        
        d1 = (math.log(S / K) + (r - q + 0.5 * sigma ** 2) * T) / (sigma * math.sqrt(T))
        d2 = d1 - sigma * math.sqrt(T)
        
        if right == "C":
            return (
                math.exp(-q * T) * S * self.norm_cdf(d1)
                - math.exp(-r * T) * K * self.norm_cdf(d2)
            )
        else:
            return (
                math.exp(-r * T) * K * self.norm_cdf(-d2)
                - math.exp(-q * T) * S * self.norm_cdf(-d1)
            )


class QuantLibGreeksCalculator(GreeksCalculator):
    """
    Calculadora de griegas basada en QuantLib.
    
    Usa la librería QuantLib para calcular las griegas, soportando ambas opciones europeas y americanas.
    Usa Barone-Adesi-Whaley para el cálculo de IV y Bjerksund-Stensland para las griegas en opciones americanas.

    """
    
    def __init__(self, calendar: Optional[object] = None):
        """
        Inicializa la calculadora de griegas basada en QuantLib.
        
        Args:
            calendar: Objeto de calendario de QuantLib (por defecto, el calendario de NYSE)
        """
        self.method_name = "quantlib"
        self.calendar = calendar or ql.UnitedStates(ql.UnitedStates.NYSE)
        self.day_count = ql.Actual365Fixed()
    
    def calculate_greeks(
        self,
        price: float,
        S: float,
        K: float,
        T: float,
        r: float,
        q: float,
        right: OptionRight
    ) -> GreeksResult:
        """
        Calcula las griegas de opciones americanas usando QuantLib.
        
        Este método requiere T (tiempo en años) y calcula la fecha de vencimiento
        desde la fecha actual.
        
        Args:
            price: Precio de mercado de la opción
            S: Precio spot del subyacente
            K: Precio de ejercicio
            T: Tiempo hasta el vencimiento (en años)
            r: Tasa libre de riesgo (anualizada)
            q: Yield de dividendos (anualizado)
            right: Tipo de opción - 'C' para Call, 'P' para Put
            
        Returns:
            GreeksResult conteniendo todas las griegas calculadas
        """
        # Convertir T a una cadena de fecha de vencimiento
        today = ql.Date.todaysDate()
        days_to_expiry = int(T * 365)
        expiry_date = today + ql.Period(days_to_expiry, ql.Days)
        expiry_str = expiry_date.to_date().strftime("%Y%m%d")
        
        return self.calculate_greeks_with_expiry(price, S, K, expiry_str, r, q, right)
    
    def calculate_greeks_with_expiry(
        self,
        price: float,
        S: float,
        K: float,
        expiry_str: str,
        r: float,
        q: float,
        right: OptionRight
    ) -> GreeksResult:
        """
        Calcula las griegas de opciones americanas usando QuantLib con fecha de vencimiento explícita.
        
        Args:
            price: Precio de mercado de la opción
            S: Precio spot del subyacente
            K: Precio de ejercicio
            expiry_str: Fecha de vencimiento en formato 'YYYYMMDD'
            r: Tasa libre de riesgo (anualizada)
            q: Yield de dividendos (anualizado)
            right: Tipo de opción - 'C' para Call, 'P' para Put
            
        Returns:
            GreeksResult conteniendo todas las griegas calculadas
        """
        result = GreeksResult(method=self.method_name)
        
        if price <= 0:
            return result
        
        try:
            today = ql.Date.todaysDate()
            ql.Settings.instance().evaluationDate = today
            exp_date = ql.DateParser.parseFormatted(expiry_str, "%Y%m%d")
            
            opt_type = ql.Option.Call if right == "C" else ql.Option.Put
            payoff = ql.PlainVanillaPayoff(opt_type, K)
            exercise = ql.AmericanExercise(today, exp_date)
            
            spot_handle = ql.QuoteHandle(ql.SimpleQuote(S))
            r_ts = ql.YieldTermStructureHandle(
                ql.FlatForward(today, r, self.day_count)
            )
            q_ts = ql.YieldTermStructureHandle(
                ql.FlatForward(today, q, self.day_count)
            )
            
            # Fase 1: Calcular IV usando aproximación Barone-Adesi-Whaley
            option_calc = ql.VanillaOption(payoff, exercise)
            vol_dummy = ql.BlackVolTermStructureHandle(
                ql.BlackConstantVol(today, self.calendar, 0.20, self.day_count)
            )
            process_calc = ql.BlackScholesMertonProcess(
                spot_handle, q_ts, r_ts, vol_dummy
            )
            option_calc.setPricingEngine(
                ql.BaroneAdesiWhaleyApproximationEngine(process_calc)
            )
            
            try:
                iv = option_calc.impliedVolatility(
                    price, process_calc, 1e-4, 100, 1e-4, 4.0
                )
            except RuntimeError:
                return result
            
            result.iv = iv
            
            # Fase 2: Calcular Griegas usando aproximación Bjerksund-Stensland
            option_greeks = ql.VanillaOption(payoff, exercise)
            vol_final = ql.BlackVolTermStructureHandle(
                ql.BlackConstantVol(today, self.calendar, iv, self.day_count)
            )
            process_final = ql.BlackScholesMertonProcess(
                spot_handle, q_ts, r_ts, vol_final
            )

            option_greeks.setPricingEngine(
                ql.BjerksundStenslandApproximationEngine(process_final)
            )

            result.delta = option_greeks.delta()
            result.gamma = option_greeks.gamma()
            result.vega = option_greeks.vega() / 100.0  # Por cambio de 1% en vol
            result.theta = option_greeks.theta() / 365.0  # Por día
            result.rho = option_greeks.rho() / 100.0  # Por cambio de 1% en tasa

            # Precio teórico de QuantLib (NPV = Valor Presente Neto)
            result.theoretical_price = option_greeks.NPV()
            
        except Exception as e:
            print(f"Error de QuantLib: {e}")
        
        return result
    
    def calculate_european_greeks(
        self,
        price: float,
        S: float,
        K: float,
        expiry_str: str,
        r: float,
        q: float,
        right: OptionRight
    ) -> GreeksResult:
        """
        Calcula las griegas de opciones europeas usando QuantLib.

        Usa el motor analítico de Black-Scholes-Merton para opciones europeas.

        Args:
            price: Precio de mercado de la opción
            S: Precio spot del subyacente
            K: Precio de ejercicio
            expiry_str: Fecha de vencimiento en formato 'YYYYMMDD'
            r: Tasa libre de riesgo (anualizada)
            q: Yield de dividendos (anualizado)
            right: Tipo de opción - 'C' para Call, 'P' para Put

        Returns:
            GreeksResult conteniendo todas las griegas calculadas
        """
        result = GreeksResult(method=f"{self.method_name}_european")

        if price <= 0:
            return result

        try:
            today = ql.Date.todaysDate()
            ql.Settings.instance().evaluationDate = today
            exp_date = ql.DateParser.parseFormatted(expiry_str, "%Y%m%d")

            opt_type = ql.Option.Call if right == "C" else ql.Option.Put
            payoff = ql.PlainVanillaPayoff(opt_type, K)
            exercise = ql.EuropeanExercise(exp_date)

            spot_handle = ql.QuoteHandle(ql.SimpleQuote(S))
            r_ts = ql.YieldTermStructureHandle(
                ql.FlatForward(today, r, self.day_count)
            )
            q_ts = ql.YieldTermStructureHandle(
                ql.FlatForward(today, q, self.day_count)
            )

            # Calcular IV
            option_calc = ql.VanillaOption(payoff, exercise)
            vol_dummy = ql.BlackVolTermStructureHandle(
                ql.BlackConstantVol(today, self.calendar, 0.20, self.day_count)
            )
            process_calc = ql.BlackScholesMertonProcess(
                spot_handle, q_ts, r_ts, vol_dummy
            )
            option_calc.setPricingEngine(ql.AnalyticEuropeanEngine(process_calc))

            try:
                iv = option_calc.impliedVolatility(
                    price, process_calc, 1e-4, 100, 1e-4, 4.0
                )
            except RuntimeError:
                return result

            result.iv = iv

            # Calcular Griegas con IV final
            option_greeks = ql.VanillaOption(payoff, exercise)
            vol_final = ql.BlackVolTermStructureHandle(
                ql.BlackConstantVol(today, self.calendar, iv, self.day_count)
            )
            process_final = ql.BlackScholesMertonProcess(
                spot_handle, q_ts, r_ts, vol_final
            )
            option_greeks.setPricingEngine(ql.AnalyticEuropeanEngine(process_final))

            result.delta = option_greeks.delta()
            result.gamma = option_greeks.gamma()
            result.vega = option_greeks.vega() / 100.0
            result.theta = option_greeks.theta() / 365.0
            result.rho = option_greeks.rho() / 100.0

            # Precio teórico de QuantLib
            result.theoretical_price = option_greeks.NPV()

        except Exception as e:
            print(f"Error de QuantLib: {e}")

        return result

    def american_option_price(
        self,
        S: float,
        K: float,
        T: float,
        r: float,
        q: float,
        sigma: float,
        right: OptionRight
    ) -> float:
        """
        Calcula el precio de una opción americana usando la aproximación de Bjerksund-Stensland de QuantLib.

        Este método calcula el precio de una opción americana dado una volatilidad (no se necesita cálculo de IV).
        Se usa en backtesting donde ya se conoce la volatilidad histórica.

        Args:
            S: Precio spot del subyacente
            K: Precio de ejercicio
            T: Tiempo hasta el vencimiento (en años)
            r: Tasa libre de riesgo (anualizada)
            q: Yield de dividendos (anualizado)
            sigma: Volatilidad (anualizada)
            right: Tipo de opción - 'C' para Call, 'P' para Put

        Returns:
            Precio de la opción americana, o NaN si el cálculo falla
        """
        if S <= 0 or K <= 0 or T <= 0 or sigma <= 0:
            return float("nan")

        try:
            today = ql.Date.todaysDate()
            ql.Settings.instance().evaluationDate = today

            # Calcular fecha de vencimiento desde T
            days_to_expiry = int(T * 365)
            exp_date = today + ql.Period(days_to_expiry, ql.Days)

            opt_type = ql.Option.Call if right == "C" else ql.Option.Put
            payoff = ql.PlainVanillaPayoff(opt_type, K)
            exercise = ql.AmericanExercise(today, exp_date)

            spot_handle = ql.QuoteHandle(ql.SimpleQuote(S))
            r_ts = ql.YieldTermStructureHandle(
                ql.FlatForward(today, r, self.day_count)
            )
            q_ts = ql.YieldTermStructureHandle(
                ql.FlatForward(today, q, self.day_count)
            )
            vol_ts = ql.BlackVolTermStructureHandle(
                ql.BlackConstantVol(today, self.calendar, sigma, self.day_count)
            )

            process = ql.BlackScholesMertonProcess(
                spot_handle, q_ts, r_ts, vol_ts
            )

            option = ql.VanillaOption(payoff, exercise)
            option.setPricingEngine(
                ql.BjerksundStenslandApproximationEngine(process)
            )

            return float(option.NPV())

        except Exception as e:
            # Fallback: retornar NaN en caso de error
            return float("nan")


@dataclass
class GreeksComparison:
    """
    Resultado de comparación entre dos cálculos de griegas.
    
    Attributes:
        manual: Resultados del cálculo manual
        quantlib: Resultados del cálculo de QuantLib
        differences: Diferencias absolutas entre los métodos
    """
    manual: GreeksResult
    quantlib: GreeksResult
    differences: dict = field(default_factory=dict)
    
    def __post_init__(self):
        """Calcula las diferencias después de la inicialización."""
        self.differences = {
            "iv": abs(self.manual.iv - self.quantlib.iv) if math.isfinite(self.manual.iv) and math.isfinite(self.quantlib.iv) else float("nan"),
            "delta": abs(self.manual.delta - self.quantlib.delta) if math.isfinite(self.manual.delta) and math.isfinite(self.quantlib.delta) else float("nan"),
            "gamma": abs(self.manual.gamma - self.quantlib.gamma) if math.isfinite(self.manual.gamma) and math.isfinite(self.quantlib.gamma) else float("nan"),
            "vega": abs(self.manual.vega - self.quantlib.vega) if math.isfinite(self.manual.vega) and math.isfinite(self.quantlib.vega) else float("nan"),
            "theta": abs(self.manual.theta - self.quantlib.theta) if math.isfinite(self.manual.theta) and math.isfinite(self.quantlib.theta) else float("nan"),
            "rho": abs(self.manual.rho - self.quantlib.rho) if math.isfinite(self.manual.rho) and math.isfinite(self.quantlib.rho) else float("nan"),
            "theoretical_price": abs(self.manual.theoretical_price - self.quantlib.theoretical_price) if math.isfinite(self.manual.theoretical_price) and math.isfinite(self.quantlib.theoretical_price) else float("nan"),
        }
    
    def summary(self) -> str:
        """Genera un resumen de comparación formateado."""
        lines = [
            "=" * 60,
            "Comparación de Griegas: Manual (BS) vs QuantLib",
            "=" * 60,
            "",
            f"{'Métrica':<12} {'Manual':>12} {'QuantLib':>12} {'Diferencia':>12}",
            "-" * 60,
        ]
        
        for greek in ["iv", "delta", "gamma", "vega", "theta", "rho", "theoretical_price"]:
            manual_val = getattr(self.manual, greek)
            ql_val = getattr(self.quantlib, greek)
            diff = self.differences[greek]
            
            label = "Precio Teórico" if greek == "theoretical_price" else greek.upper()
            lines.append(
                f"{label:<12} {manual_val:>12.6f} {ql_val:>12.6f} {diff:>12.6f}"
            )
        
        lines.append("=" * 60)
        return "\n".join(lines)


def compare_greeks(
    price: float,
    S: float,
    K: float,
    T: float,
    r: float,
    q: float,
    right: OptionRight,
    expiry_str: Optional[str] = None
) -> GreeksComparison:
    """
    Compara los cálculos de griegas entre los métodos manual y QuantLib.
    
    Args:
        price: Precio de mercado de la opción
        S: Precio spot del subyacente
        K: Precio de ejercicio
        T: Tiempo hasta el vencimiento (en años)
        r: Tasa libre de riesgo (anualizada)
        q: Yield de dividendos (anualizado)
        right: Tipo de opción - 'C' para Call, 'P' para Put
        expiry_str: Fecha de vencimiento opcional en formato 'YYYYMMDD' para QuantLib
        
    Returns:
        GreeksComparison conteniendo los resultados de ambos métodos
    """
    manual_calc = ManualGreeksCalculator()
    manual_result = manual_calc.calculate_greeks(price, S, K, T, r, q, right)
    
    ql_calc = QuantLibGreeksCalculator()
    if expiry_str:
        ql_result = ql_calc.calculate_greeks_with_expiry(
            price, S, K, expiry_str, r, q, right
        )
    else:
        ql_result = ql_calc.calculate_greeks(price, S, K, T, r, q, right)
    
    return GreeksComparison(manual=manual_result, quantlib=ql_result)


