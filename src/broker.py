from ib_insync import IB, Stock, Option, Contract, ComboLeg, Order, util
import math
from datetime import datetime
from dataclasses import dataclass, field
from typing import Optional, List, Tuple, Dict
import yfinance as yf
import numpy as np
from enum import Enum


try:
    import nest_asyncio
    nest_asyncio.apply()
except ImportError:
    pass


class OrderType(Enum):
    """Tipo de ejecución de orden."""
    COMBO = "combo"       # Straddle como una sola orden combinada
    LEGS = "legs"        # Call y Put como órdenes separadas


@dataclass
class LeggingRiskAnalysis:
    """
    Contenedor para los resultados del análisis de riesgo de legging.
    
    El riesgo de legging ocurre cuando se ejecuta una estrategia multi-leg (como straddle)
    como órdenes separadas. El riesgo es que el subyacente se mueva entre
    la ejecución de la primera y segunda pata, cambiando el costo.
    
    Nota: Dado que bid/ask puede no estar disponible con suscripciones de datos diferidos,
    los spreads se estiman a partir de IV y características de las opciones.
    """
    # Detalles de la posición
    symbol: str
    strike: float
    expiry: str
    spot: float
    
    # Precios (precio medio o precio modelo)
    call_price: float
    put_price: float
    
    # Análisis de spreads (ESTIMADOS cuando bid/ask no está disponible)
    # Estimado usando: spread ≈ option_price * spread_factor (basado en IV y liquidez)
    call_spread_estimated: float = 0.0
    put_spread_estimated: float = 0.0
    total_spread_cost: float = 0.0
    spread_estimation_method: str = "estimated"  # "actual" si bid/ask está disponible
    
    # Griegas para el cálculo de riesgo
    call_delta: float = 0.0
    put_delta: float = 0.0
    straddle_delta: float = 0.0
    call_gamma: float = 0.0
    put_gamma: float = 0.0
    call_iv: float = 0.0
    put_iv: float = 0.0
    
    # Métricas de volatilidad
    avg_iv: float = 0.0
    
    # Métricas de riesgo de legging
    expected_move_1sec: float = 0.0  # Movimiento esperado del subyacente en 1 segundo
    expected_move_5sec: float = 0.0  # Movimiento esperado del subyacente en 5 segundos
    expected_move_10sec: float = 0.0  # Movimiento esperado del subyacente en 10 segundos
    
    # Escenarios de riesgo (cambio de costo si el subyacente se mueve)
    risk_move_1_dollar: Dict[str, float] = field(default_factory=dict)
    risk_move_underlying_up_1pct: Dict[str, float] = field(default_factory=dict)
    risk_move_underlying_down_1pct: Dict[str, float] = field(default_factory=dict)
    
    # Riesgo de legging (la MÉTRICA DE RIESGO PRINCIPAL) - basada en la exposición delta durante la ejecución
    legging_risk_best: float = 0.0   # Mejor caso: no movimiento de precio
    legging_risk_expected: float = 0.0  # Esperado: basado en el tiempo de ejecución típico
    legging_risk_worst: float = 0.0  # Peor caso: movimiento de 1% adversa durante la ejecución
    
    # Recomendación
    recommended_method: str = ""
    risk_summary: str = ""
    
    def __repr__(self) -> str:
        return (
            f"LeggingRiskAnalysis({self.symbol} {self.expiry} K={self.strike:.0f})\n"
            f"  Spot: ${self.spot:.2f}\n"
            f"  Call: ${self.call_price:.2f} (IV: {self.call_iv:.1%})\n"
            f"  Put: ${self.put_price:.2f} (IV: {self.put_iv:.1%})\n"
            f"  Straddle Delta: {self.straddle_delta:.4f}\n"
            f"  Legging Risk (expected): ${self.legging_risk_expected:.2f}/contract\n"
            f"  Recommended: {self.recommended_method}\n"
            f"  {self.risk_summary}"
        )


@dataclass
class OrderResult:
    """Resultado de la ejecución de una orden."""
    success: bool
    order_id: int = 0
    status: str = ""
    filled_price: float = 0.0
    filled_qty: int = 0
    commission: float = 0.0
    message: str = ""
    
    def __repr__(self) -> str:
        if self.success:
            return f"OrderResult(OK, id={self.order_id}, filled=${self.filled_price:.2f} x{self.filled_qty})"
        return f"OrderResult(FAILED: {self.message})"


@dataclass
class StraddleOrderResult:
    """Resultado de la ejecución de una orden straddle (combo o legs)."""
    order_type: OrderType
    success: bool
    call_result: Optional[OrderResult] = None
    put_result: Optional[OrderResult] = None
    combo_result: Optional[OrderResult] = None
    total_cost: float = 0.0
    total_commission: float = 0.0
    execution_time_ms: float = 0.0
    legging_slippage: float = 0.0  # Solo para órdenes legs
    message: str = ""
    
    def __repr__(self) -> str:
        return (
            f"StraddleOrderResult({self.order_type.value})\n"
            f"  Success: {self.success}\n"
            f"  Total Cost: ${self.total_cost:.2f}\n"
            f"  Commission: ${self.total_commission:.2f}\n"
            f"  Execution Time: {self.execution_time_ms:.1f}ms"
        )

@dataclass
class OptionData:
    """Contenedor para datos de mercado de opciones y griegas del broker."""
    symbol: str
    expiry: str
    strike: float
    right: str  # 'C' o 'P'
    price: float
    bid: float
    ask: float
    # Griegas proporcionadas por el broker (from modelGreeks)
    iv: float = float("nan")
    delta: float = float("nan")
    gamma: float = float("nan")
    vega: float = float("nan")
    theta: float = float("nan")
    rho: float = float("nan")  # Normalmente NaN de IBKR
    
    def __repr__(self) -> str:
        return (
            f"OptionData({self.symbol} {self.expiry} {self.right}{self.strike:.0f}, "
            f"price={self.price:.2f}, iv={self.iv:.2%})"
        )


class Broker:
    HOST = "127.0.0.1"
    PORT = 7497
    CLIENT_ID = 100
    SYMBOL = "SPY"
    CURRENCY = "USD"
    EXCHANGE = "SMART"
    def __init__(self):
        self.ib = IB()

    def __enter__(self):
        self.ib.connect(self.HOST, self.PORT, clientId=self.CLIENT_ID, timeout=10)
        # Tipo 1 = Live, Tipo 2 = Frozen, Tipo 3 = Delayed, Tipo 4 = Delayed-Frozen
        self.ib.reqMarketDataType(3)
        print("  [Tipo de Datos de Mercado 3: datos RETRASADOS]")
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.ib.disconnect()

    def _wait_for_price(self, ticker, timeout_s: float = 5.0) -> float:
        """
        Espera a que llegue un precio válido del ticker.
        Maneja tanto datos live como delayed.
        
        Args:
            ticker: Objeto ticker de ib_insync
            timeout_s: Tiempo máximo de espera
            
        Returns:
            Precio obtenido o NaN si no hay datos
        """
        steps = int(timeout_s / 0.25)
        for _ in range(max(1, steps)):
            self.ib.sleep(0.25)
            
            # Primero intenta marketPrice (maneja tanto datos live como delayed)
            price = ticker.marketPrice()
            if math.isfinite(price) and price > 0:
                return float(price)

            # Intenta último precio
            if hasattr(ticker, 'last') and ticker.last and ticker.last > 0:
                return float(ticker.last)

            # Intenta precio de cierre
            if hasattr(ticker, 'close') and ticker.close and ticker.close > 0:
                return float(ticker.close)

            # Intenta campos delayed explícitamente
            if hasattr(ticker, 'delayedLast') and ticker.delayedLast and ticker.delayedLast > 0:
                return float(ticker.delayedLast)
            if hasattr(ticker, 'delayedClose') and ticker.delayedClose and ticker.delayedClose > 0:
                return float(ticker.delayedClose)

            # Intenta promedio bid/ask
            bid = getattr(ticker, 'bid', None) or getattr(ticker, 'delayedBid', None)
            ask = getattr(ticker, 'ask', None) or getattr(ticker, 'delayedAsk', None)
            if bid and ask and bid > 0 and ask > 0:
                return float((bid + ask) / 2.0)
                
        return float("nan")

    def get_stock(self, symbol: str = SYMBOL, duration: str = "1 Y"):
        """
        Obtiene los precios históricos de un stock.
        
        Args:
            symbol: Símbolo del stock (default: SPY)
            duration: Duración de datos históricos (default: "1 Y")
                      Ejemplos: "1 D", "1 W", "1 M", "6 M", "1 Y", "2 Y"
        """
        stock = Stock(symbol, self.EXCHANGE, self.CURRENCY)
        self.ib.qualifyContracts(stock)

        bars = self.ib.reqHistoricalData(
            stock,
            endDateTime="",  # Hasta hoy
            durationStr=duration,
            barSizeSetting="1 day",
            whatToShow="TRADES",
            useRTH=True,
            formatDate=1
        )

        if not bars:
            raise RuntimeError("No se pudieron obtener datos históricos")

        df = util.df(bars)
        return df

    def get_spot_price(self, symbol: str = SYMBOL, timeout_s: float = 5.0) -> float:
        """
        Obtiene el precio spot actual de un símbolo.
        Intenta datos en tiempo real/diferidos primero, recurre a datos históricos.
        
        Args:
            symbol: Símbolo del stock (default: SPY)
            timeout_s: Tiempo de espera en segundos
            
        Returns:
            Precio spot actual
        """
        stock = Stock(symbol, self.EXCHANGE, self.CURRENCY)
        self.ib.qualifyContracts(stock)
        
        # Intentar datos en tiempo real/diferidos primero
        ticker = self.ib.reqMktData(stock, "", False, False)
        price = self._wait_for_price(ticker, timeout_s)
        self.ib.cancelMktData(stock)
        
        if math.isfinite(price) and price > 0:
            return price
        
        # Alternativa: usar datos históricos (último cierre)
        print(f"  [Info] Usando datos históricos alternativos para precio spot de {symbol}...")
        bars = self.ib.reqHistoricalData(
            stock,
            endDateTime="",
            durationStr="2 D",
            barSizeSetting="1 day",
            whatToShow="TRADES",
            useRTH=True,
            formatDate=1
        )
        
        if bars:
            return float(bars[-1].close)
        
        return float("nan")

    def get_options_chain_params(
        self, 
        symbol: str = SYMBOL
    ) -> Tuple[List[str], List[float], str, str]:
        """
        Obtiene los parámetros de la cadena de opciones (expiraciones y strikes).
        
        Args:
            symbol: Símbolo del subyacente
            
        Returns:
            Tupla de (expiraciones, strikes, multiplier, tradingClass)
        """
        stock = Stock(symbol, self.EXCHANGE, self.CURRENCY)
        self.ib.qualifyContracts(stock)
        
        chains = self.ib.reqSecDefOptParams(
            underlyingSymbol=symbol,
            futFopExchange="",
            underlyingSecType="STK",
            underlyingConId=stock.conId
        )
        
        # Obtener la cadena estándar (exchange SMART, trading class SPY)
        chain = next(
            (c for c in chains if c.exchange == "SMART" and c.tradingClass == symbol),
            None
        )
        
        if not chain:
            raise RuntimeError(f"No se encontró la cadena de opciones para {symbol}")
        
        expirations = sorted(chain.expirations)
        strikes = sorted([float(k) for k in chain.strikes])
        
        return expirations, strikes, str(chain.multiplier), chain.tradingClass

    def pick_expiry(
        self, 
        expirations: List[str], 
        target_days: int = 30
    ) -> str:
        """
        Selecciona una fecha de vencimiento más cercana a los días objetivo desde ahora.
        
        Args:
            expirations: Lista de fechas de vencimiento (formato YYYYMMDD)
            target_days: Días objetivo a vencimiento
            
        Returns:
            Fecha de vencimiento seleccionada como string
        """
        today = datetime.now()
        
        def days_to_exp(exp_str: str) -> int:
            exp_date = datetime.strptime(exp_str, "%Y%m%d")
            return (exp_date - today).days
        
        # Filtrar fechas de vencimiento futuras y encontrar la más cercana a las fechas objetivo
        future_exps = [e for e in expirations if days_to_exp(e) > 0]
        if not future_exps:
            raise RuntimeError("No hay fechas de vencimiento futuras disponibles")
        
        return min(future_exps, key=lambda e: abs(days_to_exp(e) - target_days))

    def get_atm_strikes(
        self, 
        spot: float, 
        strikes: List[float], 
        num_strikes: int = 5
    ) -> List[float]:
        """
        Obtiene strikes alrededor de ATM (at-the-money).
        
        Args:
            spot: Precio spot actual
            strikes: Strikes disponibles
            num_strikes: Número de strikes a devolver (alrededor de ATM)
            
        Returns:
            Lista de strikes centrados alrededor de ATM
        """
        sorted_strikes = sorted(strikes, key=lambda k: abs(k - spot))
        return sorted_strikes[:num_strikes]

    def _wait_for_full_data(self, ticker, timeout_s: float = 5.0) -> Tuple[bool, bool]:
        """
        Espera por ambos datos de precio y griegas.
        
        Args:
            ticker: Ticker de opción
            timeout_s: Maximum wait time
            
        Returns:
            Tupla de (has_price, has_greeks)
        """
        has_price = False
        has_greeks = False
        
        steps = int(timeout_s / 0.2)
        for _ in range(max(1, steps)):
            self.ib.sleep(0.2)
            
            # Verificar Precio
            if ticker.marketPrice() > 0 or (ticker.last and ticker.last > 0):
                has_price = True
            
            # Verificar Griegas (IV desde modelGreeks)
            if ticker.modelGreeks and ticker.modelGreeks.impliedVol is not None:
                has_greeks = True
            
            # Salir temprano si tenemos ambos
            if has_price and has_greeks:
                break
        
        return has_price, has_greeks

    def _extract_greeks_from_ticker(self, ticker) -> dict:
        """
        Extrae Griegas desde modelGreeks del ticker.
        
        Nota: IBKR NO proporciona Rho en modelGreeks - siempre será NaN.
        """
        result = {
            "iv": float("nan"),
            "delta": float("nan"),
            "gamma": float("nan"),
            "vega": float("nan"),
            "theta": float("nan"),
            "rho": float("nan")  # IBKR nunca proporciona esto!
        }
        
        if hasattr(ticker, 'modelGreeks') and ticker.modelGreeks:
            mg = ticker.modelGreeks
            # IV
            if mg.impliedVol is not None and 0.01 < mg.impliedVol < 5.0:
                result["iv"] = mg.impliedVol
            # Delta
            if mg.delta is not None:
                result["delta"] = mg.delta
            # Gamma
            if mg.gamma is not None:
                result["gamma"] = mg.gamma
            # Vega
            if mg.vega is not None:
                result["vega"] = mg.vega
            # Theta (IBKR devuelve theta diario)
            if mg.theta is not None:
                result["theta"] = mg.theta
            # Rho - IBKR NO proporciona esto
            # Lo dejamos como NaN y lo calculamos nosotros mismos
        
        return result

    def _get_option_price(self, ticker) -> Tuple[float, float, float]:
        """
        Obtiene precio, bid, ask desde el ticker.
        
        Priority order:
        1. precio último
        2. precio de cierre  
        3. modelGreeks.optPrice (precio modelo de IB)
        4. mid = (bid + ask) / 2
        """
        # Obtener bid/ask
        bid = ticker.bid if ticker.bid and ticker.bid > 0 else float("nan")
        ask = ticker.ask if ticker.ask and ticker.ask > 0 else float("nan")
        
        price = 0.0
        
        # 1. Intentar precio último
        if ticker.last and math.isfinite(ticker.last) and ticker.last > 0:
            price = ticker.last
        # 2. Intentar precio de cierre
        elif ticker.close and math.isfinite(ticker.close) and ticker.close > 0:
            price = ticker.close
        # 3. Intentar modelGreeks.optPrice (precio teórico de IB)
        elif ticker.modelGreeks and ticker.modelGreeks.optPrice:
            mp = ticker.modelGreeks.optPrice
            if math.isfinite(mp) and mp > 0:
                price = mp
        # 4. Intentar precio medio
        elif bid > 0 and ask > 0:
            price = (bid + ask) / 2.0
        
        return price, bid, ask

    def get_options_with_greeks(
        self,
        symbol: str = SYMBOL,
        expiry: Optional[str] = None,
        strikes: Optional[List[float]] = None,
        target_dte: int = 30,
        num_strikes: int = 5,
        timeout_s: float = 5.0
    ) -> Tuple[float, List[OptionData]]:
        """
        Obtiene datos de opciones con griegas proporcionadas por el broker.
        
        Args:
            symbol: Símbolo del subyacente
            expiry: Fecha de vencimiento específica (YYYYMMDD) o None para auto-seleccionar
            strikes: Strikes específicos o None para obtener strikes alrededor de ATM
            target_dte: Días objetivo a vencimiento si no se especifica fecha de vencimiento
            num_strikes: Número de strikes si no se especifica
            timeout_s: Tiempo de espera para datos de mercado
            
        Returns:
            Tupla de (precio spot, lista de OptionData)
        """
        # Obtener precio spot (con fallback a datos históricos)
        spot = self.get_spot_price(symbol, timeout_s)
        if not math.isfinite(spot) or spot <= 0:
            raise RuntimeError(f"No se pudo obtener el precio spot para {symbol}")
        
        print(f"  Precio spot: ${spot:.2f}")
        
        # Obtener parámetros de la cadena de opciones
        expirations, all_strikes, multiplier, trading_class = \
            self.get_options_chain_params(symbol)
        
        # Seleccionar fecha de vencimiento
        if expiry is None:
            expiry = self.pick_expiry(expirations, target_dte)
        
        print(f"  Selected expiry: {expiry}")
        
        # Seleccionar strikes
        if strikes is None:
            strikes = self.get_atm_strikes(spot, all_strikes, num_strikes)
        
        print(f"  Selected strikes: {strikes}")
        
        # Crear contratos de opciones
        options_data = []
        contracts = []
        contract_info = []  # (strike, right)
        
        for K in strikes:
            for right in ["C", "P"]:
                opt = Option(
                    symbol, expiry, float(K), right,
                    self.EXCHANGE,
                    currency=self.CURRENCY,
                    multiplier=multiplier,
                    tradingClass=trading_class
                )
                contracts.append(opt)
                contract_info.append((K, right))
        
        # Calificar contratos
        self.ib.qualifyContracts(*contracts)
        valid_contracts = [(c, info) for c, info in zip(contracts, contract_info) if c.conId > 0]
        
        print(f"  Valid contracts: {len(valid_contracts)} of {len(contracts)}")
        
        if not valid_contracts:
            raise RuntimeError("No se encontraron contratos de opciones válidos")
        
        # Solicitar datos de mercado con griegas (tipos de tick)
        # 100 = Volumen de Opciones, 101 = Interés Abierto, 104 = Vol Histórica, 106 = IV/Griegas
        # Nota: 106 (modelGreeks) requiere suscripción de pago para tiempo real, pero lo intentamos
        print(f"  Solicitando datos de mercado con tipos de tick '100,101,104,106'...")
        tickers = []
        for contract, _ in valid_contracts:
            ticker = self.ib.reqMktData(contract, "100,101,104,106", False, False)
            tickers.append(ticker)

        # Esperar datos (precio + griegas)
        print(f"  Esperando datos ({timeout_s}s)...", end="", flush=True)
        
        has_any_greeks = False
        for i, (ticker, (contract, (strike, right))) in enumerate(zip(tickers, valid_contracts)):
            has_price, has_greeks = self._wait_for_full_data(ticker, timeout_s / len(tickers) + 1)
            if has_greeks:
                has_any_greeks = True
            print(".", end="", flush=True)
        
        if has_any_greeks:
            print(" hecho (¡Greeks del broker obtenidos!)")
        else:
            print(" hecho (Sin Greeks del broker - se calcularán manualmente)")
        
        # Extraer datos
        for ticker, (contract, (strike, right)) in zip(tickers, valid_contracts):
            price, bid, ask = self._get_option_price(ticker)
            greeks = self._extract_greeks_from_ticker(ticker)
            
            opt_data = OptionData(
                symbol=symbol,
                expiry=expiry,
                strike=strike,
                right=right,
                price=price,
                bid=bid,
                ask=ask,
                iv=greeks["iv"],
                delta=greeks["delta"],
                gamma=greeks["gamma"],
                vega=greeks["vega"],
                theta=greeks["theta"],
                rho=greeks["rho"]  # Siempre NaN de IBKR
            )
            options_data.append(opt_data)
        
        # Cancelar datos de mercado
        for contract, _ in valid_contracts:
            self.ib.cancelMktData(contract)
        
        return spot, options_data

    def calculate_time_to_expiry(self, expiry_str: str) -> float:
        """
        Calcula el tiempo hasta el vencimiento en años.
        
        Args:
            expiry_str: Fecha de vencimiento en formato YYYYMMDD
            
        Returns:
            Tiempo hasta el vencimiento en años
        """
        exp_date = datetime.strptime(expiry_str, "%Y%m%d")
        today = datetime.now()
        days = (exp_date - today).days
        return max(days, 1) / 365.0

    def get_risk_free_rate_yahoo(self, default: float = 0.045) -> float:
        """
        Obtiene la tasa libre de riesgo actual de Yahoo.
        Args:
            default: Tasa libre de riesgo por defecto si Yahoo no está disponible
        Returns:
            Tasa libre de riesgo actual
        """

        try:
            ticker = yf.Ticker("^IRX")
            hist = ticker.history(period="5d")
            if not hist.empty:
                return float(hist["Close"].iloc[-1] / 100.0)
        except Exception:
            pass
        return default

    def calculate_implied_q(
        self, 
        S: float, 
        K: float, 
        T: float, 
        r: float, 
        priceC: float, 
        priceP: float
    ) -> float:
        """
        Calcula el rendimiento de dividendos (q) implícito por Paridad Put-Call.
        
        Put-Call Parity: C - P = S*e^(-qT) - K*e^(-rT)
        
        Args:
            S: Precio spot
            K: Strike price (ATM recomendado)
            T: Tiempo hasta el vencimiento en años
            r: Tasa libre de riesgo
            priceC: Precio de la opción call
            priceP: Precio de la opción put
            
        Returns:
            Rendimiento de dividendos implícito (anualizado)
        """
        if S <= 0 or T <= 0:
            return 0.0
        rhs = priceC - priceP + K * math.exp(-r * T)
        if rhs <= 0:
            return 0.0
        return -(1.0 / T) * math.log(rhs / S)

    # =========================================================================
    # MÉTODOS DE EJECUCIÓN DE ÓRDENES (Paper Trading)
    # =========================================================================

    def _create_option_contract(
        self,
        symbol: str,
        expiry: str,
        strike: float,
        right: str,
        multiplier: str = "100",
        trading_class: Optional[str] = None
    ) -> Option:
        """Crea y califica un contrato de opción."""
        opt = Option(
            symbol, expiry, float(strike), right,
            self.EXCHANGE,
            currency=self.CURRENCY,
            multiplier=multiplier,
            tradingClass=trading_class or symbol
        )
        self.ib.qualifyContracts(opt)
        return opt

    def place_combo_straddle_order(
        self,
        symbol: str,
        expiry: str,
        strike: float,
        quantity: int = 1,
        order_type: str = "LMT",
        limit_price: Optional[float] = None,
        timeout_s: float = 30.0
    ) -> StraddleOrderResult:
        """
        Coloca una straddle como una orden COMBO (una sola orden para ambas patas).
        
        Este es el MÉTODO PREFERIDO ya que:
        - Elimina el riesgo de legging
        - Ejecuta ambas patas de forma atómica
        - A menudo obtiene mejores fills al precio medio
        
        Args:
            symbol: Símbolo del subyacente (e.g., "SPY")
            expiry: Fecha de vencimiento (YYYYMMDD)
            strike: Strike price (ATM recomendado)
            quantity: Número de straddles (default: 1)
            order_type: "LMT" para límite, "MKT" para mercado
            limit_price: Precio límite para la combo (requerido para LMT)
            timeout_s: Tiempo de espera para la ejecución de la orden
            
        Returns:
            StraddleOrderResult con detalles de ejecución
        """
        import time
        start_time = time.time()
        
        try:
            # Obtener parámetros de la cadena de opciones para el multiplicador y la clase de trading
            _, _, multiplier, trading_class = self.get_options_chain_params(symbol)
            
            # Crear contratos de call y put
            call = self._create_option_contract(
                symbol, expiry, strike, "C", multiplier, trading_class
            )
            put = self._create_option_contract(
                symbol, expiry, strike, "P", multiplier, trading_class
            )
            
            if call.conId == 0 or put.conId == 0:
                # No se pudieron crear contratos de opciones válidos
                return StraddleOrderResult(
                    order_type=OrderType.COMBO,
                    success=False,
                    message="Failed to qualify option contracts"
                )
            
            # Crear contrato BAG (combo)
            combo = Contract()
            combo.symbol = symbol
            combo.secType = "BAG"
            combo.exchange = self.EXCHANGE
            combo.currency = self.CURRENCY
            
            # Definir patas de combo
            leg1 = ComboLeg()
            leg1.conId = call.conId
            leg1.ratio = 1
            leg1.action = "BUY"
            leg1.exchange = self.EXCHANGE
            
            leg2 = ComboLeg()
            leg2.conId = put.conId
            leg2.ratio = 1
            leg2.action = "BUY"
            leg2.exchange = self.EXCHANGE
            
            combo.comboLegs = [leg1, leg2]
            
            # Crear orden
            if order_type == "MKT":
                order = Order()
                order.action = "BUY"
                order.orderType = "MKT"
                order.totalQuantity = quantity
                order.transmit = True
            else:  # LMT
                if limit_price is None:
                    # Obtener precios actuales para calcular el límite
                    # Usar _get_option_price que funciona con datos diferidos (no bid/ask)
                    call_ticker = self.ib.reqMktData(call, "106", False, False)
                    put_ticker = self.ib.reqMktData(put, "106", False, False)
                    self._wait_for_full_data(call_ticker, 3.0)
                    self._wait_for_full_data(put_ticker, 3.0)
                    
                    call_price, _, _ = self._get_option_price(call_ticker)
                    put_price, _, _ = self._get_option_price(put_ticker)
                    
                    self.ib.cancelMktData(call)
                    self.ib.cancelMktData(put)
                    
                    # Usar los precios obtenidos como límite
                    limit_price = call_price + put_price
                    if limit_price <= 0:
                        return StraddleOrderResult(
                            order_type=OrderType.COMBO,
                            success=False,
                            message="No se pudieron obtener precios de opciones para la orden límite"
                        )
                
                order = Order()
                order.action = "BUY"
                order.orderType = "LMT"
                order.totalQuantity = quantity
                order.lmtPrice = round(limit_price, 2)
                order.transmit = True
            
            # Colocar orden
            trade = self.ib.placeOrder(combo, order)
            
            # Esperar a que se ejecute la orden
            filled = False
            elapsed = 0
            while elapsed < timeout_s:
                self.ib.sleep(0.5)
                elapsed = time.time() - start_time
                
                if trade.orderStatus.status in ['Filled', 'Cancelled', 'ApiCancelled']:
                    # La orden se ha ejecutado
                    filled = trade.orderStatus.status == 'Filled'
                    break
            
            # Calcular el tiempo de ejecución
            execution_time = (time.time() - start_time) * 1000
            
            if filled:
                avg_price = trade.orderStatus.avgFillPrice
                filled_qty = int(trade.orderStatus.filled)
                total_commission = sum(f.commission for f in trade.fills) if trade.fills else 0.0
                
                return StraddleOrderResult(
                    order_type=OrderType.COMBO,
                    success=True,
                    combo_result=OrderResult(
                        success=True,
                        order_id=trade.order.orderId,
                        status="Filled",
                        filled_price=avg_price,
                        filled_qty=filled_qty,
                        commission=total_commission
                    ),
                    total_cost=avg_price * filled_qty * 100,  # por contrato
                    total_commission=total_commission,
                    execution_time_ms=execution_time,
                    message=f"Combo straddle filled at ${avg_price:.2f}"
                )
            else:
                # Cancelar orden no ejecutada
                self.ib.cancelOrder(order)
                return StraddleOrderResult(
                    order_type=OrderType.COMBO,
                    success=False,
                    execution_time_ms=execution_time,
                    message=f"Orden no ejecutada. Estado: {trade.orderStatus.status}"
                )
                
        except Exception as e:
            return StraddleOrderResult(
                order_type=OrderType.COMBO,
                success=False,
                message=f"Error al colocar la orden combo: {str(e)}"
            )

    def place_leg_straddle_orders(
        self,
        symbol: str,
        expiry: str,
        strike: float,
        quantity: int = 1,
        order_type: str = "LMT",
        call_limit: Optional[float] = None,
        put_limit: Optional[float] = None,
        timeout_s: float = 30.0
    ) -> StraddleOrderResult:
        """
        Coloca una straddle como órdenes LEG separadas (call y put independientemente).
        
        ADVERTENCIA: Este método tiene riesgo de legging!
        El subyacente puede moverse entre la ejecución de la primera y segunda pata,
        resultando en diferentes costos que los esperados.
        
        Args:
            symbol: Símbolo del subyacente
            expiry: Fecha de vencimiento (YYYYMMDD)
            strike: Strike price (ATM recomendado)
            quantity: Número de contratos por pata
            order_type: "LMT" para límite, "MKT" para mercado
            call_limit: Precio límite para la call (para órdenes LMT)
            put_limit: Precio límite para la put (para órdenes LMT)
            timeout_s: Tiempo de espera para cada orden
            
        Returns:
            StraddleOrderResult con detalles de ejecución y slippage de legging
        """
        import time
        start_time = time.time()
        
        try:
            # Obtener parámetros de la cadena de opciones
            _, _, multiplier, trading_class = self.get_options_chain_params(symbol)
            
            # Crear contratos
            call = self._create_option_contract(
                symbol, expiry, strike, "C", multiplier, trading_class
            )
            put = self._create_option_contract(
                symbol, expiry, strike, "P", multiplier, trading_class
            )
            
            # Obtener precios iniciales para el cálculo de slippage
            # Usar _get_option_price que funciona con datos diferidos (no bid/ask)
            call_ticker = self.ib.reqMktData(call, "106", False, False)
            put_ticker = self.ib.reqMktData(put, "106", False, False)
            self._wait_for_full_data(call_ticker, 3.0)
            self._wait_for_full_data(put_ticker, 3.0)
            
            initial_call_price, _, _ = self._get_option_price(call_ticker)
            initial_put_price, _, _ = self._get_option_price(put_ticker)
            initial_straddle_cost = initial_call_price + initial_put_price
            
            if initial_call_price <= 0 or initial_put_price <= 0:
                self.ib.cancelMktData(call)
                self.ib.cancelMktData(put)
                return StraddleOrderResult(
                    order_type=OrderType.LEGS,
                    success=False,
                    message="No se pudieron obtener precios de opciones para las órdenes leg"
                )
            
            # ----- COLOCAR ÓRDEN CALL (Primera Pata) -----
            if order_type == "LMT":
                if call_limit is None:
                    call_limit = initial_call_price
                call_order = Order()
                call_order.action = "BUY"
                call_order.orderType = "LMT"
                call_order.totalQuantity = quantity
                call_order.lmtPrice = round(call_limit, 2)
                call_order.transmit = True
            else:
                call_order = Order()
                call_order.action = "BUY"
                call_order.orderType = "MKT"
                call_order.totalQuantity = quantity
                call_order.transmit = True
            
            call_trade = self.ib.placeOrder(call, call_order)
            
            # Esperar a que se ejecute la orden call
            call_filled = False
            elapsed = 0
            while elapsed < timeout_s / 2:
                self.ib.sleep(0.5)
                elapsed = time.time() - start_time
                if call_trade.orderStatus.status in ['Filled', 'Cancelled', 'ApiCancelled']:
                    call_filled = call_trade.orderStatus.status == 'Filled'
                    break
            
            if not call_filled:
                self.ib.cancelOrder(call_order)
                self.ib.cancelMktData(call)
                self.ib.cancelMktData(put)
                return StraddleOrderResult(
                    order_type=OrderType.LEGS,
                    success=False,
                    message=f"Call order not filled. Status: {call_trade.orderStatus.status}"
                )
            
            call_fill_price = call_trade.orderStatus.avgFillPrice
            call_commission = sum(f.commission for f in call_trade.fills) if call_trade.fills else 0.0
            
            # ----- OBTENER PRECIO PUT ACTUALIZADO (después de que se haya ejecutado la orden call) -----
            # Esto es donde se manifiesta el riesgo de legging - el precio de la put puede haber cambiado!
            self.ib.sleep(0.5)
            # Re-solicitar datos de mercado para la put para obtener el precio actualizado
            self.ib.cancelMktData(put)
            put_ticker = self.ib.reqMktData(put, "106", False, False)
            self._wait_for_full_data(put_ticker, 2.0)
            updated_put_price, _, _ = self._get_option_price(put_ticker)
            if updated_put_price <= 0:
                updated_put_price = initial_put_price
            
            # ----- COLOCAR ÓRDEN PUT (Segunda Pata) -----
            if order_type == "LMT":
                if put_limit is None:
                    put_limit = updated_put_price  # Usar precio actualizado
                put_order = Order()
                put_order.action = "BUY"
                put_order.orderType = "LMT"
                put_order.totalQuantity = quantity
                put_order.lmtPrice = round(put_limit, 2)
                put_order.transmit = True
            else:
                put_order = Order()
                put_order.action = "BUY"
                put_order.orderType = "MKT"
                put_order.totalQuantity = quantity
                put_order.transmit = True
            
            put_trade = self.ib.placeOrder(put, put_order)
            
            # Esperar a que se ejecute la orden put
            put_filled = False
            while (time.time() - start_time) < timeout_s:
                self.ib.sleep(0.5)
                if put_trade.orderStatus.status in ['Filled', 'Cancelled', 'ApiCancelled']:
                    put_filled = put_trade.orderStatus.status == 'Filled'
                    break
            
            self.ib.cancelMktData(call)
            self.ib.cancelMktData(put)
            
            execution_time = (time.time() - start_time) * 1000
            
            if not put_filled:
                # PELIGRO: Tenemos un fill parcial! La call está llena pero la put no
                self.ib.cancelOrder(put_order)
                return StraddleOrderResult(
                    order_type=OrderType.LEGS,
                    success=False,
                    call_result=OrderResult(
                        success=True,
                        order_id=call_trade.order.orderId,
                        status="Filled",
                        filled_price=call_fill_price,
                        filled_qty=int(call_trade.orderStatus.filled),
                        commission=call_commission
                    ),
                    message="WARNING: PARTIAL FILL - Call filled but Put not filled! Manual intervention required."
                )
            
            put_fill_price = put_trade.orderStatus.avgFillPrice
            put_commission = sum(f.commission for f in put_trade.fills) if put_trade.fills else 0.0
            
            # Calcular el costo actual de la straddle y el slippage de legging
            actual_straddle_cost = call_fill_price + put_fill_price
            legging_slippage = actual_straddle_cost - initial_straddle_cost
            
            return StraddleOrderResult(
                order_type=OrderType.LEGS,
                success=True,
                call_result=OrderResult(
                    success=True,
                    order_id=call_trade.order.orderId,
                    status="Filled",
                    filled_price=call_fill_price,
                    filled_qty=int(call_trade.orderStatus.filled),
                    commission=call_commission
                ),
                put_result=OrderResult(
                    success=True,
                    order_id=put_trade.order.orderId,
                    status="Filled",
                    filled_price=put_fill_price,
                    filled_qty=int(put_trade.orderStatus.filled),
                    commission=put_commission
                ),
                total_cost=(call_fill_price + put_fill_price) * quantity * 100,
                total_commission=call_commission + put_commission,
                execution_time_ms=execution_time,
                legging_slippage=legging_slippage * 100,  # Por contrato en dólares
                message=f"Legs filled: Call ${call_fill_price:.2f}, Put ${put_fill_price:.2f}, Slippage: ${legging_slippage:.2f}"
            )
            
        except Exception as e:
            return StraddleOrderResult(
                order_type=OrderType.LEGS,
                success=False,
                message=f"Error al colocar las órdenes leg: {str(e)}"
            )

    def _estimate_spread(
        self,
        price: float,
        iv: float,
        delta: float,
        is_liquid_underlying: bool = True
    ) -> float:
        """
        Estimar el spread bid-ask cuando el bid/ask actual no está disponible.
        
        Spread estimation based on:
        1. Precio de la opción (precio más alto = spread más ancho en términos absolutos)
        2. IV (IV más alto = spread más ancho como % del precio)
        3. Delta (opciones ATM = spreads más estrechos, deep ITM/OTM = spreads más anchos)
        4. Liquidez del subyacente (SPY = muy líquido = spreads más estrechos)
        
        For SPY options, typical spreads are:
        - ATM: $0.01-$0.03 (muy estrechos)
        - Near ATM: $0.02-$0.05
        - OTM: $0.03-$0.10
        
        Args:
            price: Precio de la opción
            iv: Volatilidad implícita
            delta: Delta de la opción
            is_liquid_underlying: True para subyacentes líquidos como SPY
            
        Returns:
            Spread bid-ask estimado
        """
        if price <= 0:
            return 0.0
        
        # Factor base de spread (como % del precio)
        # Subyacentes líquidos: 0.5-2% del precio
        # Subyacentes ilíquidos: 2-5% del precio
        base_factor = 0.01 if is_liquid_underlying else 0.03
        
        # Ajuste de IV: IV más alto = spreads más anchos
        iv_factor = 1.0 + max(0, (iv - 0.20) * 2)  # Increases for IV > 20%
        
        # Ajuste de Delta: ATM (|delta| ~ 0.5) = más estrechos
        # Deep ITM/OTM = más anchos
        delta_distance = abs(abs(delta) - 0.5)  # 0 at ATM, 0.5 at deep ITM/OTM
        delta_factor = 1.0 + delta_distance * 0.5
        
        # Calcular el spread
        spread = price * base_factor * iv_factor * delta_factor
        
        # Spread mínimo: $0.01 (tamaño del tick)
        # Spread máximo: límite razonable
        spread = max(0.01, min(spread, price * 0.10))
        
        return round(spread, 2)

    def analyze_legging_risk(
        self,
        symbol: str = SYMBOL,
        expiry: Optional[str] = None,
        strike: Optional[float] = None,
        target_dte: int = 30,
        r: float = 0.045,
        q: float = 0.013,
        timeout_s: float = 5.0
    ) -> LeggingRiskAnalysis:
        """
        Analizar el RIESGO DE LEGGING al ejecutar un straddle como piernas separadas.
        
        El riesgo de legging es el riesgo de que el precio del subyacente se mueva entre
        la ejecución de la primera y segunda pierna del straddle.
        
        Este análisis calcula:
        1. Spreads estimados (ya que bid/ask puede no estar disponible)
        2. Exposición delta durante el legging (EL RIESGO PRINCIPAL)
        3. Movimiento de precio esperado basado en volatilidad
        4. Escenarios de peor caso
        5. Recomendación: Combo vs Piernas
        
        Nota: Dado que las suscripciones de datos diferidos no proporcionan bid/ask,
        los spreads se estiman basándose en IV, delta y spreads típicos de opciones SPY.
        
        Args:
            symbol: Símbolo del subyacente
            expiry: Fecha de expiración (o None para auto-seleccionar)
            strike: Precio de ejercicio (o None para ATM)
            target_dte: DTE objetivo si no se especifica expiry
            r: Tasa libre de riesgo
            q: Rendimiento de dividendos
            timeout_s: Timeout para datos de mercado
            
        Returns:
            LeggingRiskAnalysis con métricas de riesgo detalladas
        """
        # Get spot price
        spot = self.get_spot_price(symbol, timeout_s)
        if not math.isfinite(spot) or spot <= 0:
            raise RuntimeError(f"No se pudo obtener el precio spot para {symbol}")
        
        # Obtener parámetros de la cadena de opciones
        expirations, all_strikes, multiplier, trading_class = self.get_options_chain_params(symbol)
        
        # Seleccionar vencimiento si no se proporciona
        if expiry is None:
            expiry = self.pick_expiry(expirations, target_dte)
        
        # Seleccionar strike ATM si no se proporciona
        if strike is None:
            strike = min(all_strikes, key=lambda k: abs(k - spot))
        
        # Crear contratos de opciones
        call = self._create_option_contract(symbol, expiry, strike, "C", multiplier, trading_class)
        put = self._create_option_contract(symbol, expiry, strike, "P", multiplier, trading_class)
        
        # Solicitar datos de mercado con griegas
        call_ticker = self.ib.reqMktData(call, "100,101,104,106", False, False)
        put_ticker = self.ib.reqMktData(put, "100,101,104,106", False, False)
        
        # Esperar a que se reciban los datos
        self._wait_for_full_data(call_ticker, timeout_s)
        self._wait_for_full_data(put_ticker, timeout_s)
        
        # Extraer precios (usa last/close/modelGreeks.optPrice - NO bid/ask)
        call_price, _, _ = self._get_option_price(call_ticker)
        put_price, _, _ = self._get_option_price(put_ticker)
        
        # Extraer griegas
        call_greeks = self._extract_greeks_from_ticker(call_ticker)
        put_greeks = self._extract_greeks_from_ticker(put_ticker)
        
        self.ib.cancelMktData(call)
        self.ib.cancelMktData(put)
        
        # Obtener griegas con fallback a valores calculados si IBKR no las proporciona
        call_delta = call_greeks["delta"] if math.isfinite(call_greeks["delta"]) else 0.5
        put_delta = put_greeks["delta"] if math.isfinite(put_greeks["delta"]) else -0.5
        call_gamma = call_greeks["gamma"] if math.isfinite(call_greeks["gamma"]) else 0.02
        put_gamma = put_greeks["gamma"] if math.isfinite(put_greeks["gamma"]) else 0.02
        call_iv = call_greeks["iv"] if math.isfinite(call_greeks["iv"]) else 0.20
        put_iv = put_greeks["iv"] if math.isfinite(put_greeks["iv"]) else 0.20
        
        # Delta de la straddle (debería ser cercano a cero para ATM)
        straddle_delta = call_delta + put_delta
        
        # Calcular tiempo hasta el vencimiento
        T = self.calculate_time_to_expiry(expiry)
        
        # Estimar volatilidad del subyacente (anualizada)
        avg_iv = (call_iv + put_iv) / 2
        
        # ESTIMAR SPREADS (ya que bid/ask no está disponible con datos diferidos)
        is_liquid = symbol.upper() in ["SPY", "QQQ", "IWM", "AAPL", "MSFT", "TSLA", "NVDA"]
        call_spread_est = self._estimate_spread(call_price, call_iv, call_delta, is_liquid)
        put_spread_est = self._estimate_spread(put_price, put_iv, put_delta, is_liquid)
        total_spread_cost = call_spread_est + put_spread_est
        
        # Movimientos esperados basados en la volatilidad
        # Para periodos cortos, usar: σ * S * sqrt(t)
        # donde t es en años
        seconds_per_year = 252 * 6.5 * 3600  # Segundos de trading por año
        
        expected_move_1sec = avg_iv * spot * math.sqrt(1 / seconds_per_year)
        expected_move_5sec = avg_iv * spot * math.sqrt(5 / seconds_per_year)
        expected_move_10sec = avg_iv * spot * math.sqrt(10 / seconds_per_year)
        
        # =====================================================================
        # CÁLCULO DE RIESGO DE LEGGING (LA MÉTRICA DE RIESGO PRINCIPAL)
        # =====================================================================
        # Cuando compramos CALL primero:
        #   - Si el subyacente sube: Put se hace más barato (bueno para nosotros)
        #   - Si el subyacente baja: Put se hace más caro (malo para nosotros)
        # El riesgo depende del delta de la pata no ejecutada
        
        # Escenario: el subyacente se mueve $1
        put_change_1dollar_up = put_delta * 1  # Delta de put es negativa, por lo que esto es una disminución
        put_change_1dollar_down = put_delta * (-1)  # Esto es un aumento
        
        risk_move_1_dollar = {
            "underlying_up_1": put_change_1dollar_up,  # Put más barato (ahorro)
            "underlying_down_1": put_change_1dollar_down,  # Put más caro (costo)
            "max_adverse_1dollar": abs(put_delta) * 1  # Peor caso
        }
        
        # Escenario: el subyacente se mueve 1%
        move_1pct = spot * 0.01
        put_change_1pct_up = put_delta * move_1pct + 0.5 * put_gamma * move_1pct**2
        put_change_1pct_down = put_delta * (-move_1pct) + 0.5 * put_gamma * move_1pct**2
        
        risk_move_underlying_up_1pct = {
            "underlying_move": move_1pct,
            "put_price_change": put_change_1pct_up,
            "impact_per_contract": put_change_1pct_up * 100
        }
        
        risk_move_underlying_down_1pct = {
            "underlying_move": -move_1pct,
            "put_price_change": put_change_1pct_down,
            "impact_per_contract": put_change_1pct_down * 100
        }
        
        # CÁLCULO DE RIESGO DE LEGGING:
        # Mejor caso: ejecución instantánea, no movimiento de precio
        legging_risk_best = 0.0
        
        # Escenario esperado: ejecución típica de 5 segundos
        # Riesgo = |delta_pata_no_ejecutada| * movimiento esperado
        legging_risk_expected = abs(put_delta) * expected_move_5sec * 100  # Per contract
        
        # Peor caso: movimiento adverso de 1% durante la ejecución
        legging_risk_worst = abs(put_change_1pct_down) * 100  # Per contract
        
        # Recommendation based on legging risk
        if legging_risk_expected > 5.0:  # Más de $5/contrato de riesgo esperado
            recommended_method = "COMBO"
            risk_summary = (
                f"Use COMBO order. Riesgo de legging esperado: ${legging_risk_expected:.2f}/contrato. "
                f"Peor caso: ${legging_risk_worst:.2f}/contrato."
            )
        elif avg_iv > 0.30:  # Entorno de alta volatilidad
            recommended_method = "COMBO"
            risk_summary = (
                f"Use COMBO order. IV alta ({avg_iv:.1%}) aumenta el riesgo de legging. "
                f"Movimiento esperado en 5 segundos: ${expected_move_5sec:.2f}."
            )
        elif abs(straddle_delta) > 0.10:  # Significant directional bias
            recommended_method = "COMBO (Preferido)"
            risk_summary = (
                f"COMBO preferido. Straddle tiene bias direccional (delta={straddle_delta:.2f}). "
                f"Riesgo de legging: ${legging_risk_expected:.2f}/contrato."
            )
        elif legging_risk_expected < 2.0 and avg_iv < 0.20:  # Entorno de bajo riesgo
            recommended_method = "LEGS (Bajo Riesgo)"
            risk_summary = (
                f"Legs aceptable. IV baja ({avg_iv:.1%}), riesgo de legging bajo (${legging_risk_expected:.2f}/contrato). "
                f"Costo estimado de spread: ${total_spread_cost:.2f}/straddle."
            )
        else:
            recommended_method = "COMBO (Preferido)"
            risk_summary = (
                f"COMBO preferido pero LEGS posible. "
                f"Riesgo de legging: ${legging_risk_expected:.2f}/contrato, peor caso: ${legging_risk_worst:.2f}/contrato."
            )
        
        return LeggingRiskAnalysis(
            symbol=symbol,
            strike=strike,
            expiry=expiry,
            spot=spot,
            call_price=call_price,
            put_price=put_price,
            call_spread_estimated=call_spread_est,
            put_spread_estimated=put_spread_est,
            total_spread_cost=total_spread_cost,
            spread_estimation_method="estimated",
            call_delta=call_delta,
            put_delta=put_delta,
            straddle_delta=straddle_delta,
            call_gamma=call_gamma,
            put_gamma=put_gamma,
            call_iv=call_iv,
            put_iv=put_iv,
            avg_iv=avg_iv,
            expected_move_1sec=expected_move_1sec,
            expected_move_5sec=expected_move_5sec,
            expected_move_10sec=expected_move_10sec,
            risk_move_1_dollar=risk_move_1_dollar,
            risk_move_underlying_up_1pct=risk_move_underlying_up_1pct,
            risk_move_underlying_down_1pct=risk_move_underlying_down_1pct,
            legging_risk_best=legging_risk_best,
            legging_risk_expected=legging_risk_expected,
            legging_risk_worst=legging_risk_worst,
            recommended_method=recommended_method,
            risk_summary=risk_summary
        )

    def run_legging_risk_comparison(
        self,
        symbol: str = SYMBOL,
        target_dte: int = 30,
        r: float = 0.045,
        q: float = 0.013
    ) -> None:
        """
        Ejecuta un análisis completo de riesgo de legging y muestra un informe detallado.
        
        Este es el punto de entrada principal para analizar la ejecución de combo vs patas.
        """
        print("=" * 80)
        print("ANÁLISIS DE RIESGO DE LEGGING: Orden Combo vs Legs Separadas")
        print("=" * 80)
        print(f"\nSímbolo: {symbol}")
        print(f"DTE Objetivo: {target_dte} días")
        print(f"Tasa libre de riesgo: {r:.2%}")
        print(f"Rendimiento de dividendos: {q:.2%}")
        
        analysis = self.analyze_legging_risk(
            symbol=symbol,
            target_dte=target_dte,
            r=r,
            q=q
        )
        
        print(f"\n{'='*60}")
        print("DATOS DE MERCADO")
        print(f"{'='*60}")
        print(f"  Precio Spot:    ${analysis.spot:.2f}")
        print(f"  Vencimiento:    {analysis.expiry}")
        print(f"  Strike (ATM):   ${analysis.strike:.0f}")
        
        print(f"\n  CALL {analysis.strike:.0f}:")
        print(f"    Precio:          ${analysis.call_price:.2f}")
        print(f"    IV:              {analysis.call_iv:.2%}")
        print(f"    Delta:           {analysis.call_delta:.4f}")
        print(f"    Gamma:           {analysis.call_gamma:.4f}")
        print(f"    Spread (est):    ${analysis.call_spread_estimated:.2f}")
        
        print(f"\n  PUT {analysis.strike:.0f}:")
        print(f"    Precio:          ${analysis.put_price:.2f}")
        print(f"    IV:              {analysis.put_iv:.2%}")
        print(f"    Delta:           {analysis.put_delta:.4f}")
        print(f"    Gamma:           {analysis.put_gamma:.4f}")
        print(f"    Spread (est):    ${analysis.put_spread_estimated:.2f}")
        
        print(f"\n  Nota: Los spreads son estimados (bid/ask no disponible con datos diferidos)")
        
        print(f"\n{'='*60}")
        print("MÉTRICAS DEL STRADDLE")
        print(f"{'='*60}")
        straddle_cost = analysis.call_price + analysis.put_price
        print(f"  Costo Straddle:      ${straddle_cost:.2f}/acción (${straddle_cost*100:.2f}/contrato)")
        print(f"  Delta Straddle:      {analysis.straddle_delta:.4f}")
        print(f"  IV Promedio:         {analysis.avg_iv:.2%}")
        print(f"  Spread Total (est):  ${analysis.total_spread_cost:.2f}")
        
        print(f"\n{'='*60}")
        print("ANÁLISIS DE RIESGO DE LEGGING")
        print(f"{'='*60}")
        print(f"\n  Movimientos esperados del subyacente (basado en IV = {analysis.avg_iv:.1%}):")
        print(f"    1 segundo:   ${analysis.expected_move_1sec:.4f}")
        print(f"    5 segundos:  ${analysis.expected_move_5sec:.4f}")
        print(f"    10 segundos: ${analysis.expected_move_10sec:.4f}")
        
        print(f"\n  Escenario de Riesgo: Subyacente se mueve $1 entre patas")
        print(f"    Si SUBE $1:   Put cambia en ${analysis.risk_move_1_dollar['underlying_up_1']:.4f}")
        print(f"    Si BAJA $1:   Put cambia en ${analysis.risk_move_1_dollar['underlying_down_1']:.4f}")
        print(f"    Máx adverso:  ${analysis.risk_move_1_dollar['max_adverse_1dollar']:.4f}/acción = ${analysis.risk_move_1_dollar['max_adverse_1dollar']*100:.2f}/contrato")
        
        print(f"\n  Escenario de Riesgo: Subyacente se mueve 1% (${analysis.risk_move_underlying_up_1pct['underlying_move']:.2f})")
        print(f"    Si SUBE 1%:   Impacto costo Put ${analysis.risk_move_underlying_up_1pct['impact_per_contract']:.2f}/contrato")
        print(f"    Si BAJA 1%:   Impacto costo Put ${analysis.risk_move_underlying_down_1pct['impact_per_contract']:.2f}/contrato")
        
        print(f"\n{'='*60}")
        print("RESUMEN DE RIESGO DE LEGGING")
        print(f"{'='*60}")
        print(f"\n  ORDEN COMBO (Recomendada):")
        print(f"    - Riesgo Legging:  $0.00 (ejecución atómica)")
        print(f"    - Ambas patas se ejecutan juntas")
        print(f"    - Sin exposición delta entre fills")
        
        print(f"\n  ORDEN PATAS SEPARADAS:")
        print(f"    - Mejor caso:    ${analysis.legging_risk_best:.2f}/contrato (fill instantáneo)")
        print(f"    - Esperado:      ${analysis.legging_risk_expected:.2f}/contrato (ejecución 5-seg)")
        print(f"    - Peor caso:     ${analysis.legging_risk_worst:.2f}/contrato (movimiento adverso 1%)")
        print(f"\n    Riesgos:")
        print(f"      - Exposición delta: |{analysis.put_delta:.2f}| hasta que se llene la segunda pata")
        print(f"      - Posibles fills parciales (una pata llena, otra no)")
        print(f"      - El mercado puede moverse en contra")
        
        print(f"\n{'='*60}")
        print("RECOMENDACIÓN")
        print(f"{'='*60}")
        print(f"\n  >> {analysis.recommended_method} <<")
        print(f"\n  {analysis.risk_summary}")
        
        print(f"\n{'='*60}")
        print("FIN DEL ANÁLISIS")
        print(f"{'='*60}\n")
    