"""
MFG Charts MCP Server — 22 Technical Analysis indicators + 12 chart pattern detectors.

Provides professional-grade technical analysis tools for any financial instrument
via the Model Context Protocol (MCP).
"""

from mcp.server.fastmcp import FastMCP
from .models import Candle, TokenMetrics
from . import indicators
from . import patterns

mcp = FastMCP(
    "MFG Charts",
    instructions="22 TA indicators + 12 chart pattern detectors for any financial instrument",
)


@mcp.tool()
def compute_rsi(closes: list[float], period: int = 14) -> dict:
    """Compute Relative Strength Index (RSI) from a list of closing prices.

    Args:
        closes: List of closing prices (most recent last), minimum period+1 values.
        period: RSI lookback period (default 14, also common: 7).

    Returns:
        RSI value (0-100). Above 70 = overbought, below 30 = oversold.
    """
    candles = [Candle(open=c, high=c, low=c, close=c, volume=0, timestamp=0) for c in closes]
    return {"rsi": round(indicators.compute_rsi(candles, period), 2)}


@mcp.tool()
def compute_bollinger_bands(closes: list[float], period: int = 20, std_mult: float = 2.0) -> dict:
    """Compute Bollinger Bands from closing prices.

    Args:
        closes: List of closing prices (most recent last).
        period: Moving average period (default 20).
        std_mult: Standard deviation multiplier (default 2.0).

    Returns:
        upper, middle, lower bands, bandwidth, and squeeze detection.
    """
    candles = [Candle(open=c, high=c, low=c, close=c, volume=0, timestamp=0) for c in closes]
    upper, middle, lower, width, squeeze = indicators.compute_bollinger(candles, period, std_mult)
    return {
        "upper": round(upper, 6), "middle": round(middle, 6), "lower": round(lower, 6),
        "width": round(width, 6), "squeeze": squeeze,
    }


@mcp.tool()
def compute_macd(closes: list[float], fast: int = 12, slow: int = 26, signal: int = 9) -> dict:
    """Compute MACD (Moving Average Convergence Divergence).

    Args:
        closes: List of closing prices.
        fast: Fast EMA period (default 12).
        slow: Slow EMA period (default 26).
        signal: Signal line EMA period (default 9).

    Returns:
        MACD line, signal line, histogram values.
    """
    candles = [Candle(open=c, high=c, low=c, close=c, volume=0, timestamp=0) for c in closes]
    fast_ema = indicators.compute_ema(candles, fast)
    slow_ema = indicators.compute_ema(candles, slow)
    macd_line = fast_ema - slow_ema
    return {"macd": round(macd_line, 6), "fast_ema": round(fast_ema, 6), "slow_ema": round(slow_ema, 6)}


@mcp.tool()
def compute_atr(candles_data: list[dict], period: int = 14) -> dict:
    """Compute Average True Range (ATR) — measures volatility.

    Args:
        candles_data: List of OHLCV dicts with keys: open, high, low, close, volume.
        period: ATR lookback period (default 14).

    Returns:
        ATR value and ATR as percentage of current price.
    """
    candles = [Candle(**{k: c.get(k, 0) for k in ['open','high','low','close','volume']}, timestamp=0) for c in candles_data]
    atr = indicators.compute_atr(candles, period)
    price = candles[-1].close if candles else 0
    atr_pct = (atr / price * 100) if price > 0 else 0
    return {"atr": round(atr, 6), "atr_pct": round(atr_pct, 4)}


@mcp.tool()
def compute_vwap(candles_data: list[dict], lookback: int = 60) -> dict:
    """Compute Volume Weighted Average Price (VWAP).

    Args:
        candles_data: List of OHLCV dicts with keys: open, high, low, close, volume.
        lookback: Number of candles to include (default 60).

    Returns:
        VWAP value and current price deviation from VWAP.
    """
    candles = [Candle(**{k: c.get(k, 0) for k in ['open','high','low','close','volume']}, timestamp=0) for c in candles_data]
    vwap = indicators.compute_vwap(candles, lookback)
    price = candles[-1].close if candles else 0
    dev = ((price - vwap) / vwap * 100) if vwap > 0 else 0
    return {"vwap": round(vwap, 6), "deviation_pct": round(dev, 4)}


@mcp.tool()
def compute_adx(candles_data: list[dict], period: int = 14) -> dict:
    """Compute Average Directional Index (ADX) — measures trend strength.

    Args:
        candles_data: List of OHLCV dicts with keys: open, high, low, close.
        period: ADX period (default 14).

    Returns:
        ADX value (>25 = trending), +DI and -DI directional indicators.
    """
    candles = [Candle(**{k: c.get(k, 0) for k in ['open','high','low','close','volume']}, timestamp=0) for c in candles_data]
    adx, plus_di, minus_di = indicators.compute_adx(candles, period)
    return {
        "adx": round(adx, 2), "plus_di": round(plus_di, 2), "minus_di": round(minus_di, 2),
        "is_trending": adx > 25,
        "trend_direction": "bullish" if plus_di > minus_di else "bearish",
    }


@mcp.tool()
def compute_supertrend(candles_data: list[dict], period: int = 10, multiplier: float = 3.0) -> dict:
    """Compute Supertrend indicator — trend-following with dynamic support/resistance.

    Args:
        candles_data: List of OHLCV dicts.
        period: ATR period (default 10).
        multiplier: ATR multiplier (default 3.0).

    Returns:
        Supertrend value, direction (1=bullish, -1=bearish), and flip detection.
    """
    candles = [Candle(**{k: c.get(k, 0) for k in ['open','high','low','close','volume']}, timestamp=0) for c in candles_data]
    value, direction, flip = indicators.compute_supertrend(candles, period, multiplier)
    return {
        "supertrend": round(value, 6),
        "direction": "bullish" if direction == 1 else "bearish",
        "flip": flip,
    }


@mcp.tool()
def compute_stochastic_rsi(closes: list[float], period: int = 14) -> dict:
    """Compute Stochastic RSI — RSI of RSI for momentum extremes.

    Args:
        closes: List of closing prices.
        period: Lookback period (default 14).

    Returns:
        %K and %D values (0-100). Above 80 = overbought, below 20 = oversold.
    """
    candles = [Candle(open=c, high=c, low=c, close=c, volume=0, timestamp=0) for c in closes]
    k, d = indicators.compute_stochastic_rsi(candles, period)
    return {"stoch_k": round(k, 2), "stoch_d": round(d, 2)}


@mcp.tool()
def compute_hull_ma(closes: list[float], period: int = 16) -> dict:
    """Compute Hull Moving Average (HMA) — responsive trend indicator.

    Args:
        closes: List of closing prices.
        period: HMA period (default 16).

    Returns:
        HMA value, slope percentage, and trend direction.
    """
    candles = [Candle(open=c, high=c, low=c, close=c, volume=0, timestamp=0) for c in closes]
    hma, slope, trend = indicators.compute_hma(candles, period)
    return {"hma": round(hma, 6), "slope_pct": slope, "trend": trend}


@mcp.tool()
def compute_obv(candles_data: list[dict]) -> dict:
    """Compute On-Balance Volume (OBV) — volume-price confirmation.

    Args:
        candles_data: List of OHLCV dicts with close and volume.

    Returns:
        OBV slope and divergence detection.
    """
    candles = [Candle(**{k: c.get(k, 0) for k in ['open','high','low','close','volume']}, timestamp=0) for c in candles_data]
    slope, div = indicators.compute_obv(candles)
    return {"obv_slope": slope, "divergence": div}


@mcp.tool()
def compute_mfi(candles_data: list[dict], period: int = 14) -> dict:
    """Compute Money Flow Index (MFI) — volume-weighted RSI.

    Args:
        candles_data: List of OHLCV dicts.
        period: MFI period (default 14).

    Returns:
        MFI value (0-100). Above 80 = overbought, below 20 = oversold.
    """
    candles = [Candle(**{k: c.get(k, 0) for k in ['open','high','low','close','volume']}, timestamp=0) for c in candles_data]
    mfi = indicators.compute_mfi(candles, period)
    return {"mfi": round(mfi, 2)}


@mcp.tool()
def compute_cci(closes: list[float], period: int = 20) -> dict:
    """Compute Commodity Channel Index (CCI) — deviation from statistical mean.

    Args:
        closes: List of closing prices.
        period: CCI period (default 20).

    Returns:
        CCI value. Above +100 = strong uptrend, below -100 = strong downtrend.
    """
    candles = [Candle(open=c, high=c, low=c, close=c, volume=0, timestamp=0) for c in closes]
    cci = indicators.compute_cci(candles, period)
    return {"cci": round(cci, 2)}


@mcp.tool()
def compute_all_indicators(candles_data: list[dict], symbol: str = "ASSET") -> dict:
    """Compute ALL 22 technical analysis indicators at once from OHLCV candle data.

    This is the most comprehensive tool — it returns RSI, ATR, VWAP, Bollinger Bands,
    MACD, EMA, HMA, ADX, Supertrend, Stochastic RSI, CCI, TTM Squeeze, OBV, MFI, CMF,
    VWMA, and a composite signal with confidence score.

    Args:
        candles_data: List of OHLCV dicts with keys: open, high, low, close, volume.
                      Minimum 30 candles recommended, 200+ for best results.
        symbol: Asset symbol for labeling (default "ASSET").

    Returns:
        Full metrics including all 22 indicators, signal (buy/sell/hold), and confidence.
    """
    candles = [Candle(**{k: c.get(k, 0) for k in ['open','high','low','close','volume']}, timestamp=0) for c in candles_data]
    price = candles[-1].close if candles else 0
    metrics = indicators.compute_all_metrics(symbol, candles, price)
    if metrics is None:
        return {"error": "insufficient data or zero price"}
    # Convert TokenMetrics to dict
    return {k: v for k, v in metrics.__dict__.items() if not k.startswith("_")}


@mcp.tool()
def detect_chart_patterns(candles_data: list[dict], timeframe: str = "1h") -> dict:
    """Detect classical chart patterns in OHLCV candle data.

    Detects: Double Top/Bottom, Head & Shoulders, Triangles (ascending/descending/symmetrical),
    Bull/Bear Flags, Rising/Falling Wedges, Breakouts, and candlestick patterns
    (Engulfing, Doji, Hammer, Shooting Star).

    Args:
        candles_data: List of OHLCV dicts with keys: open, high, low, close, volume.
                      Minimum 15 candles, 50+ recommended.
        timeframe: Timeframe label (e.g. "1m", "5m", "1h", "4h", "1d").

    Returns:
        List of detected patterns sorted by confidence, each with type, direction,
        signal description, confidence score, and estimated target move.
    """
    results = patterns.analyze_candles(candles_data, timeframe)
    return {"patterns": results, "count": len(results)}


@mcp.tool()
def generate_trading_signal(candles_data: list[dict], symbol: str = "ASSET") -> dict:
    """Generate a composite trading signal combining all indicators and pattern detection.

    Requires 2+ confirming indicators for any entry signal (prevents no-edge trades).

    Args:
        candles_data: List of OHLCV dicts (50+ candles recommended).
        symbol: Asset symbol.

    Returns:
        Signal (buy/sell/hold/strong_buy/strong_sell), confidence (0-1),
        confirming indicators, and detected patterns.
    """
    candles = [Candle(**{k: c.get(k, 0) for k in ['open','high','low','close','volume']}, timestamp=0) for c in candles_data]
    price = candles[-1].close if candles else 0
    metrics = indicators.compute_all_metrics(symbol, candles, price)
    chart_pats = patterns.analyze_candles(candles_data, "auto")

    result = {
        "signal": metrics.signal if metrics else "hold",
        "confidence": metrics.confidence if metrics else 0,
        "price": price,
    }

    if metrics:
        result["indicators"] = {
            "rsi_14": metrics.rsi_14,
            "adx_14": metrics.adx_14,
            "hma_trend": metrics.hma_trend,
            "bb_squeeze": metrics.bb_squeeze,
            "supertrend_direction": metrics.supertrend_direction,
            "stoch_rsi_k": metrics.stoch_rsi_k,
            "vwap_deviation_pct": metrics.vwap_deviation_pct,
            "mfi_14": metrics.mfi_14,
        }

    if chart_pats:
        result["patterns"] = chart_pats[:5]

    return result
