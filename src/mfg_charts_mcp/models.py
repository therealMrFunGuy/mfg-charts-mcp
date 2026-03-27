"""Standalone data models for MFG Charts MCP Server."""

from dataclasses import dataclass, field


@dataclass
class Candle:
    """OHLCV candle — generic, works with any financial instrument."""
    open: float
    high: float
    low: float
    close: float
    volume: float
    timestamp: int


@dataclass
class TokenMetrics:
    """Computed metrics for a single asset."""
    symbol: str
    current_price: float
    price_1m_ago: float
    price_5m_ago: float
    price_15m_ago: float
    price_1h_ago: float
    change_1m_pct: float
    change_5m_pct: float
    change_15m_pct: float
    change_1h_pct: float
    volatility_5m: float  # std dev of 1m returns over 5 mins
    momentum_score: float  # -100 to +100
    mean_reversion_score: float  # -100 to +100
    volume_trend: str  # "up", "down", "flat"
    signal: str  # "strong_buy", "buy", "hold", "sell", "strong_sell"
    confidence: float
    # Technical indicators
    rsi_7: float = 50.0        # RSI(7) — short-term overbought/oversold
    rsi_14: float = 50.0       # RSI(14) — standard
    atr_14: float = 0.0        # ATR(14) in price units
    atr_pct: float = 0.0       # ATR as % of price
    vwap: float = 0.0          # Session VWAP
    vwap_deviation_pct: float = 0.0  # % above/below VWAP
    bb_upper: float = 0.0      # Bollinger upper band (20,2)
    bb_middle: float = 0.0     # Bollinger middle (SMA20)
    bb_lower: float = 0.0      # Bollinger lower band
    bb_width: float = 0.0      # Band width (volatility measure)
    bb_squeeze: bool = False   # True if BB width at 10h low (squeeze)
    # Hull Moving Average — smoother trend detection
    hma_16: float = 0.0           # HMA(16) value
    hma_slope: float = 0.0        # HMA slope as % change
    hma_trend: str = "flat"       # "bullish", "bearish", "flat"
    # ADX — trend strength
    adx_14: float = 0.0           # ADX(14) — 0=no trend, 25+=trending, 40+=strong
    plus_di: float = 0.0          # +DI — bullish directional
    minus_di: float = 0.0         # -DI — bearish directional
    is_trending: bool = False     # ADX > 25
    # RSI Divergence — reversal detection
    rsi_divergence: str = "none"    # "bullish", "bearish", "none"
    rsi_div_strength: float = 0.0   # 0.0-1.0 strength
    # Volume indicators — confirms whether moves are real
    obv_slope: float = 0.0           # OBV trend direction (normalized)
    obv_divergence: str = "none"     # "bullish", "bearish", "none"
    mfi_14: float = 50.0             # Money Flow Index (volume-weighted RSI)
    cmf_21: float = 0.0              # Chaikin Money Flow (-1 to +1)
    vwma_20: float = 0.0             # Volume Weighted MA
    vwma_vs_sma: float = 0.0         # VWMA - SMA spread (volume confirmation)
    # Trend indicators
    supertrend: float = 0.0          # Supertrend value
    supertrend_direction: int = 1    # 1=bullish, -1=bearish
    supertrend_flip: bool = False    # True if direction just changed
    stoch_rsi_k: float = 50.0       # Stochastic RSI %K (0-100)
    stoch_rsi_d: float = 50.0       # Stochastic RSI %D (0-100)
    cci_20: float = 0.0              # CCI(20) — >100 strong up, <-100 strong down
    # Squeeze detection (enhanced)
    ttm_squeeze: bool = False        # True if BB inside Keltner (tighter than bb_squeeze)
    ttm_momentum: float = 0.0       # Squeeze momentum direction


@dataclass
class PatternResult:
    pattern: str          # e.g. "double_bottom", "head_shoulders"
    direction: str        # "bullish" or "bearish"
    signal: str           # human-readable summary
    confidence: float     # 0.0-1.0
    timeframe: str        # "1h", "4h", etc.
    strength: str = ""    # "strong", "moderate", "weak"
    detail: str = ""      # extra context
    target_pct: float = 0 # estimated target move %
    pivots: list = field(default_factory=list)  # key price levels

    def to_dict(self) -> dict:
        d = {
            "type": f"chart_{self.pattern}",
            "direction": self.direction,
            "signal": self.signal,
            "confidence": round(self.confidence, 3),
            "timeframe": self.timeframe,
            "strength": self.strength,
        }
        if self.detail:
            d["detail"] = self.detail
        if self.target_pct:
            d["target_pct"] = round(self.target_pct, 2)
        return d
