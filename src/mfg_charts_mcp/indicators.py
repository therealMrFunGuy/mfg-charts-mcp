"""
Chain-agnostic pure TA indicator functions.

These 22 technical analysis indicators are pure functions with no dependencies on
Solana, Jupiter, Redis, or any other infrastructure. They operate on generic OHLCV
candle data (any object with .open, .high, .low, .close, .volume attributes)
and can be reused across any financial instrument.

Indicators included:
  - RSI (7, 14), ATR, VWAP, Bollinger Bands, EMA, WMA, HMA
  - ADX (+DI/-DI), RSI Divergence detection
  - OBV, MFI, CMF, VWMA (volume-based)
  - Supertrend, Stochastic RSI, CCI, TTM Squeeze (trend-based)
  - Composite signal generator with cross-indicator confluence scoring

Entry point: compute_all_metrics(symbol, candles, current_price, get_price_at_fn)
"""

from typing import Optional

from .models import Candle, TokenMetrics


# ── Core indicators ──────────────────────────────────────────────────────────


def compute_rsi(candles: list, period: int = 14) -> float:
    """Compute RSI from candle closes."""
    if len(candles) < period + 1:
        return 50.0
    closes = [c.close for c in candles[-(period + 1):]]
    gains, losses = [], []
    for i in range(1, len(closes)):
        delta = closes[i] - closes[i - 1]
        gains.append(max(delta, 0))
        losses.append(max(-delta, 0))
    avg_gain = sum(gains) / period
    avg_loss = sum(losses) / period
    if avg_loss == 0:
        return 100.0
    rs = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))


def compute_atr(candles: list, period: int = 14) -> float:
    """Compute Average True Range from candles."""
    if len(candles) < period + 1:
        return 0.0
    trs = []
    for i in range(1, len(candles)):
        c = candles[i]
        prev_close = candles[i - 1].close
        tr = max(c.high - c.low, abs(c.high - prev_close), abs(c.low - prev_close))
        trs.append(tr)
    if len(trs) < period:
        return sum(trs) / len(trs) if trs else 0.0
    return sum(trs[-period:]) / period


def compute_vwap(candles: list, lookback: int = 60) -> float:
    """Compute VWAP using volume (last N candles)."""
    recent = candles[-lookback:] if len(candles) > lookback else candles
    if not recent:
        return 0.0
    total_pv = sum(((c.high + c.low + c.close) / 3) * c.volume for c in recent)
    total_vol = sum(c.volume for c in recent)
    return total_pv / total_vol if total_vol > 0 else recent[-1].close


def compute_bollinger(candles: list, period: int = 20, std_mult: float = 2.0) -> tuple[float, float, float, float, bool]:
    """Compute Bollinger Bands. Returns (upper, middle, lower, width, is_squeeze)."""
    if len(candles) < period:
        if candles:
            p = candles[-1].close
            return p, p, p, 0.0, False
        return 0, 0, 0, 0, False
    closes = [c.close for c in candles[-period:]]
    middle = sum(closes) / period
    if middle == 0:
        return 0, 0, 0, 0, False
    variance = sum((c - middle) ** 2 for c in closes) / period
    std = variance ** 0.5
    upper = middle + std_mult * std
    lower = middle - std_mult * std
    width = (upper - lower) / middle if middle > 0 else 0

    # Squeeze detection: check if current width is near 10-hour (120 candle) low
    is_squeeze = False
    if len(candles) >= 120:
        widths = []
        for i in range(max(0, len(candles) - 120), len(candles) - period + 1):
            chunk = [c.close for c in candles[i:i + period]]
            m = sum(chunk) / period
            if m > 0:
                s = (sum((c - m) ** 2 for c in chunk) / period) ** 0.5
                w = (2 * std_mult * s) / m
                widths.append(w)
        if widths:
            min_width = min(widths)
            is_squeeze = width <= min_width * 1.05

    return upper, middle, lower, width, is_squeeze


def compute_ema(candles: list, period: int) -> float:
    """Compute EMA of closes."""
    if not candles:
        return 0.0
    if len(candles) < period:
        return sum(c.close for c in candles) / len(candles)
    multiplier = 2 / (period + 1)
    ema = sum(c.close for c in candles[:period]) / period
    for c in candles[period:]:
        ema = (c.close - ema) * multiplier + ema
    return ema


def compute_wma(values: list[float], period: int) -> float:
    """Compute Weighted Moving Average."""
    if len(values) < period:
        return sum(values) / len(values) if values else 0.0
    chunk = values[-period:]
    weights = list(range(1, period + 1))
    return sum(v * w for v, w in zip(chunk, weights)) / sum(weights)


def compute_hma(candles: list, period: int = 16) -> tuple[float, float, str]:
    """Compute Hull Moving Average. Returns (hma, slope_pct, trend)."""
    min_len = period + int(period ** 0.5)
    if len(candles) < min_len:
        return 0.0, 0.0, "flat"
    closes = [c.close for c in candles]
    half = period // 2
    sqrt_p = max(int(period ** 0.5), 2)

    # Build diff series: 2*WMA(half) - WMA(period) for each position
    diff_series = []
    for i in range(period, len(closes) + 1):
        chunk = closes[i - period:i]
        wma_full = compute_wma(chunk, period)
        wma_half = compute_wma(chunk[-half:], half)
        diff_series.append(2 * wma_half - wma_full)

    if len(diff_series) < sqrt_p + 1:
        return 0.0, 0.0, "flat"

    # HMA = WMA(sqrt(period)) of diff series
    hma = compute_wma(diff_series, sqrt_p)
    hma_prev = compute_wma(diff_series[:-1], sqrt_p)

    slope = ((hma - hma_prev) / hma_prev * 100) if hma_prev != 0 else 0
    if slope > 0.01:
        trend = "bullish"
    elif slope < -0.01:
        trend = "bearish"
    else:
        trend = "flat"
    return hma, round(slope, 4), trend


def compute_adx(candles: list, period: int = 14) -> tuple[float, float, float]:
    """Compute ADX, +DI, -DI using Wilder's smoothing. Returns (adx, plus_di, minus_di)."""
    if len(candles) < 2 * period + 1:
        return 0.0, 0.0, 0.0

    plus_dm_list, minus_dm_list, tr_list = [], [], []
    for i in range(1, len(candles)):
        high, low = candles[i].high, candles[i].low
        prev_high, prev_low = candles[i - 1].high, candles[i - 1].low
        prev_close = candles[i - 1].close

        up = high - prev_high
        down = prev_low - low
        plus_dm_list.append(up if up > down and up > 0 else 0)
        minus_dm_list.append(down if down > up and down > 0 else 0)
        tr_list.append(max(high - low, abs(high - prev_close), abs(low - prev_close)))

    if len(tr_list) < 2 * period:
        return 0.0, 0.0, 0.0

    # Wilder's smoothing: first value = sum of first `period`
    sm_plus_dm = sum(plus_dm_list[:period])
    sm_minus_dm = sum(minus_dm_list[:period])
    sm_tr = sum(tr_list[:period])

    dx_list = []
    for i in range(period, len(tr_list)):
        sm_plus_dm = sm_plus_dm - sm_plus_dm / period + plus_dm_list[i]
        sm_minus_dm = sm_minus_dm - sm_minus_dm / period + minus_dm_list[i]
        sm_tr = sm_tr - sm_tr / period + tr_list[i]

        if sm_tr == 0:
            continue
        plus_di = (sm_plus_dm / sm_tr) * 100
        minus_di = (sm_minus_dm / sm_tr) * 100
        di_sum = plus_di + minus_di
        dx = (abs(plus_di - minus_di) / di_sum * 100) if di_sum > 0 else 0
        dx_list.append((dx, plus_di, minus_di))

    if len(dx_list) < period:
        if dx_list:
            last = dx_list[-1]
            return round(last[0], 1), round(last[1], 1), round(last[2], 1)
        return 0.0, 0.0, 0.0

    # ADX = Wilder's smooth of DX
    adx = sum(d[0] for d in dx_list[:period]) / period
    for i in range(period, len(dx_list)):
        adx = (adx * (period - 1) + dx_list[i][0]) / period

    final_plus_di = dx_list[-1][1]
    final_minus_di = dx_list[-1][2]
    return round(adx, 1), round(final_plus_di, 1), round(final_minus_di, 1)


def detect_rsi_divergence(candles: list, rsi_period: int = 14, lookback: int = 30) -> tuple[str, float]:
    """Detect RSI divergence. Returns (type, strength) where type is 'bullish', 'bearish', or 'none'."""
    needed = rsi_period + lookback + 5
    if len(candles) < needed:
        return "none", 0.0

    window = candles[-needed:]
    closes = [c.close for c in window]

    # Compute rolling RSI for each position in the lookback window
    rsi_values = []
    for i in range(rsi_period + 1, len(closes) + 1):
        chunk = closes[i - rsi_period - 1:i]
        gains, losses = [], []
        for j in range(1, len(chunk)):
            d = chunk[j] - chunk[j - 1]
            gains.append(max(d, 0))
            losses.append(max(-d, 0))
        ag = sum(gains) / rsi_period
        al = sum(losses) / rsi_period
        rsi_values.append(100 - (100 / (1 + ag / al)) if al > 0 else 100.0)

    if len(rsi_values) < 10:
        return "none", 0.0

    price_window = closes[-(len(rsi_values)):]

    # Find local lows (for bullish divergence) and highs (for bearish)
    margin = 2
    lows, highs = [], []
    for i in range(margin, len(price_window) - margin):
        if all(price_window[i] <= price_window[i + d] for d in range(-margin, margin + 1) if d != 0):
            lows.append(i)
        if all(price_window[i] >= price_window[i + d] for d in range(-margin, margin + 1) if d != 0):
            highs.append(i)

    # Bullish: price lower low, RSI higher low
    best_bull = 0.0
    for j in range(1, len(lows)):
        i1, i2 = lows[j - 1], lows[j]
        if price_window[i2] < price_window[i1] and rsi_values[i2] > rsi_values[i1]:
            # Strength: RSI divergence magnitude * recency
            rsi_diff = rsi_values[i2] - rsi_values[i1]
            recency = 1.0 - (len(price_window) - i2) / len(price_window)
            strength = min(rsi_diff / 15 * recency, 1.0)
            best_bull = max(best_bull, strength)

    # Bearish: price higher high, RSI lower high
    best_bear = 0.0
    for j in range(1, len(highs)):
        i1, i2 = highs[j - 1], highs[j]
        if price_window[i2] > price_window[i1] and rsi_values[i2] < rsi_values[i1]:
            rsi_diff = rsi_values[i1] - rsi_values[i2]
            recency = 1.0 - (len(price_window) - i2) / len(price_window)
            strength = min(rsi_diff / 15 * recency, 1.0)
            best_bear = max(best_bear, strength)

    if best_bull > 0.3 and best_bull >= best_bear:
        return "bullish", round(best_bull, 2)
    if best_bear > 0.3 and best_bear > best_bull:
        return "bearish", round(best_bear, 2)
    return "none", 0.0


# ── Volume-based indicators ─────────────────────────────────────────────────


def compute_obv(candles: list, lookback: int = 30) -> tuple[float, str]:
    """On-Balance Volume — cumulative volume flow.

    Returns (slope_normalized, divergence).
    slope_normalized: rate of OBV change over lookback, normalized by volume.
    divergence: 'bullish' if price down but OBV up, 'bearish' if price up but OBV down.
    """
    if len(candles) < lookback + 1:
        return 0.0, "none"
    window = candles[-(lookback + 1):]
    obv = [0.0]
    for i in range(1, len(window)):
        if window[i].close > window[i - 1].close:
            obv.append(obv[-1] + window[i].volume)
        elif window[i].close < window[i - 1].close:
            obv.append(obv[-1] - window[i].volume)
        else:
            obv.append(obv[-1])

    # OBV slope: compare recent half vs earlier half
    mid = len(obv) // 2
    early_avg = sum(obv[:mid]) / mid if mid > 0 else 0
    late_avg = sum(obv[mid:]) / (len(obv) - mid) if (len(obv) - mid) > 0 else 0
    total_vol = sum(c.volume for c in window[1:]) or 1
    slope = (late_avg - early_avg) / (total_vol / len(window))

    # Divergence: compare price direction vs OBV direction
    price_change = window[-1].close - window[0].close
    obv_change = obv[-1] - obv[0]
    divergence = "none"
    if price_change < 0 and obv_change > 0:
        divergence = "bullish"  # Price down, volume accumulating
    elif price_change > 0 and obv_change < 0:
        divergence = "bearish"  # Price up, volume distributing

    return round(slope, 3), divergence


def compute_mfi(candles: list, period: int = 14) -> float:
    """Money Flow Index — volume-weighted RSI (0-100).

    Uses typical price * volume as money flow proxy.
    """
    if len(candles) < period + 1:
        return 50.0
    window = candles[-(period + 1):]
    pos_flow = 0.0
    neg_flow = 0.0
    for i in range(1, len(window)):
        tp = (window[i].high + window[i].low + window[i].close) / 3
        prev_tp = (window[i - 1].high + window[i - 1].low + window[i - 1].close) / 3
        raw_flow = tp * max(window[i].volume, 1)
        if tp > prev_tp:
            pos_flow += raw_flow
        elif tp < prev_tp:
            neg_flow += raw_flow
    if neg_flow == 0:
        return 100.0
    ratio = pos_flow / neg_flow
    return round(100 - (100 / (1 + ratio)), 1)


def compute_cmf(candles: list, period: int = 21) -> float:
    """Chaikin Money Flow — buying/selling pressure (-1 to +1).

    Measures whether closes are near highs (buying) or lows (selling),
    weighted by volume.
    """
    if len(candles) < period:
        return 0.0
    window = candles[-period:]
    mfv_sum = 0.0
    vol_sum = 0.0
    for c in window:
        hl_range = c.high - c.low
        if hl_range > 0:
            mf_multiplier = ((c.close - c.low) - (c.high - c.close)) / hl_range
        else:
            mf_multiplier = 0.0
        vol = max(c.volume, 1)
        mfv_sum += mf_multiplier * vol
        vol_sum += vol
    return round(mfv_sum / vol_sum, 4) if vol_sum > 0 else 0.0


def compute_vwma(candles: list, period: int = 20) -> tuple[float, float]:
    """Volume Weighted Moving Average.

    Returns (vwma, vwma_minus_sma).
    VWMA > SMA means heavy volume on up candles (bullish confirmation).
    """
    if len(candles) < period:
        return 0.0, 0.0
    window = candles[-period:]
    pv_sum = sum(c.close * max(c.volume, 1) for c in window)
    v_sum = sum(max(c.volume, 1) for c in window)
    vwma = pv_sum / v_sum if v_sum > 0 else 0.0
    sma = sum(c.close for c in window) / period
    spread = ((vwma - sma) / sma * 100) if sma > 0 else 0.0
    return round(vwma, 8), round(spread, 3)


# ── Trend indicators ────────────────────────────────────────────────────────


def compute_supertrend(candles: list, period: int = 10,
                       multiplier: float = 3.0) -> tuple[float, int, bool]:
    """Supertrend — trend direction with dynamic trailing stop.

    Returns (supertrend_value, direction, just_flipped).
    direction: 1 = bullish (price above supertrend), -1 = bearish.
    """
    if len(candles) < period + 1:
        return 0.0, 1, False

    atr = compute_atr(candles, period)
    if atr <= 0:
        return 0.0, 1, False

    # Compute final bands with clamping
    prev_upper = float('inf')
    prev_lower = 0.0
    prev_st = 0.0
    prev_dir = 1
    direction = 1
    supertrend = 0.0

    for i in range(period, len(candles)):
        hl2 = (candles[i].high + candles[i].low) / 2
        # Recompute ATR for this position
        local_atr = compute_atr(candles[:i + 1], period)
        basic_upper = hl2 + multiplier * local_atr
        basic_lower = hl2 - multiplier * local_atr

        # Clamp bands
        final_upper = basic_upper
        if basic_upper < prev_upper or candles[i - 1].close > prev_upper:
            final_upper = basic_upper
        else:
            final_upper = prev_upper

        final_lower = basic_lower
        if basic_lower > prev_lower or candles[i - 1].close < prev_lower:
            final_lower = basic_lower
        else:
            final_lower = prev_lower

        # Determine direction
        if prev_st == prev_upper:
            if candles[i].close <= final_upper:
                supertrend = final_upper
                direction = -1
            else:
                supertrend = final_lower
                direction = 1
        else:
            if candles[i].close >= final_lower:
                supertrend = final_lower
                direction = 1
            else:
                supertrend = final_upper
                direction = -1

        prev_upper = final_upper
        prev_lower = final_lower
        prev_dir = direction
        prev_st = supertrend

    # Check if direction just flipped (compare last 2 iterations)
    flipped = False
    if len(candles) > period + 1:
        prev_close = candles[-2].close
        if direction == 1 and prev_close < prev_lower:
            flipped = True
        elif direction == -1 and prev_close > prev_upper:
            flipped = True

    return round(supertrend, 8), direction, flipped


def compute_stoch_rsi(candles: list, rsi_period: int = 14,
                      stoch_period: int = 14, k_smooth: int = 3,
                      d_smooth: int = 3) -> tuple[float, float]:
    """Stochastic RSI — applies Stochastic formula to RSI values.

    Returns (%K, %D) in range 0-100.
    More sensitive than raw RSI for detecting OB/OS extremes.
    """
    needed = rsi_period + stoch_period + k_smooth + d_smooth
    if len(candles) < needed:
        return 50.0, 50.0

    # Compute RSI series
    closes = [c.close for c in candles]
    rsi_series = []
    for i in range(rsi_period + 1, len(closes) + 1):
        segment = closes[i - rsi_period - 1:i]
        gains = []
        losses = []
        for j in range(1, len(segment)):
            diff = segment[j] - segment[j - 1]
            gains.append(max(diff, 0))
            losses.append(max(-diff, 0))
        avg_gain = sum(gains) / len(gains)
        avg_loss = sum(losses) / len(losses)
        if avg_loss == 0:
            rsi_series.append(100.0)
        else:
            rs = avg_gain / avg_loss
            rsi_series.append(100 - 100 / (1 + rs))

    if len(rsi_series) < stoch_period:
        return 50.0, 50.0

    # Apply Stochastic to RSI
    stoch_values = []
    for i in range(stoch_period - 1, len(rsi_series)):
        window = rsi_series[i - stoch_period + 1:i + 1]
        low_rsi = min(window)
        high_rsi = max(window)
        if high_rsi - low_rsi == 0:
            stoch_values.append(50.0)
        else:
            stoch_values.append((rsi_series[i] - low_rsi) / (high_rsi - low_rsi) * 100)

    # Smooth %K
    if len(stoch_values) < k_smooth:
        return 50.0, 50.0
    k_values = []
    for i in range(k_smooth - 1, len(stoch_values)):
        k_values.append(sum(stoch_values[i - k_smooth + 1:i + 1]) / k_smooth)

    # Smooth %D
    if len(k_values) < d_smooth:
        return round(k_values[-1], 1), round(k_values[-1], 1)
    d_val = sum(k_values[-d_smooth:]) / d_smooth

    return round(k_values[-1], 1), round(d_val, 1)


# Alias for server.py compatibility
def compute_stochastic_rsi(candles: list, period: int = 14) -> tuple[float, float]:
    """Wrapper that calls compute_stoch_rsi with default smoothing."""
    return compute_stoch_rsi(candles, rsi_period=period)


def compute_cci(candles: list, period: int = 20) -> float:
    """Commodity Channel Index — cyclical momentum.

    CCI > +100 = strong uptrend, CCI < -100 = strong downtrend.
    CCI > +200 or < -200 = extreme, likely reversal.
    """
    if len(candles) < period:
        return 0.0
    window = candles[-period:]
    tp_values = [(c.high + c.low + c.close) / 3 for c in window]
    sma_tp = sum(tp_values) / period
    mean_dev = sum(abs(tp - sma_tp) for tp in tp_values) / period
    if mean_dev == 0:
        return 0.0
    return round((tp_values[-1] - sma_tp) / (0.015 * mean_dev), 1)


def compute_ttm_squeeze(candles: list, period: int = 20,
                        bb_mult: float = 2.0, kc_mult: float = 1.5) -> tuple[bool, float]:
    """TTM Squeeze — Bollinger Bands inside Keltner Channels detection.

    Returns (squeeze_on, momentum_value).
    squeeze_on: True when BB is inside KC (low volatility, breakout imminent).
    momentum: positive = bullish breakout direction, negative = bearish.
    """
    if len(candles) < period:
        return False, 0.0

    window = candles[-period:]
    closes = [c.close for c in window]
    sma = sum(closes) / period
    std_dev = (sum((c - sma) ** 2 for c in closes) / period) ** 0.5

    # BB bands
    bb_upper = sma + bb_mult * std_dev
    bb_lower = sma - bb_mult * std_dev

    # Keltner Channels (EMA + ATR)
    ema = compute_ema(candles, period)
    atr = compute_atr(candles, period)
    kc_upper = ema + kc_mult * atr
    kc_lower = ema - kc_mult * atr

    # Squeeze: BB inside KC
    squeeze_on = bb_lower > kc_lower and bb_upper < kc_upper

    # Momentum: linear regression of delta
    # delta = close - average of (highest_high/2 + lowest_low/2, sma)
    highs = [c.high for c in window]
    lows = [c.low for c in window]
    mid_hl = (max(highs) + min(lows)) / 2
    delta = closes[-1] - (mid_hl + sma) / 2

    return squeeze_on, round(delta, 8)


# ── Signal generator ────────────────────────────────────────────────────────


def generate_signal(c1m, c5m, c15m, c1h, momentum, mean_rev, vol, vol_trend,
                    rsi_7=50, rsi_14=50, vwap_dev=0, bb_squeeze=False, atr_pct=0,
                    hma_trend="flat", adx=0, plus_di=0, minus_di=0,
                    rsi_divergence="none", rsi_div_strength=0,
                    obv_slope=0, obv_divergence="none", mfi=50, cmf=0,
                    vwma_vs_sma=0, supertrend_dir=1, supertrend_flip=False,
                    stoch_k=50, stoch_d=50, cci=0,
                    ttm_squeeze=False, ttm_momentum=0):
    """Generate a trading signal from metrics including RSI, VWAP, BB.

    Scoring is designed to fire in NORMAL markets, not just extremes.
    Sideways/range-bound markets should produce buy signals near support
    and sell signals near resistance.
    """
    score = 0.0

    # ── RSI component (weight: 25%) ──
    if rsi_7 < 20:
        score += 25  # deeply oversold — strong buy
    elif rsi_7 < 30:
        score += 20  # oversold
    elif rsi_7 < 40:
        score += 10  # approaching oversold — opportunity zone
    elif rsi_7 > 80:
        score -= 25  # deeply overbought — strong sell
    elif rsi_7 > 70:
        score -= 20  # overbought
    elif rsi_7 > 60:
        score -= 8   # approaching overbought

    # ── VWAP mean reversion (weight: 25%) ──
    if vwap_dev < -2.0:
        score += 25  # well below VWAP — strong buy zone
    elif vwap_dev < -1.0:
        score += 15
    elif vwap_dev < -0.3:
        score += 8   # slightly below VWAP — mild buy
    elif vwap_dev > 2.0:
        score -= 25  # well above VWAP — sell zone
    elif vwap_dev > 1.0:
        score -= 15
    elif vwap_dev > 0.3:
        score -= 8   # slightly above VWAP — mild sell

    # ── Bollinger Band squeeze breakout (weight: 15%) ──
    if bb_squeeze:
        if c1m > 0.1 or c5m > 0.2:
            score += 15  # squeeze breaking upward
        elif c1m < -0.1 or c5m < -0.2:
            score -= 15  # squeeze breaking downward
        else:
            score += 5   # squeeze itself is a buy setup (volatility expansion coming)

    # ── Momentum (weight: 20%) ──
    if momentum > 12:
        score += 20
    elif momentum > 5:
        score += 12
    elif momentum > 2:
        score += 5   # mild positive momentum
    elif momentum < -12:
        score -= 20
    elif momentum < -5:
        score -= 12
    elif momentum < -2:
        score -= 5

    # ── Short-term price action (weight: 10%) ──
    if c1m > 0.3:
        score += 10
    elif c1m > 0.1:
        score += 5
    elif c1m < -0.3:
        score -= 10
    elif c1m < -0.1:
        score -= 5

    # ── Volume confirmation (weight: 5%) ──
    if vol_trend == "up":
        score += 5
    elif vol_trend == "down":
        score -= 3

    # ── Volatility filter ──
    vol_penalty = 1.0
    if atr_pct > 5.0:
        vol_penalty = 0.7  # extreme volatility
    elif atr_pct > 3.0:
        vol_penalty = 0.85

    # ── Confluence bonuses ──
    if rsi_7 < 35 and vwap_dev < -0.5:
        score += 10  # RSI + VWAP both say buy
    elif rsi_7 > 65 and vwap_dev > 0.5:
        score -= 10  # both say sell

    # BB squeeze + RSI oversold = strong mean reversion
    if bb_squeeze and rsi_7 < 40:
        score += 8

    # ── Hull MA trend (weight: 10%) ──
    if hma_trend == "bullish":
        score += 10
    elif hma_trend == "bearish":
        score -= 10

    # ── ADX trend strength filter ──
    if adx > 0:
        if adx < 20:
            # No trend — dampen all signals by 30% (choppy market)
            score *= 0.7
        elif adx > 25:
            # Confirmed trend — amplify directional signals
            if plus_di > minus_di:
                score += 8  # bullish trend confirmed
            else:
                score -= 8  # bearish trend confirmed
        if adx > 40:
            # Strong trend — boost momentum component
            if plus_di > minus_di and momentum > 0:
                score += 5
            elif minus_di > plus_di and momentum < 0:
                score -= 5

    # ── RSI divergence (weight: 12%) ──
    if rsi_divergence == "bullish" and rsi_div_strength > 0.3:
        score += 12 * rsi_div_strength
    elif rsi_divergence == "bearish" and rsi_div_strength > 0.3:
        score -= 12 * rsi_div_strength

    # ── Volume indicators (weight: 15%) ──
    # OBV divergence — leading indicator of smart money
    if obv_divergence == "bullish":
        score += 12
    elif obv_divergence == "bearish":
        score -= 12
    # OBV slope confirms trend
    if obv_slope > 0.5:
        score += 5
    elif obv_slope < -0.5:
        score -= 5

    # MFI — volume-weighted RSI, catches fake pumps
    if mfi < 20:
        score += 10  # oversold with volume
    elif mfi < 30:
        score += 5
    elif mfi > 80:
        score -= 10  # overbought with volume
    elif mfi > 70:
        score -= 5

    # CMF — buying/selling pressure
    if cmf > 0.15:
        score += 8   # strong buying pressure
    elif cmf > 0.05:
        score += 4
    elif cmf < -0.15:
        score -= 8   # strong selling pressure
    elif cmf < -0.05:
        score -= 4

    # VWMA vs SMA — volume confirmation of trend
    if vwma_vs_sma > 0.1:
        score += 4   # volume confirming upward price action
    elif vwma_vs_sma < -0.1:
        score -= 4   # volume confirming downward action

    # ── Supertrend (weight: 10%) ──
    if supertrend_flip:
        if supertrend_dir == 1:
            score += 12  # Bullish flip — strong buy signal
        else:
            score -= 12  # Bearish flip — strong sell signal
    elif supertrend_dir == 1:
        score += 5   # In uptrend
    else:
        score -= 5   # In downtrend

    # ── Stochastic RSI (weight: 8%) ──
    if stoch_k < 20 and stoch_d < 20:
        score += 8   # Deeply oversold
    elif stoch_k < 20:
        score += 5
    elif stoch_k > 80 and stoch_d > 80:
        score -= 8   # Deeply overbought
    elif stoch_k > 80:
        score -= 5
    # K crossing above D in oversold zone = buy signal
    if stoch_k > stoch_d and stoch_k < 30:
        score += 6
    elif stoch_k < stoch_d and stoch_k > 70:
        score -= 6

    # ── CCI (weight: 5%) ──
    if cci < -100:
        score += 5   # Oversold / strong downtrend reversal zone
    elif cci > 100:
        score -= 5   # Overbought / strong uptrend exhaustion
    if cci < -200 or cci > 200:
        # Extreme — high probability reversal
        score += 5 if cci < 0 else -5

    # ── TTM Squeeze (weight: 8%) ──
    if ttm_squeeze:
        if ttm_momentum > 0:
            score += 8   # Squeeze + bullish momentum = breakout up
        elif ttm_momentum < 0:
            score -= 8   # Squeeze + bearish momentum = breakout down
        else:
            score += 3   # Squeeze building — volatility expansion coming

    # ── Cross-indicator confluence bonuses ──
    # Bullish divergence + below VWAP = high-probability reversal
    if rsi_divergence == "bullish" and vwap_dev < -0.5:
        score += 8
    # HMA bullish + RSI recovering from oversold
    if hma_trend == "bullish" and rsi_7 < 40:
        score += 5
    # Volume confirms trend: OBV + CMF + price all agree
    if obv_slope > 0.3 and cmf > 0.05 and c5m > 0:
        score += 8  # Triple volume confirmation bullish
    elif obv_slope < -0.3 and cmf < -0.05 and c5m < 0:
        score -= 8  # Triple volume confirmation bearish
    # Supertrend + Stochastic RSI alignment
    if supertrend_dir == 1 and stoch_k < 30:
        score += 6  # Uptrend + oversold = pullback buy
    elif supertrend_dir == -1 and stoch_k > 70:
        score -= 6  # Downtrend + overbought = rally sell
    # Squeeze firing with volume
    if ttm_squeeze and cmf > 0.10 and obv_slope > 0:
        score += 6  # Squeeze + money flowing in

    # Map score to signal — normalize against wider scoring range
    confidence = min(abs(score) / 100, 1.0) * vol_penalty
    if score > 40:
        return "strong_buy", confidence
    elif score > 20:
        return "buy", confidence
    elif score < -40:
        return "strong_sell", confidence
    elif score < -20:
        return "sell", confidence
    else:
        return "hold", min(confidence * 0.5 + 0.1, 0.5)


# ── Main entry point ────────────────────────────────────────────────────────


def compute_all_metrics(symbol: str, candles: list, current_price: float,
                        get_price_at_fn=None) -> Optional[TokenMetrics]:
    """Compute all 22 TA indicators and return a TokenMetrics for the given symbol.

    Args:
        symbol: Token symbol (e.g. "SOL", "ETH").
        candles: List of OHLCV candle objects (.open, .high, .low, .close, .volume).
        current_price: Current price of the token in USD.
        get_price_at_fn: Optional callable(seconds_ago) -> float|None that returns
                         the historical price N seconds ago. If None, current_price
                         is used for all historical lookbacks.

    Returns:
        TokenMetrics with all indicators populated, or None if current_price <= 0.
    """
    if not current_price or current_price <= 0:
        return None

    if get_price_at_fn is None:
        def get_price_at_fn(seconds_ago):
            return None

    p1m = get_price_at_fn(60) or current_price
    p5m = get_price_at_fn(300) or current_price
    p15m = get_price_at_fn(900) or current_price
    p1h = get_price_at_fn(3600) or current_price

    # Use only last 200 candles for indicator computation (longest lookback ~50)
    candles = candles[-200:] if len(candles) > 200 else candles

    def pct_change(old, new):
        return ((new - old) / old * 100) if old > 0 else 0

    c1m = pct_change(p1m, current_price)
    c5m = pct_change(p5m, current_price)
    c15m = pct_change(p15m, current_price)
    c1h = pct_change(p1h, current_price)

    # Volatility: std dev of 1-minute returns over last 5 candles
    returns_1m = []
    if len(candles) >= 2:
        for i in range(max(0, len(candles) - 6), len(candles) - 1):
            if candles[i].close > 0:
                ret = (candles[i + 1].close - candles[i].close) / candles[i].close * 100
                returns_1m.append(ret)

    vol_5m = 0.0
    if returns_1m:
        mean_ret = sum(returns_1m) / len(returns_1m)
        vol_5m = (sum((r - mean_ret) ** 2 for r in returns_1m) / len(returns_1m)) ** 0.5

    # Momentum score: weighted combination of timeframe changes
    momentum = (c1m * 3 + c5m * 2 + c15m * 1) / 6 * 20
    momentum = max(-100, min(100, momentum))

    # Mean reversion: if price deviated significantly, expect reversion
    mean_rev = 0.0
    if len(candles) >= 15:
        avg_15 = sum(c.close for c in candles[-15:]) / 15
        deviation = (current_price - avg_15) / avg_15 * 100
        mean_rev = -deviation * 10  # higher deviation = stronger reversion signal
        mean_rev = max(-100, min(100, mean_rev))

    # Volume trend from volume in candles
    vol_trend = "flat"
    if len(candles) >= 3:
        recent_vol = sum(c.volume for c in candles[-3:])
        older_vol = sum(c.volume for c in candles[-6:-3]) if len(candles) >= 6 else recent_vol
        if older_vol > 0:
            vol_change = (recent_vol - older_vol) / older_vol
            if vol_change > 0.2:
                vol_trend = "up"
            elif vol_change < -0.2:
                vol_trend = "down"

    # ── Technical indicators ──
    rsi_7 = compute_rsi(candles, 7) if len(candles) >= 8 else 50.0
    rsi_14 = compute_rsi(candles, 14) if len(candles) >= 15 else 50.0
    atr_14 = compute_atr(candles, 14)
    atr_pct = (atr_14 / current_price * 100) if current_price > 0 else 0
    vwap = compute_vwap(candles, 60)
    vwap_dev = ((current_price - vwap) / vwap * 100) if vwap > 0 else 0
    bb_upper, bb_middle, bb_lower, bb_width, bb_squeeze = compute_bollinger(candles, 20, 2.0)

    # ── New indicators: HMA, ADX, RSI divergence ──
    hma_16, hma_slope, hma_trend = compute_hma(candles, 16) if len(candles) >= 20 else (0.0, 0.0, "flat")
    adx_14, plus_di, minus_di = compute_adx(candles, 14) if len(candles) >= 29 else (0.0, 0.0, 0.0)
    is_trending = adx_14 > 25
    rsi_divergence, rsi_div_strength = detect_rsi_divergence(candles, 14, 30) if len(candles) >= 49 else ("none", 0.0)

    # ── Volume-based indicators ──
    obv_slope, obv_divergence = compute_obv(candles, 30) if len(candles) >= 31 else (0.0, "none")
    mfi_14 = compute_mfi(candles, 14) if len(candles) >= 15 else 50.0
    cmf_21 = compute_cmf(candles, 21) if len(candles) >= 21 else 0.0
    vwma_20, vwma_vs_sma = compute_vwma(candles, 20) if len(candles) >= 20 else (0.0, 0.0)

    # ── Trend indicators ──
    st_val, st_dir, st_flip = compute_supertrend(candles, 10, 3.0) if len(candles) >= 12 else (0.0, 1, False)
    stoch_k, stoch_d = compute_stoch_rsi(candles) if len(candles) >= 40 else (50.0, 50.0)
    cci_20 = compute_cci(candles, 20) if len(candles) >= 20 else 0.0
    ttm_sq, ttm_mom = compute_ttm_squeeze(candles, 20) if len(candles) >= 20 else (False, 0.0)

    # Generate signal with all indicators
    signal, confidence = generate_signal(
        c1m, c5m, c15m, c1h, momentum, mean_rev, vol_5m, vol_trend,
        rsi_7=rsi_7, rsi_14=rsi_14, vwap_dev=vwap_dev,
        bb_squeeze=bb_squeeze, atr_pct=atr_pct,
        hma_trend=hma_trend, adx=adx_14, plus_di=plus_di, minus_di=minus_di,
        rsi_divergence=rsi_divergence, rsi_div_strength=rsi_div_strength,
        obv_slope=obv_slope, obv_divergence=obv_divergence, mfi=mfi_14, cmf=cmf_21,
        vwma_vs_sma=vwma_vs_sma, supertrend_dir=st_dir, supertrend_flip=st_flip,
        stoch_k=stoch_k, stoch_d=stoch_d, cci=cci_20,
        ttm_squeeze=ttm_sq, ttm_momentum=ttm_mom,
    )

    return TokenMetrics(
        symbol=symbol, current_price=current_price,
        price_1m_ago=p1m, price_5m_ago=p5m,
        price_15m_ago=p15m, price_1h_ago=p1h,
        change_1m_pct=c1m, change_5m_pct=c5m,
        change_15m_pct=c15m, change_1h_pct=c1h,
        volatility_5m=vol_5m, momentum_score=momentum,
        mean_reversion_score=mean_rev, volume_trend=vol_trend,
        signal=signal, confidence=confidence,
        rsi_7=round(rsi_7, 1), rsi_14=round(rsi_14, 1),
        atr_14=atr_14, atr_pct=round(atr_pct, 2),
        vwap=vwap, vwap_deviation_pct=round(vwap_dev, 2),
        bb_upper=bb_upper, bb_middle=bb_middle, bb_lower=bb_lower,
        bb_width=round(bb_width, 4), bb_squeeze=bb_squeeze,
        hma_16=round(hma_16, 8), hma_slope=hma_slope, hma_trend=hma_trend,
        adx_14=adx_14, plus_di=plus_di, minus_di=minus_di, is_trending=is_trending,
        rsi_divergence=rsi_divergence, rsi_div_strength=rsi_div_strength,
        obv_slope=obv_slope, obv_divergence=obv_divergence,
        mfi_14=mfi_14, cmf_21=cmf_21,
        vwma_20=vwma_20, vwma_vs_sma=vwma_vs_sma,
        supertrend=st_val, supertrend_direction=st_dir, supertrend_flip=st_flip,
        stoch_rsi_k=stoch_k, stoch_rsi_d=stoch_d,
        cci_20=cci_20,
        ttm_squeeze=ttm_sq, ttm_momentum=ttm_mom,
    )
