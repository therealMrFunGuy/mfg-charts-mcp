"""
Classical Chart Pattern Detection — standalone module.

Detects traditional chart patterns from OHLCV candle data:
  - Double Top / Double Bottom
  - Head & Shoulders / Inverse H&S
  - Ascending / Descending / Symmetrical Triangles
  - Bull / Bear Flags & Pennants
  - Rising / Falling Wedges
  - Support / Resistance Breakouts
  - Engulfing candles (bullish/bearish)
  - Doji / Hammer / Shooting Star
  - Three White Soldiers / Three Black Crows

Uses scipy-free peak/trough detection via local min/max scanning.
Works with any timeframe candles (1h recommended for swing, 4h for position).
"""

from __future__ import annotations

import math
from typing import Optional

from .models import PatternResult


# ── Utility functions ────────────────────────────────────────────────────────

def _find_peaks(closes: list[float], order: int = 5) -> list[int]:
    """Find local maxima indices. order = how many bars on each side to compare."""
    peaks = []
    for i in range(order, len(closes) - order):
        if all(closes[i] >= closes[i - j] for j in range(1, order + 1)) and \
           all(closes[i] >= closes[i + j] for j in range(1, order + 1)):
            peaks.append(i)
    return peaks


def _find_troughs(closes: list[float], order: int = 5) -> list[int]:
    """Find local minima indices."""
    troughs = []
    for i in range(order, len(closes) - order):
        if all(closes[i] <= closes[i - j] for j in range(1, order + 1)) and \
           all(closes[i] <= closes[i + j] for j in range(1, order + 1)):
            troughs.append(i)
    return troughs


def _pct_diff(a: float, b: float) -> float:
    """Percentage difference between two values."""
    if a == 0:
        return 0
    return abs(a - b) / abs(a) * 100


def _slope(vals: list[float]) -> float:
    """Simple linear slope over values (per-index change)."""
    if len(vals) < 2:
        return 0
    n = len(vals)
    x_mean = (n - 1) / 2
    y_mean = sum(vals) / n
    numer = sum((i - x_mean) * (vals[i] - y_mean) for i in range(n))
    denom = sum((i - x_mean) ** 2 for i in range(n))
    return numer / denom if denom else 0


def _normalize_slope(slope_val: float, price: float) -> float:
    """Normalize slope as % of price per bar."""
    if price == 0:
        return 0
    return slope_val / price * 100


# ── Pattern Detectors ────────────────────────────────────────────────────────

def detect_double_top(highs: list[float], closes: list[float], tf: str) -> Optional[PatternResult]:
    """Double top: two peaks at similar level with a valley between."""
    peaks = _find_peaks(highs, order=4)
    if len(peaks) < 2:
        return None

    # Check last two peaks
    for i in range(len(peaks) - 1, 0, -1):
        p2 = peaks[i]
        p1 = peaks[i - 1]
        if p2 - p1 < 5:  # Too close
            continue

        h1, h2 = highs[p1], highs[p2]
        diff = _pct_diff(h1, h2)
        if diff > 2.0:  # Peaks must be within 2%
            continue

        # Find the valley between peaks
        valley_slice = closes[p1:p2 + 1]
        valley_low = min(valley_slice)
        neckline_drop = (max(h1, h2) - valley_low) / max(h1, h2) * 100

        if neckline_drop < 2:  # Valley must be meaningful
            continue

        # Current price should be near or below the second peak
        current = closes[-1]
        if current > h2 * 1.01:  # Already broke above — invalidated
            continue

        conf = min(0.85, 0.5 + neckline_drop / 20)
        return PatternResult(
            pattern="double_top",
            direction="bearish",
            signal=f"Double top at {h1:.4g}/{h2:.4g}, neckline drop {neckline_drop:.1f}%",
            confidence=conf,
            timeframe=tf,
            strength="strong" if neckline_drop > 5 else "moderate",
            target_pct=-neckline_drop,
            pivots=[h1, h2, valley_low],
        )
    return None


def detect_double_bottom(lows: list[float], closes: list[float], tf: str) -> Optional[PatternResult]:
    """Double bottom: two troughs at similar level with a peak between."""
    troughs = _find_troughs(lows, order=4)
    if len(troughs) < 2:
        return None

    for i in range(len(troughs) - 1, 0, -1):
        t2 = troughs[i]
        t1 = troughs[i - 1]
        if t2 - t1 < 5:
            continue

        l1, l2 = lows[t1], lows[t2]
        diff = _pct_diff(l1, l2)
        if diff > 2.0:
            continue

        # Peak between troughs
        peak_slice = closes[t1:t2 + 1]
        peak_high = max(peak_slice)
        neckline_rise = (peak_high - min(l1, l2)) / min(l1, l2) * 100

        if neckline_rise < 2:
            continue

        current = closes[-1]
        if current < l2 * 0.99:  # Broke below — invalidated
            continue

        conf = min(0.85, 0.5 + neckline_rise / 20)
        return PatternResult(
            pattern="double_bottom",
            direction="bullish",
            signal=f"Double bottom at {l1:.4g}/{l2:.4g}, neckline rise {neckline_rise:.1f}%",
            confidence=conf,
            timeframe=tf,
            strength="strong" if neckline_rise > 5 else "moderate",
            target_pct=neckline_rise,
            pivots=[l1, l2, peak_high],
        )
    return None


def detect_head_shoulders(highs: list[float], lows: list[float], closes: list[float], tf: str) -> Optional[PatternResult]:
    """Head and shoulders (bearish) or inverse (bullish)."""
    peaks = _find_peaks(highs, order=4)
    troughs = _find_troughs(lows, order=4)

    # Regular H&S: three peaks, middle highest
    if len(peaks) >= 3:
        for i in range(len(peaks) - 2):
            p1, p2, p3 = peaks[i], peaks[i + 1], peaks[i + 2]
            h1, h2, h3 = highs[p1], highs[p2], highs[p3]

            # Head must be highest, shoulders roughly equal
            if h2 > h1 and h2 > h3 and _pct_diff(h1, h3) < 3:
                head_prominence = (h2 - max(h1, h3)) / h2 * 100
                if head_prominence < 1.5:
                    continue

                # Find neckline (troughs between shoulders and head)
                neckline_vals = []
                for t in troughs:
                    if p1 < t < p3:
                        neckline_vals.append(lows[t])
                neckline = min(neckline_vals) if neckline_vals else min(lows[p1:p3])

                current = closes[-1]
                drop_target = (h2 - neckline) / h2 * 100

                conf = min(0.80, 0.45 + head_prominence / 15 + (0.1 if current < neckline else 0))
                return PatternResult(
                    pattern="head_shoulders",
                    direction="bearish",
                    signal=f"H&S: head={h2:.4g} shoulders={h1:.4g}/{h3:.4g} neckline={neckline:.4g}",
                    confidence=conf,
                    timeframe=tf,
                    strength="strong" if head_prominence > 4 else "moderate",
                    target_pct=-drop_target,
                    pivots=[h1, h2, h3, neckline],
                )

    # Inverse H&S: three troughs, middle lowest (bullish)
    if len(troughs) >= 3:
        for i in range(len(troughs) - 2):
            t1, t2, t3 = troughs[i], troughs[i + 1], troughs[i + 2]
            l1, l2, l3 = lows[t1], lows[t2], lows[t3]

            if l2 < l1 and l2 < l3 and _pct_diff(l1, l3) < 3:
                head_prominence = (min(l1, l3) - l2) / min(l1, l3) * 100
                if head_prominence < 1.5:
                    continue

                neckline_vals = []
                for p in peaks:
                    if t1 < p < t3:
                        neckline_vals.append(highs[p])
                neckline = max(neckline_vals) if neckline_vals else max(highs[t1:t3])

                current = closes[-1]
                rise_target = (neckline - l2) / l2 * 100

                conf = min(0.80, 0.45 + head_prominence / 15 + (0.1 if current > neckline else 0))
                return PatternResult(
                    pattern="inv_head_shoulders",
                    direction="bullish",
                    signal=f"Inv H&S: head={l2:.4g} shoulders={l1:.4g}/{l3:.4g} neckline={neckline:.4g}",
                    confidence=conf,
                    timeframe=tf,
                    strength="strong" if head_prominence > 4 else "moderate",
                    target_pct=rise_target,
                    pivots=[l1, l2, l3, neckline],
                )
    return None


def detect_triangle(highs: list[float], lows: list[float], closes: list[float], tf: str) -> Optional[PatternResult]:
    """Ascending, descending, or symmetrical triangle."""
    if len(closes) < 20:
        return None

    # Use last 30 bars
    window = min(30, len(closes))
    h = highs[-window:]
    l = lows[-window:]
    c = closes[-window:]

    peaks = _find_peaks(h, order=3)
    troughs = _find_troughs(l, order=3)

    if len(peaks) < 2 or len(troughs) < 2:
        return None

    # Get slopes of peak highs and trough lows
    peak_vals = [h[p] for p in peaks]
    trough_vals = [l[t] for t in troughs]

    high_slope = _normalize_slope(_slope(peak_vals), peak_vals[-1])
    low_slope = _normalize_slope(_slope(trough_vals), trough_vals[-1])

    # Range is converging?
    first_range = peak_vals[0] - trough_vals[0] if trough_vals[0] else 0
    last_range = peak_vals[-1] - trough_vals[-1] if trough_vals[-1] else 0
    if first_range <= 0:
        return None
    convergence = (first_range - last_range) / first_range * 100

    if convergence < 15:  # Not converging enough
        return None

    avg_price = sum(c) / len(c)
    height_pct = first_range / avg_price * 100

    # Ascending: flat top, rising bottom
    if abs(high_slope) < 0.05 and low_slope > 0.02:
        return PatternResult(
            pattern="ascending_triangle",
            direction="bullish",
            signal=f"Ascending triangle, converging {convergence:.0f}%, resistance flat",
            confidence=min(0.80, 0.5 + convergence / 100),
            timeframe=tf,
            strength="strong" if convergence > 30 else "moderate",
            target_pct=height_pct,
            detail=f"high_slope={high_slope:.3f} low_slope={low_slope:.3f}",
        )

    # Descending: flat bottom, falling top
    if abs(low_slope) < 0.05 and high_slope < -0.02:
        return PatternResult(
            pattern="descending_triangle",
            direction="bearish",
            signal=f"Descending triangle, converging {convergence:.0f}%, support flat",
            confidence=min(0.80, 0.5 + convergence / 100),
            timeframe=tf,
            strength="strong" if convergence > 30 else "moderate",
            target_pct=-height_pct,
            detail=f"high_slope={high_slope:.3f} low_slope={low_slope:.3f}",
        )

    # Symmetrical: both converging
    if high_slope < -0.01 and low_slope > 0.01:
        # Direction bias from recent price action
        recent_bias = "bullish" if c[-1] > c[-5] else "bearish"
        return PatternResult(
            pattern="symmetrical_triangle",
            direction=recent_bias,
            signal=f"Symmetrical triangle, converging {convergence:.0f}%, bias={recent_bias}",
            confidence=min(0.70, 0.4 + convergence / 100),
            timeframe=tf,
            strength="moderate",
            target_pct=height_pct if recent_bias == "bullish" else -height_pct,
            detail=f"high_slope={high_slope:.3f} low_slope={low_slope:.3f}",
        )

    return None


def detect_flag(highs: list[float], lows: list[float], closes: list[float], tf: str) -> Optional[PatternResult]:
    """Bull/bear flag: strong move followed by consolidation channel."""
    if len(closes) < 25:
        return None

    # Look for a pole (strong move) in bars -25 to -15, then flag (consolidation) in -15 to now
    pole = closes[-25:-15]
    flag = closes[-15:]

    if not pole or not flag:
        return None

    pole_move = (pole[-1] - pole[0]) / pole[0] * 100
    flag_range = (max(flag) - min(flag)) / min(flag) * 100
    flag_move = (flag[-1] - flag[0]) / flag[0] * 100

    # Bull flag: strong up move, then slight down/sideways consolidation
    if pole_move > 5 and flag_range < pole_move * 0.5 and flag_move < 0:
        return PatternResult(
            pattern="bull_flag",
            direction="bullish",
            signal=f"Bull flag: pole={pole_move:+.1f}% then consolidation {flag_move:+.1f}%",
            confidence=min(0.80, 0.5 + abs(pole_move) / 30),
            timeframe=tf,
            strength="strong" if pole_move > 10 else "moderate",
            target_pct=pole_move * 0.7,  # Flags typically retrace 50-70% of pole
            detail=f"pole={pole_move:.1f}% flag_range={flag_range:.1f}%",
        )

    # Bear flag: strong down move, then slight up/sideways
    if pole_move < -5 and flag_range < abs(pole_move) * 0.5 and flag_move > 0:
        return PatternResult(
            pattern="bear_flag",
            direction="bearish",
            signal=f"Bear flag: pole={pole_move:+.1f}% then consolidation {flag_move:+.1f}%",
            confidence=min(0.80, 0.5 + abs(pole_move) / 30),
            timeframe=tf,
            strength="strong" if abs(pole_move) > 10 else "moderate",
            target_pct=pole_move * 0.7,
            detail=f"pole={pole_move:.1f}% flag_range={flag_range:.1f}%",
        )

    return None


def detect_wedge(highs: list[float], lows: list[float], closes: list[float], tf: str) -> Optional[PatternResult]:
    """Rising wedge (bearish) / Falling wedge (bullish)."""
    if len(closes) < 20:
        return None

    window = min(30, len(closes))
    h = highs[-window:]
    l = lows[-window:]

    peaks = _find_peaks(h, order=3)
    troughs = _find_troughs(l, order=3)

    if len(peaks) < 2 or len(troughs) < 2:
        return None

    peak_vals = [h[p] for p in peaks]
    trough_vals = [l[t] for t in troughs]

    high_slope = _normalize_slope(_slope(peak_vals), peak_vals[-1])
    low_slope = _normalize_slope(_slope(trough_vals), trough_vals[-1])

    # Rising wedge: both slopes positive but converging (highs rising slower than lows)
    if high_slope > 0.01 and low_slope > 0.01 and low_slope > high_slope:
        convergence = low_slope - high_slope
        wedge_height = (peak_vals[-1] - trough_vals[-1]) / trough_vals[-1] * 100
        return PatternResult(
            pattern="rising_wedge",
            direction="bearish",
            signal=f"Rising wedge (bearish), highs/lows converging upward",
            confidence=min(0.75, 0.45 + convergence * 5),
            timeframe=tf,
            strength="strong" if convergence > 0.05 else "moderate",
            target_pct=-wedge_height * 0.6,
            detail=f"high_slope={high_slope:.3f} low_slope={low_slope:.3f}",
        )

    # Falling wedge: both slopes negative but converging (lows falling slower than highs)
    if high_slope < -0.01 and low_slope < -0.01 and high_slope < low_slope:
        convergence = low_slope - high_slope
        wedge_height = (peak_vals[0] - trough_vals[0]) / trough_vals[0] * 100
        return PatternResult(
            pattern="falling_wedge",
            direction="bullish",
            signal=f"Falling wedge (bullish), highs/lows converging downward",
            confidence=min(0.75, 0.45 + convergence * 5),
            timeframe=tf,
            strength="strong" if convergence > 0.05 else "moderate",
            target_pct=wedge_height * 0.6,
            detail=f"high_slope={high_slope:.3f} low_slope={low_slope:.3f}",
        )

    return None


def detect_breakout(highs: list[float], lows: list[float], closes: list[float], volumes: list[float], tf: str) -> Optional[PatternResult]:
    """Support/resistance breakout with volume confirmation."""
    if len(closes) < 20:
        return None

    # Compute recent range (last 20 bars excluding last 3)
    lookback = closes[-20:-3]
    recent = closes[-3:]
    resistance = max(highs[-20:-3])
    support = min(lows[-20:-3])

    current = closes[-1]
    avg_vol = sum(volumes[-20:-3]) / max(len(volumes[-20:-3]), 1) if volumes else 0
    recent_vol = sum(volumes[-3:]) / 3 if volumes and len(volumes) >= 3 else 0

    vol_surge = recent_vol / avg_vol if avg_vol > 0 else 1

    # Resistance breakout
    if current > resistance and current > max(recent[:-1]):
        breakout_pct = (current - resistance) / resistance * 100
        if breakout_pct > 0.5:  # At least 0.5% above resistance
            conf = min(0.85, 0.5 + breakout_pct / 10 + (0.15 if vol_surge > 1.5 else 0))
            return PatternResult(
                pattern="resistance_breakout",
                direction="bullish",
                signal=f"Broke resistance at {resistance:.4g} by {breakout_pct:.1f}%",
                confidence=conf,
                timeframe=tf,
                strength="strong" if vol_surge > 1.5 and breakout_pct > 2 else "moderate",
                detail=f"vol_surge={vol_surge:.1f}x" if vol_surge > 1 else "",
                pivots=[resistance],
            )

    # Support breakdown
    if current < support and current < min(recent[:-1]):
        breakdown_pct = (support - current) / support * 100
        if breakdown_pct > 0.5:
            conf = min(0.85, 0.5 + breakdown_pct / 10 + (0.15 if vol_surge > 1.5 else 0))
            return PatternResult(
                pattern="support_breakdown",
                direction="bearish",
                signal=f"Broke support at {support:.4g} by {breakdown_pct:.1f}%",
                confidence=conf,
                timeframe=tf,
                strength="strong" if vol_surge > 1.5 and breakdown_pct > 2 else "moderate",
                detail=f"vol_surge={vol_surge:.1f}x" if vol_surge > 1 else "",
                pivots=[support],
            )

    return None


def detect_candlestick_patterns(opens: list[float], highs: list[float], lows: list[float], closes: list[float], tf: str) -> list[PatternResult]:
    """Detect single and multi-candle patterns on last few bars."""
    if len(closes) < 3:
        return []

    results = []

    # Last candle analysis
    o, h, l, c = opens[-1], highs[-1], lows[-1], closes[-1]
    body = abs(c - o)
    full_range = h - l
    if full_range == 0:
        return []

    body_pct = body / full_range
    upper_wick = h - max(o, c)
    lower_wick = min(o, c) - l

    prev_o, prev_c = opens[-2], closes[-2]
    prev_body = abs(prev_c - prev_o)

    # ── Bullish Engulfing ──
    if c > o and prev_c < prev_o and body > prev_body * 1.2 and o <= prev_c and c >= prev_o:
        results.append(PatternResult(
            pattern="bullish_engulfing",
            direction="bullish",
            signal="Bullish engulfing candle",
            confidence=min(0.70, 0.45 + body_pct * 0.3),
            timeframe=tf,
            strength="strong" if body > prev_body * 1.5 else "moderate",
        ))

    # ── Bearish Engulfing ──
    if c < o and prev_c > prev_o and body > prev_body * 1.2 and o >= prev_c and c <= prev_o:
        results.append(PatternResult(
            pattern="bearish_engulfing",
            direction="bearish",
            signal="Bearish engulfing candle",
            confidence=min(0.70, 0.45 + body_pct * 0.3),
            timeframe=tf,
            strength="strong" if body > prev_body * 1.5 else "moderate",
        ))

    # ── Hammer (bullish reversal at bottom) ──
    if lower_wick > body * 2 and upper_wick < body * 0.5 and body_pct < 0.35:
        # Should be in a downtrend
        if closes[-1] < closes[-5] if len(closes) >= 5 else True:
            results.append(PatternResult(
                pattern="hammer",
                direction="bullish",
                signal="Hammer candle (potential reversal)",
                confidence=0.55,
                timeframe=tf,
                strength="moderate",
            ))

    # ── Shooting Star (bearish reversal at top) ──
    if upper_wick > body * 2 and lower_wick < body * 0.5 and body_pct < 0.35:
        if closes[-1] > closes[-5] if len(closes) >= 5 else True:
            results.append(PatternResult(
                pattern="shooting_star",
                direction="bearish",
                signal="Shooting star candle (potential reversal)",
                confidence=0.55,
                timeframe=tf,
                strength="moderate",
            ))

    # ── Doji (indecision) ──
    if body_pct < 0.1 and full_range > 0:
        results.append(PatternResult(
            pattern="doji",
            direction="bearish" if closes[-2] > closes[-3] else "bullish",
            signal="Doji (indecision after trend)",
            confidence=0.40,
            timeframe=tf,
            strength="weak",
        ))

    # ── Three White Soldiers / Three Black Crows ──
    if len(closes) >= 4:
        # Three consecutive bullish candles with higher closes
        if (closes[-1] > opens[-1] and closes[-2] > opens[-2] and closes[-3] > opens[-3]
                and closes[-1] > closes[-2] > closes[-3]):
            total_move = (closes[-1] - opens[-3]) / opens[-3] * 100
            if total_move > 2:
                results.append(PatternResult(
                    pattern="three_white_soldiers",
                    direction="bullish",
                    signal=f"Three white soldiers (+{total_move:.1f}%)",
                    confidence=min(0.75, 0.5 + total_move / 20),
                    timeframe=tf,
                    strength="strong" if total_move > 5 else "moderate",
                ))

        # Three consecutive bearish candles with lower closes
        if (closes[-1] < opens[-1] and closes[-2] < opens[-2] and closes[-3] < opens[-3]
                and closes[-1] < closes[-2] < closes[-3]):
            total_move = (opens[-3] - closes[-1]) / opens[-3] * 100
            if total_move > 2:
                results.append(PatternResult(
                    pattern="three_black_crows",
                    direction="bearish",
                    signal=f"Three black crows (-{total_move:.1f}%)",
                    confidence=min(0.75, 0.5 + total_move / 20),
                    timeframe=tf,
                    strength="strong" if total_move > 5 else "moderate",
                ))

    return results


# ── Main entry point ─────────────────────────────────────────────────────────

def analyze_candles(candles: list[dict], timeframe: str = "1h") -> list[dict]:
    """
    Run all chart pattern detectors on a list of OHLCV candles.

    Args:
        candles: List of dicts with keys: o, h, l, c, v (and optionally t)
                 Also accepts: open, high, low, close, volume
        timeframe: Label for the timeframe (e.g. "1h", "4h")

    Returns:
        List of pattern dicts sorted by confidence.
    """
    if len(candles) < 15:
        return []

    opens = [c.get("o", c.get("open", 0)) for c in candles]
    highs = [c.get("h", c.get("high", 0)) for c in candles]
    lows = [c.get("l", c.get("low", 0)) for c in candles]
    closes = [c.get("c", c.get("close", 0)) for c in candles]
    volumes = [c.get("v", c.get("volume", c.get("tick_count", 0))) for c in candles]

    # Filter out zero-price candles
    if not any(c > 0 for c in closes):
        return []

    results: list[PatternResult] = []

    # Multi-candle chart patterns
    dt = detect_double_top(highs, closes, timeframe)
    if dt:
        results.append(dt)

    db = detect_double_bottom(lows, closes, timeframe)
    if db:
        results.append(db)

    hs = detect_head_shoulders(highs, lows, closes, timeframe)
    if hs:
        results.append(hs)

    tri = detect_triangle(highs, lows, closes, timeframe)
    if tri:
        results.append(tri)

    flg = detect_flag(highs, lows, closes, timeframe)
    if flg:
        results.append(flg)

    wdg = detect_wedge(highs, lows, closes, timeframe)
    if wdg:
        results.append(wdg)

    brk = detect_breakout(highs, lows, closes, volumes, timeframe)
    if brk:
        results.append(brk)

    # Candlestick patterns
    candle_pats = detect_candlestick_patterns(opens, highs, lows, closes, timeframe)
    results.extend(candle_pats)

    # Convert to dicts and sort by confidence
    output = [r.to_dict() for r in results]
    output.sort(key=lambda x: x["confidence"], reverse=True)
    return output
