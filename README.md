# MFG Charts MCP Server

Professional-grade technical analysis tools exposed via the Model Context Protocol (MCP).

## Features

### 22 Technical Indicators
- **Momentum**: RSI (7/14), Stochastic RSI, CCI, MFI
- **Trend**: EMA, HMA, ADX (+DI/-DI), Supertrend, TTM Squeeze
- **Volatility**: ATR, Bollinger Bands (with squeeze detection)
- **Volume**: OBV, CMF, VWMA, VWAP
- **Composite**: Multi-indicator confluence scoring with buy/sell/hold signals

### 12 Chart Pattern Detectors
- Double Top / Double Bottom
- Head & Shoulders / Inverse H&S
- Ascending / Descending / Symmetrical Triangles
- Bull / Bear Flags & Pennants
- Rising / Falling Wedges
- Support / Resistance Breakouts
- Candlestick patterns: Engulfing, Doji, Hammer, Shooting Star

## Installation

```bash
pip install mfg-charts-mcp
```

## Usage with Claude Desktop

Add to your Claude Desktop config:

```json
{
  "mcpServers": {
    "mfg-charts": {
      "command": "mfg-charts-mcp"
    }
  }
}
```

## Available Tools

| Tool | Description |
|------|------------|
| `compute_rsi` | Relative Strength Index |
| `compute_bollinger_bands` | Bollinger Bands with squeeze detection |
| `compute_macd` | MACD line and signal |
| `compute_atr` | Average True Range (volatility) |
| `compute_vwap` | Volume Weighted Average Price |
| `compute_adx` | Average Directional Index (trend strength) |
| `compute_supertrend` | Supertrend trend-following indicator |
| `compute_stochastic_rsi` | Stochastic RSI momentum |
| `compute_hull_ma` | Hull Moving Average |
| `compute_obv` | On-Balance Volume |
| `compute_mfi` | Money Flow Index |
| `compute_cci` | Commodity Channel Index |
| `compute_all_indicators` | All 22 indicators at once |
| `detect_chart_patterns` | All 12 chart patterns |
| `generate_trading_signal` | Composite signal with indicator confluence |

## Data Format

All tools accept standard OHLCV candle data as lists of dicts:

```json
[
  {"open": 100.0, "high": 105.0, "low": 99.0, "close": 103.0, "volume": 1500},
  {"open": 103.0, "high": 108.0, "low": 102.0, "close": 107.0, "volume": 2000}
]
```

Simple tools (RSI, Bollinger, etc.) accept just a list of closing prices for convenience.

## License

MIT
