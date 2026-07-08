from pathlib import Path

# Resolve workspace root (Options_visualized)
WORKSPACE_ROOT = Path(__file__).resolve().parents[1]

CACHE_DIR = WORKSPACE_ROOT / ".cache"
OUTPUT_PATH = WORKSPACE_ROOT / "plots" / "astrology_backtest_overfitting.png"
MODEL_PATH = Path(__file__).resolve().parent / "astrology_model.joblib"
BTC_KLINES_URL = "https://api.binance.com/api/v3/klines"
LIMIT_DAYS = 1000  # ~3 years of daily data

# Dark financial theme
COLORS = {
    "bg": "#0b0f14",
    "panel": "#111820",
    "grid": "#1e2a36",
    "text": "#d7e0ea",
    "muted": "#7f92a8",
    "btc": "#f7931a",
    "p_hacked": "#7ee787",
    "avg_model": "#ff7b72",
    "buy_hold": "#4cc9f0",
    "white": "#ffffff",
}
