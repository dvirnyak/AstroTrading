from pathlib import Path

# Resolve workspace root (Options_visualized)
WORKSPACE_ROOT = Path(__file__).resolve().parents[1]

SPOT_URL = "https://api.binance.com/api/v3/klines"
OPTIONS_INFO_URL = "https://eapi.binance.com/eapi/v1/exchangeInfo"
OPTIONS_MARK_URL = "https://eapi.binance.com/eapi/v1/mark"
CACHE_DIR = WORKSPACE_ROOT / ".cache"
OUTPUT_PATH = WORKSPACE_ROOT / "plots" / "btc_options_visualization.png"

HISTORY_DAYS = 90
TARGET_HORIZONS = (1, 45, 90)  # 1 day, ~1.5 months, ~3 months

# Dark financial theme
COLORS = {
    "bg": "#0b0f14",
    "panel": "#111820",
    "grid": "#1e2a36",
    "text": "#d7e0ea",
    "muted": "#7f92a8",
    "btc": "#f7931a",
    "btc_fill": "#f7931a33",
    "now": "#ffffff",
    "horizon_1": "#4cc9f0",
    "horizon_2": "#b388ff",
    "prob_line": "#7ee787",
    "prob_fill": "#7ee78722",
    "spot": "#ffd166",
}
