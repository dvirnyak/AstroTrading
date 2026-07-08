from pathlib import Path

# Resolve workspace root (Options_visualized)
WORKSPACE_ROOT = Path(__file__).resolve().parents[1]

OUTPUT_PATH = WORKSPACE_ROOT / "plots" / "delta_hedging_visualization.png"

# Dark financial theme
COLORS = {
    "bg": "#0b0f14",
    "panel": "#111820",
    "grid": "#1e2a36",
    "text": "#d7e0ea",
    "muted": "#7f92a8",
    "btc": "#f7931a",
    "up": "#7ee787",
    "down": "#ff7b72",
    "blue": "#4cc9f0",
    "purple": "#b388ff",
    "spot": "#ffd166",
    "white": "#ffffff",
}
