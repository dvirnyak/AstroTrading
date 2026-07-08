#!/usr/bin/env python3
"""Bitcoin options visualization using live Binance spot + options data."""

from __future__ import annotations

from options_viz.plotter import create_visualization


def main() -> None:
    print("Fetching live Binance BTC spot and options data...")
    output = create_visualization()
    print(f"Saved visualization to: {output}")


if __name__ == "__main__":
    main()
