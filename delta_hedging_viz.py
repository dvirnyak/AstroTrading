#!/usr/bin/env python3
"""Black-Scholes Dynamic Delta Hedging Simulation and Visualization."""

from __future__ import annotations

from delta_hedging.plotter import create_visualization


def main() -> None:
    print("Running Black-Scholes dynamic hedging simulation...")
    output = create_visualization()
    print(f"Saved visualization to: {output}")


if __name__ == "__main__":
    main()
