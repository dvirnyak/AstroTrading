import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from delta_hedging.config import COLORS, OUTPUT_PATH
from delta_hedging.simulator import run_simulation

def style_axes(ax: plt.Axes, title: str, ylabel: str, xlabel: str | None = None) -> None:
    ax.set_facecolor(COLORS["panel"])
    ax.set_title(title, color=COLORS["text"], fontsize=11, fontweight="bold", pad=10)
    ax.set_ylabel(ylabel, color=COLORS["muted"], fontsize=9)
    if xlabel:
        ax.set_xlabel(xlabel, color=COLORS["muted"], fontsize=9)
    ax.tick_params(colors=COLORS["muted"], labelsize=8)
    ax.grid(True, color=COLORS["grid"], linewidth=0.6, alpha=0.8)
    for spine in ax.spines.values():
        spine.set_color(COLORS["grid"])


def create_visualization() -> Path:
    # Simulation Parameters
    S0 = 100.0      # Initial Stock Price
    K = 100.0       # Strike Price
    T = 30 / 365.0  # 30 Days to Expiration
    r = 0.05        # 5% Risk-free Rate
    vol_impl = 0.40 # 40% Implied Volatility (Option Price)
    N = 100         # Number of steps (rebalancing points)
    seed = 42

    # Run the three scenarios
    sim_eq = run_simulation(S0, K, T, r, vol_impl, vol_real=0.40, N=N, seed=seed)  # Realized = Implied
    sim_hi = run_simulation(S0, K, T, r, vol_impl, vol_real=0.60, N=N, seed=seed)  # Realized > Implied
    sim_lo = run_simulation(S0, K, T, r, vol_impl, vol_real=0.20, N=N, seed=seed)  # Realized < Implied

    steps = np.arange(N + 1)

    plt.style.use("dark_background")
    fig, axs = plt.subplots(2, 2, figsize=(16, 10), facecolor=COLORS["bg"])
    fig.subplots_adjust(hspace=0.3, wspace=0.22, left=0.06, right=0.95, top=0.9, bottom=0.08)

    # -------------------------------------------------------------------------
    # PANEL 1: Stock Price Path & Option Delta (Realized = Implied Case)
    # -------------------------------------------------------------------------
    ax1 = axs[0, 0]
    style_axes(ax1, "1. Underlying Price Path & Option Delta (Δ)", "Stock Price ($)", "Rebalancing Step")
    
    # Plot Stock Price
    line1 = ax1.plot(steps, sim_eq["S"], color=COLORS["btc"], linewidth=2.0, label="Stock Price (S_t)", zorder=3)
    ax1.axhline(K, color=COLORS["muted"], linestyle="--", linewidth=1.0, alpha=0.7, label=f"Strike Price (K=${K:.0f})")
    
    # Plot Delta on twin axis
    ax1_twin = ax1.twinx()
    ax1_twin.set_facecolor("none")
    line2 = ax1_twin.plot(steps, sim_eq["deltas"], color=COLORS["blue"], linewidth=1.5, linestyle="-.", label="Option Delta (Δ_t)", alpha=0.85)
    ax1_twin.set_ylabel("Delta (Δ)", color=COLORS["blue"], fontsize=9)
    ax1_twin.tick_params(colors=COLORS["blue"], labelsize=8)
    ax1_twin.set_ylim(-0.05, 1.05)
    for spine in ax1_twin.spines.values():
        spine.set_color(COLORS["grid"])

    # Combine legends
    lines = line1 + [ax1.get_lines()[0]] + line2
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc="upper left", frameon=True, facecolor=COLORS["bg"], edgecolor=COLORS["grid"], fontsize=8.5)

    # -------------------------------------------------------------------------
    # PANEL 2: Portfolio Components (Long Call + Short Stock + Cash)
    # -------------------------------------------------------------------------
    ax2 = axs[0, 1]
    style_axes(ax2, "2. Portfolio Components & Net Value (Realized = Implied)", "Value ($)", "Rebalancing Step")
    
    ax2.plot(steps, sim_eq["C"], color=COLORS["up"], linewidth=1.5, label="Long Call Option Value (C_t)", alpha=0.9)
    ax2.plot(steps, -sim_eq["deltas"] * sim_eq["S"], color=COLORS["down"], linewidth=1.5, label="Short Stock Position (-Δ_t * S_t)", alpha=0.9)
    ax2.plot(steps, sim_eq["B"], color=COLORS["purple"], linewidth=1.5, label="Cash Balance (B_t)", alpha=0.9)
    
    # Net Portfolio Value
    ax2.plot(steps, sim_eq["V"], color=COLORS["white"], linewidth=2.2, label="Net Portfolio P&L (V_t)", zorder=4)
    
    ax2.legend(loc="upper left", frameon=True, facecolor=COLORS["bg"], edgecolor=COLORS["grid"], fontsize=8.5)

    # -------------------------------------------------------------------------
    # PANEL 3: Theta vs. Gamma Trade-off (The "Zero P&L" Engine)
    # -------------------------------------------------------------------------
    ax3 = axs[1, 0]
    style_axes(ax3, "3. Daily Theta Decay vs. Gamma Profit (Realized = Implied)", "Daily Change ($)", "Rebalancing Step")
    
    # Plot daily Theta decay (always negative) and Gamma profit (always positive)
    mid_steps = np.arange(1, N + 1)
    ax3.bar(mid_steps, sim_eq["theta_effects"], color=COLORS["down"], alpha=0.6, label="Theta Decay (Time Loss)", width=1.0)
    ax3.bar(mid_steps, sim_eq["gamma_effects"], color=COLORS["up"], alpha=0.6, label="Gamma Profit (Movement Gain)", width=1.0)
    
    # Net step-by-step change
    net_step_change = sim_eq["theta_effects"] + sim_eq["gamma_effects"]
    ax3.plot(mid_steps, net_step_change, color=COLORS["white"], linewidth=1.0, label="Net Daily Change", alpha=0.8)
    
    ax3.legend(loc="lower left", frameon=True, facecolor=COLORS["bg"], edgecolor=COLORS["grid"], fontsize=8.5)

    # -------------------------------------------------------------------------
    # PANEL 4: The Three Volatility Scenarios (The P&L Outcomes)
    # -------------------------------------------------------------------------
    ax4 = axs[1, 1]
    style_axes(ax4, "4. Portfolio P&L under Different Volatilities", "Cumulative P&L ($)", "Rebalancing Step")
    
    ax4.plot(steps, sim_hi["V"], color=COLORS["up"], linewidth=2.0, label="Realized Vol (60%) > Implied Vol (40%) -> PROFIT")
    ax4.plot(steps, sim_eq["V"], color=COLORS["white"], linewidth=2.0, linestyle="--", label="Realized Vol (40%) = Implied Vol (40%) -> BREAK-EVEN")
    ax4.plot(steps, sim_lo["V"], color=COLORS["down"], linewidth=2.0, label="Realized Vol (20%) < Implied Vol (40%) -> LOSS")
    
    ax4.axhline(0, color=COLORS["muted"], linestyle=":", linewidth=1.0, alpha=0.5)
    ax4.legend(loc="lower left", frameon=True, facecolor=COLORS["bg"], edgecolor=COLORS["grid"], fontsize=8.5)

    # Add explanatory annotations on Panel 4
    ax4.annotate(
        f"Ends at ${sim_hi['V'][-1]:+.2f}\n(Gamma wins!)",
        xy=(N, sim_hi["V"][-1]),
        xytext=(-70, 15),
        textcoords="offset points",
        color=COLORS["up"],
        fontsize=8,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=COLORS["up"], lw=0.8),
    )
    ax4.annotate(
        f"Ends at ${sim_eq['V'][-1]:+.2f}\n(Perfect offset!)",
        xy=(N, sim_eq["V"][-1]),
        xytext=(-85, -25),
        textcoords="offset points",
        color=COLORS["white"],
        fontsize=8,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=COLORS["white"], lw=0.8),
    )
    ax4.annotate(
        f"Ends at ${sim_lo['V'][-1]:+.2f}\n(Theta wins!)",
        xy=(N, sim_lo["V"][-1]),
        xytext=(-70, -25),
        textcoords="offset points",
        color=COLORS["down"],
        fontsize=8,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=COLORS["down"], lw=0.8),
    )

    # Main Title and Subtitle
    fig.suptitle(
        "Black-Scholes Dynamic Delta Hedging Mechanics",
        fontsize=18,
        fontweight="bold",
        color=COLORS["text"],
        y=0.96,
    )
    fig.text(
        0.06,
        0.92,
        "How a delta-hedged option portfolio achieves exactly zero profit or loss when realized volatility matches implied volatility.",
        color=COLORS["muted"],
        fontsize=10.5,
    )

    # Ensure output directory exists
    OUTPUT_PATH.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(OUTPUT_PATH, dpi=180, facecolor=COLORS["bg"], bbox_inches="tight")
    plt.close(fig)
    return OUTPUT_PATH
