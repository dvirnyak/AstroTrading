import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from astrology_model.config import COLORS, OUTPUT_PATH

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


def generate_plots(
    dates_train: pd.Series,
    dates_val: pd.Series,
    cum_ret_best_train: np.ndarray,
    cum_ret_bh_train: np.ndarray,
    cum_ret_best_val: np.ndarray,
    cum_ret_bh_val: np.ndarray,
    imp_df: pd.DataFrame,
    all_val_pnls: list[float],
    best_val_pnl: float,
    mercury_retro_importance: float,
) -> None:
    """
    Generate the beautiful 4-panel dashboard.
    """
    plt.style.use("dark_background")
    fig, axs = plt.subplots(2, 2, figsize=(16, 10), facecolor=COLORS["bg"])
    fig.subplots_adjust(hspace=0.32, wspace=0.22, left=0.06, right=0.95, top=0.9, bottom=0.08)

    # PANEL 1: Training Period PnL
    ax1 = axs[0, 0]
    style_axes(ax1, "1. Training Period Cumulative PnL (In-Sample Performance)", "Cumulative Return", "Date")
    ax1.plot(dates_train.dt.to_pydatetime(), cum_ret_best_train, color=COLORS["p_hacked"], linewidth=2.0, label="Astrology Model")
    ax1.plot(dates_train.dt.to_pydatetime(), cum_ret_bh_train, color=COLORS["buy_hold"], linewidth=1.5, linestyle="--", label="BTC Buy & Hold")
    ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:+.0%}"))
    ax1.legend(loc="upper left", frameon=True, facecolor=COLORS["bg"], edgecolor=COLORS["grid"])

    # PANEL 2: Validation Period PnL (Out-of-Sample Performance)
    ax2 = axs[0, 1]
    style_axes(ax2, "2. Validation Period Cumulative PnL (Out-of-Sample Performance)", "Cumulative Return", "Date")
    ax2.plot(dates_val.dt.to_pydatetime(), cum_ret_best_val, color=COLORS["p_hacked"], linewidth=2.2, label="Astrology Model")
    ax2.plot(dates_val.dt.to_pydatetime(), cum_ret_bh_val, color=COLORS["buy_hold"], linewidth=1.2, linestyle="--", label="BTC Buy & Hold")
    ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:+.0%}"))
    ax2.legend(loc="upper left", frameon=True, facecolor=COLORS["bg"], edgecolor=COLORS["grid"])

    # PANEL 3: Feature Importances
    ax3 = axs[1, 0]
    style_axes(ax3, "3. Top 15 'Most Important' Astrology Features", "Relative Importance")
    top_15 = imp_df.head(15).iloc[::-1]
    
    if "Mercury_retrograde" not in top_15["feature"].values:
        merc_row = imp_df[imp_df["feature"] == "Mercury_retrograde"]
        top_15 = pd.concat([merc_row, top_15.iloc[1:]]).sort_values(by="importance")
        
    bar_colors = [COLORS["avg_model"] if f == "Mercury_retrograde" else COLORS["p_hacked"] for f in top_15["feature"]]
    ax3.barh(top_15["feature"], top_15["importance"], color=bar_colors, alpha=0.85)
    
    ax3.annotate(
        "Mercury Retrograde!",
        xy=(mercury_retro_importance, "Mercury_retrograde"),
        xytext=(30, 0),
        textcoords="offset points",
        color=COLORS["avg_model"],
        fontsize=9,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=COLORS["avg_model"], lw=0.8),
    )

    # PANEL 4: Distribution of Validation Outcomes
    ax4 = axs[1, 1]
    style_axes(ax4, "4. Distribution of Validation Returns (Multiple Testing Bias)", "Frequency", "Validation Return")
    
    n, bins, patches = ax4.hist(all_val_pnls, bins=25, color=COLORS["panel"], edgecolor=COLORS["grid"], alpha=0.85)
    
    for patch, left_bin in zip(patches, bins[:-1]):
        if left_bin <= best_val_pnl <= left_bin + (bins[1] - bins[0]):
            patch.set_facecolor(COLORS["p_hacked"])
            patch.set_edgecolor(COLORS["white"])
            
    ax4.axvline(best_val_pnl, color=COLORS["p_hacked"], linestyle="--", linewidth=1.5)
    ax4.axvline(np.mean(all_val_pnls), color=COLORS["avg_model"], linestyle="-", linewidth=1.5, label=f"Average Model Return ({np.mean(all_val_pnls):.1%})")
    ax4.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:+.0%}"))
    
    ax4.annotate(
        f"Astrology Model\n({best_val_pnl:.1%})",
        xy=(best_val_pnl, max(n) * 0.4),
        xytext=(-95, 20),
        textcoords="offset points",
        color=COLORS["p_hacked"],
        fontsize=9,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=COLORS["p_hacked"], lw=0.8),
    )
    ax4.legend(loc="upper right", frameon=True, facecolor=COLORS["bg"], edgecolor=COLORS["grid"])

    # Main Title and Subtitle
    fig.suptitle(
        "Bitcoin Astrology Trading Model Performance",
        fontsize=18,
        fontweight="bold",
        color=COLORS["text"],
        y=0.96,
    )
    fig.text(
        0.06,
        0.92,
        "A machine learning model predicting daily Bitcoin price direction using geocentric planetary coordinates, aspects, and zodiac signs.",
        color=COLORS["muted"],
        fontsize=10.5,
    )

    fig.savefig(OUTPUT_PATH, dpi=180, facecolor=COLORS["bg"], bbox_inches="tight")
    plt.close(fig)
    print(f"Saved visualization to: {OUTPUT_PATH}")
