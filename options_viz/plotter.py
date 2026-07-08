import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from datetime import datetime, timedelta, timezone
from pathlib import Path
from options_viz.config import COLORS, OUTPUT_PATH, HISTORY_DAYS, TARGET_HORIZONS
from options_viz.data_fetcher import (
    MarketData,
    OptionExpiry,
    fetch_spot_history,
    fetch_current_spot,
    fetch_market_data,
)
from options_viz.probability_calculator import build_expiry_view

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


def format_price(value: float, _: object) -> str:
    if value >= 100_000:
        return f"${value/1000:.0f}k"
    if value >= 10_000:
        return f"${value/1000:.1f}k"
    return f"${value:,.0f}"


def annotate_panel(ax: plt.Axes, text: str) -> None:
    ax.text(
        0.02,
        0.96,
        text,
        transform=ax.transAxes,
        ha="left",
        va="top",
        color=COLORS["muted"],
        fontsize=8,
        bbox={
            "boxstyle": "round,pad=0.35",
            "facecolor": COLORS["bg"],
            "edgecolor": COLORS["grid"],
            "alpha": 0.9,
        },
    )


def get_atm_iv(chain: list[dict], spot: float) -> float:
    if not chain:
        return 0.40  # default fallback
    closest_row = min(chain, key=lambda row: abs(row["strike"] - spot))
    return closest_row["iv"]


def create_visualization() -> Path:
    now = datetime.now(timezone.utc)
    history_dates, history_prices = fetch_spot_history(HISTORY_DAYS)
    spot = fetch_current_spot()
    market = fetch_market_data()

    expiries = [build_expiry_view(market, target, spot) for target in TARGET_HORIZONS]

    plt.style.use("dark_background")
    fig, ax = plt.subplots(figsize=(15, 9), facecolor=COLORS["bg"])

    style_axes(ax, "Bitcoin Price Timeline & Option-Implied Continuous Distributions", "Price (USDT)")

    # --- Plot Historical Price ---
    ax.plot(
        history_dates,
        history_prices,
        color=COLORS["btc"],
        linewidth=2.5,
        label="BTC/USDT Daily Close",
        zorder=3,
    )
    ax.fill_between(history_dates, history_prices, color=COLORS["btc_fill"], zorder=2)

    # --- Plot "Now" Marker ---
    ax.axvline(now, color=COLORS["now"], linestyle="--", linewidth=1.2, alpha=0.85, zorder=4)
    ax.scatter([now], [spot], color=COLORS["spot"], s=65, zorder=6)
    ax.annotate(
        f"Now: ${spot:,.0f}",
        xy=(now, spot),
        xytext=(12, 5),
        textcoords="offset points",
        color=COLORS["spot"],
        fontsize=10,
        fontweight="bold",
        zorder=7,
    )

    # --- Calculate and Plot Continuous Probability Cone ---
    atm_ivs = [get_atm_iv(e.chain, spot) for e in expiries]
    
    all_strikes = []
    for expiry in expiries:
        all_strikes.extend(expiry.probabilities["strikes"])
    min_strike = min(all_strikes) if all_strikes else spot * 0.7
    max_strike = max(all_strikes) if all_strikes else spot * 1.5

    y_min = min(history_prices.min(), min_strike) * 0.96
    y_max = max(history_prices.max(), max_strike) * 1.04
    ax.set_ylim(y_min, y_max)

    future_end = max(e.expiry_date for e in expiries) + timedelta(days=30)
    ax.set_xlim(history_dates[0], future_end)

    def get_iv_for_date(target_date: datetime) -> float:
        days = (target_date - now).total_seconds() / 86400.0
        if days <= 0:
            return atm_ivs[0]
        if days <= expiries[0].days_ahead:
            return atm_ivs[0]
        elif days <= expiries[1].days_ahead:
            t = (days - expiries[0].days_ahead) / (expiries[1].days_ahead - expiries[0].days_ahead)
            return atm_ivs[0] + t * (atm_ivs[1] - atm_ivs[0])
        else:
            return atm_ivs[1]

    future_dates = [now + timedelta(days=i) for i in range((future_end - now).days + 1)]
    
    cone_upper_90 = []
    cone_lower_90 = []
    cone_upper_50 = []
    cone_lower_50 = []
    
    for d in future_dates:
        t = (d - now).total_seconds() / (365.0 * 86400.0)
        if t <= 0:
            cone_upper_90.append(spot)
            cone_lower_90.append(spot)
            cone_upper_50.append(spot)
            cone_lower_50.append(spot)
            continue
            
        vol = get_iv_for_date(d)
        std_dev = vol * np.sqrt(t)
        
        r = 0.035  # proxy risk-free rate
        drift = (r - 0.5 * vol**2) * t
        
        upper_90 = spot * np.exp(drift + 1.645 * std_dev)
        lower_90 = spot * np.exp(drift - 1.645 * std_dev)
        upper_50 = spot * np.exp(drift + 0.674 * std_dev)
        lower_50 = spot * np.exp(drift - 0.674 * std_dev)
        
        cone_upper_90.append(upper_90)
        cone_lower_90.append(lower_90)
        cone_upper_50.append(upper_50)
        cone_lower_50.append(lower_50)

    ax.fill_between(
        future_dates,
        cone_lower_90,
        cone_upper_90,
        color=COLORS["btc"],
        alpha=0.03,
        label="90% Implied Range (Continuous)",
        zorder=1,
    )
    ax.fill_between(
        future_dates,
        cone_lower_50,
        cone_upper_50,
        color=COLORS["btc"],
        alpha=0.08,
        label="50% Implied Range (Continuous)",
        zorder=1,
    )

    # --- Plot Expiries and Vertical Distributions ---
    vertical_expiries = [e for e in expiries if e.target_days > 1]
    
    horizon_colors = [COLORS["horizon_1"], COLORS["horizon_2"]]
    total_span_days = (future_end - history_dates[0]).days
    width_days = total_span_days * 0.08

    directions = [-1, 1]
    alignments = ["right", "left"]

    for expiry, color, direction, align in zip(vertical_expiries, horizon_colors, directions, alignments):
        expiry_num = mdates.date2num(expiry.expiry_date)
        strikes = expiry.probabilities["strikes"]
        pdf = expiry.probabilities["pdf"]
        prob_above = expiry.probabilities["prob_above"]
        max_pdf = np.max(pdf)

        ax.axvline(expiry.expiry_date, color=color, linestyle=":", linewidth=1.5, alpha=0.85, zorder=4)
        
        ax.text(
            expiry.expiry_date,
            y_max * 0.97,
            f" Expiry {expiry.expiry_date.strftime('%b %d')}\n ({expiry.days_ahead:.0f} days to go)",
            color=color,
            fontsize=9,
            fontweight="bold",
            va="top",
            ha="left" if direction == 1 else "right",
            zorder=5,
        )

        x_curve = expiry_num + direction * (pdf / max_pdf) * width_days

        ax.plot(x_curve, strikes, color=color, linewidth=2.0, alpha=0.95, zorder=5, label=f"{expiry.expiry_date.strftime('%b %d')} Implied PDF")
        ax.fill_betweenx(strikes, expiry_num, x_curve, color=color, alpha=0.18, zorder=4)

        # --- Key Annotations on the Distribution Curve ---
        # 1. Peak (Most Likely Price / Mode)
        idx_peak = np.argmax(pdf)
        strike_peak = strikes[idx_peak]
        x_peak = expiry_num + direction * (pdf[idx_peak] / max_pdf) * width_days
        
        ax.plot([expiry_num, x_peak], [strike_peak, strike_peak], color=color, linestyle="--", linewidth=0.8, alpha=0.7, zorder=5)
        
        x_text = x_peak + direction * total_span_days * 0.005
        ax.text(
            x_text,
            strike_peak,
            f"Most Likely: ${strike_peak/1000:.1f}k",
            color=color,
            fontsize=8.5,
            fontweight="bold",
            va="center",
            ha=align,
            zorder=6,
            bbox={
                "boxstyle": "round,pad=0.2",
                "facecolor": COLORS["bg"],
                "edgecolor": color,
                "alpha": 0.8,
                "linewidth": 0.5,
            }
        )

        # 2. Downside Support (75% probability of staying above)
        idx_75 = np.argmin(np.abs(prob_above - 0.75))
        strike_75 = strikes[idx_75]
        x_75 = expiry_num + direction * (pdf[idx_75] / max_pdf) * width_days
        ax.plot([expiry_num, x_75], [strike_75, strike_75], color=color, linestyle=":", linewidth=0.8, alpha=0.6, zorder=5)
        ax.text(
            x_75 + direction * total_span_days * 0.005,
            strike_75,
            f"75% chance > ${strike_75/1000:.1f}k",
            color=COLORS["muted"],
            fontsize=8,
            va="center",
            ha=align,
            zorder=6,
        )

        # 3. Upside Resistance (25% probability of exceeding)
        idx_25 = np.argmin(np.abs(prob_above - 0.25))
        strike_25 = strikes[idx_25]
        x_25 = expiry_num + direction * (pdf[idx_25] / max_pdf) * width_days
        ax.plot([expiry_num, x_25], [strike_25, strike_25], color=color, linestyle=":", linewidth=0.8, alpha=0.6, zorder=5)
        ax.text(
            x_25 + direction * total_span_days * 0.005,
            strike_25,
            f"25% chance > ${strike_25/1000:.1f}k",
            color=COLORS["muted"],
            fontsize=8,
            va="center",
            ha=align,
            zorder=6,
        )

    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax.xaxis.set_major_locator(mdates.WeekdayLocator(interval=2))
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(format_price))

    ax.legend(loc="upper left", frameon=True, facecolor=COLORS["bg"], edgecolor=COLORS["grid"], fontsize=9.5)

    annotate_panel(
        ax,
        f"Source: Binance Spot & European Options\n"
        f"Method: Breeden-Litzenberger with BS IV Smile Smoothing\n"
        f"History window: {HISTORY_DAYS} days",
    )

    fig.suptitle(
        "Bitcoin Price Timeline & Option-Implied Distributions",
        fontsize=18,
        fontweight="bold",
        color=COLORS["text"],
        y=0.96,
    )
    fig.text(
        0.07,
        0.92,
        "Continuous probability cones (50% and 90% confidence bands) expanding from 'Now' alongside mathematically smoothed, arbitrage-free risk-neutral PDFs.",
        color=COLORS["muted"],
        fontsize=10,
    )

    # Ensure output directory exists
    OUTPUT_PATH.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(OUTPUT_PATH, dpi=180, facecolor=COLORS["bg"], bbox_inches="tight")
    plt.close(fig)
    return OUTPUT_PATH
