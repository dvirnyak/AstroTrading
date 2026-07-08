import numpy as np
import scipy.stats as stats
from scipy.interpolate import PchipInterpolator
from options_viz.data_fetcher import MarketData, OptionExpiry, fetch_option_chain, pick_nearest_expiry

def risk_neutral_probabilities(
    strikes: np.ndarray,
    ivs: np.ndarray,
    rate: float,
    years: float,
    spot: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Extracts a perfectly smooth and continuous risk-neutral PDF and CDF 
    by interpolating the IV smile and using the Black-Scholes formula.
    """
    # Keep liquid strikes in a band around spot for a stable density estimate.
    lo, hi = spot * 0.55, spot * 1.8
    mask = (ivs > 0.05) & (ivs < 2.5) & (strikes >= lo) & (strikes <= hi)
    strikes = strikes[mask]
    ivs = ivs[mask]

    if len(strikes) < 5:
        # Fallback to a constant IV if we don't have enough points
        strikes = np.array([spot * 0.8, spot * 0.9, spot * 1.0, spot * 1.1, spot * 1.2])
        ivs = np.array([0.4, 0.4, 0.4, 0.4, 0.4])

    # Sort strikes and ivs
    sort_idx = np.argsort(strikes)
    strikes = strikes[sort_idx]
    ivs = ivs[sort_idx]

    # Interpolate IV smile using PCHIP (monotonic cubic spline) to avoid oscillations
    iv_interpolator = PchipInterpolator(strikes, ivs, extrapolate=False)
    
    # Create a dense grid of strikes
    grid = np.linspace(strikes.min(), strikes.max(), 400)
    smooth_ivs = iv_interpolator(grid)
    
    # Extrapolate flatly at the boundaries to avoid NaNs
    nan_mask = np.isnan(smooth_ivs)
    if np.any(nan_mask):
        first_valid_idx = np.where(~nan_mask)[0][0]
        last_valid_idx = np.where(~nan_mask)[0][-1]
        smooth_ivs[grid < grid[first_valid_idx]] = smooth_ivs[first_valid_idx]
        smooth_ivs[grid > grid[last_valid_idx]] = smooth_ivs[last_valid_idx]

    # Calculate Black-Scholes call prices on the dense grid
    discount = np.exp(-rate * years)
    d1 = (np.log(spot / grid) + (rate + 0.5 * smooth_ivs**2) * years) / (smooth_ivs * np.sqrt(years))
    d2 = d1 - smooth_ivs * np.sqrt(years)
    smooth_calls = spot * stats.norm.cdf(d1) - grid * discount * stats.norm.cdf(d2)

    # Take derivatives
    dK = np.gradient(grid)
    dC = np.gradient(smooth_calls, grid)
    d2C = np.gradient(dC, grid)

    # Breeden-Litzenberger formulas
    # P(S > K) = -e^{r T} * dC/dK
    prob_above = np.clip(-np.exp(rate * years) * dC, 0.0, 1.0)
    # PDF = e^{r T} * d^2C/dK^2
    pdf = np.clip(np.exp(rate * years) * d2C, 0.0, None)

    # Normalize PDF to integrate to 1.0
    area = np.trapezoid(pdf, grid) if hasattr(np, "trapezoid") else np.trapz(pdf, grid)
    if area > 0:
        pdf /= area

    return grid, prob_above, pdf


def build_expiry_view(market: MarketData, target_days: int, spot: float) -> OptionExpiry:
    expiry_ms, expiry_date, days_ahead = pick_nearest_expiry(market, target_days)
    chain = fetch_option_chain(market, expiry_ms)

    strikes = np.array([row["strike"] for row in chain])
    ivs = np.array([row["iv"] for row in chain])
    rate = float(np.median([row["r"] for row in chain])) if chain else 0.0
    years = days_ahead / 365.0

    strikes_grid, prob_above, pdf = risk_neutral_probabilities(strikes, ivs, rate, years, spot)

    return OptionExpiry(
        expiry_ms=expiry_ms,
        expiry_date=expiry_date,
        days_ahead=days_ahead,
        target_days=target_days,
        chain=chain,
        spot=spot,
        probabilities={
            "strikes": strikes_grid,
            "prob_above": prob_above,
            "pdf": pdf,
            "rate": np.array([rate]),
        },
    )
