import numpy as np
import scipy.stats as stats

def bs_call(S: float | np.ndarray, K: float, t: float, r: float, sigma: float) -> tuple[float | np.ndarray, float | np.ndarray, float | np.ndarray, float | np.ndarray]:
    """Calculate Black-Scholes Call Price, Delta, Gamma, and Theta."""
    if t <= 0:
        price = np.maximum(S - K, 0.0)
        delta = np.where(S > K, 1.0, 0.0)
        gamma = 0.0
        theta = 0.0
        return price, delta, gamma, theta

    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * t) / (sigma * np.sqrt(t))
    d2 = d1 - sigma * np.sqrt(t)
    
    price = S * stats.norm.cdf(d1) - K * np.exp(-r * t) * stats.norm.cdf(d2)
    delta = stats.norm.cdf(d1)
    gamma = stats.norm.pdf(d1) / (S * sigma * np.sqrt(t))
    theta = -(S * stats.norm.pdf(d1) * sigma) / (2 * np.sqrt(t)) - r * K * np.exp(-r * t) * stats.norm.cdf(d2)
    
    return price, delta, gamma, theta
