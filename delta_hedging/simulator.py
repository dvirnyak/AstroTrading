import numpy as np
from delta_hedging.black_scholes import bs_call

def run_simulation(
    S0: float,
    K: float,
    T: float,
    r: float,
    vol_impl: float,
    vol_real: float,
    N: int,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Run a step-by-step delta-hedging simulation."""
    dt = T / N
    np.random.seed(seed)
    
    # Generate stock price path
    S = [S0]
    Z = np.random.normal(size=N)
    for i in range(N):
        S_next = S[-1] * np.exp((r - 0.5 * vol_real**2) * dt + vol_real * np.sqrt(dt) * Z[i])
        S.append(S_next)
    S = np.array(S)

    # Track portfolio components
    # We are LONG 1 Call Option, SHORT Delta shares of Stock, and hold Cash (B)
    C = []
    deltas = []
    gammas = []
    thetas = []
    
    for i in range(N + 1):
        t_rem = T - i * dt
        Ci, delta_i, gamma_i, theta_i = bs_call(S[i], K, t_rem, r, vol_impl)
        C.append(Ci)
        deltas.append(delta_i)
        gammas.append(gamma_i)
        thetas.append(theta_i)
        
    C = np.array(C)
    deltas = np.array(deltas)
    gammas = np.array(gammas)
    thetas = np.array(thetas)

    # Cash account tracking (self-financing setup)
    B = [deltas[0] * S0 - C[0]]  # Initial cash from shorting stock minus buying call
    for i in range(1, N + 1):
        # Cash grows with interest
        B_prior = B[-1] * np.exp(r * dt)
        # Cash flow from rebalancing stock position from deltas[i-1] to deltas[i]
        cash_flow = (deltas[i] - deltas[i-1]) * S[i]
        B.append(B_prior + cash_flow)
    B = np.array(B)

    # Total portfolio value (P&L) over time
    # V = Option Value - Stock Position Value + Cash Balance
    # Since stock position is short, its value is -deltas * S
    V = C - deltas * S + B

    # Calculate step-by-step Theta and Gamma effects for explanation
    theta_effects = []
    gamma_effects = []
    for i in range(1, N + 1):
        t_prev = T - (i - 1) * dt
        S_prev = S[i - 1]
        _, _, gamma_prev, theta_prev = bs_call(S_prev, K, t_prev, r, vol_impl)
        
        dS = S[i] - S_prev
        
        # Theta effect: Theta * dt
        theta_effects.append(theta_prev * dt)
        # Gamma effect: 0.5 * Gamma * dS^2
        gamma_effects.append(0.5 * gamma_prev * (dS**2))

    return {
        "S": S,
        "C": C,
        "deltas": deltas,
        "gammas": gammas,
        "thetas": thetas,
        "B": B,
        "V": V,
        "theta_effects": np.array(theta_effects),
        "gamma_effects": np.array(gamma_effects),
    }
