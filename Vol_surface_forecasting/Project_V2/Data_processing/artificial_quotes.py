# synthetic_quotes.py
import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Sequence, Optional

# ---------- Black–Scholes ----------
def _Phi(z):
    import math
    return 0.5 * (1.0 + math.erf(z / np.sqrt(2.0)))

def bs_call_price(F, K, tau, sigma, df=1.0):
    if tau <= 0:
        return df * max(F - K, 0.0)
    vol = max(sigma, 1e-9) * np.sqrt(tau)
    d1 = (np.log(max(F,1e-12)/max(K,1e-12)) + 0.5*vol*vol) / vol
    d2 = d1 - vol
    return df * (F * _Phi(d1) - K * _Phi(d2))

# ---------- SVI (raw) total variance in log-moneyness x ----------
# w(x; tau) = a(tau) + b(tau) * ( rho*(x-m) + sqrt((x-m)^2 + s^2) )
@dataclass
class SVIParams:
    a0: float = 0.02   # base level of total variance at very short tenors
    a_term: float = 0.20  # long-run add-on to total variance
    kappa: float = 1.2    # term-structure speed (years)
    b: float = 0.35       # smile amplitude
    rho: float = -0.3     # skew
    m: float = 0.0        # horizontal shift
    s: float = 0.25       # “wing” thickness

def svi_total_variance(x, tau, p: SVIParams):
    # simple term structure on the SVI 'a' only; others kept constant for clarity
    a_tau = p.a0 + p.a_term * (1.0 - np.exp(-tau / max(p.kappa, 1e-4)))
    return a_tau + p.b * (p.rho*(x - p.m) + np.sqrt((x - p.m)**2 + p.s**2))

# ---------- Underlying & curves simulators ----------
def simulate_spot_path(start_price, dates, mu_annual=0.00, vol_annual=0.20, seed=0):
    rng = np.random.default_rng(seed)
    S = [start_price]
    for t in range(1, len(dates)):
        dt = (dates[t] - dates[t-1]).days / 365.0
        z = rng.standard_normal()
        S.append(S[-1] * np.exp((mu_annual - 0.5*vol_annual**2)*dt + vol_annual*np.sqrt(dt)*z))
    return np.array(S)

def piecewise_flat_curve(val, bp=0.02):
    # constant 2% by default
    return bp

# ---------- Main generator ----------
def generate_artificial_quotes(
    start_date: str,
    end_date: str,
    maturities_days: Sequence[int] = (7,14,21,30,45,60,90,120,180,270,365),
    x_grid: np.ndarray = None,                  # log-moneyness grid for strike placement
    strikes_per_tau: int = 21,                  # if x_grid is None, build this many strikes around ATM
    start_price: float = 4500.0,
    r_annual: float = 0.02,
    q_annual: float = 0.015,
    svi_params: Optional[SVIParams] = None,
    price_noise_bps: float = 2.0,               # price noise in vols → converted to price (approx)
    seed: int = 42,
) -> pd.DataFrame:
    """
    Returns a DataFrame with columns: [date, K, price_mid, cp_flag, expiry, r, q, S]
    - Calls only (cp_flag='C') to match the Part-1 inversion flow.
    - IV surface from SVI in x with a simple a(tau) term structure (total variance).
    """
    svi_params = svi_params or SVIParams()
    rng = np.random.default_rng(seed)

    # trading day calendar (business days)
    dates = pd.bdate_range(start=start_date, end=end_date, freq="C")
    T = len(dates)
    if T == 0:
        return pd.DataFrame(columns=["date","K","price_mid","cp_flag","expiry","r","q","S"])

    # simulate spot path
    S_path = simulate_spot_path(start_price, dates, mu_annual=0.00, vol_annual=0.18, seed=seed)

    # default x grid if not supplied
    if x_grid is None:
        x_grid = np.linspace(-0.5, 0.5, strikes_per_tau)

    # build expiries per day (realistic: same listed expiries rolling forward)
    maturities_days = np.array(sorted(set(int(x) for x in maturities_days)))
    # Precompute per-day expiry dates
    expiry_matrix = {d: [d + pd.Timedelta(int(md), unit="D") for md in maturities_days] for d in dates}

    rows = []
    for t_idx, d in enumerate(dates):
        S = S_path[t_idx]
        r = piecewise_flat_curve(d, r_annual)
        q = q_annual

        # per-tenor loop
        for md, exp_date in zip(maturities_days, expiry_matrix[d]):
            tau = max(md / 365.0, 1e-6)
            df = np.exp(-r * tau)
            F = S * np.exp((r - q) * tau)

            # construct strikes from log-moneyness grid
            K_grid = F * np.exp(x_grid)

            # build IVs from SVI total variance; convert to sigma
            w = svi_total_variance(x_grid, tau, svi_params)
            w = np.clip(w, 1e-6, None)
            sigma = np.sqrt(w / tau)
            sigma = np.clip(sigma, 0.02, 2.0)  # keep sane

            # price calls and add light noise
            prices = np.array([bs_call_price(F, float(K_grid[i]), tau, float(sigma[i]), df=df)
                               for i in range(len(K_grid))])

            # add noise on price roughly tied to sigma basis points (tiny)
            if price_noise_bps > 0:
                noise = rng.normal(0.0, price_noise_bps/1e4, size=len(prices))
                prices = np.maximum(prices * (1.0 + noise), 0.0)

            for i in range(len(K_grid)):
                rows.append({
                    "date": d,
                    "K": float(K_grid[i]),
                    "price_mid": float(prices[i]),
                    "cp_flag": "C",
                    "expiry": exp_date,
                    "r": r,
                    "q": q,
                    "S": float(S),
                })

    df = pd.DataFrame(rows)
    return df
