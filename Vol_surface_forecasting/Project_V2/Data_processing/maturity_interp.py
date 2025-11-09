# maturity_interp.py
import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline, interp1d

TRADING_DAYS = 252.0
# to check: do you want to swith to 365?


def interp_total_variance_to_tenors(
    x_obs, tau_obs, iv_obs,
    x_grid, tau_targets,
    min_pts_per_tau=8,
    max_extrap_td=15  # max allowed extrapolation in trading days
):
    """
    x_obs:   (N,) log-moneyness of observed quotes
    tau_obs: (N,) time-to-maturity in YEARS for observed quotes
    iv_obs:  (N,) implied vols for observed quotes
    x_grid:  (Nx,) target x grid
    tau_targets: (Nm,) target tenors in YEARS

    Returns: sigma_grid (Nx, Nm) with NaNs where interpolation is unreliable.
    """
    # 1) Build cross-sections by listed maturity (rounded to 1td buckets)
    df = pd.DataFrame({"x": x_obs, "tau": tau_obs, "iv": iv_obs}).dropna()
    if df.empty:
        return np.full((len(x_grid), len(tau_targets)), np.nan)

    df["tau_b"] = (df["tau"] * TRADING_DAYS).round().astype(int) / TRADING_DAYS
    groups = df.groupby("tau_b")

    # For each listed tau, spline IV in x_grid, then convert to total variance
    taus_listed = []
    w_x_tau = []  # total variance across x_grid at each listed tau
    for tb, g in groups:
        g = g.sort_values("x")
        if len(g) < min_pts_per_tau:
            continue
        # Spline iv(x) at this tau
        cs_x = CubicSpline(g["x"].values, g["iv"].values, bc_type="natural", extrapolate=True)
        iv_on_grid = cs_x(x_grid)  # (Nx,)
        iv_on_grid = np.clip(iv_on_grid, 1e-6, 5.0)
        w_on_grid  = (iv_on_grid**2) * tb  # total variance
        taus_listed.append(tb)
        w_x_tau.append(w_on_grid)

    if len(taus_listed) < 2:
        # Not enough maturities to interpolate in tau
        return np.full((len(x_grid), len(tau_targets)), np.nan)

    taus_listed = np.array(sorted(taus_listed))
    # Reorder w_x_tau to match sorted taus
    order = np.argsort(taus_listed)
    taus_listed = taus_listed[order]
    w_x_tau = np.stack([w_x_tau[i] for i in order], axis=1)  # (Nx, M_listed)

    # 2) For each x_grid point, interpolate w in tau with piecewise linear
    Nm = len(tau_targets)
    Nx = len(x_grid)
    W_target = np.full((Nx, Nm), np.nan)
    td_min, td_max = taus_listed.min()*TRADING_DAYS, taus_listed.max()*TRADING_DAYS

    for i in range(Nx):
        # linear interp in tau for total variance (calendar-arb friendly)
        lin_tau = interp1d(taus_listed, w_x_tau[i], kind="linear", fill_value="extrapolate", bounds_error=False)
        for j, tt in enumerate(tau_targets):
            td = tt * TRADING_DAYS
            # guard against aggressive extrapolation
            if (td < td_min - max_extrap_td) or (td > td_max + max_extrap_td):
                continue
            W_target[i, j] = float(lin_tau(tt))

    # Convert back to sigma on the target grid
    Sigma = np.full_like(W_target, np.nan)
    for j, tt in enumerate(tau_targets):
        if tt <= 0: 
            continue
        Sigma[:, j] = np.sqrt(np.clip(W_target[:, j], 0.0, None) / tt)
    return Sigma
