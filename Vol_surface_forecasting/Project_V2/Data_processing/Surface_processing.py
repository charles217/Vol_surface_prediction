# part1_surface_prep_linear.py
import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Sequence, Tuple, Optional
from sklearn.decomposition import PCA
from scipy.interpolate import interp1d
import os
import json
import joblib
from types import SimpleNamespace

# =========================
# Basics
# =========================
TRADING_DAYS = 252.0

def yearfrac(t0: pd.Timestamp, t1: pd.Timestamp):
    return (t1 - t0).days / 365.0

def log_moneyness(K: float, F: float):
    return np.log(max(K, 1e-12) / max(F, 1e-12))

# Black Scholes + IV inversion 

def _Phi(z):
    import math
    return 0.5 * (1.0 + math.erf(z / np.sqrt(2.0)))

def bs_call_price(F, K, tau, sigma, df=1.0):
    if sigma <= 0.0 or tau <= 0.0:
        return df * max(F - K, 0.0)
    vol = sigma * np.sqrt(tau)
    d1 = (np.log(F / K) + 0.5 * vol * vol) / vol
    d2 = d1 - vol
    return df * (F * _Phi(d1) - K * _Phi(d2))

def implied_vol_call_brent(price, F, K, tau, df=1.0, lo=1e-6, hi=5.0, tol=1e-7, maxit=100):
    intrinsic = df * max(F - K, 0.0)
    theo_hi = bs_call_price(F, K, tau, hi, df)
    price = float(price)
    if price < intrinsic - 1e-10 or price > theo_hi + 1e-10:
        return np.nan
    a, b = lo, hi
    fa = bs_call_price(F, K, tau, a, df) - price
    fb = bs_call_price(F, K, tau, b, df) - price
    if fa * fb > 0:
        return np.nan
    for _ in range(maxit):
        c = 0.5 * (a + b)
        fc = bs_call_price(F, K, tau, c, df) - price
        if abs(fc) < tol or (b - a) / 2 < tol:
            return max(c, 1e-9)
        if fa * fc <= 0:
            b, fb = c, fc
        else:
            a, fa = c, fc
    return np.nan

# =========================
# Fixed grids
# =========================
@dataclass
class SurfaceGrid:
    x_grid: np.ndarray          # log-moneyness grid, shape (Nx,)
    tau_grid: np.ndarray        # target tenors (years), shape (Nm,)
    shape: Tuple[int, int]

def make_default_grid(
    nx: int = 31,
    x_min: float = -0.5,
    x_max: float = 0.5,
    maturities_days: Sequence[int] = (7, 14, 21, 30, 45, 60, 90, 120, 180, 270, 365)):
    
    # return SurfaceGrid object 

    xg = np.linspace(x_min, x_max, nx)
    tg = np.asarray(maturities_days, dtype=float) / 365.0
    
    return SurfaceGrid(xg, tg, (nx, len(tg)))

# =========================
# Linear-only interpolation
# =========================
def _linear_in_x(x_obs, y_obs, x_grid):
    """
    Piecewise-linear in x with safe fallbacks and deduping.
    """
    x_obs = np.asarray(x_obs)
    y_obs = np.asarray(y_obs)
    idx = np.argsort(x_obs)
    x_sorted, y_sorted = x_obs[idx], y_obs[idx]
    ux, inv = np.unique(x_sorted, return_inverse=True)
    if len(ux) == 1:
        return np.full_like(x_grid, y_sorted.mean(), dtype=float)
    y_avg = np.array([y_sorted[inv == i].mean() for i in range(len(ux))])
    f = interp1d(ux, y_avg, kind="linear", fill_value="extrapolate", bounds_error=False)
    return f(x_grid)

def grid_one_day_linear_only(
    day_quotes: pd.DataFrame,
    grid: SurfaceGrid,
    min_pts_per_tau: int = 5,
    max_extrap_td: int = 15,
    use_total_variance: bool = False):  # optional transform for storage/PCA 
    #-> np.ndarray:
    
    """
    Build a surface for one date on a fixed (x_grid, tau_grid) using:
      - linear in x to get smiles at each listed expiry
      - linear in tau on total variance to reach target tenors
    day_quotes columns required: [date, K, price_mid, expiry, r, q, S]
    Returns: Sigma (Nx, Nm) possibly with NaNs near unsupported edges.
    """
    day = day_quotes.copy()
    if day.empty:
        return np.full(grid.shape, np.nan)

    d0 = pd.to_datetime(day["date"].iloc[0])
    tau = day["expiry"].apply(lambda e: yearfrac(d0, pd.to_datetime(e))).to_numpy()

    r = day["r"].to_numpy()
    q = day["q"].to_numpy()
    S = day["S"].to_numpy()
    F = S * np.exp((r - q) * tau)
    K = day["K"].to_numpy()
    df = np.exp(-r * tau)
    x  = np.log(np.maximum(K, 1e-12) / np.maximum(F, 1e-12))

    P = day["price_mid"].to_numpy()
    iv = np.array([implied_vol_call_brent(P[i]/df[i], F[i], K[i], tau[i], df[i]) for i in range(len(P))])
    good = np.isfinite(iv) & (iv > 1e-6) & (iv < 5.0)
    x_obs, tau_obs, iv_obs = x[good], tau[good], iv[good]

    df_obs = pd.DataFrame({"x": x_obs, "tau": tau_obs, "iv": iv_obs})
    if df_obs.empty:
        return np.full(grid.shape, np.nan)

    # --- bucket by listed maturity at 1-trading-day resolution ---
    df_obs["tau_b"] = (df_obs["tau"] * TRADING_DAYS).round().astype(int) / TRADING_DAYS
    groups = df_obs.groupby("tau_b")

    taus_listed = []
    w_x_tau = []  # total variance along x_grid per listed tau

    for tb, g in groups:
        if len(g) < min_pts_per_tau:
            continue
        g = g.sort_values("x")
        iv_on_x = _linear_in_x(g["x"].to_numpy(), g["iv"].to_numpy(), grid.x_grid)
        iv_on_x = np.clip(iv_on_x, 1e-6, 5.0)
        w_on_x  = (iv_on_x ** 2) * tb  # total variance slice at this tau
        taus_listed.append(tb)
        w_x_tau.append(w_on_x)

    if len(taus_listed) < 2:
        return np.full(grid.shape, np.nan)

    order = np.argsort(taus_listed)
    taus_listed = np.asarray(taus_listed)[order]
    w_x_tau = np.stack([w_x_tau[i] for i in order], axis=1)  # shape (Nx, M_listed)

    # --- linear in tau for total variance -> fixed tenors ---
    Nx, Nm = grid.shape
    W_target = np.full((Nx, Nm), np.nan)
    td_min, td_max = taus_listed.min() * TRADING_DAYS, taus_listed.max() * TRADING_DAYS

    for i in range(Nx):
        f_tau = interp1d(taus_listed, w_x_tau[i], kind="linear", fill_value="extrapolate", bounds_error=False)
        for j, tt in enumerate(grid.tau_grid):
            td = tt * TRADING_DAYS
            if (td < td_min - max_extrap_td) or (td > td_max + max_extrap_td):
                continue  # leave NaN when extrapolation is too aggressive
            W_target[i, j] = float(f_tau(tt))

    # --- back to sigma on the target grid (or keep total variance if requested) ---
    if use_total_variance:
        # store total variance grid directly (good for later PCA)
        return np.clip(W_target, 0.0, None)
    else:
        Sigma = np.full_like(W_target, np.nan)
        for j, tt in enumerate(grid.tau_grid):
            if tt > 0:
                Sigma[:, j] = np.sqrt(np.clip(W_target[:, j], 0.0, None) / tt)
        return Sigma

# =========================
# Weighted PCA wrapper (unchanged API)
# =========================
class WeightedPCA:
    """
    Weighted PCA via column scaling:
    PCA on (S - mean) * diag(sqrt(w)).
    """
    def __init__(self, n_components: int, weights: Optional[np.ndarray] = None, random_state: int = 0):
        self.n_components = n_components
        self.weights = weights
        self.random_state = random_state
        self._pca = PCA(n_components=n_components, svd_solver="full", whiten=False, random_state=random_state)
        self.mean_ = None
        self.scale_ = None

    def fit_transform(self, S: np.ndarray) -> np.ndarray:
        self.mean_ = S.mean(axis=0)
        X = S - self.mean_
        if self.weights is not None:
            self.scale_ = np.sqrt(np.clip(self.weights, 0.0, None))
            Xw = X * self.scale_
        else:
            self.scale_ = None
            Xw = X
        return self._pca.fit_transform(Xw)

    def transform(self, S: np.ndarray) -> np.ndarray:
        X = S - self.mean_
        Xw = X * self.scale_ if self.scale_ is not None else X
        return self._pca.transform(Xw)

    def inverse_transform(self, Z: np.ndarray) -> np.ndarray:
        Xw_rec = self._pca.inverse_transform(Z)
        X_rec  = Xw_rec / self.scale_ if self.scale_ is not None else Xw_rec
        return X_rec + self.mean_

    @property
    def components_(self):
        if self.scale_ is None:
            return self._pca.components_
        return self._pca.components_ * self.scale_[None, :]

# =========================
# End-to-end dataset builder
# =========================
def build_surface_dataset_linear(
    quotes: pd.DataFrame,
    # required columns: [date, K, price_mid, cp_flag, expiry, r, q, S]
    grid: SurfaceGrid,
    use_total_variance: bool = False,  # keep as total variance for PCA
    weights_scheme: str = "atm_focus",
    n_components: int = 24,
    min_pts_per_tau: int = 5,
    max_extrap_td: int = 15,
    nan_row_threshold: float = 0.9,
):
    """
    Returns:
      surfaces: (T, G) array on the fixed grid (IV or total variance per flag)
      pca_model: WeightedPCA
      coeffs: (T, k)
      dates: list[pd.Timestamp]
    """
    dates = sorted(pd.to_datetime(quotes["date"].unique()))
    Nx, Nm = grid.shape
    G = Nx * Nm
    surface_rows = []
    kept_dates = []

    for d in dates:
        day_q = quotes[quotes["date"] == d]
        Sigma = grid_one_day_linear_only(
            day_q, grid,
            min_pts_per_tau=min_pts_per_tau,
            max_extrap_td=max_extrap_td,
            use_total_variance=use_total_variance
        )
        surface_rows.append(Sigma.reshape(-1))
        kept_dates.append(d)

    M = np.vstack(surface_rows)  # (T, G)

    # Drop days with too many NaNs
    good_rows = np.isfinite(M).sum(axis=1) > int(nan_row_threshold * G)
    M = M[good_rows]
    dates = [d for i, d in enumerate(kept_dates) if good_rows[i]]

    # Column-wise fill for remaining NaNs (median)
    col_med = np.nanmedian(M, axis=0)
    r, c = np.where(~np.isfinite(M))
    M[r, c] = col_med[c]

    # Weights (optional): emphasize ATM and short/medium tenors
    if weights_scheme == "atm_focus":
        wx = np.exp(-(grid.x_grid[:, None] ** 2) / (2 * 0.12 ** 2))     # (Nx,1)
        wt = 1.0 / (1.0 + 3.0 * grid.tau_grid[None, :])                 # (1,Nm)
        W = (wx * wt).reshape(-1)
    else:
        W = None

    wpca = WeightedPCA(n_components=n_components, weights=W)
    coeffs = wpca.fit_transform(M)

    return M, wpca, coeffs, dates

# =========================
# Dataset Loader
# =========================

def save_part1_artifacts(
    save_dir,
    wpca,                 # your WeightedPCA from Part 1
    grid,                 # SurfaceGrid with x_grid, tau_grid, shape
    use_total_variance,   # bool
    n_components          # int
):
    os.makedirs(save_dir, exist_ok=True)
    # PCA model (joblib can pickle the custom wrapper)
    joblib.dump(wpca, os.path.join(save_dir, "wpca.joblib"))
    # Grid
    np.save(os.path.join(save_dir, "x_grid.npy"), grid.x_grid)
    np.save(os.path.join(save_dir, "tau_grid.npy"), grid.tau_grid)
    # Metadata
    meta = {
        "grid_shape": tuple(grid.shape),
        "use_total_variance": bool(use_total_variance),
        "n_components": int(n_components)
    }
    with open(os.path.join(save_dir, "part1_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

def load_part1_artifacts(save_dir="artifacts_iv_ntk"):
    wpca = joblib.load(os.path.join(save_dir, "wpca.joblib"))
    x_grid = np.load(os.path.join(save_dir, "x_grid.npy"))
    tau_grid = np.load(os.path.join(save_dir, "tau_grid.npy"))
    with open(os.path.join(save_dir, "part1_meta.json"), "r") as f:
        meta = json.load(f)
    grid_shape = tuple(meta["grid_shape"])
    use_total_variance = bool(meta["use_total_variance"])
    n_components = int(meta["n_components"])
    # lightweight container similar to your SurfaceGrid
    grid = SimpleNamespace(x_grid=x_grid, tau_grid=tau_grid, shape=grid_shape)
    return {"wpca": wpca, "grid": grid, "use_total_variance": use_total_variance, "n_components": n_components}
