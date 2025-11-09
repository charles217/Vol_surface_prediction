import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional
from .ivs import fit_surface_coeffs
from .basis import TensorCubicBasis

@dataclass
class IVSDataset:
    basis: TensorCubicBasis
    days: List[pd.Timestamp]
    call_coeffs: Dict[pd.Timestamp, np.ndarray]
    put_coeffs: Dict[pd.Timestamp, np.ndarray]
    call_points: Dict[pd.Timestamp, Tuple[np.ndarray, np.ndarray, np.ndarray]]
    put_points: Dict[pd.Timestamp, Tuple[np.ndarray, np.ndarray, np.ndarray]]

# ------------------ Existing helpers kept for convenience ------------------
def generate_synthetic_surfaces(n_days=300, seed=42, m_bounds=(-2.5,2.5), tau_bounds=(1.0,280.0)):
    rng = np.random.default_rng(seed)
    basis = TensorCubicBasis(m_bounds=m_bounds, tau_bounds=tau_bounds)
    days = pd.date_range("2019-01-01", periods=n_days, freq="B")
    call_coeffs, put_coeffs = {}, {}
    call_pts, put_pts = {}, {}

    for t, date in enumerate(days):
        n = 400
        m = rng.uniform(m_bounds[0], m_bounds[1], size=n)
        tau = rng.uniform(tau_bounds[0], tau_bounds[1], size=n)

        level = 0.18 + 0.02*np.sin(2*np.pi*t/90.0)
        skew  = 0.02*np.tanh(-0.7*m) * (0.5 + 0.5*np.sin(2*np.pi*t/70.0))
        term  = 0.015*np.log1p(tau/30.0) * (0.6 + 0.4*np.cos(2*np.pi*t/120.0))
        curv  = 0.01*(m**2)/(1+np.abs(m)) * (0.6 + 0.4*np.sin(2*np.pi*t/45.0))
        iv_call = np.clip(level + skew + term + curv + rng.normal(0, 0.002, size=n), 0.05, 1.0)

        level_p = 0.19 + 0.02*np.cos(2*np.pi*t/110.0)
        skew_p  = 0.025*np.tanh(0.7*m) * (0.5 + 0.5*np.sin(2*np.pi*t/75.0))
        term_p  = 0.013*np.log1p(tau/25.0) * (0.7 + 0.3*np.cos(2*np.pi*t/100.0))
        curv_p  = 0.009*(m**2)/(1+np.abs(m)) * (0.5 + 0.5*np.sin(2*np.pi*t/55.0))
        iv_put  = np.clip(level_p + skew_p + term_p + curv_p + rng.normal(0, 0.002, size=n), 0.05, 1.0)

        y_call, _ = fit_surface_coeffs(m, tau, iv_call, m_bounds, tau_bounds)
        y_put, _  = fit_surface_coeffs(m, tau, iv_put,  m_bounds, tau_bounds)

        call_coeffs[date] = y_call
        put_coeffs[date]  = y_put
        call_pts[date] = (m, tau, iv_call)
        put_pts[date]  = (m, tau, iv_put)

    return IVSDataset(basis=basis, days=list(days),
                      call_coeffs=call_coeffs, put_coeffs=put_coeffs,
                      call_points=call_pts, put_points=put_pts)

def load_csv_as_dataset(csv_path, m_bounds=(-2.5,2.5), tau_bounds=(1.0,280.0)):
    df = pd.read_csv(csv_path)
    df["date"] = pd.to_datetime(df["date"])
    basis = TensorCubicBasis(m_bounds=m_bounds, tau_bounds=tau_bounds)

    call_coeffs, put_coeffs = {}, {}
    call_pts, put_pts = {}, {}
    days = sorted(df["date"].unique())

    for date in days:
        for side in ["call", "put"]:
            sub = df[(df["date"]==date) & (df["type"].str.lower()==side)]
            if len(sub)==0:
                continue
            m = sub["m"].values.astype(float)
            tau = sub["tau_days"].values.astype(float)
            iv = sub["iv"].values.astype(float)
            ok = np.isfinite(m) & np.isfinite(tau) & np.isfinite(iv) & (tau>0)
            m, tau, iv = m[ok], tau[ok], iv[ok]
            if len(m) < 16:
                continue
            y, _ = fit_surface_coeffs(m, tau, iv, m_bounds, tau_bounds)
            if side=="call":
                call_coeffs[date] = y
                call_pts[date] = (m, tau, iv)
            else:
                put_coeffs[date] = y
                put_pts[date] = (m, tau, iv)

    return IVSDataset(basis=basis, days=list(pd.to_datetime(days)),
                      call_coeffs=call_coeffs, put_coeffs=put_coeffs,
                      call_points=call_pts, put_points=put_pts)

def load_spx_as_dataset(spx_path: str,
                        m_col: str = "Moneyness_M",
                        tau_col: str = "Maturity",
                        iv_col: str = "IV",
                        date_col: str = "Date",
                        pc_flag_col: str = "PC_flag",
                        put_value: int = -1,
                        call_value: int = 1,
                        m_bounds=(-2.5, 2.5),
                        tau_bounds=(1.0, 280.0),
                        min_points_per_side: int = 32) -> IVSDataset:
    """
    Load the provided SPX.data format, which includes columns:
      Date, Strike, Bid, Ask, Premium, IV, Spot, IR, Volume, Exp_date, Maturity,
      PC_flag, DividendYield, Year, ForwardPrice, Moneyness_M

    We build per-day surfaces for puts (PC_flag = -1 by default) and calls (PC_flag = 1).
    The basis fit uses (m = Moneyness_M, tau_days = Maturity, iv = IV).

    Args:
      spx_path: path to SPX.data (CSV with comma delimiter).
      min_points_per_side: minimum number of points required to fit a surface for a side on a given day.
    """
    df = pd.read_csv(spx_path)

    # parse date col (YYYYMMDD as int -> Timestamp)
    if np.issubdtype(df[date_col].dtype, np.number):
        df["date"] = pd.to_datetime(df[date_col].astype(str), format="%Y%m%d")
    else:
        df["date"] = pd.to_datetime(df[date_col])

    # basic cleaning
    for c in [m_col, tau_col, iv_col, pc_flag_col]:
        if c not in df.columns:
            raise ValueError(f"Required column '{c}' not found in SPX file.")
    # keep finite rows with positive maturity and reasonable IV
    df = df[np.isfinite(df[m_col]) & np.isfinite(df[tau_col]) & np.isfinite(df[iv_col])]
    df = df[df[tau_col] > 0]
    df = df[(df[iv_col] > 0) & (df[iv_col] < 5.0)]

    basis = TensorCubicBasis(m_bounds=m_bounds, tau_bounds=tau_bounds)
    call_coeffs, put_coeffs = {}, {}
    call_pts, put_pts = {}, {}

    days = sorted(df["date"].unique())
    for date in days:
        day_df = df[df["date"] == date]

        # PUTS
        puts = day_df[day_df[pc_flag_col] == put_value]
        if len(puts) >= min_points_per_side:
            m = puts[m_col].to_numpy(float)
            tau = puts[tau_col].to_numpy(float)
            iv  = puts[iv_col].to_numpy(float)
            ok = np.isfinite(m) & np.isfinite(tau) & np.isfinite(iv)
            m, tau, iv = m[ok], tau[ok], iv[ok]
            if len(m) >= min_points_per_side:
                y_put, _ = fit_surface_coeffs(m, tau, iv, m_bounds, tau_bounds)
                put_coeffs[date] = y_put
                put_pts[date] = (m, tau, iv)

        # CALLS
        calls = day_df[day_df[pc_flag_col] == call_value]
        if len(calls) >= min_points_per_side:
            m = calls[m_col].to_numpy(float)
            tau = calls[tau_col].to_numpy(float)
            iv  = calls[iv_col].to_numpy(float)
            ok = np.isfinite(m) & np.isfinite(tau) & np.isfinite(iv)
            m, tau, iv = m[ok], tau[ok], iv[ok]
            if len(m) >= min_points_per_side:
                y_call, _ = fit_surface_coeffs(m, tau, iv, m_bounds, tau_bounds)
                call_coeffs[date] = y_call
                call_pts[date] = (m, tau, iv)

    return IVSDataset(basis=basis, days=list(pd.to_datetime(days)),
                      call_coeffs=call_coeffs, put_coeffs=put_coeffs,
                      call_points=call_pts, put_points=put_pts)
