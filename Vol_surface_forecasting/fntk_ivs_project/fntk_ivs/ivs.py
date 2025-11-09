import numpy as np
from .basis import TensorCubicBasis

def normalized_moneyness(K, F_tau, tau_years, iv_atm_tau):
    # m = ln(K / F_tau) / (sqrt(tau_years) * IV_atm(tau))
    tau_years = np.maximum(tau_years, 1e-8)
    denom = np.sqrt(tau_years) * np.maximum(iv_atm_tau, 1e-8)
    return np.log(np.maximum(K, 1e-12) / np.maximum(F_tau, 1e-12)) / denom

def fit_surface_coeffs(m, tau_days, iv, m_bounds=(-2.5, 2.5), tau_bounds=(1.0, 280.0)):
    # Fit a functional surface from point observations using 16-dim tensor-cubic basis.
    basis = TensorCubicBasis(m_bounds=m_bounds, tau_bounds=tau_bounds)
    coeffs = basis.fit_coefficients(m, tau_days, iv)
    return coeffs, basis
