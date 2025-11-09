# example_usage.py
import pandas as pd
from Surface_processing import make_default_grid, build_surface_dataset_linear, save_part1_artifacts
import numpy as np
import matplotlib.pyplot as plt
from artificial_quotes import generate_artificial_quotes

# quotes DataFrame must have: [date, K, price_mid, cp_flag, expiry, r, q, S]
# 1) make synthetic quotes for ~6 months
df_quotes = generate_artificial_quotes(
    start_date="2023-01-02",
    end_date="2023-06-30",
    maturities_days=(7,14,21,30,45,60,90,120,180,270,365),
    strikes_per_tau=31,           # ~ your x-grid density
    start_price=4200.0,
    r_annual=0.025,
    q_annual=0.012,
    price_noise_bps=3.0,
    seed=7
)

# one row per option quote; date/expiry can be strings parseable by pandas.

grid = make_default_grid(nx=31, x_min=-0.5, x_max=0.5,
                         maturities_days=(7,14,21,30,45,60,90,120,180,270,365))

surfaces, pca_model, coeffs, dates = build_surface_dataset_linear(
    quotes=df_quotes,                  # your cleaned quotes
    grid=grid,
    use_total_variance=False,          # keep IV; set True to store total variance
    weights_scheme="atm_focus",
    n_components=24,
    min_pts_per_tau=5,
    max_extrap_td=15
)

# surfaces.shape == (T, Nx*Nm) ; coeffs.shape == (T, k)
# Feed `coeffs` to your NFAR/NTK Part 2 builder.

# --- Print + graph the latest surface ---

Nx, Nm = grid.shape
last_idx = -1  # most recent
surface_vec = surfaces[last_idx]
surface = surface_vec.reshape(Nx, Nm)  # (x, tau)

# Basic stats
print(f"Surface date: {pd.to_datetime(dates[last_idx]).date()}")
print(f"Grid: {Nx} x-points × {Nm} tenors")
print(f"IV range: {np.nanmin(surface):.4f} to {np.nanmax(surface):.4f}")

# Heatmap (x on horizontal axis, tenor (calendar days) on vertical)
fig = plt.figure()
ax = plt.gca()
im = ax.imshow(
    surface.T,                        # (Nm, Nx): put tenor on the vertical axis
    origin="lower",
    aspect="auto",
    extent=[
        float(grid.x_grid[0]), float(grid.x_grid[-1]),           # x range
        float(grid.tau_grid[0] * 365.0), float(grid.tau_grid[-1] * 365.0)  # tenor in days
    ],
)
plt.colorbar(im, ax=ax, label="Implied Volatility")
ax.set_xlabel("log-moneyness  x = ln(K/F)")
ax.set_ylabel("tenor (calendar days)")
ax.set_title("Implied Volatility Surface — most recent date")
plt.tight_layout()
plt.show()


save_part1_artifacts(
    save_dir="artifacts_iv_ntk",
    wpca=pca_model,
    grid=grid,
    use_total_variance=False,   # or True if you stored w = sigma^2 * tau
    n_components=24
)