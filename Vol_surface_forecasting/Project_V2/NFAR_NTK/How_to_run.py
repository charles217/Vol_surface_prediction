import os, json, joblib, sys, numpy as np
from train_nfar_ntk import train_nfar_ntk
from infer_nfar_ntk import load_nfar_ntk, forecast_next_coeffs
from reconstruct_surface import reconstruct_surface_from_coeffs
import Data_processing.Surface_processing as Surface_processing
#sys.modules['Surface_processing'] = Surface_processing


# --- Load Part 1 artifacts ---
print(20*"=")
print('Loading the surfaces...')
wpca = joblib.load(os.path.join("artifacts_iv_ntk", "wpca.joblib"))
with open(os.path.join("artifacts_iv_ntk", "part1_meta.json"), "r") as f:
    p1m = json.load(f)
grid_shape = tuple(p1m["grid_shape"])

# You already have Part-1 coeffs in memory as `coeffs` (T, k).
# If not, you can rebuild from stored surfaces OR persist coeffs after Part-1.

# 1) Train NFAR+NTK
print(20*"=")
print('Training the model...')
train_nfar_ntk(
    coeffs=coeffs,
    save_dir="artifacts_iv_ntk",
    n_lags=3,
    horizon=1,
    lam=5e-4,
    depth=3,
    nonlinearity="relu",
)

# 2) Load the trained model
print(20*"=")
print("Loading the trained model...")
mdl = load_nfar_ntk("artifacts_iv_ntk")

# 3) Forecast next PCA coefficients from the latest L
print(20*"=")
print("Forecast the next PCA coefficient form the latert L...")

L = mdl["meta"]["n_lags"]
recent = [coeffs[-i-1] for i in range(L)]   # [c_t, c_{t-1}, ..., c_{t-L+1}]
c_hat = forecast_next_coeffs(mdl, recent)   # (k,)

# 4) Reconstruct surface on your fixed grid
print(20*"=")
print("Reconstruct surface on your fixed grid...")
surface_hat = reconstruct_surface_from_coeffs(wpca, c_hat, grid_shape)
print("Forecast surface shape:", surface_hat.shape)  # (Nx, Nm)
