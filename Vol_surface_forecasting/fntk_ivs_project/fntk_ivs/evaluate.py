import numpy as np
import pandas as pd
from typing import Dict, Tuple
from .basis import TensorCubicBasis

def rmse_at_points(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))

def oos_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    num = np.sum((y_true - y_pred) ** 2)
    den = np.sum((y_true - y_true.mean()) ** 2) + 1e-12
    return float(1.0 - num / den)

def evaluate_predictions(days, preds_coeffs: Dict[pd.Timestamp, np.ndarray],
                         points_by_day: Dict[pd.Timestamp, Tuple[np.ndarray, np.ndarray, np.ndarray]],
                         basis: TensorCubicBasis):
    # Evaluate RMSE and OoR2 by reconstructing predicted surfaces at observed points.
    rmses, r2s, n_count = [], [], 0
    for d, coeffs_hat in preds_coeffs.items():
        if d not in points_by_day:
            continue
        m, tau, iv_true = points_by_day[d]
        iv_hat = basis.reconstruct(m, tau, coeffs_hat)
        rmses.append(rmse_at_points(iv_true, iv_hat))
        r2s.append(oos_r2(iv_true, iv_hat))
        n_count += len(iv_true)
    if len(rmses)==0:
        return float("nan"), float("nan"), 0
    return float(np.mean(rmses)), float(np.mean(r2s)), n_count
