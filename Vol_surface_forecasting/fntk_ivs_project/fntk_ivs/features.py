import numpy as np
from typing import Dict, List, Tuple
import pandas as pd

def build_lag_features(days: List[pd.Timestamp], coeffs_by_day: Dict[pd.Timestamp, np.ndarray]):
    # Returns dictionaries (Xd, Xw, Xm) of per-day coefficient vectors.
    Xd, Xw, Xm = {}, {}, {}
    for i, d in enumerate(days):
        if d not in coeffs_by_day:
            continue
        y_d = coeffs_by_day[d]
        Xd[d] = y_d
        if i >= 4:
            ys = [coeffs_by_day[days[j]] for j in range(i-4, i+1) if days[j] in coeffs_by_day]
            if len(ys)==5:
                Xw[d] = np.mean(ys, axis=0)
        if i >= 21:
            ys = [coeffs_by_day[days[j]] for j in range(i-21, i+1) if days[j] in coeffs_by_day]
            if len(ys)==22:
                Xm[d] = np.mean(ys, axis=0)
    return Xd, Xw, Xm

def concat_dwm(xd: np.ndarray, xw: np.ndarray, xm: np.ndarray):
    return np.concatenate([xd, xw, xm], axis=0)
