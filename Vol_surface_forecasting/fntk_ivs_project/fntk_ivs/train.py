import numpy as np
import pandas as pd
from typing import Dict, List, Tuple
from dataclasses import dataclass
from .features import build_lag_features, concat_dwm
from .ntk import TrainConfig, train_mlp, predict_mlp

@dataclass
class Scaling:
    mux: np.ndarray
    sx: np.ndarray
    muy: np.ndarray
    sy: np.ndarray

def standardize_xy(X: np.ndarray, Y: np.ndarray):
    mux = X.mean(axis=0)
    sx = X.std(axis=0) + 1e-8
    muy = Y.mean(axis=0)
    sy = Y.std(axis=0) + 1e-8
    return (X - mux) / sx, (Y - muy) / sy, Scaling(mux, sx, muy, sy)

def apply_scaling(X: np.ndarray, sc: Scaling) -> np.ndarray:
    return (X - sc.mux) / sc.sx

def invert_scaling(Ystd: np.ndarray, sc: Scaling) -> np.ndarray:
    return Ystd * sc.sy + sc.muy

def build_datasets(days: List[pd.Timestamp], coeffs: Dict[pd.Timestamp, np.ndarray]):
    Xd, Xw, Xm = build_lag_features(days, coeffs)
    X_list = []
    for i, d in enumerate(days):
        if d in Xd and d in Xw and d in Xm:
            x = concat_dwm(Xd[d], Xw[d], Xm[d])
            X_list.append((d, x))
    return X_list

def rolling_train_predict(days: List[pd.Timestamp],
                          coeffs_by_day: Dict[pd.Timestamp, np.ndarray],
                          horizon: int,
                          window_train: int = 250,
                          window_val: int = 50,
                          cfg: TrainConfig = TrainConfig()):
    preds = {}
    X_list = build_datasets(days, coeffs_by_day)
    x_by_date = {d: x for (d, x) in X_list}

    for i, date in enumerate(days):
        if date not in x_by_date:
            continue
        if i + horizon >= len(days):
            continue
        target_date = days[i + horizon]
        if target_date not in coeffs_by_day:
            continue

        end_idx = i  # exclusive
        start_idx = max(0, end_idx - (window_train + window_val))
        train_range = days[start_idx:end_idx]

        X_tr, Y_tr, X_va, Y_va = [], [], [], []
        split_idx = max(start_idx, end_idx - window_val)
        for d in train_range:
            if d not in x_by_date:
                continue
            idx_d = days.index(d)
            if idx_d + horizon >= len(days):
                continue
            d_target = days[idx_d + horizon]
            if d_target not in coeffs_by_day:
                continue
            x = x_by_date[d]
            y = coeffs_by_day[d_target]
            if d >= days[split_idx]:
                X_va.append(x); Y_va.append(y)
            else:
                X_tr.append(x); Y_tr.append(y)

        if len(X_tr) < 50 or len(X_va) < 20:
            continue

        X_tr = np.stack(X_tr, axis=0)
        Y_tr = np.stack(Y_tr, axis=0)
        X_va = np.stack(X_va, axis=0)
        Y_va = np.stack(Y_va, axis=0)

        Xtr_std, Ytr_std, sc = standardize_xy(X_tr, Y_tr)
        Xva_std = apply_scaling(X_va, sc)
        net, hist = train_mlp(Xtr_std, Ytr_std, Xva_std, (Y_va - sc.muy)/sc.sy, cfg)

        x_cur_std = apply_scaling(x_by_date[date][None, :], sc)
        y_hat_std = predict_mlp(net, x_cur_std, device=cfg.device)
        y_hat = invert_scaling(y_hat_std, sc)[0]
        preds[target_date] = y_hat

    return preds
