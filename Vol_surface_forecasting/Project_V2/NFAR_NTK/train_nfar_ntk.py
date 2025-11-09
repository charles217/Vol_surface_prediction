import os, json, joblib, numpy as np
from nfar_dataset import make_supervised, standardize_train
from ntk_krr import build_ntk_kernel, krr_fit

def train_nfar_ntk(
    coeffs,                       # (T,k) from Part 1
    save_dir="artifacts_iv_ntk",
    n_lags=3,
    horizon=1,
    lam=5e-4,
    depth=3,
    nonlinearity="relu",
):
    os.makedirs(save_dir, exist_ok=True)

    X, Y, t_idx = make_supervised(coeffs, n_lags=n_lags, horizon=horizon)
    xsc, ysc = standardize_train(X, Y)
    Xs, Ys = xsc.transform(X), ysc.transform(Y)

    kernel_fn = build_ntk_kernel(depth=depth, nonlinearity=nonlinearity)
    model = krr_fit(kernel_fn, Xs, Ys, lam=lam)

    joblib.dump(xsc, os.path.join(save_dir, "xsc.joblib"))
    joblib.dump(ysc, os.path.join(save_dir, "ysc.joblib"))
    np.save(os.path.join(save_dir, "alpha.npy"), model["alpha"])
    np.save(os.path.join(save_dir, "X_train.npy"), model["X_train"])
    with open(os.path.join(save_dir, "meta.json"), "w") as f:
        json.dump(dict(n_lags=n_lags, horizon=horizon, lam=lam, depth=depth, nonlinearity=nonlinearity), f)
    np.save(os.path.join(save_dir, "t_idx.npy"), t_idx)

    return {"X": X, "Y": Y, "xsc": xsc, "ysc": ysc}
