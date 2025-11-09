import os, json, joblib, numpy as np
from ntk_krr import build_ntk_kernel, krr_predict

def load_nfar_ntk(save_dir="artifacts_iv_ntk"):
    with open(os.path.join(save_dir, "meta.json"), "r") as f:
        meta = json.load(f)
    xsc = joblib.load(os.path.join(save_dir, "xsc.joblib"))
    ysc = joblib.load(os.path.join(save_dir, "ysc.joblib"))
    alpha = np.load(os.path.join(save_dir, "alpha.npy"))
    X_train = np.load(os.path.join(save_dir, "X_train.npy"))
    kernel_fn = build_ntk_kernel(depth=meta["depth"], nonlinearity=meta["nonlinearity"])
    return {"xsc": xsc, "ysc": ysc, "alpha": alpha, "X_train": X_train, "meta": meta, "kernel_fn": kernel_fn}

def make_feature_from_coeffs_recent(coeffs_recent, n_lags):
    """
    coeffs_recent: list/array of length >= L (most-recent first); each (k,)
    """
    L = n_lags
    assert len(coeffs_recent) >= L
    stacked = np.stack(coeffs_recent[:L], axis=0)
    return stacked.reshape(1, -1)  # (1, kL)

def forecast_next_coeffs(model, coeffs_recent):
    xsc, ysc, meta = model["xsc"], model["ysc"], model["meta"]
    X_feat = make_feature_from_coeffs_recent(coeffs_recent, meta["n_lags"])
    Xs_feat = xsc.transform(X_feat)
    krr_model = {"alpha": model["alpha"], "X_train": model["X_train"]}
    Yhat_s = krr_predict(krr_model, model["kernel_fn"], Xs_feat)
    return ysc.inverse_transform(Yhat_s)[0]  # (k,)
