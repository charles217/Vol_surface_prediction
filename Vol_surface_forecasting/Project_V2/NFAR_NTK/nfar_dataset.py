import numpy as np
from sklearn.preprocessing import StandardScaler

def make_supervised(coeffs: np.ndarray, n_lags: int = 3, horizon: int = 1):
    """
    coeffs: (T, k)
    Returns X: (N, k*L), Y: (N, k), t_idx: (N,)
    """
    T, k = coeffs.shape
    N = T - n_lags - horizon + 1
    X = np.zeros((N, k * n_lags), dtype=np.float32)
    Y = np.zeros((N, k), dtype=np.float32)
    t_idx = np.empty(N, dtype=int)
    for i in range(N):
        # [c_t, c_{t-1}, ..., c_{t-L+1}] (most recent first)
        window = coeffs[i:i+n_lags][::-1].reshape(-1)
        X[i] = window
        Y[i] = coeffs[i + n_lags + horizon - 1]
        t_idx[i] = i + n_lags - 1
    return X, Y, t_idx

def standardize_train(X_train, Y_train):
    xsc = StandardScaler().fit(X_train)
    ysc = StandardScaler().fit(Y_train)
    return xsc, ysc

