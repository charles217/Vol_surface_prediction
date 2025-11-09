import jax, jax.numpy as jnp
from neural_tangents import stax
import numpy as np
from functools import partial
from numpy.linalg import solve

def build_ntk_kernel(depth: int = 3, nonlinearity: str = "relu"):
    act = stax.Relu if nonlinearity.lower() == "relu" else stax.Gelu
    layers = []
    for _ in range(depth - 1):
        layers += [stax.Dense(1024), act()]
    layers += [stax.Dense(1)]
    _, _, kernel_fn = stax.serial(*layers)
    return jax.jit(partial(kernel_fn, get="ntk"))

def _gram_blocks(kernel_fn, X, Y=None, batch=2048):
    Xj = jnp.asarray(X)
    if Y is None:
        n = X.shape[0]
        K = np.zeros((n, n), dtype=np.float32)
        step = min(batch, n)
        for i in range(0, n, step):
            K[i:i+step] = np.asarray(kernel_fn(Xj[i:i+step], Xj))
        return K
    Yj = jnp.asarray(Y)
    m = X.shape[0]
    Kxy = np.zeros((m, Y.shape[0]), dtype=np.float32)
    step = min(batch, m)
    for i in range(0, m, step):
        Kxy[i:i+step] = np.asarray(kernel_fn(jnp.asarray(X[i:i+step]), Yj))
    return Kxy

def krr_fit(kernel_fn, Xs, Ys, lam=1e-4, batch=2048):
    K = _gram_blocks(kernel_fn, Xs, batch=batch)         # (N,N)
    A = K + lam * np.eye(K.shape[0], dtype=K.dtype)
    alpha = solve(A, Ys)                                  # (N,k)
    return {"alpha": alpha.astype(np.float32), "X_train": Xs.astype(np.float32)}

def krr_predict(model, kernel_fn, Xs_new, batch=2048):
    K_star = _gram_blocks(kernel_fn, Xs_new, model["X_train"], batch=batch)  # (M,N)
    return K_star @ model["alpha"]                                           # (M,k)
