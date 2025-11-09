import numpy as np

def _bernstein_cubic(u):
    # Returns 4 cubic Bernstein basis values at u in [0,1].
    u = np.asarray(u)
    B0 = (1 - u) ** 3
    B1 = 3 * u * (1 - u) ** 2
    B2 = 3 * u ** 2 * (1 - u)
    B3 = u ** 3
    return np.stack([B0, B1, B2, B3], axis=-1)  # (..., 4)

def _normalize(x, x_min, x_max):
    u = (x - x_min) / (x_max - x_min + 1e-12)
    return np.clip(u, 0.0, 1.0)

class TensorCubicBasis:
    '''
    Tensor-product cubic Bernstein basis over rectangular domain:
      m in [m_min, m_max], tau in [tau_min, tau_max]
    Produces J = 16 basis functions phi_{k,l}(m, tau) = B_k(m_norm) * B_l(tau_norm).
    '''
    def __init__(self, m_bounds=(-2.5, 2.5), tau_bounds=(1.0, 280.0)):
        self.m_min, self.m_max = m_bounds
        self.tau_min, self.tau_max = tau_bounds
        self.idx_pairs = [(i, j) for i in range(4) for j in range(4)]
        self.J = 16

    def design_matrix(self, m, tau):
        # Build design matrix B of shape (N, 16) for N points (m, tau).
        m = np.asarray(m).reshape(-1)
        tau = np.asarray(tau).reshape(-1)
        assert m.shape == tau.shape
        N = m.shape[0]
        u_m = _normalize(m, self.m_min, self.m_max)
        u_t = _normalize(tau, self.tau_min, self.tau_max)
        Bm = _bernstein_cubic(u_m)  # (N, 4)
        Bt = _bernstein_cubic(u_t)  # (N, 4)
        B = np.empty((N, 16), dtype=float)
        col = 0
        for i in range(4):
            for j in range(4):
                B[:, col] = Bm[:, i] * Bt[:, j]
                col += 1
        return B

    def fit_coefficients(self, m, tau, iv, ridge=0.0):
        # Solve for coefficients y in least squares (with optional L2 ridge).
        m = np.asarray(m).reshape(-1)
        tau = np.asarray(tau).reshape(-1)
        iv = np.asarray(iv).reshape(-1)
        B = self.design_matrix(m, tau)  # (N, 16)
        if ridge > 0:
            BtB = B.T @ B + ridge * np.eye(B.shape[1])
            Btv = B.T @ iv
            y = np.linalg.solve(BtB, Btv)
        else:
            y, *_ = np.linalg.lstsq(B, iv, rcond=None)
        return y

    def reconstruct(self, m, tau, coeffs):
        # Evaluate surface given coeffs y (shape (16,)) at points (m, tau).
        B = self.design_matrix(m, tau)
        return B @ coeffs
