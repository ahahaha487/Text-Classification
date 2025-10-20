import numpy as np
from numpy.random import default_rng
from scipy.linalg import toeplitz, svd


def set_all_seeds(seed: int) -> np.random.Generator:
    """Create a reproducible RNG and set numpy's global seed for libs relying on it."""
    np.random.seed(seed)
    return default_rng(seed)


def toeplitz_cov(p: int, rho: float = 0.7) -> np.ndarray:
    """Construct a Toeplitz covariance matrix with entries rho^{|i-j|}."""
    idx = np.arange(p)
    return toeplitz(rho ** np.abs(idx - idx[0]))


def op_norm(A: np.ndarray) -> float:
    """Operator norm (spectral norm) via top singular value."""
    return svd(A, full_matrices=False, compute_uv=False)[0]


def normalize_operator_norm(A: np.ndarray, target: float = 1.0) -> np.ndarray:
    s = op_norm(A)
    if s <= 0:
        return A.copy()
    return A * (target / s)


def make_low_rank_B(p: int, num_tasks: int, d: int, rng: np.random.Generator) -> np.ndarray:
    """Create low-rank matrix L = Phi1 @ Phi2 with ||L||_op = 1.
    Returns shape (p, num_tasks)."""
    Phi1 = rng.normal(0.0, 1.0 / np.sqrt(p), size=(p, d))
    Phi2 = rng.normal(0.0, 1.0, size=(d, num_tasks))
    L = Phi1 @ Phi2
    L = normalize_operator_norm(L, target=1.0)
    return L


def make_sparse_S(p: int, num_tasks: int, s: int, sigma_s: float, rng: np.random.Generator) -> np.ndarray:
    """Create sparse matrix with s nonzeros per column drawn from N(0, sigma_s^2)."""
    S = np.zeros((p, num_tasks))
    for k in range(num_tasks):
        idx = rng.choice(p, size=min(s, p), replace=False)
        S[idx, k] = rng.normal(0.0, sigma_s, size=idx.shape[0])
    return S


def construct_B(p: int, K: int, d: int, s: int, alpha: float, sigma_s: float,
                 rng: np.random.Generator,
                 multinomial_C: int | None = None,
                 make_last_far: bool = True,
                 far_const: float = 5.0) -> np.ndarray:
    """Construct coefficient matrix B.

    If multinomial_C is None: shape (p, K+1).
    If multinomial_C is given: shape (p, (K+1)*C) stacking task-class columns.
    The last task (k=K) can be made far from main task k=0 by adding a constant vector.
    """
    if multinomial_C is None:
        num_cols = K + 1
    else:
        num_cols = (K + 1) * multinomial_C

    L = make_low_rank_B(p, num_cols, d, rng)
    S = make_sparse_S(p, num_cols, s, sigma_s, rng)
    B = alpha * L + (1.0 - alpha) * S

    if make_last_far:
        if multinomial_C is None:
            # push last task column away from main
            B[:, -1] = B[:, -1] + far_const
        else:
            # push the whole last task block away
            start = K * multinomial_C
            end = (K + 1) * multinomial_C
            B[:, start:end] = B[:, start:end] + far_const
    return B


def sample_noise(K: int, N: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Create Sigma_epsilon with ||.||_op = 1 and sample N vectors in R^{K+1}."""
    dim = K + 1
    tilde = rng.normal(0.0, 1.0 / np.sqrt(dim), size=(dim, dim))
    Sigma = tilde @ tilde.T
    Sigma = normalize_operator_norm(Sigma, target=1.0)
    E = rng.multivariate_normal(mean=np.zeros(dim), cov=Sigma, size=N)
    return Sigma, E


def train_test_split_indices(N: int, train_ratio: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    idx = np.arange(N)
    rng.shuffle(idx)
    n_train = int(np.floor(N * train_ratio))
    return idx[:n_train], idx[n_train:]
