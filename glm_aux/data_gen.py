from __future__ import annotations
import numpy as np
from numpy.random import Generator
from scipy.stats import multivariate_normal
from .utils import toeplitz_cov, construct_B, sample_noise


def generate_X(N: int, p: int, rho: float, rng: Generator) -> np.ndarray:
    Sigma_xx = toeplitz_cov(p, rho)
    mean = np.zeros(p)
    X = multivariate_normal.rvs(mean=mean, cov=Sigma_xx, size=N, random_state=rng)
    if X.ndim == 1:
        X = X[None, :]
    return X.astype(float)


def generate_B(p: int, K: int, d: int, s: int, alpha: float, rng: Generator,
               multinomial_C: int | None = None,
               sigma_s: float = 1.0,
               make_last_far: bool = True,
               far_const: float = 5.0) -> np.ndarray:
    return construct_B(p, K, d, s, alpha, sigma_s, rng, multinomial_C, make_last_far, far_const)


def linear_response(X: np.ndarray, B: np.ndarray, K: int, rng: Generator,
                    noise_shared: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Generate Y for linear model: Y_i^{(k)} = X_i^T beta^{(k)} + eps_i^{(k)}.
    If noise_shared: eps_i across tasks follow a correlated Gaussian per i; otherwise iid per task.
    Returns (Y, Sigma_epsilon) where Y shape is (N, K+1).
    """
    N, p = X.shape
    num_cols = K + 1
    if B.shape != (p, num_cols):
        raise ValueError("B shape mismatch for linear model")

    if noise_shared:
        Sigma_e, E = sample_noise(K, N, rng)
        eps = E  # (N, K+1)
    else:
        Sigma_e, E = np.eye(K + 1), rng.normal(0.0, 1.0, size=(N, K + 1))
        eps = E

    Y = X @ B + eps
    return Y, Sigma_e


def probit_response(X: np.ndarray, B: np.ndarray, K: int, rng: Generator) -> np.ndarray:
    """Binary probit per task. Returns Y in {0,1}^{N x (K+1)}."""
    N, p = X.shape
    if B.shape != (p, K + 1):
        raise ValueError("B shape mismatch for probit model")
    eta = X @ B  # (N, K+1)
    Z = eta + rng.normal(0.0, 1.0, size=eta.shape)
    Y = (Z > 0).astype(int)
    return Y


def multinomial_response(X: np.ndarray, B: np.ndarray, K: int, C: int, rng: Generator) -> np.ndarray:
    """Multinomial logistic. B shape (p, (K+1)*C). Returns labels Y in {0,1,2,..,C-1}^{N x (K+1)}.
    For each task k, softmax over its C class weight vectors.
    """
    N, p = X.shape
    if B.shape != (p, (K + 1) * C):
        raise ValueError("B shape mismatch for multinomial model")

    Y = np.zeros((N, K + 1), dtype=int)
    for k in range(K + 1):
        Wk = B[:, k * C : (k + 1) * C]  # (p, C)
        logits = X @ Wk  # (N, C)
        # stability
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        # sample class
        cum = np.cumsum(probs, axis=1)
        u = rng.uniform(size=N)[:, None]
        Y[:, k] = (u > cum[:, :-1]).sum(axis=1)
    return Y
