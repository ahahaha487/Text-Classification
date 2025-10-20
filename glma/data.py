from __future__ import annotations
import numpy as np
from numpy.random import Generator, PCG64
from scipy.linalg import toeplitz, svd
from typing import Dict, Tuple, List


def toeplitz_covariance(p: int, rho: float = 0.5) -> np.ndarray:
    first_col = rho ** np.arange(p)
    return toeplitz(first_col)


def make_low_rank_plus_sparse(p: int, k_cols: int, d: int, alpha: float, s: int, rng: Generator) -> np.ndarray:
    # Low-rank part L = Phi1 Phi2 with op norm 1
    phi1 = rng.normal(0.0, 1.0 / np.sqrt(p), size=(p, d))
    phi2 = rng.normal(0.0, 1.0, size=(d, k_cols))
    L = phi1 @ phi2
    # Normalize operator norm to 1
    u, svals, vt = svd(L, full_matrices=False)
    op = svals[0] if svals.size > 0 else 1.0
    if op <= 0:
        op = 1.0
    L = L / op

    # Sparse part S: each column has s nonzeros from N(0, sigma_s^2)
    sigma_s = 1.0
    S = np.zeros((p, k_cols))
    if s > 0:
        for j in range(k_cols):
            idx = rng.choice(p, size=min(s, p), replace=False)
            S[idx, j] = rng.normal(0.0, sigma_s, size=idx.shape[0])

    B = alpha * L + (1.0 - alpha) * S
    return B


def make_noise_cov(k1: int, rng: Generator) -> np.ndarray:
    # k1 = K+1
    tilde = rng.normal(0.0, 1.0 / np.sqrt(k1), size=(k1, k1))
    Sigma = tilde @ tilde.T
    # Normalize operator norm to 1
    u, svals, vt = svd(Sigma, full_matrices=False)
    op = svals[0] if svals.size > 0 else 1.0
    if op <= 0:
        op = 1.0
    Sigma = Sigma / (op ** 2)
    return Sigma


def generate_dataset(
    N: int = 400,
    p: int = None,
    K: int = 10,
    d: int = 5,
    s: int = 10,
    alpha: float = 0.2,
    C: int = 3,
    model: str = "linear",
    train_ratio: float = 0.7,
    seed: int = 42,
) -> Dict:
    if p is None:
        p = 2 * N

    rng = Generator(PCG64(seed))

    # Covariance for X
    Sigma_xx = toeplitz_covariance(p)
    Lx = np.linalg.cholesky(Sigma_xx)

    # X samples (shared across tasks)
    X = rng.normal(0.0, 1.0, size=(N, p)) @ Lx.T

    # Coefficient matrix B
    if model == "multinomial":
        k_cols = (K + 1) * C
    else:
        k_cols = (K + 1)

    B = make_low_rank_plus_sparse(p=p, k_cols=k_cols, d=d, alpha=alpha, s=s, rng=rng)

    # Make last auxiliary task clearly unhelpful for transfer: add large constant vector to the last column of per-task block
    if model == "multinomial":
        for c in range(C):
            col = K * C + c  # last task index block start is K*C, main is 0..C-1
            B[:, col] += 5.0  # large shift
    else:
        B[:, K] += 5.0

    # Noise across tasks
    Sigma_eps = make_noise_cov(K + 1, rng)
    L_eps = np.linalg.cholesky(Sigma_eps)
    E = rng.normal(0.0, 1.0, size=(N, K + 1)) @ L_eps.T

    # Responses per model
    if model == "linear":
        # y^{(k)} = X beta^{(k)} + eps^{(k)}
        Y = np.zeros((N, K + 1))
        for k in range(K + 1):
            beta = B[:, k]
            Y[:, k] = X @ beta + E[:, k]

    elif model == "probit":
        Y = np.zeros((N, K + 1), dtype=int)
        for k in range(K + 1):
            beta = B[:, k]
            Z = X @ beta + rng.normal(0.0, 1.0, size=N)
            Y[:, k] = (Z > 0.0).astype(int)

    elif model == "multinomial":
        Y = np.zeros((N, K + 1), dtype=int)
        for k in range(K + 1):
            # Parameters for task k are block of C columns
            betas = np.stack([B[:, k * C + c] for c in range(C)], axis=1)  # p x C
            logits = X @ betas  # N x C
            # softmax
            logits = logits - logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            # sample class
            cum = np.cumsum(probs, axis=1)
            r = rng.random(size=N)[:, None]
            Y[:, k] = (cum < r).sum(axis=1)
    else:
        raise ValueError(f"Unknown model: {model}")

    # Train/test split
    n_train = int(N * train_ratio)
    idx = rng.permutation(N)
    train_idx = idx[:n_train]
    test_idx = idx[n_train:]

    data = {
        "X": X,
        "Y": Y,
        "B": B,
        "Sigma_xx": Sigma_xx,
        "Sigma_eps": Sigma_eps,
        "train_idx": train_idx,
        "test_idx": test_idx,
        "N": N,
        "p": p,
        "K": K,
        "d": d,
        "s": s,
        "alpha": alpha,
        "C": C,
        "model": model,
    }
    return data
