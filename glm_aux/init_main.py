from __future__ import annotations
import numpy as np


def estimate_residual_covariance(X_list, y_list, beta_list) -> np.ndarray:
    """Compute residual covariance across tasks using per-sample residual vectors.
    Add small ridge for stability.
    """
    # Assumes all tasks share same sample indices (aligned) and lengths
    K_plus_1 = len(X_list)
    n = X_list[0].shape[0]
    R = []
    for i in range(n):
        r_i = []
        for k in range(K_plus_1):
            Xk_i = X_list[k][i]
            yk_i = y_list[k][i]
            betak = beta_list[k]
            mu = float(Xk_i @ betak)
            r_i.append(yk_i - mu)
        R.append(r_i)
    R = np.asarray(R)
    Sigma = (R.T @ R) / n
    Sigma = Sigma + 1e-3 * np.eye(K_plus_1)
    return Sigma


def nullspace_weights(Bhat: np.ndarray, Sigma_eps: np.ndarray) -> np.ndarray:
    """Compute w* = e1 - Theta (Theta^T Sigma Theta)^{-1} Theta^T Sigma e1 where Theta spans nullspace of B^T B.
    Here we approximate Theta using eigenvectors of B^T B with small eigenvalues.
    """
    BTB = Bhat.T @ Bhat
    # eigendecomposition
    vals, vecs = np.linalg.eigh(BTB)
    # select near-zero eigenvalues as nullspace; use a tolerance
    tol = max(BTB.shape) * np.finfo(float).eps * vals.max()
    null_idx = np.where(vals <= tol)[0]
    if null_idx.size == 0:
        # No exact nullspace; take smallest few directions as proxy
        k = min(2, BTB.shape[0] - 1)
        null_idx = np.argsort(vals)[:k]
    Theta = vecs[:, null_idx]  # (K+1, r0)

    e1 = np.zeros(Bhat.shape[1])
    e1[0] = 1.0
    A = Theta.T @ Sigma_eps @ Theta
    A = A + 1e-6 * np.eye(A.shape[0])
    w = e1 - Theta @ (np.linalg.pinv(A) @ (Theta.T @ Sigma_eps @ e1))
    return w


def init_main_beta(Bhat: np.ndarray, w: np.ndarray) -> np.ndarray:
    return Bhat @ w
