from __future__ import annotations
import numpy as np
from sklearn.linear_model import LassoCV


def update_beta_linear(X: np.ndarray, y: np.ndarray, B: np.ndarray, w: np.ndarray,
                       gamma: float, lam: float, omega: np.ndarray,
                       random_state: int | None = None) -> np.ndarray:
    n, p = X.shape
    # augmented design
    X_aug = np.vstack([X, np.sqrt(2 * gamma) * np.eye(p)])
    y_aug = np.concatenate([y, np.sqrt(2 * gamma) * (B @ w)])
    # weighted L1 via feature scaling: scale columns by 1/omega
    scale = 1.0 / np.maximum(omega, 1e-8)
    X_scaled = X_aug * scale[None, :]
    # lambda handled by LassoCV; we provide alphas grid
    alphas = np.logspace(-3, 1, 20) if lam is None else np.array([lam])
    model = LassoCV(alphas=alphas, cv=5, random_state=random_state, max_iter=10000, n_jobs=-1)
    model.fit(X_scaled, y_aug)
    beta_scaled = model.coef_
    beta = beta_scaled * scale  # invert scaling
    return beta


def update_w(B: np.ndarray, beta: np.ndarray) -> np.ndarray:
    w, *_ = np.linalg.lstsq(B, beta, rcond=None)
    return w


def alternating_opt_linear(X: np.ndarray, y: np.ndarray, B: np.ndarray,
                           beta_init: np.ndarray, w_init: np.ndarray,
                           gamma: float, lam: float, omega: np.ndarray,
                           max_iter: int = 20, tol: float = 1e-4,
                           random_state: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    beta = beta_init.copy()
    w = w_init.copy()
    obj_prev = np.inf
    for t in range(max_iter):
        beta = update_beta_linear(X, y, B, w, gamma, lam, omega, random_state)
        w = update_w(B, beta)
        # compute objective
        resid = y - X @ beta
        obj = 0.5 * np.mean(resid**2) + gamma * np.sum((beta - B @ w) ** 2) + np.sum(np.abs(beta) * omega)
        if np.abs(obj - obj_prev) <= tol * (1.0 + np.abs(obj_prev)):
            break
        obj_prev = obj
    return beta, w
