from __future__ import annotations
import numpy as np
from dataclasses import dataclass
from typing import Dict, Tuple, List, Optional
from sklearn.linear_model import LassoCV


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -30, 30)
    return 1.0 / (1.0 + np.exp(-x_clip))


def _scale_columns(X: np.ndarray, weights: np.ndarray) -> np.ndarray:
    # Scale columns j by 1/weights[j] to implement adaptive lasso
    w = np.asarray(weights)
    w = np.where(w <= 1e-8, 1e-8, w)
    return X / w[None, :]


def _unscale_beta(beta_scaled: np.ndarray, weights: np.ndarray) -> np.ndarray:
    w = np.asarray(weights)
    w = np.where(w <= 1e-8, 1e-8, w)
    return beta_scaled / w


def initialize_main_task(
    X: np.ndarray,
    Y: np.ndarray,
    beta_hat: np.ndarray,
    U_r: np.ndarray,
    model: str,
    K: int,
    C: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Residual covariance across tasks
    n, p = X.shape
    if model == "multinomial":
        # Build per-task predictions using beta_hat and compute residual indicators
        Cc = C
        preds = []
        for k in range(K + 1):
            betas = beta_hat[:, k * Cc : (k + 1) * Cc]
            logits = X @ betas
            logits = logits - logits.max(axis=1, keepdims=True)
            probs = np.exp(logits)
            probs /= probs.sum(axis=1, keepdims=True)
            preds.append(probs)
        # Convert y to one-hot and compute residual per task as probability error on true class
        R = np.zeros((n, K + 1))
        for k in range(K + 1):
            yk = Y[:, k]
            R[:, k] = 1.0 - preds[k][np.arange(n), yk]
    elif model == "probit":
        R = np.zeros((n, K + 1))
        for k in range(K + 1):
            beta = beta_hat[:, k]
            p_hat = _sigmoid(X @ beta)
            R[:, k] = (Y[:, k] - p_hat)
    else:  # linear
        R = np.zeros((n, K + 1))
        for k in range(K + 1):
            beta = beta_hat[:, k]
            R[:, k] = Y[:, k] - X @ beta
    Sigma_eps_hat = (R.T @ R) / float(n) + 1e-3 * np.eye(K + 1)

    # Nullspace basis of B^T B
    # Use beta_hat as B surrogate for initialization stage
    BtB = beta_hat.T @ beta_hat
    svals, vecs = np.linalg.eigh(BtB)
    tol = 1e-8 * max(BtB.shape)
    null_mask = svals < tol
    if np.any(null_mask):
        Theta = vecs[:, null_mask]  # (K+1) x q
    else:
        Theta = np.zeros((K + 1, 0))

    e1 = np.zeros(K + 1)
    e1[0] = 1.0

    if Theta.shape[1] == 0:
        w_star = e1.copy()
    else:
        A = Theta.T @ Sigma_eps_hat @ Theta
        A = A + 1e-6 * np.eye(A.shape[0])
        w_star = e1 - Theta @ (np.linalg.pinv(A, rcond=1e-8) @ (Theta.T @ Sigma_eps_hat @ e1))

    if model == "multinomial":
        beta_init = np.zeros(beta_hat.shape[:])
        # Apply same weights per class block
        for c in range(C):
            B_col = beta_hat[:, 0 * C + c : (K + 1) * C : C]  # shape (p, K+1) picking class c of each task
            beta_init[:, c] = B_col @ w_star
    else:
        beta_init = beta_hat @ w_star  # shape (p,)

    return beta_init, w_star, Sigma_eps_hat


@dataclass
class AltOptConfig:
    max_outer_iters: int = 10
    tol: float = 1e-4
    lambda_strength: float = 0.05
    gamma_couple: float = 0.5
    adaptive_nu: float = 1.0
    random_state: int = 0


def alternating_optimize_linear(
    X: np.ndarray,
    y: np.ndarray,
    B: np.ndarray,  # (p, K+1)
    beta_init: np.ndarray,
    w_init: np.ndarray,
    config: AltOptConfig,
) -> Tuple[np.ndarray, np.ndarray]:
    n, p = X.shape
    beta = beta_init.copy()
    w = w_init.copy()

    for it in range(config.max_outer_iters):
        # Adaptive weights
        omega = 1.0 / np.maximum(np.abs(beta), 1e-6) ** config.adaptive_nu
        X_aug = np.vstack([X, np.sqrt(2.0 * config.gamma_couple) * np.eye(p)])
        y_aug = np.concatenate([y, np.sqrt(2.0 * config.gamma_couple) * (B @ w)])
        X_scaled = _scale_columns(X_aug, omega)
        model = LassoCV(cv=3, fit_intercept=False, n_alphas=100, max_iter=5000, n_jobs=-1, random_state=config.random_state)
        model.fit(X_scaled, y_aug)
        beta_new = _unscale_beta(model.coef_.copy(), omega)

        # Update w by least squares
        w_new, *_ = np.linalg.lstsq(B, beta_new, rcond=None)

        # Check convergence
        delta = np.linalg.norm(beta_new - beta) / (np.linalg.norm(beta) + 1e-8)
        beta, w = beta_new, w_new
        if delta < config.tol:
            break
    return beta, w


def alternating_optimize_probit(
    X: np.ndarray,
    y: np.ndarray,
    B: np.ndarray,  # (p, K+1)
    beta_init: np.ndarray,
    w_init: np.ndarray,
    config: AltOptConfig,
) -> Tuple[np.ndarray, np.ndarray]:
    n, p = X.shape
    beta = beta_init.copy()
    w = w_init.copy()

    for it in range(config.max_outer_iters):
        # IRLS weights and working response using logistic link as approximation
        eta = X @ beta
        mu = _sigmoid(eta)
        W = mu * (1.0 - mu) + 1e-6
        z = eta + (y - mu) / W
        # Form weighted least squares design
        sqrtW = np.sqrt(W)
        Xw = sqrtW[:, None] * X
        zw = sqrtW * z
        X_aug = np.vstack([Xw, np.sqrt(2.0 * config.gamma_couple) * np.eye(p)])
        y_aug = np.concatenate([zw, np.sqrt(2.0 * config.gamma_couple) * (B @ w)])
        # Adaptive lasso
        omega = 1.0 / np.maximum(np.abs(beta), 1e-6) ** config.adaptive_nu
        X_scaled = _scale_columns(X_aug, omega)
        model = LassoCV(cv=3, fit_intercept=False, n_alphas=100, max_iter=5000, n_jobs=-1, random_state=config.random_state)
        model.fit(X_scaled, y_aug)
        beta_new = _unscale_beta(model.coef_.copy(), omega)

        # Update w by least squares
        w_new, *_ = np.linalg.lstsq(B, beta_new, rcond=None)

        delta = np.linalg.norm(beta_new - beta) / (np.linalg.norm(beta) + 1e-8)
        beta, w = beta_new, w_new
        if delta < config.tol:
            break
    return beta, w


def alternating_optimize_multinomial(
    X: np.ndarray,
    y: np.ndarray,  # ints in [0, C)
    B: np.ndarray,  # (p, K+1)
    beta_init: np.ndarray,  # (p, C)
    w_init: np.ndarray,  # (K+1,)
    config: AltOptConfig,
) -> Tuple[np.ndarray, np.ndarray]:
    n, p = X.shape
    C = beta_init.shape[1]
    beta = beta_init.copy()
    w = w_init.copy()

    for it in range(config.max_outer_iters):
        beta_new = np.zeros_like(beta)
        for c in range(C):
            # One-vs-rest working response (approximate multinomial IRLS)
            yc = (y == c).astype(float)
            eta = X @ beta[:, c]
            mu = _sigmoid(eta)
            W = mu * (1.0 - mu) + 1e-6
            z = eta + (yc - mu) / W
            sqrtW = np.sqrt(W)
            Xw = sqrtW[:, None] * X
            zw = sqrtW * z
            X_aug = np.vstack([Xw, np.sqrt(2.0 * config.gamma_couple) * np.eye(p)])
            y_aug = np.concatenate([zw, np.sqrt(2.0 * config.gamma_couple) * (B @ w)])
            omega = 1.0 / np.maximum(np.abs(beta[:, c]), 1e-6) ** config.adaptive_nu
            X_scaled = _scale_columns(X_aug, omega)
            model = LassoCV(cv=3, fit_intercept=False, n_alphas=100, max_iter=5000, n_jobs=-1, random_state=config.random_state)
            model.fit(X_scaled, y_aug)
            beta_new[:, c] = _unscale_beta(model.coef_.copy(), omega)

        # Update w by least squares per class then average
        w_accum = np.zeros_like(w)
        for c in range(C):
            wc, *_ = np.linalg.lstsq(B, beta_new[:, c], rcond=None)
            w_accum += wc
        w_new = w_accum / float(C)

        delta = np.linalg.norm(beta_new - beta) / (np.linalg.norm(beta) + 1e-8)
        beta, w = beta_new, w_new
        if delta < config.tol:
            break
    return beta, w


def transfer_estimator(X: np.ndarray, y: np.ndarray, B: np.ndarray, w: np.ndarray, random_state: int = 0) -> np.ndarray:
    # One-step shrinkage to B w via augmented design
    n, p = X.shape
    gamma = 0.5
    X_aug = np.vstack([X, np.sqrt(2.0 * gamma) * np.eye(p)])
    y_aug = np.concatenate([y, np.sqrt(2.0 * gamma) * (B @ w)])
    model = LassoCV(cv=3, fit_intercept=False, n_alphas=100, max_iter=5000, n_jobs=-1, random_state=random_state)
    model.fit(X_aug, y_aug)
    return model.coef_.copy()


def mtl_projection_estimator(beta_hat_tasks: np.ndarray, U_r: np.ndarray) -> np.ndarray:
    # Project task betas onto shared subspace and return main task beta
    # beta_hat_tasks: (p, K+1)
    Proj = U_r @ U_r.T
    beta_proj = Proj @ beta_hat_tasks
    return beta_proj[:, 0].copy()
