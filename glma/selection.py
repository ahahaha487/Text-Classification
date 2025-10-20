from __future__ import annotations
import numpy as np
from numpy.random import default_rng, Generator, PCG64
from typing import Dict, Tuple, List
from dataclasses import dataclass
from scipy.linalg import svd


def _estimate_precision_from_X(X: np.ndarray, ridge: float = 1e-2) -> np.ndarray:
    n, p = X.shape
    S = (X.T @ X) / float(n)
    S_reg = S + ridge * np.eye(p)
    # Use symmetric pseudo-inverse for stability
    Theta = np.linalg.pinv(S_reg, rcond=1e-6)
    return Theta


def _svd_top_r(Bhat: np.ndarray, r: int) -> np.ndarray:
    # Returns U_r of shape (p, r)
    U, svals, Vt = svd(Bhat, full_matrices=False)
    r_use = min(r, U.shape[1])
    return U[:, :r_use]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -30, 30)
    return 1.0 / (1.0 + np.exp(-x_clip))


@dataclass
class SelectionResult:
    effective_indices: List[int]
    p_values: np.ndarray  # length K
    U_r: np.ndarray  # (p, r)
    beta_hat: np.ndarray  # (p, K+1) or (p, (K+1)C)


def select_effective_aux_tasks(
    X: np.ndarray,
    Y: np.ndarray,
    model: str,
    K: int,
    C: int,
    d: int,
    seed: int,
    baseline_fitter,
    n_boot: int = 200,
    alpha: float = 0.05,
) -> SelectionResult:
    rng = Generator(PCG64(seed))
    n, p = X.shape

    # 1) Fit per-task baselines to get beta_hat
    if model == "multinomial":
        beta_hat = np.zeros((p, (K + 1) * C))
        for k in range(K + 1):
            yk = Y[:, k]
            res = baseline_fitter(X, yk, random_state=seed + k)
            beta_hat[:, k * C : (k + 1) * C] = res.coef
    else:
        beta_hat = np.zeros((p, K + 1))
        for k in range(K + 1):
            yk = Y[:, k]
            res = baseline_fitter(X, yk, random_state=seed + k)
            beta_hat[:, k] = res.coef

    # 2) Top-r SVD to get shared basis U_r
    U_r = _svd_top_r(beta_hat, d)
    r = U_r.shape[1]

    # 3) Debiasing using approximate precision of X
    Theta = _estimate_precision_from_X(X)

    # Compute gradients and debiased betas
    def debias_for_task(k: int) -> np.ndarray:
        if model == "linear":
            beta = beta_hat[:, k]
            residual = Y[:, k] - X @ beta
            grad = (X.T @ residual) / float(n)
            return beta + Theta @ grad
        elif model == "probit":
            beta = beta_hat[:, k]
            p_hat = _sigmoid(X @ beta)
            residual = Y[:, k] - p_hat
            grad = (X.T @ residual) / float(n)
            return beta + Theta @ grad
        elif model == "multinomial":
            betas = beta_hat[:, k * C : (k + 1) * C]  # (p, C)
            logits = X @ betas
            logits = logits - logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            # One-hot labels
            y_onehot = np.eye(C)[Y[:, k]]
            residual = y_onehot - probs  # N x C
            grad = (X.T @ residual) / float(n)  # p x C
            return betas + Theta @ grad
        else:
            raise ValueError

    if model == "multinomial":
        beta_tilde = np.zeros_like(beta_hat)
        for k in range(K + 1):
            beta_tilde[:, k * C : (k + 1) * C] = debias_for_task(k)
        c_tilde = np.zeros(((K + 1), r * C))
        for k in range(K + 1):
            bt = beta_tilde[:, k * C : (k + 1) * C]  # p x C
            # project each class and flatten
            proj = U_r.T @ bt  # r x C
            c_tilde[k, :] = proj.reshape(-1)
    else:
        beta_tilde = np.zeros_like(beta_hat)
        for k in range(K + 1):
            beta_tilde[:, k] = debias_for_task(k)
        c_tilde = np.zeros(((K + 1), r))
        for k in range(K + 1):
            c_tilde[k, :] = U_r.T @ beta_tilde[:, k]

    # 4) Build deltas and test statistic per auxiliary task
    main = 0
    deltas = []
    p_values = []

    # Influence contributions phi_i for multiplier bootstrap
    def influence_phi_rows(k: int) -> np.ndarray:
        if model == "linear":
            beta = beta_hat[:, k]
            residual_k = Y[:, k] - X @ beta
            beta0 = beta_hat[:, main]
            residual_0 = Y[:, main] - X @ beta0
            diff = residual_k - residual_0  # N
            Phi = (X @ (Theta @ U_r)).astype(float)  # N x r
            return (diff[:, None] * Phi) / float(n)
        elif model == "probit":
            beta = beta_hat[:, k]
            p_k = _sigmoid(X @ beta)
            beta0 = beta_hat[:, main]
            p_0 = _sigmoid(X @ beta0)
            diff = (Y[:, k] - p_k) - (Y[:, main] - p_0)  # N
            Phi = (X @ (Theta @ U_r))  # N x r
            return (diff[:, None] * Phi) / float(n)
        elif model == "multinomial":
            # Sum influence across classes; project and flatten into r*C, return N x (r*C)
            betas_k = beta_hat[:, k * C : (k + 1) * C]
            betas_0 = beta_hat[:, main * C : (main + 1) * C]
            logits_k = X @ betas_k
            logits_k -= logits_k.max(axis=1, keepdims=True)
            pk = np.exp(logits_k)
            pk /= pk.sum(axis=1, keepdims=True)
            logits_0 = X @ betas_0
            logits_0 -= logits_0.max(axis=1, keepdims=True)
            p0 = np.exp(logits_0)
            p0 /= p0.sum(axis=1, keepdims=True)
            y1 = np.eye(C)[Y[:, k]]
            y0 = np.eye(C)[Y[:, main]]
            diff = (y1 - pk) - (y0 - p0)  # N x C
            TU = Theta @ U_r  # p x r
            # For each class c, contribution is (X TU) times diff[:, c]
            Phi = X @ TU  # N x r
            out = []
            for c in range(C):
                out.append(diff[:, [c]] * Phi)
            Phi_full = np.concatenate(out, axis=1)  # N x (r*C)
            return Phi_full / float(n)
        else:
            raise ValueError

    for k in range(1, K + 1):
        delta = c_tilde[k] - c_tilde[main]
        Phi_rows = influence_phi_rows(k)  # N x r or N x (r*C)
        Sigma_c = (Phi_rows.T @ Phi_rows)  # (r x r) or (rC x rC) scaled by 1/n^2 * sum diff^2 * (X TU)^T (X TU)
        # Regularize
        Sigma_c = Sigma_c + 1e-6 * np.eye(Sigma_c.shape[0])
        # Test statistic
        T_stat = (n * float(delta.T @ np.linalg.pinv(Sigma_c, rcond=1e-8) @ delta))
        # Multiplier bootstrap
        g = rng.normal(size=(n, n_boot))  # N x B
        v = Phi_rows.T @ g  # (r or rC) x B
        # Each bootstrap sample vector is sum_i g_i phi_i; its covariance is Sigma_c
        T_boot = np.sum(v * (np.linalg.pinv(Sigma_c, rcond=1e-8) @ v), axis=0)  # length B, not scaled by n; need n scaling
        T_boot = n * T_boot
        p_val = (np.sum(T_boot >= T_stat) + 1.0) / (n_boot + 1.0)
        deltas.append(delta)
        p_values.append(p_val)

    p_values = np.array(p_values)

    # FDR control via BH at level alpha; effective tasks are those NOT significantly different
    # i.e., retain tasks with p >= alpha after BH filtering of significant ones
    K_aux = K
    order = np.argsort(p_values)
    crit = alpha * (np.arange(1, K_aux + 1) / K_aux)
    below = p_values[order] <= crit
    if np.any(below):
        k_max = np.max(np.where(below)[0])
        rejected = set((order[: k_max + 1] + 1).tolist())  # +1 to map to task indices 1..K
    else:
        rejected = set()
    # Effective = not rejected
    effective = [k for k in range(1, K + 1) if k not in rejected]

    return SelectionResult(effective_indices=effective, p_values=p_values, U_r=U_r, beta_hat=beta_hat)
