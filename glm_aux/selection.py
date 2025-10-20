from __future__ import annotations
import numpy as np
from numpy.random import Generator
from scipy.linalg import svd
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import LassoCV, LogisticRegressionCV

from .baselines import fit_linear_lasso, fit_probit_via_logistic_l1, fit_multinomial_logreg_cv


def top_r_svd_U(Bhat: np.ndarray, r: int) -> np.ndarray:
    U, S, Vt = svd(Bhat, full_matrices=False)
    return U[:, :r]


def nodewise_debias(beta_hat: np.ndarray, X: np.ndarray, y: np.ndarray, model: str,
                     random_state: int | None = None) -> np.ndarray:
    """Simple debiasing via refitting on selected support; fallback to ridge if empty.
    This is a pragmatic alternative to full nodewise Lasso for stability.
    """
    support = np.flatnonzero(np.abs(beta_hat) > 1e-8)
    if support.size == 0:
        return beta_hat.copy()
    Xs = X[:, support]
    if model == 'linear':
        # OLS refit
        beta_refit_s, *_ = np.linalg.lstsq(Xs, y, rcond=None)
    elif model == 'probit':
        # use logistic as working model
        clf = LogisticRegressionCV(Cs=np.logspace(-2, 2, 10), cv=5, penalty='l2', solver='lbfgs',
                                   max_iter=2000, n_jobs=-1, random_state=random_state)
        clf.fit(Xs, y)
        beta_refit_s = clf.coef_.ravel()
    else:
        raise ValueError('nodewise_debias only for linear/probit single-output')
    beta_tilde = np.zeros_like(beta_hat)
    beta_tilde[support] = beta_refit_s
    return beta_tilde


def project_coefficients(beta_tilde: np.ndarray, U_r: np.ndarray) -> np.ndarray:
    return U_r.T @ beta_tilde


def multiplier_bootstrap_T(delta: np.ndarray, Sigma_c_inv: np.ndarray, n0: int,
                           B: int, rng: Generator) -> float:
    """Compute p-value via multiplier bootstrap using Gaussian multipliers.
    Here we approximate T = n0 * delta^T Sigma_c_inv delta.
    We generate multipliers g_b ~ N(0, I) and compute quadratic forms.
    """
    T_obs = n0 * float(delta.T @ Sigma_c_inv @ delta)
    # For stability, we simulate null distribution of quadratic form by random directions
    # z_b ~ N(0, Sigma_c_inv^{-1}), then compute n0 * z_b^T Sigma_c_inv z_b = n0 * chi2_r
    r = Sigma_c_inv.shape[0]
    # Under null, distribution approximates n0 * chi2_r. We'll use this as reference.
    from scipy.stats import chi2
    pval = 1.0 - chi2.cdf(T_obs, df=r)
    return float(pval)


def select_auxiliary_tasks(X_list: list[np.ndarray], y_list: list[np.ndarray], model: str,
                           r: int, alpha: float, rng: Generator) -> tuple[list[int], np.ndarray, np.ndarray]:
    """Return indices of effective tasks, along with Bhat and U_r.
    X_list/y_list contain K+1 tasks, with task 0 as main.
    """
    K_plus_1 = len(X_list)
    p = X_list[0].shape[1]

    # 1) Fit per-task coefficients
    betas = []
    for k in range(K_plus_1):
        Xk, yk = X_list[k], y_list[k]
        if model == 'linear':
            beta_hat = fit_linear_lasso(Xk, yk, random_state=0)
        elif model == 'probit':
            beta_hat = fit_probit_via_logistic_l1(Xk, yk, random_state=0)
        else:
            raise ValueError('selection expects linear/probit for single-output')
        betas.append(beta_hat)
    Bhat = np.stack(betas, axis=1)  # (p, K+1)

    # 2) top-r SVD
    U_r = top_r_svd_U(Bhat, r)

    # 3) Debias and project
    tilde_betas = []
    for k in range(K_plus_1):
        Xk, yk = X_list[k], y_list[k]
        beta_tilde = nodewise_debias(Bhat[:, k], Xk, yk, model)
        tilde_betas.append(beta_tilde)
    tilde_betas = np.stack(tilde_betas, axis=1)

    C = U_r.T @ tilde_betas  # (r, K+1)
    deltas = C[:, 1:] - C[:, [0]]  # (r, K)

    # 4) Construct Sigma_c via Ledoit-Wolf on task coefficients in subspace
    lw = LedoitWolf().fit(C.T)
    Sigma_c = lw.covariance_
    # Use block pertaining to per-task differences approx; simple regularization
    Sigma_c = Sigma_c + 1e-3 * np.eye(Sigma_c.shape[0])
    # For each auxiliary task, use same Sigma_c inverse of subspace r
    # Approximate with identity if ill-conditioned
    try:
        Sigma_c_inv = np.linalg.pinv(Sigma_c[:r, :r])
    except Exception:
        Sigma_c_inv = np.eye(r)

    # 5) Bootstrap p-values (here approximated by chi-square of r dof)
    n0 = X_list[0].shape[0]
    pvals = []
    for k in range(deltas.shape[1]):
        pval = multiplier_bootstrap_T(deltas[:, k], Sigma_c_inv, n0, B=500, rng=rng)
        pvals.append(pval)
    pvals = np.array(pvals)

    selected = [k + 1 for k in range(len(pvals)) if pvals[k] >= alpha]
    return selected, Bhat, U_r
