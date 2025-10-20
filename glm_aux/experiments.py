from __future__ import annotations
import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Literal

from .utils import set_all_seeds
from .data_gen import generate_X, generate_B, linear_response, probit_response, multinomial_response
from .baselines import (
    fit_linear_lasso, fit_probit_via_logistic_l1, fit_multinomial_logreg_cv,
    predict_linear, predict_proba_binary_logit, predict_proba_multinomial,
)
from .selection import select_auxiliary_tasks
from .init_main import estimate_residual_covariance, nullspace_weights, init_main_beta
from .alternating import alternating_opt_linear


@dataclass
class ExperimentConfig:
    N: int = 400
    train_ratio: float = 0.7
    K: int = 10
    s: int = 10
    d: int = 5
    alpha_share: float = 0.2
    rho_x: float = 0.7
    seed: int = 42
    model: Literal['linear', 'probit', 'multinomial'] = 'linear'
    multinomial_C: int = 3
    r_subspace: int = 5
    lambda_l1: float | None = None
    gamma_aux: float = 1.0
    nu_adapt: float = 1.0
    repetitions: int = 200


def run_single_rep(cfg: ExperimentConfig) -> dict:
    rng = set_all_seeds(cfg.seed)
    p = 2 * cfg.N
    # Generate data X (shared across tasks) and coefficients B
    X = generate_X(cfg.N, p, rho=cfg.rho_x, rng=rng)

    if cfg.model == 'multinomial':
        B = generate_B(p, cfg.K, cfg.d, cfg.s, cfg.alpha_share, rng,
                       multinomial_C=cfg.multinomial_C, sigma_s=1.0, make_last_far=True)
    else:
        B = generate_B(p, cfg.K, cfg.d, cfg.s, cfg.alpha_share, rng,
                       multinomial_C=None, sigma_s=1.0, make_last_far=True)

    # Responses per model
    if cfg.model == 'linear':
        Y, Sigma_e = linear_response(X, B, cfg.K, rng)
    elif cfg.model == 'probit':
        Y = probit_response(X, B, cfg.K, rng)
        Sigma_e = np.eye(cfg.K + 1)
    else:
        Y = multinomial_response(X, B, cfg.K, cfg.multinomial_C, rng)
        Sigma_e = np.eye(cfg.K + 1)

    # Split train/test indices
    idx = np.arange(cfg.N)
    rng.shuffle(idx)
    n_train = int(cfg.N * cfg.train_ratio)
    tr, te = idx[:n_train], idx[n_train:]

    # Build per-task datasets
    X_list_tr, y_list_tr = [], []
    X_list_te, y_list_te = [], []

    if cfg.model in ('linear', 'probit'):
        for k in range(cfg.K + 1):
            X_list_tr.append(X[tr])
            X_list_te.append(X[te])
            y_list_tr.append(Y[tr, k])
            y_list_te.append(Y[te, k])
    else:
        C = cfg.multinomial_C
        for k in range(cfg.K + 1):
            X_list_tr.append(X[tr])
            X_list_te.append(X[te])
            y_list_tr.append(Y[tr, k])
            y_list_te.append(Y[te, k])

    # Baseline: per-task single-task estimation
    if cfg.model == 'linear':
        beta_baseline = fit_linear_lasso(X_list_tr[0], y_list_tr[0], random_state=cfg.seed)
        yhat_te_baseline = predict_linear(X_list_te[0], beta_baseline)
        mse_pred_baseline = float(np.mean((yhat_te_baseline - y_list_te[0]) ** 2))
        mse_param_baseline = float(np.mean((beta_baseline - B[:, 0]) ** 2))
    elif cfg.model == 'probit':
        beta_baseline = fit_probit_via_logistic_l1(X_list_tr[0], y_list_tr[0], random_state=cfg.seed)
        phat_te = predict_proba_binary_logit(X_list_te[0], beta_baseline)
        acc_baseline = float(np.mean((phat_te >= 0.5).astype(int) == y_list_te[0]))
        mse_param_baseline = float(np.mean((beta_baseline - B[:, 0]) ** 2))
    else:
        W_baseline = fit_multinomial_logreg_cv(X_list_tr[0], y_list_tr[0], random_state=cfg.seed)
        P_te = predict_proba_multinomial(X_list_te[0], W_baseline)
        acc_baseline = float(np.mean(P_te.argmax(axis=1) == y_list_te[0]))
        mse_param_baseline = float(np.mean((W_baseline - B[:, 0:cfg.multinomial_C]) ** 2))

    results = {
        'baseline/mse_param': mse_param_baseline,
    }

    if cfg.model == 'linear':
        results['baseline/mse_pred'] = mse_pred_baseline
    else:
        results['baseline/acc'] = acc_baseline

    # Selection of effective auxiliaries (linear/probit only for now)
    if cfg.model in ('linear', 'probit'):
        selected, Bhat, U_r = select_auxiliary_tasks(X_list_tr, y_list_tr, model=cfg.model,
                                                      r=cfg.r_subspace, alpha=0.05, rng=rng)
        # Initialization
        Sigma_hat = estimate_residual_covariance(X_list_tr, y_list_tr, [Bhat[:, k] for k in range(cfg.K + 1)])
        w_star = nullspace_weights(Bhat, Sigma_hat)
        beta_init = init_main_beta(Bhat, w_star)

        # Alternating optimization (linear only here)
        if cfg.model == 'linear':
            omega = 1.0 / (np.maximum(np.abs(beta_init), 1e-6) ** cfg.nu_adapt)
            beta_alt, w_alt = alternating_opt_linear(X_list_tr[0], y_list_tr[0], Bhat,
                                                     beta_init, w_star, cfg.gamma_aux,
                                                     cfg.lambda_l1, omega, random_state=cfg.seed)
            yhat_te_alt = predict_linear(X_list_te[0], beta_alt)
            results['glmaux/mse_pred'] = float(np.mean((yhat_te_alt - y_list_te[0]) ** 2))
            results['glmaux/mse_param'] = float(np.mean((beta_alt - B[:, 0]) ** 2))

        # Init-only metric
        results['init/mse_param'] = float(np.mean((beta_init - B[:, 0]) ** 2))
        if cfg.model == 'linear':
            yhat_te_init = predict_linear(X_list_te[0], beta_init)
            results['init/mse_pred'] = float(np.mean((yhat_te_init - y_list_te[0]) ** 2))
    else:
        # Multinomial path: we implement baselines only in this draft
        pass

    return results


def run_experiment(cfg: ExperimentConfig) -> pd.DataFrame:
    out = []
    for rep in range(cfg.repetitions):
        cfg_rep = ExperimentConfig(**{**cfg.__dict__, 'seed': cfg.seed + rep})
        res = run_single_rep(cfg_rep)
        res['rep'] = rep
        res['model'] = cfg.model
        out.append(res)
    return pd.DataFrame(out)
