from __future__ import annotations
import os
import numpy as np
import pandas as pd
from typing import List, Dict
from dataclasses import dataclass
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns

from .data import generate_dataset
from .estimators import fit_baseline_linear, fit_baseline_probit, fit_baseline_multinomial
from .selection import select_effective_aux_tasks
from .optimization import (
    initialize_main_task,
    alternating_optimize_linear,
    alternating_optimize_probit,
    alternating_optimize_multinomial,
    AltOptConfig,
    transfer_estimator,
    mtl_projection_estimator,
)


@dataclass
class Metrics:
    mse_param: float
    mse_pred: float | None
    acc: float | None


def _evaluate_linear(X_test, y_test, beta):
    y_pred = X_test @ beta
    mse = float(np.mean((y_test - y_pred) ** 2))
    return mse


def _evaluate_binary(X_test, y_test, beta):
    logits = X_test @ beta
    p = 1.0 / (1.0 + np.exp(-np.clip(logits, -30, 30)))
    y_hat = (p >= 0.5).astype(int)
    acc = float(np.mean(y_hat == y_test))
    return acc


def _evaluate_multinomial(X_test, y_test, beta_mat):
    logits = X_test @ beta_mat
    logits = logits - logits.max(axis=1, keepdims=True)
    p = np.exp(logits)
    p /= p.sum(axis=1, keepdims=True)
    y_hat = np.argmax(p, axis=1)
    acc = float(np.mean(y_hat == y_test))
    return acc


def _fit_task_baseline(model: str, Xtr, ytr, seed):
    if model == "linear":
        res = fit_baseline_linear(Xtr, ytr, random_state=seed)
        return res.coef
    elif model == "probit":
        res = fit_baseline_probit(Xtr, ytr, random_state=seed)
        return res.coef
    else:
        res = fit_baseline_multinomial(Xtr, ytr, random_state=seed)
        return res.coef


def run_single_rep(rep_seed: int, model: str, defaults: Dict, output_records: List[Dict]):
    data = generate_dataset(N=defaults["N"], p=defaults["p"], K=defaults["K"], d=defaults["d"], s=defaults["s"], alpha=defaults["alpha"], C=defaults["C"], model=model, seed=rep_seed)
    X, Y, B = data["X"], data["Y"], data["B"]
    tr, te = data["train_idx"], data["test_idx"]
    Xtr, Xte = X[tr], X[te]

    # 1) Baseline
    if model == "multinomial":
        ytr0 = Y[tr, 0]
        yte0 = Y[te, 0]
        beta_base = _fit_task_baseline(model, Xtr, ytr0, seed=rep_seed)
        mse_param = np.nan  # not defined for multinomial
        acc = _evaluate_multinomial(Xte, yte0, beta_base)
        output_records.append({"rep": rep_seed, "model": model, "method": "Baseline", "mse_param": np.nan, "mse_pred": np.nan, "acc": acc})
    else:
        ytr0 = Y[tr, 0]
        yte0 = Y[te, 0]
        beta_base = _fit_task_baseline(model, Xtr, ytr0, seed=rep_seed)
        mse_param = float(np.mean((beta_base - B[:, 0]) ** 2))
        if model == "linear":
            mse_pred = _evaluate_linear(Xte, yte0, beta_base)
            output_records.append({"rep": rep_seed, "model": model, "method": "Baseline", "mse_param": mse_param, "mse_pred": mse_pred, "acc": np.nan})
        else:
            acc = _evaluate_binary(Xte, yte0, beta_base)
            output_records.append({"rep": rep_seed, "model": model, "method": "Baseline", "mse_param": mse_param, "mse_pred": np.nan, "acc": acc})

    # 2) Effective auxiliary selection
    if model == "linear":
        base_fitter = fit_baseline_linear
    elif model == "probit":
        base_fitter = fit_baseline_probit
    else:
        base_fitter = fit_baseline_multinomial

    sel = select_effective_aux_tasks(Xtr, Y[tr], model=model, K=defaults["K"], C=defaults["C"], d=defaults["d"], seed=rep_seed, baseline_fitter=base_fitter)
    effective = sel.effective_indices
    # Build B_hat (for linear/probit: p x K+1; multinomial: use per-class blocks)
    if model == "multinomial":
        # Build per-class B for coupling by taking class-wise columns and stacking into a list
        B_tasks = np.stack([sel.beta_hat[:, c :: defaults["C"]] for c in range(defaults["C"])], axis=2)  # p x (K+1) x C
        # Initialize using initialization formula applied per class block
        beta_init, w_star, Sigma_hat = initialize_main_task(Xtr, Y[tr], sel.beta_hat, sel.U_r, model=model, K=defaults["K"], C=defaults["C"])
        # Prepare B for coupling (shared across classes)
        B_couple = sel.beta_hat[:, 0 :: defaults["C"]]  # take class 0 columns across tasks as representative (p x K+1)
    else:
        B_tasks = sel.beta_hat
        beta_init, w_star, Sigma_hat = initialize_main_task(Xtr, Y[tr], sel.beta_hat, sel.U_r, model=model, K=defaults["K"], C=defaults["C"])
        B_couple = sel.beta_hat

    # 3) Init method (use beta_init for prediction)
    if model == "multinomial":
        yte0 = Y[te, 0]
        acc = np.nan
        try:
            acc = _evaluate_multinomial(Xte, yte0, beta_init)
        except Exception:
            pass
        output_records.append({"rep": rep_seed, "model": model, "method": "Init", "mse_param": np.nan, "mse_pred": np.nan, "acc": acc})
    else:
        mse_param_init = float(np.mean((beta_init - B[:, 0]) ** 2))
        if model == "linear":
            mse_pred_init = _evaluate_linear(Xte, yte0, beta_init)
            output_records.append({"rep": rep_seed, "model": model, "method": "Init", "mse_param": mse_param_init, "mse_pred": mse_pred_init, "acc": np.nan})
        else:
            acc_init = _evaluate_binary(Xte, yte0, beta_init)
            output_records.append({"rep": rep_seed, "model": model, "method": "Init", "mse_param": mse_param_init, "mse_pred": np.nan, "acc": acc_init})

    # 4) MTL baseline (projection onto shared subspace)
    if model == "multinomial":
        # Project each class block then evaluate
        beta_proj = np.zeros_like(beta_init)
        for c in range(defaults["C"]):
            Bc = sel.beta_hat[:, c :: defaults["C"]]
            beta_proj[:, c] = mtl_projection_estimator(Bc, sel.U_r)
        acc = _evaluate_multinomial(Xte, Y[te, 0], beta_proj)
        output_records.append({"rep": rep_seed, "model": model, "method": "MTL", "mse_param": np.nan, "mse_pred": np.nan, "acc": acc})
    else:
        beta_mtl = mtl_projection_estimator(sel.beta_hat, sel.U_r)
        mse_param_mtl = float(np.mean((beta_mtl - B[:, 0]) ** 2))
        if model == "linear":
            mse_pred_mtl = _evaluate_linear(Xte, Y[te, 0], beta_mtl)
            output_records.append({"rep": rep_seed, "model": model, "method": "MTL", "mse_param": mse_param_mtl, "mse_pred": mse_pred_mtl, "acc": np.nan})
        else:
            acc_mtl = _evaluate_binary(Xte, Y[te, 0], beta_mtl)
            output_records.append({"rep": rep_seed, "model": model, "method": "MTL", "mse_param": mse_param_mtl, "mse_pred": np.nan, "acc": acc_mtl})

    # 5) Transfer baseline (shrink to B w*)
    if model == "multinomial":
        # One-vs-rest shrinkage per class
        beta_trans = np.zeros_like(beta_init)
        for c in range(defaults["C"]):
            ytr0 = (Y[tr, 0] == c).astype(float)
            beta_trans[:, c] = transfer_estimator(Xtr, ytr0, B_couple, w_star, random_state=rep_seed)
        acc_trans = _evaluate_multinomial(Xte, Y[te, 0], beta_trans)
        output_records.append({"rep": rep_seed, "model": model, "method": "Trans", "mse_param": np.nan, "mse_pred": np.nan, "acc": acc_trans})
    else:
        beta_trans = transfer_estimator(Xtr, Y[tr, 0], B_couple, w_star, random_state=rep_seed)
        mse_param_trans = float(np.mean((beta_trans - B[:, 0]) ** 2))
        if model == "linear":
            mse_pred_trans = _evaluate_linear(Xte, Y[te, 0], beta_trans)
            output_records.append({"rep": rep_seed, "model": model, "method": "Trans", "mse_param": mse_param_trans, "mse_pred": mse_pred_trans, "acc": np.nan})
        else:
            acc_trans = _evaluate_binary(Xte, Y[te, 0], beta_trans)
            output_records.append({"rep": rep_seed, "model": model, "method": "Trans", "mse_param": mse_param_trans, "mse_pred": np.nan, "acc": acc_trans})

    # 6) GLM-Auxiliary alternating optimization
    cfg = AltOptConfig(max_outer_iters=8, tol=1e-4, lambda_strength=0.05, gamma_couple=0.5, adaptive_nu=1.0, random_state=rep_seed)
    if model == "linear":
        beta_fin, w_fin = alternating_optimize_linear(Xtr, Y[tr, 0], B_couple, beta_init, w_star, cfg)
        mse_param_fin = float(np.mean((beta_fin - B[:, 0]) ** 2))
        mse_pred_fin = _evaluate_linear(Xte, Y[te, 0], beta_fin)
        output_records.append({"rep": rep_seed, "model": model, "method": "GLM-Auxiliary", "mse_param": mse_param_fin, "mse_pred": mse_pred_fin, "acc": np.nan})
    elif model == "probit":
        beta_fin, w_fin = alternating_optimize_probit(Xtr, Y[tr, 0], B_couple, beta_init, w_star, cfg)
        mse_param_fin = float(np.mean((beta_fin - B[:, 0]) ** 2))
        acc_fin = _evaluate_binary(Xte, Y[te, 0], beta_fin)
        output_records.append({"rep": rep_seed, "model": model, "method": "GLM-Auxiliary", "mse_param": mse_param_fin, "mse_pred": np.nan, "acc": acc_fin})
    else:
        beta_fin, w_fin = alternating_optimize_multinomial(Xtr, Y[tr, 0], B_couple, beta_init, w_star, cfg)
        acc_fin = _evaluate_multinomial(Xte, Y[te, 0], beta_fin)
        output_records.append({"rep": rep_seed, "model": model, "method": "GLM-Auxiliary", "mse_param": np.nan, "mse_pred": np.nan, "acc": acc_fin})


def make_boxplots(df: pd.DataFrame, output_dir: str):
    os.makedirs(output_dir, exist_ok=True)
    sns.set(style="whitegrid", context="talk")

    # Param MSE for linear/probit
    dfp = df[df["model"].isin(["linear", "probit"]) & df["method"].isin(["Baseline", "Init", "MTL", "Trans", "GLM-Auxiliary"])]
    if not dfp.empty:
        g = sns.catplot(data=dfp, x="method", y="mse_param", hue="model", kind="box")
        g.set_xticklabels(rotation=20)
        g.fig.suptitle("Parameter MSE across methods")
        g.savefig(os.path.join(output_dir, "param_mse_boxplot.png"), bbox_inches="tight")
        plt.close(g.fig)

    # Prediction metrics
    dfl = df[(df["model"] == "linear") & df["method"].isin(["Baseline", "Init", "MTL", "Trans", "GLM-Auxiliary"])]
    if not dfl.empty:
        g = sns.catplot(data=dfl, x="method", y="mse_pred", kind="box")
        g.set_xticklabels(rotation=20)
        g.fig.suptitle("Linear prediction MSE across methods")
        g.savefig(os.path.join(output_dir, "linear_pred_mse_boxplot.png"), bbox_inches="tight")
        plt.close(g.fig)

    # Classification accuracy
    dfc = df[df["model"].isin(["probit", "multinomial"]) & df["method"].isin(["Baseline", "Init", "MTL", "Trans", "GLM-Auxiliary"])]
    if not dfc.empty:
        g = sns.catplot(data=dfc, x="method", y="acc", hue="model", kind="box")
        g.set_xticklabels(rotation=20)
        g.fig.suptitle("Classification accuracy across methods")
        g.savefig(os.path.join(output_dir, "classification_acc_boxplot.png"), bbox_inches="tight")
        plt.close(g.fig)


def run_experiments(reps: int, seed: int, models: List[str], exp: str, make_plots: bool, output_dir: str):
    defaults = {
        "N": 400,
        "p": 800,
        "K": 10,
        "d": 5,
        "s": 10,
        "alpha": 0.2,
        "C": 3,
    }

    records: List[Dict] = []
    rng = np.random.default_rng(seed)

    for rep in tqdm(range(reps), desc=f"Running {exp}"):
        rep_seed = int(rng.integers(0, 1_000_000_000))
        for model in models:
            run_single_rep(rep_seed, model, defaults, records)

    df = pd.DataFrame.from_records(records)
    os.makedirs(output_dir, exist_ok=True)
    outcsv = os.path.join(output_dir, f"{exp}_results.csv")
    df.to_csv(outcsv, index=False)

    if make_plots:
        make_boxplots(df, output_dir)
