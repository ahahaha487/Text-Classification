from __future__ import annotations
import numpy as np
from dataclasses import dataclass
from typing import Dict, Tuple, Optional
from sklearn.linear_model import LassoCV, LogisticRegressionCV, LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline


@dataclass
class FitResult:
    coef: np.ndarray  # shape (p,) for linear/probit or (p, C) for multinomial
    intercept: float | np.ndarray
    y_pred: np.ndarray  # predictions on given X
    proba: Optional[np.ndarray] = None  # for classification


def _lasso_cv_fit(X: np.ndarray, y: np.ndarray, random_state: int = 0) -> FitResult:
    model = LassoCV(cv=3, fit_intercept=False, n_alphas=100, max_iter=5000, n_jobs=-1, random_state=random_state)
    model.fit(X, y)
    coef = model.coef_.copy()
    y_pred = X @ coef
    return FitResult(coef=coef, intercept=0.0, y_pred=y_pred)


def fit_baseline_linear(X: np.ndarray, y: np.ndarray, random_state: int = 0) -> FitResult:
    return _lasso_cv_fit(X, y, random_state=random_state)


def fit_baseline_probit(X: np.ndarray, y: np.ndarray, random_state: int = 0) -> FitResult:
    # Use logistic with L1 as proxy for probit estimation
    # Return probabilities and class predictions
    Cs = np.logspace(-2, 2, 10)
    lr = LogisticRegressionCV(
        Cs=Cs,
        penalty="l1",
        solver="saga",
        cv=3,
        fit_intercept=False,
        max_iter=5000,
        n_jobs=-1,
        random_state=random_state,
        scoring="accuracy",
    )
    lr.fit(X, y)
    coef = lr.coef_.ravel().copy()
    proba = lr.predict_proba(X)[:, 1]
    y_pred = (proba >= 0.5).astype(int)
    return FitResult(coef=coef, intercept=0.0, y_pred=y_pred, proba=proba)


def fit_baseline_multinomial(X: np.ndarray, y: np.ndarray, random_state: int = 0) -> FitResult:
    # Multinomial logistic with L1, saga
    Cs = np.logspace(-2, 2, 8)
    lr = LogisticRegressionCV(
        Cs=Cs,
        penalty="l1",
        solver="saga",
        cv=3,
        fit_intercept=False,
        max_iter=5000,
        n_jobs=-1,
        random_state=random_state,
        multi_class="multinomial",
        scoring="accuracy",
    )
    lr.fit(X, y)
    coef = lr.coef_.T.copy()  # shape (C, p) -> (p, C)
    proba = lr.predict_proba(X)
    y_pred = lr.predict(X)
    return FitResult(coef=coef, intercept=np.zeros(coef.shape[1]), y_pred=y_pred, proba=proba)
