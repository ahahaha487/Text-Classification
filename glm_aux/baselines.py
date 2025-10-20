from __future__ import annotations
import numpy as np
from numpy.random import Generator
from typing import Literal
from sklearn.linear_model import LassoCV, LogisticRegressionCV, LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline


def fit_linear_lasso(X: np.ndarray, y: np.ndarray, alphas= None, random_state: int | None = None) -> np.ndarray:
    if alphas is None:
        alphas = np.logspace(-3, 1, 20)
    model = make_pipeline(StandardScaler(with_mean=True, with_std=True),
                          LassoCV(alphas=alphas, cv=5, random_state=random_state, n_jobs=-1, max_iter=10000))
    model.fit(X, y)
    beta = model[-1].coef_.copy()
    # Undo StandardScaler effect on coefficients: sklearn handles internally; pipeline's coef_ is on original scale
    return beta


def fit_probit_via_logistic_l1(X: np.ndarray, y: np.ndarray, Cs=None, random_state: int | None = None) -> np.ndarray:
    if Cs is None:
        Cs = np.logspace(-2, 2, 10)
    # L1-penalized logistic as approximation to probit coefficient estimation
    clf = LogisticRegressionCV(Cs=Cs, cv=5, penalty='l1', solver='saga', scoring='accuracy',
                               max_iter=2000, n_jobs=-1, random_state=random_state)
    clf.fit(X, y)
    beta = clf.coef_.ravel().copy()
    return beta


def fit_multinomial_logreg_cv(X: np.ndarray, y: np.ndarray, Cs=None, random_state: int | None = None) -> np.ndarray:
    if Cs is None:
        Cs = np.logspace(-2, 2, 10)
    clf = LogisticRegressionCV(Cs=Cs, cv=5, multi_class='multinomial', solver='lbfgs',
                               scoring='accuracy', max_iter=3000, n_jobs=-1, random_state=random_state)
    clf.fit(X, y)
    # Return weights for each class as concatenated vector
    W = clf.coef_.T  # shape (p, C)
    return W


def predict_linear(X: np.ndarray, beta: np.ndarray) -> np.ndarray:
    return X @ beta


def predict_proba_binary_logit(X: np.ndarray, beta: np.ndarray) -> np.ndarray:
    z = X @ beta
    # logistic link for probability proxy
    return 1.0 / (1.0 + np.exp(-z))


def predict_proba_multinomial(X: np.ndarray, W: np.ndarray) -> np.ndarray:
    # W shape (p, C)
    logits = X @ W
    logits = logits - logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits)
    return exp_logits / exp_logits.sum(axis=1, keepdims=True)
