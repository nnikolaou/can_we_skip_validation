"""Probe mode (v4): alternative target losses for classification.

For each (replayed) configuration we record, on the test set,
    test_auc   macro one-vs-rest AUROC (from class probabilities, or from class scores for SVM / KRR)
    test_brier multiclass Brier score (families with predict_proba)
    test_nll   mean negative log-likelihood, probabilities clipped at 1e-6 (as in the main runs)
and the matching cross-validated estimates from pooled out-of-fold predictions
(5 folds; 3 for networks, as in the main runs): cv_auc, cv_brier, cv_nll, plus cv_err on the same folds.
"""
import numpy as np
from scipy.special import softmax
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

EPS = 1e-6


def class_scores(model, Xq, C, has_proba):
    """n x C matrix of class probabilities (has_proba) or scores; columns aligned to labels 0..C-1."""
    S = model.predict_proba(Xq) if has_proba else model.scores(Xq)
    S = np.asarray(S, float)
    if S.shape[1] == C:
        return S
    cls = getattr(model, "classes_", None)          # a fold may miss a class
    if cls is None:
        raise ValueError("cannot align classes")
    out = np.zeros((len(Xq), C)) if has_proba else np.full((len(Xq), C), -1e6)
    out[:, np.asarray(cls, int)] = S
    return out


def metrics(S, y, C, has_proba):
    r = {}
    P = S if has_proba else softmax(S, axis=1)
    try:
        if C == 2:
            r["auc"] = roc_auc_score(y, S[:, 1] - S[:, 0])
        else:
            present = np.unique(y)
            Pp = P[:, present] / np.clip(P[:, present].sum(1, keepdims=True), 1e-12, None)
            r["auc"] = roc_auc_score(y, Pp, multi_class="ovr", average="macro", labels=present) if len(present) > 2 \
                else roc_auc_score(y == present[1], Pp[:, 1])
    except ValueError:
        r["auc"] = np.nan
    r["err"] = float(np.mean(S.argmax(1) != y))
    if has_proba:
        Y = np.eye(C)[y]
        r["brier"] = float(((P - Y) ** 2).sum(1).mean())
        r["nll"] = float(-np.log(np.clip(P[np.arange(len(y)), y], EPS, 1)).mean())
    return r


def probe_measures(model, fit_fn, X, y, Xte, yte, C, has_proba, k=5, seed=0):
    out = {}
    for key, v in metrics(class_scores(model, Xte, C, has_proba), yte, C, has_proba).items():
        out[f"test_{key}"] = v
    oof = np.zeros((len(y), C))
    try:
        skf = StratifiedKFold(k, shuffle=True, random_state=seed)
        splits = list(skf.split(X, y))
    except ValueError:
        rng = np.random.RandomState(seed); p = rng.permutation(len(y)); splits = [(np.setdiff1d(p, f), f) for f in np.array_split(p, k)]
    for tr, va in splits:
        m = fit_fn(X[tr], y[tr])
        oof[va] = class_scores(m, X[va], C, has_proba)
    for key, v in metrics(oof, y, C, has_proba).items():
        out[f"cv_{key}"] = v
    # training-set versions (fit statistics for the new targets)
    tr_m = metrics(class_scores(model, X, C, has_proba), y, C, has_proba)
    out["train_auc_neg"] = -tr_m["auc"] if np.isfinite(tr_m["auc"]) else np.nan
    if has_proba:
        out["train_brier"] = tr_m["brier"]
    return out
