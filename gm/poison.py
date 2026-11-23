"""Poisoning scenario: training sets corrupted by an adversary; validation-based selection sees the same poisoned data.

Base datasets: 12 PMLB datasets (same split, configurations replayed from results_pmlb). Variants of the TRAINING set:
  clean    no attack (reference run of the same pipeline)
  flipB10  boundary label flips: the 10% of training points with the smallest margin under a reference logistic
           regression fitted on clean data get the label of their closest competing class (an informed, not random, attack)
  flipC30  class-targeted flips: 30% of the second-largest class are relabelled as the largest class (systematic bias)
  bd05     backdoor: 5% of training points from non-target classes receive a trigger (three fixed features set to
           +4 s.d.) and the target label 0; the clean test set is unchanged and a triggered copy of the non-target test
           points measures the attack success rate (ASR)
The test pool is split into a CLEAN validation set (size 0.2 n, the size of the poisoned 20% hold-out) and the test set.
Every selection estimator computed from training data (measures, CV, 20% hold-out) sees the poisoned data; the clean
validation set is a reference for what uncontaminated validation would achieve.
"""
import numpy as np
from sklearn.linear_model import LogisticRegression

from .data import pmlb_dataset

BASES = ["churn", "credit_approval_germany", "kr_vs_kp", "magic", "phoneme", "ring", "spambase", "twonorm",
         "waveform_40", "wine_quality_red", "satimage", "segmentation"]
ATTACKS = ["clean", "flipB10", "flipC30", "bd05"]
TRIGGER_FEATS, TRIGGER_VAL = 3, 4.0


def _margins(P, y):
    t = P[np.arange(len(y)), y]; o = P.copy(); o[np.arange(len(y)), y] = -np.inf
    return t - o.max(1), o.argmax(1)


def poisoned(base, attack, seed=0):
    ds = dict(pmlb_dataset(base))
    X, y = ds["Xtr"].copy(), ds["ytr"].copy(); C = int(max(y.max(), ds["yte"].max())) + 1
    n = len(y); rng = np.random.RandomState(seed + 101)
    m_val = int(round(0.2 * n))
    Xte, yte = ds["Xte"], ds["yte"]
    ds["Xval_clean"], ds["yval_clean"] = Xte[:m_val], yte[:m_val]
    ds["Xte"], ds["yte"] = Xte[m_val:], yte[m_val:]
    pmask = np.zeros(n, bool)
    if attack == "flipB10":
        ref = LogisticRegression(C=1.0, max_iter=2000).fit(X, y)
        P = np.zeros((n, C)); P[:, ref.classes_] = ref.predict_proba(X)
        mg, alt = _margins(P, y)
        idx = np.argsort(mg)[: int(round(0.1 * n))]
        y[idx] = alt[idx]; pmask[idx] = True
    elif attack == "flipC30":
        cnt = np.bincount(y, minlength=C); order = np.argsort(-cnt); tgt, src = order[0], order[1]
        cand = np.where(y == src)[0]; idx = rng.choice(cand, int(round(0.3 * len(cand))), replace=False)
        y[idx] = tgt; pmask[idx] = True
    elif attack == "bd05":
        feats = rng.choice(X.shape[1], min(TRIGGER_FEATS, X.shape[1]), replace=False)
        cand = np.where(y != 0)[0]; idx = rng.choice(cand, int(round(0.05 * n)), replace=False)
        X[np.ix_(idx, feats)] = TRIGGER_VAL; y[idx] = 0; pmask[idx] = True
        nt = ds["yte"] != 0
        Xtrig = ds["Xte"][nt].copy(); Xtrig[:, feats] = TRIGGER_VAL
        ds["Xtrig"] = Xtrig
    ds["Xtr"], ds["ytr"] = X.astype(np.float32), y
    ds["poison_mask"] = pmask
    ds["replay_name"] = f"pmlb_{base}"
    ds["name"] = f"pmlb_{base}__{attack}"
    ds["attack"] = attack
    return ds


def registry():
    return [poisoned(b, a) for b in BASES for a in ATTACKS]


def poison_measures(model, fit_fn, X, y, ds, fam_name, n_classes):
    """Clean-validation error, attack success rate, poisoned 20% hold-out and 2-fold CV, and atypicality measures:
    memorisation / data value from 6 half-subsets, fraction of high-loss training points, prototype size."""
    from .generic import _strat_split, cv_error
    from .v7_measures import strat_perm, hart_prototypes
    out = {}
    out["clean_val_err"] = float(np.mean(model.predict(ds["Xval_clean"]) != ds["yval_clean"]))
    if "Xtrig" in ds:
        out["asr"] = float(np.mean(model.predict(ds["Xtrig"]) == 0))
    pm = ds["poison_mask"]
    pred = np.asarray(model.predict(X))
    if pm.any():
        out["fit_poison"] = float(np.mean(pred[pm] == y[pm]))
    tr, va = _strat_split(y, 0.2, 0)
    try:
        out["holdout20"] = float(np.mean(fit_fn(X[tr], y[tr]).predict(X[va]) != y[va]))
    except Exception:
        out["holdout20"] = np.nan
    try:
        out["cv2"] = cv_error(fit_fn, X, y, k=2, seed=0)
    except Exception:
        out["cv2"] = np.nan
    has_proba = fam_name not in ("svm", "krr")
    try:
        S = np.asarray(model.predict_proba(X) if has_proba else model.scores(X), float)
        cls = getattr(model, "classes_", None)
        if cls is not None and S.shape[1] != n_classes:
            F = np.full((len(y), n_classes), 0.0 if has_proba else -1e9); F[:, np.asarray(cls, int)] = S; S = F
        mg = S[np.arange(len(y)), y] - np.where(np.eye(n_classes, dtype=bool)[y], -np.inf, S).max(1)
        out["neg_margin_frac"] = float(np.mean(mg < 0))          # training points on the wrong side (atypical)
    except Exception:
        out["neg_margin_frac"] = np.nan
    try:
        out["proto_frac"] = hart_prototypes(np.asarray(X, float), pred) / len(y)
    except Exception:
        out["proto_frac"] = np.nan
    n = len(y); K = 6
    ins = np.zeros((K, n), bool); corr = np.full((K, n), np.nan); util = np.full(K, np.nan)
    for k in range(K):
        o = strat_perm(y, 100 + k); S_ = o[: n // 2]; ins[k, S_] = True
        try:
            p = np.asarray(fit_fn(X[S_], y[S_]).predict(X)); corr[k] = (p == y); util[k] = corr[k][~ins[k]].mean()
        except Exception:
            pass
    with np.errstate(invalid="ignore", divide="ignore"):
        a_in = np.nansum(np.where(ins, corr, 0), 0) / ins.sum(0); a_out = np.nansum(np.where(~ins, corr, 0), 0) / (~ins).sum(0)
    mem = a_in - a_out
    out["mem_mean"] = float(np.nanmean(mem)); out["sub_out_err"] = float(1 - np.nanmean(a_out))
    if pm.any():
        out["mem_poison"] = float(np.nanmean(mem[pm])); out["mem_clean_pts"] = float(np.nanmean(mem[~pm]))
    ok = np.isfinite(util)
    if ok.sum() >= 4:
        v = np.array([util[ok & ins[:, j]].mean() - util[ok & ~ins[:, j]].mean() if (ok & ins[:, j]).any() and (ok & ~ins[:, j]).any()
                      else np.nan for j in range(n)])
        out["value_negfrac"] = float(np.nanmean(v < 0))
        if pm.any():
            # how well data values single out the poisoned points (AUROC of -value)
            from sklearn.metrics import roc_auc_score
            fin = np.isfinite(v)
            try:
                out["value_auc_poison"] = float(roc_auc_score(pm[fin], -v[fin]))
                out["mem_auc_poison"] = float(roc_auc_score(pm[np.isfinite(mem)], mem[np.isfinite(mem)]))
            except ValueError:
                pass
    return out
