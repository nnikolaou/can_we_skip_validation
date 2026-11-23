"""v8: (a) the no-refit scenario and (b) hyperparameter grids for measures that have hyperparameters.

(a) No refit. In the main protocol every strategy deploys the candidate trained on ALL training data, i.e. CV and
    hold-out selection are implicitly followed by a refit. Here we also record what is deployed without a refit:
      test_err_ho80        the model trained on the 80% part of the (same) 20% hold-out split
      test_err_cvfold      mean test error of the single fold models of the (same) 5-fold CV (3 folds for networks)
      test_err_cvens       test error of the fold-model ensemble (averaged probabilities, or averaged scores)
(b) Hyperparameter grids (computed on the same full-data model):
      flip rate under input noise       sigma in {0.03, 0.1, 0.3, 0.6, 1.0}            -> flip_s{sigma}
      input sensitivity                 eps in {0.01, 0.1, 0.5}                         -> insens_e{eps}
      margin percentile                 q in {0, 1, 5, 10, 25, 50}                      -> negmargin_q{q}
      GDF label-perturbation fraction   {0.02, 0.3} (0.1 = existing gdf)                -> selfinf_p{p}   (non-network families)
      random-label fraction             {0.25, 0.5} (1.0 = existing rand_label_fit)      -> randfit_p{p}   (non-network families)
      G-LMC ridge lambda                {1e-4, 1e-3, 1e-2, 1e-1, 1}, raw / standardised -> glmc_l{lam}[_std]  (networks)
    Penalty weights of information criteria (train NLL + c * dof / n) are tuned in the analysis from stored columns.
"""
import numpy as np
from sklearn.model_selection import StratifiedKFold
from scipy.special import softmax

from .generic import _strat_split, stability, input_sensitivity, score_margin
from .v7_measures import glmc_dperp

SIGMAS = [0.03, 0.1, 0.3, 0.6, 1.0]
EPSS = [0.01, 0.1, 0.5]
QS = [0, 1, 5, 10, 25, 50]
LAMS = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]


def _scores(m, X, C, has_proba):
    S = np.asarray(m.predict_proba(X) if has_proba else m.scores(X), float)
    cls = getattr(m, "classes_", None)
    if S.shape[1] != C and cls is not None:
        full = np.zeros((len(X), C)) if has_proba else np.full((len(X), C), -1e6); full[:, np.asarray(cls, int)] = S; S = full
    return S if has_proba else softmax(S - S.max(1, keepdims=True), 1)


def v8_measures(model, fit_fn, X, y, ds, fam_name):
    out = {}; C = int(max(y.max(), ds["yte"].max())) + 1; Xte, yte = ds["Xte"], ds["yte"]
    is_nn = fam_name in ("mlp", "cnn")
    has_proba = fam_name not in ("svm", "krr")
    # ---------------- (a) no refit
    tr, va = _strat_split(y, 0.2, 0)
    try:
        out["test_err_ho80"] = float(np.mean(fit_fn(X[tr], y[tr]).predict(Xte) != yte))
    except Exception:
        out["test_err_ho80"] = np.nan
    k = 3 if is_nn else 5
    P = np.zeros((len(Xte), C)); fold_errs = []
    try:
        for a, b in StratifiedKFold(n_splits=k, shuffle=True, random_state=0).split(X, y):
            m = fit_fn(X[a], y[a])
            fold_errs.append(np.mean(m.predict(Xte) != yte)); P += _scores(m, Xte, C, has_proba)
        out["test_err_cvfold"] = float(np.mean(fold_errs)); out["test_err_cvens"] = float(np.mean(P.argmax(1) != yte))
    except Exception:
        out["test_err_cvfold"] = out["test_err_cvens"] = np.nan
    # ---------------- (b) hyperparameter grids on the full-data model
    rng = np.random.RandomState(0); idx = rng.choice(len(y), min(len(y), 2000), replace=False); Xs = X[idx]
    for s in SIGMAS:
        out[f"flip_s{s}"] = stability(model.predict, Xs, s, np.random.RandomState(1))
    scorefn = model.predict_proba if has_proba else model.scores
    for e in EPSS:
        out[f"insens_e{e}"] = input_sensitivity(scorefn, Xs, np.random.RandomState(2), eps=e)
    S = np.asarray(model.predict_proba(X) if has_proba else model.scores(X), float)
    try:
        mg = score_margin(S if S.shape[1] == C else _scores(model, X, C, has_proba), y)
        for q in QS:
            out[f"negmargin_q{q}"] = -float(np.percentile(mg, q))
    except Exception:
        pass
    n = len(y)
    if not is_nn:
        for p in (0.02, 0.3):
            rr = np.random.RandomState(7); kk = max(5, int(p * n)); ii = rr.choice(n, kk, replace=False)
            yp = y.copy(); yp[ii] = (y[ii] + rr.randint(1, max(C, 2), kk)) % max(C, 2)
            try:
                base = model.predict(X[ii]); mp = fit_fn(X, yp)
                out[f"selfinf_p{p}"] = float(np.mean(mp.predict(X[ii]) == yp[ii]) - np.mean(base == yp[ii]))
            except Exception:
                out[f"selfinf_p{p}"] = np.nan
        for p in (0.25, 0.5):
            rr = np.random.RandomState(8); kk = int(p * n); ii = rr.choice(n, kk, replace=False)
            yp = y.copy(); yp[ii] = rr.permutation(y[ii])
            try:
                acc = np.mean(fit_fn(X, yp).predict(X[ii]) == yp[ii]); maj = np.bincount(yp[ii]).max() / kk
                out[f"randfit_p{p}"] = float((acc - maj) / (1 - maj + 1e-12))
            except Exception:
                out[f"randfit_p{p}"] = np.nan
    else:
        try:
            import torch
            from sklearn.linear_model import LogisticRegression
            net = model.net; net.eval()
            with torch.no_grad():
                Z = net[:-1](model._t(X)).reshape(n, -1).numpy().astype(float)
            if "_glmc_ref" not in ds:
                ds["_glmc_ref"] = LogisticRegression(C=1.0, max_iter=2000).fit(X, y).predict_proba(X)
            Zs = (Z - Z.mean(0)) / (Z.std(0) + 1e-8)
            for lam in LAMS:
                out[f"glmc_l{lam}"] = glmc_dperp(Z, ds["_glmc_ref"], lam)
                out[f"glmc_l{lam}_std"] = glmc_dperp(Zs, ds["_glmc_ref"], lam)
        except Exception:
            pass
    return out
