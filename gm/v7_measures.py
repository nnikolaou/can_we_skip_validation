"""v7: excess-complexity, reconstruction, change-set, memorisation and data-valuation measures.

Every quantity uses only the training data and the trained model (some retrain the same configuration on subsets
or perturbations of the TRAINING data, like LOO/CV do; those are flagged as retraining-based).

Excess complexity
  glmc_dperp_ref   G-LMC nuisance score D_perp,1 = tr(C_perp (C_Z + lam I)^-1) of the penultimate representation Z,
                   with C_perp the covariance of Z not linearly explained by a reference logistic regression's class
                   probabilities T_hat (networks only; lam = 0.01)
  glmc_dperp_self  the same with T_hat = the network's own predicted probabilities
  (derived in analysis: complexity residualised on training error; prequential code length minus training NLL)
Reconstruction size (retraining-based)
  recon_f95/f99    smallest fraction of the training set from which the same configuration reproduces >= 95% / 99% of
                   the model's training-set predictions (nested stratified subsets 1/16 ... 3/4; 1 if never)
  recon_auc        mean disagreement with the full model over the subset grid
  proto_frac       size of a condensed-nearest-neighbour prototype set (Hart 1968) that reproduces the model's
                   training-set predictions with 1-NN in input space, as a fraction of n (no retraining)
Minimum change set (retraining-based)
  flipchg_neg_f    minus the smallest fraction of randomly flipped training labels that changes >= 5% of the model's
                   predictions on the UNflipped training points (grid 2% ... 20%; 0.4 if never)  [lower = less stable]
  flipchg_auc      mean such change over the grid
  remchg_neg_f     minus the smallest fraction of lowest-margin training points whose removal changes >= 5% of the
                   predictions on the remaining training points (an approximate minimum removal set)
  remchg_auc       mean such change over the grid
Memorisation and data valuation (retraining-based; K = 6 random half-subsets)
  mem_mean         mean memorisation score (Feldman & Zhang 2020): P(correct | in subset) - P(correct | out)
  mem_frac50       fraction of training points with memorisation >= 0.5
  value_negfrac    fraction of training points with negative subset-based data value (Monte-Carlo, Ghorbani & Zou 2019
                   style: utility = accuracy on the training points left out of each subset)
  value_gini       Gini concentration of the absolute data values
  sub_out_err      error on left-out training points of the half-subset models (a 2-fold-CV-like resampling estimate,
                   reported to show that mem_mean is essentially a resampled gap estimate)
Orientation: every column is oriented so that LOWER = predicted better generalization, EXCEPT that for the new
complexity-type measures the sign is the paper's convention for complexity (higher value = more complex); their
empirical sign is what the analysis tests.
"""
import time
import numpy as np
from sklearn.linear_model import LogisticRegression

RFR = [1 / 16, 1 / 8, 1 / 4, 1 / 2, 3 / 4]
CFR = [0.02, 0.05, 0.10, 0.20]


def strat_perm(y, seed):
    """A permutation in which every prefix is (approximately) stratified by class."""
    rng = np.random.RandomState(seed); classes = np.unique(y)
    per = {c: list(rng.permutation(np.where(y == c)[0])) for c in classes}
    frac = {c: len(per[c]) / len(y) for c in classes}; cnt = {c: 0 for c in classes}; out = []
    for t in range(len(y)):
        c = max(classes, key=lambda c: frac[c] * (t + 1) - cnt[c] if cnt[c] < len(per[c]) else -np.inf)
        out.append(per[c][cnt[c]]); cnt[c] += 1
    return np.array(out)


def _pred(m, X):
    return np.asarray(m.predict(X))


def _margin(model, X, y, has_proba):
    S = model.predict_proba(X) if has_proba else model.scores(X)
    S = np.asarray(S, float)
    cls = getattr(model, "classes_", None)
    if cls is not None and S.shape[1] != int(y.max()) + 1:
        full = np.full((len(y), int(y.max()) + 1), -1e9); full[:, np.asarray(cls, int)] = S; S = full
    t = S[np.arange(len(y)), y]; o = S.copy(); o[np.arange(len(y)), y] = -np.inf
    return t - o.max(1)


def hart_prototypes(X, labels, seed=0, passes=5):
    rng = np.random.RandomState(seed); order = rng.permutation(len(X))
    protos = [order[0]]
    d = ((X - X[order[0]]) ** 2).sum(1); lab = np.full(len(X), labels[order[0]])
    for _ in range(passes):
        added = False
        for i in order:
            if lab[i] != labels[i]:
                protos.append(i); added = True
                dn = ((X - X[i]) ** 2).sum(1); upd = dn < d; d[upd] = dn[upd]; lab[upd] = labels[i]
        if not added:
            break
    return len(protos)


def glmc_dperp(Z, T, lam=0.01):
    n = len(Z); Zc = Z - Z.mean(0)
    T2 = np.column_stack([np.ones(n), T[:, :-1]]) if T.shape[1] > 1 else np.column_stack([np.ones(n), T])
    B, *_ = np.linalg.lstsq(T2, Z, rcond=None); R = Z - T2 @ B
    Cp = R.T @ R / n; Cz = Zc.T @ Zc / n
    return float(np.trace(np.linalg.solve(Cz + lam * np.eye(Cz.shape[0]), Cp)))


def v7_measures(model, fit_fn, X, y, ds, fam_name):
    out = {}; n = len(y); C = int(y.max()) + 1
    has_proba = fam_name not in ("svm", "krr")
    pred = _pred(model, X)
    # ---------------- excess complexity (networks)
    if fam_name in ("mlp", "cnn", "mlp_fixedloss", "cnn_fixedloss"):
        t = time.time()
        try:
            import torch
            net = model.net; net.eval()
            with torch.no_grad():
                Z = net[:-1](model._t(X)).reshape(n, -1).numpy().astype(float)
            if "_glmc_ref" not in ds:
                ds["_glmc_ref"] = LogisticRegression(C=1.0, max_iter=2000).fit(X, y).predict_proba(X)
            out["glmc_dperp_ref"] = glmc_dperp(Z, ds["_glmc_ref"])
            out["glmc_dperp_self"] = glmc_dperp(Z, model.predict_proba(X))
            out["glmc_dim"] = Z.shape[1]
        except Exception:
            out["glmc_dperp_ref"] = out["glmc_dperp_self"] = np.nan
        out["t_glmc"] = time.time() - t
    # ---------------- prototype reconstruction size (no retraining)
    t = time.time()
    try:
        out["proto_frac"] = hart_prototypes(np.asarray(X, float), pred) / n
    except Exception:
        out["proto_frac"] = np.nan
    out["t_proto"] = time.time() - t
    import os
    if os.environ.get("GM_V7_LIGHT"):          # networks on the CNN collection: no-retraining measures only
        return out
    # ---------------- reconstruction from subsets
    t = time.time(); order = strat_perm(y, 3); agr = []
    for f in RFR:
        k = max(int(round(f * n)), 2 * C)
        try:
            agr.append(float(np.mean(_pred(fit_fn(X[order[:k]], y[order[:k]]), X) == pred)))
        except Exception:
            agr.append(0.0)
    agr = np.array(agr)
    out["recon_auc"] = float(np.mean(1 - agr))
    for q, nm in ((0.95, "recon_f95"), (0.99, "recon_f99")):
        hit = np.where(agr >= q)[0]; out[nm] = float(RFR[hit[0]]) if len(hit) else 1.0
    out["t_recon"] = time.time() - t
    # ---------------- minimum change sets
    t = time.time(); rng = np.random.RandomState(4); perm = rng.permutation(n); shift = rng.randint(1, max(C, 2), n)
    chg = []
    for f in CFR:
        k = max(int(round(f * n)), 1); idx = perm[:k]; yp = y.copy(); yp[idx] = (y[idx] + shift[idx]) % C
        keep = np.setdiff1d(np.arange(n), idx)
        try:
            chg.append(float(np.mean(_pred(fit_fn(X, yp), X[keep]) != pred[keep])))
        except Exception:
            chg.append(np.nan)
    chg = np.array(chg); hit = np.where(chg >= 0.05)[0]
    out["flipchg_neg_f"] = -(float(CFR[hit[0]]) if len(hit) else 0.4); out["flipchg_auc"] = float(np.nanmean(chg))
    out["t_flipchg"] = time.time() - t
    t = time.time()
    try:
        mg = _margin(model, X, y, has_proba); order_m = np.argsort(mg, kind="stable"); chg = []
        for f in CFR:
            k = max(int(round(f * n)), 1); keep = np.sort(order_m[k:])
            try:
                chg.append(float(np.mean(_pred(fit_fn(X[keep], y[keep]), X[keep]) != pred[keep])))
            except Exception:
                chg.append(np.nan)
        chg = np.array(chg); hit = np.where(chg >= 0.05)[0]
        out["remchg_neg_f"] = -(float(CFR[hit[0]]) if len(hit) else 0.4); out["remchg_auc"] = float(np.nanmean(chg))
    except Exception:
        out["remchg_neg_f"] = out["remchg_auc"] = np.nan
    out["t_remchg"] = time.time() - t
    # ---------------- memorisation and data valuation from K half-subsets
    t = time.time(); K = 6; rng = np.random.RandomState(5)
    ins = np.zeros((K, n), bool); corr = np.zeros((K, n)); util = np.full(K, np.nan)
    for k in range(K):
        o = strat_perm(y, 100 + k); S = o[: n // 2]; ins[k, S] = True
        try:
            p = _pred(fit_fn(X[S], y[S]), X); corr[k] = (p == y)
            util[k] = corr[k][~ins[k]].mean()
        except Exception:
            corr[k] = np.nan
    with np.errstate(invalid="ignore", divide="ignore"):
        a_in = np.nansum(np.where(ins, corr, 0), 0) / ins.sum(0)
        a_out = np.nansum(np.where(~ins, corr, 0), 0) / (~ins).sum(0)
    mem = a_in - a_out
    out["mem_mean"] = float(np.nanmean(mem)); out["mem_frac50"] = float(np.nanmean(mem >= 0.5))
    out["sub_out_err"] = float(1 - np.nanmean(a_out))
    ok = np.isfinite(util)
    if ok.sum() >= 4:
        v = np.array([util[ok & ins[:, j]].mean() - util[ok & ~ins[:, j]].mean() if (ok & ins[:, j]).any() and (ok & ~ins[:, j]).any()
                      else np.nan for j in range(n)])
        out["value_negfrac"] = float(np.nanmean(v < 0))
        a = np.sort(np.abs(v[np.isfinite(v)])); m = len(a)
        out["value_gini"] = float((2 * np.arange(1, m + 1) - m - 1) @ a / (m * a.sum())) if m and a.sum() > 0 else np.nan
    out["t_memval"] = time.time() - t
    return out
