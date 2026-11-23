"""v10: four further combination schemes, evaluated within and across families, internal (leave-one-dataset-out) and
external (trained on all internal datasets), in the refit and no-refit regimes.

(1) Capacity-path ("knee") features.  Candidates of a task are ordered by a capacity index (mean within-task rank of
    effective dof, parameter count and random-label fit). The knee of the training-error-vs-capacity curve (Kneedle:
    largest distance below the chord, after min-max scaling) defines set-level features of every candidate: signed and
    absolute distance to the knee in capacity rank, local slope of training error, training error minus the knee's and
    minus the task minimum (in points). Used (a) unsupervised: pick the candidate closest to the knee, or rank(train err)
    + rank(|knee distance|); (b) as extra features of the LightGBM meta-model.
(3) Abstain-or-validate.  A bootstrap ensemble of B meta-models (resampling training datasets) scores each task; the
    confidence is the share of members whose top pick equals the ensemble's top pick. Below a threshold the task is
    'validated': the ensemble's top-k shortlist is evaluated by the 20% hold-out (or 5-fold CV) and its best is deployed.
    Cost: fraction of tasks validated x k/m x cost of the validator relative to 5-fold CV on all m candidates
    (hold-out 0.2, CV 1.0). Compared with random abstention at the same rate and with an oracle that validates the tasks
    where the meta-model's regret is highest.
(4) Robust / similarity-weighted meta-learning.  (a) Training datasets weighted by a Gaussian kernel on standardised
    training-data-only task descriptors (bandwidth = median distance); (b) group-DRO-style reweighting: three rounds in
    which each training dataset's weight is multiplied by exp(eta * its relative loss).
(5) Unsupervised agreement weighting (no labels, no other datasets).  Within a task, each oriented measure's rank vector
    is a noisy ranker; the spectral meta-learner weights measures by the leading eigenvector of their rank correlation
    matrix (Parisi et al. 2014), with its sign anchored so that training error has positive weight; an iterative variant
    re-estimates weights as correlations with the current consensus, starting from training error. Compared with the plain
    rank average (which fails because many measures point the wrong way).
"""
import os, warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.stats import spearmanr, wilcoxon

from .v9_analysis import build, tasks, feats, FAMS, LGB
from .prereg import GEN
from .v8_analysis import rk

warnings.filterwarnings("ignore")
A = "analysis"
CAP = ["dof", "param_count", "rand_label_fit"]
DESC = ["log_n", "log_n_over_d", "n_classes", "class_entropy", "imbalance", "intrinsic_dim", "id_ratio", "fisher_f1",
        "n1_boundary", "linear_train_err"]
B, K_SHORT = 6, 3


def setfeats(g):
    """Capacity-path features for the candidates of one task."""
    caps = [rk(g[c]) for c in CAP if c in g and g[c].notna().mean() > 0.5 and g[c].std() > 0]
    cap = np.nanmean(np.column_stack(caps), 1) if caps else np.full(len(g), 0.5)
    cap = np.nan_to_num(cap, nan=0.5)
    E = g.train_err.values.astype(float)
    o = np.argsort(cap, kind="stable"); c, e = cap[o], E[o]
    cn = (c - c.min()) / (np.ptp(c) + 1e-12); en = (e - e.min()) / (np.ptp(e) + 1e-12)
    chord = en[0] + (en[-1] - en[0]) * cn
    ko = int(np.argmax(chord - en)); knee_c, knee_e = c[ko], e[ko]
    slope = np.zeros(len(g)); so = np.gradient(e, c + 1e-9 * np.arange(len(c))) if len(c) > 2 else np.zeros(len(c)); slope[o] = so
    F = np.column_stack([cap, cap - knee_c, np.abs(cap - knee_c), np.clip(slope, -50, 50), 100 * (E - knee_e), 100 * (E - E.min())])
    return F


def X_of(g, extra=False):
    X = feats(g)
    return np.hstack([X, setfeats(g)]) if extra else X


def regret(s, T):
    s = np.where(np.isnan(s), np.inf, np.asarray(s, float))
    return 100 * (T[np.isclose(s, s.min(), rtol=0, atol=1e-12)].mean() - T.min())


def pick(s):
    s = np.where(np.isnan(s), np.inf, np.asarray(s, float)); return np.where(np.isclose(s, s.min(), rtol=0, atol=1e-12))[0]


def fit(T, extra=False, w=None, cross=False, seed=0):
    X = np.vstack([X_of(g, extra) for _, g in T]); y = np.concatenate([rk(g.test_err) for _, g in T])
    sw = None if w is None else np.concatenate([np.full(len(g), w[g.dataset.iloc[0]]) for _, g in T])
    p = dict(LGB); p["random_state"] = seed
    return lgb.LGBMRegressor(num_leaves=8 if cross else 4, **p).fit(X, y, sample_weight=sw)


def descriptors():
    m = pd.read_csv(f"{A}/meta_all.csv").set_index("dataset")[DESC].astype(float)
    return (m - m.mean()) / (m.std() + 1e-9)


def run_pool(Ti, Te, cross):
    """All supervised variants for one pool; returns per-row scores for every task."""
    D = descriptors(); out = {}
    dsets = sorted({g.dataset.iloc[0] for _, g in Ti})
    folds = [(ds, [t for t in Ti if t[1].dataset.iloc[0] != ds], [t for t in Ti if t[1].dataset.iloc[0] == ds]) for ds in dsets]
    folds.append(("__ext__", Ti, Te))
    for hold, tr, te in folds:
        if not te:
            continue
        trd = sorted({g.dataset.iloc[0] for _, g in tr})
        m0 = fit(tr, cross=cross); m1 = fit(tr, extra=True, cross=cross)
        rng = np.random.RandomState(0); ens = []
        for b in range(B):
            bs = rng.choice(trd, len(trd), replace=True); cnt = pd.Series(bs).value_counts()
            ens.append(fit(tr, w={d: float(cnt.get(d, 0)) for d in trd}, cross=cross, seed=b))
        # group-DRO-style reweighting
        w = {d: 1.0 for d in trd}
        for _ in range(3):
            mm = fit(tr, w=w, cross=cross)
            loss = {}
            for _, g in tr:
                d = g.dataset.iloc[0]; loss.setdefault(d, []).append(np.mean((mm.predict(X_of(g)) - rk(g.test_err)) ** 2))
            L = pd.Series({d: np.mean(v) for d, v in loss.items()}); L = L / L.mean()
            w = {d: w[d] * float(np.exp(1.0 * (L[d] - 1))) for d in trd}
        mdro = fit(tr, w=w, cross=cross)
        for k, g in te:
            d = g.dataset.iloc[0]; X = X_of(g)
            r = dict(meta=m0.predict(X), meta_set=m1.predict(X_of(g, True)), dro=mdro.predict(X))
            E = np.column_stack([e.predict(X) for e in ens]); r["ens"] = E.mean(1)
            tops = [set(pick(E[:, b])) for b in range(B)]; top = set(pick(E.mean(1)))
            r["conf"] = np.full(len(g), np.mean([len(t & top) > 0 for t in tops]))
            if d in D.index:
                dist = np.sqrt(((D.loc[trd] - D.loc[d]) ** 2).sum(1)); h = np.median(dist) + 1e-9
                wk = np.exp(-dist ** 2 / (2 * h ** 2)); wk = wk / wk.mean()
                r["sim"] = fit(tr, w=wk.to_dict(), cross=cross).predict(X)
            out[k] = pd.DataFrame(r, index=g.index)
    return out


def sml(g, iterative=False):
    """Spectral / iterative agreement weighting of oriented measure ranks within one task (no labels)."""
    cols = [f for f in GEN if f in g and g[f].notna().mean() >= 0.9 and g[f].std() > 0]
    R = np.column_stack([np.nan_to_num(rk(g[f]), nan=0.5) for f in cols]); Rc = R - R.mean(0)
    if "train_err" not in cols or R.shape[1] < 2:
        return rk(g.train_err), rk(g.train_err)
    a = cols.index("train_err")
    Q = np.corrcoef(Rc.T); Q = np.nan_to_num(Q)
    off = Q - np.diag(np.diag(Q))
    # rank-1 fit of the off-diagonal (Parisi et al.): iterate diagonal imputation
    M = Q.copy()
    for _ in range(20):
        vals, vecs = np.linalg.eigh(M); v = vecs[:, -1] * np.sqrt(max(vals[-1], 0)); M = off + np.diag(v ** 2)
    v = v * np.sign(v[a] if v[a] != 0 else 1)
    s_sml = Rc @ v
    s = Rc[:, a].copy()
    for _ in range(20):
        w = np.array([np.corrcoef(Rc[:, j], s)[0, 1] if Rc[:, j].std() > 0 else 0 for j in range(R.shape[1])]); w = np.nan_to_num(w)
        s_new = Rc @ w
        if np.allclose(s_new, s):
            break
        s = s_new
    return s_sml, s


def evaluate(df):
    rows = []; scores = {}
    for setting in ("within", "cross"):
        pools = FAMS if setting == "within" else ["ALL"]
        for pool in pools:
            d = df if pool == "ALL" else df[df.family == pool]
            T = tasks(d, setting)
            Ti = [t for t in T if t[1].coll.iloc[0] == "internal"]; Te = [t for t in T if t[1].coll.iloc[0] == "external"]
            S = run_pool(Ti, Te, cross=(pool == "ALL"))
            for k, g in T:
                if k not in S:
                    continue
                s = S[k]; Tt = g.test_err.values; n = g.n_train.iloc[0]; m = len(g)
                sf = setfeats(g)
                sml_s, it_s = sml(g)
                cand = dict(train_err=g.train_err.values, cv=g.cv_err.values, ho=g.holdout20.values, meta=s.meta.values,
                            meta_set=s.meta_set.values, knee=sf[:, 2] + 1e-6 * rk(g.train_err), knee_fit=rk(g.train_err) + rk(sf[:, 2]),
                            ens=s.ens.values, dro=s.dro.values, sim=s.sim.values if "sim" in s else np.full(m, np.nan),
                            rankavg=np.nanmean(np.column_stack([rk(g[f]) for f in GEN if f in g and g[f].notna().mean() >= 0.9]), 1),
                            sml=sml_s, sml_iter=it_s)
                r = dict(setting=setting, task=k, dataset=g.dataset.iloc[0], coll=g.coll.iloc[0], family=g.family.iloc[0] if setting == "within" else "ALL",
                         n=n, m=m, conf=float(s.conf.iloc[0]))
                for nm, v in cand.items():
                    if np.isfinite(v).sum() >= 0.9 * m:
                        r[f"rho:{nm}"] = spearmanr(v, Tt, nan_policy="omit").correlation; r[f"reg:{nm}"] = regret(v, Tt)
                # abstain-or-validate ingredients: shortlist of the ensemble, validated by hold-out / CV, both regimes
                sl = np.argsort(s.ens.values, kind="stable")[:K_SHORT]
                for vn, col in (("ho", "holdout20"), ("cv", "cv_err")):
                    j = sl[pick(g[col].values[sl])]
                    r[f"val_{vn}_refit"] = 100 * (Tt[j].mean() - Tt.min())
                    dep = "test_err_ho80" if vn == "ho" else "test_err_cvens"
                    if dep in g and g[dep].notna().all():
                        r[f"val_{vn}_norefit"] = 100 * (g[dep].values[j].mean() - Tt.min())
                i = pick(g.holdout20.values); r["ho_refit"] = 100 * (Tt[i].mean() - Tt.min())
                if "test_err_ho80" in g and g.test_err_ho80.notna().all():
                    r["ho_norefit"] = 100 * (g.test_err_ho80.values[i].mean() - Tt.min())
                i = pick(g.cv_err.values); r["cv_refit"] = 100 * (Tt[i].mean() - Tt.min())
                if "test_err_cvens" in g and g.test_err_cvens.notna().all():
                    r["cv_ens"] = 100 * (g.test_err_cvens.values[i].mean() - Tt.min())
                r["kfrac"] = min(K_SHORT, m) / m
                rows.append(r)
            print("pool", setting, pool, flush=True)
    R = pd.DataFrame(rows); R.to_csv(f"{A}/v10_tasks.csv", index=False)
    return R


def abstain_curve(R):
    """Regret vs validation cost of abstain-or-validate, against random abstention and an oracle."""
    out = []
    for (st, coll), g in R.groupby(["setting", "coll"]):
        g = g.dropna(subset=["reg:ens", "val_ho_refit"])
        for frac in (0, 0.1, 0.25, 0.5, 0.75, 1.0):
            nval = int(round(frac * len(g)))
            order = g.sort_values(["conf", "task"]).index            # least confident first
            orc = g.sort_values("reg:ens", ascending=False).index     # oracle: worst meta picks first
            for vn, cval in (("ho", 0.2), ("cv", 1.0)):
                for regime in ("refit", "norefit"):
                    col = f"val_{vn}_{regime}"
                    if col not in g or g[col].isna().all():
                        continue
                    base = g["reg:ens"].copy()
                    pol = base.copy(); pol.loc[order[:nval]] = g.loc[order[:nval], col]
                    ora = base.copy(); ora.loc[orc[:nval]] = g.loc[orc[:nval], col]
                    rnd = base.mean() * (1 - frac) + g[col].mean() * frac
                    cost = frac * (g.kfrac.mean()) * cval
                    out.append(dict(setting=st, coll=coll, validator=vn, regime=regime, frac=frac, cost=cost,
                                    policy=pol.mean(), random=rnd, oracle=ora.mean(),
                                    full_validator=g[f"{vn}_{'refit' if regime == 'refit' else ('norefit' if vn == 'ho' else 'ens')}"].mean()
                                    if f"{vn}_{'refit' if regime == 'refit' else ('norefit' if vn == 'ho' else 'ens')}" in g else np.nan))
    C = pd.DataFrame(out); C.to_csv(f"{A}/v10_abstain.csv", index=False)
    return C


def summarise(R):
    pd.set_option("display.width", 250)
    meths = ["train_err", "rankavg", "sml", "sml_iter", "knee", "knee_fit", "meta", "meta_set", "ens", "dro", "sim", "ho", "cv"]
    rho = R.groupby(["setting", "coll"])[[f"rho:{m}" for m in meths if f"rho:{m}" in R]].mean().T.round(3)
    reg = R.groupby(["setting", "coll"])[[f"reg:{m}" for m in meths if f"reg:{m}" in R]].mean().T.round(2)
    rho.to_csv(f"{A}/v10_rho.csv"); reg.to_csv(f"{A}/v10_regret.csv")
    print(rho.to_string()); print(reg.to_string())
    tests = []
    pairs = [("meta_set", "meta"), ("knee_fit", "train_err"), ("knee", "train_err"), ("dro", "meta"), ("sim", "meta"), ("ens", "meta"),
             ("sml", "rankavg"), ("sml", "train_err"), ("sml_iter", "train_err"), ("sml_iter", "rankavg"), ("meta_set", "train_err")]
    for (st, coll), g in R.groupby(["setting", "coll"]):
        for a, b in pairs:
            for kind in ("rho", "reg"):
                x = g[[f"{kind}:{a}", f"{kind}:{b}"]].dropna()
                if len(x) < 5:
                    continue
                d = (x.iloc[:, 0] - x.iloc[:, 1]) * (1 if kind == "rho" else -1)
                tests.append(dict(setting=st, coll=coll, method=a, versus=b, metric=kind, n=len(x), mean_a=x.iloc[:, 0].mean(),
                                  mean_b=x.iloc[:, 1].mean(), adv=d.mean(), win=float((d > 0).mean() + 0.5 * (d == 0).mean()),
                                  p=float(wilcoxon(d).pvalue) if d.abs().sum() > 0 else np.nan))
    W = pd.DataFrame(tests); W.to_csv(f"{A}/v10_tests.csv", index=False); print(W.round(3).to_string())
    C = abstain_curve(R); print(C.round(3).to_string())


def main():
    df = build()
    R = evaluate(df) if not os.environ.get("V10_REUSE") else pd.read_csv(f"{A}/v10_tasks.csv")
    summarise(R)


if __name__ == "__main__":
    main()
