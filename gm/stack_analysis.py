"""v13: does combining CV / hold-out with training-data-only measures improve on the validator alone?

(A) Stacking.  A LightGBM meta-model whose features are the within-task ranks of the 13 generic measures PLUS the
    validator (its within-task rank and its value relative to the task minimum, in points) and task-level noise
    features (log n, number of candidates, the validator's spread across candidates, its binomial standard error and
    their ratio = signal-to-noise). Target: within-task rank of test error. Trained leave-one-dataset-out on the internal
    collections; applied unchanged (trained on all internal datasets) to the external collection. Control: the same
    model WITHOUT the measures (validator + noise features only), so that any gain can be attributed to the measures
    rather than to the learner. Validators x regimes:
       ho refit     features from full-data models, 20% hold-out error; deploy the refit (full-data) model
       ho norefit   features from the 80% models (results_v9), their hold-out error; deploy the 80% model
       cv refit     5-fold CV; deploy the refit model
       cv norefit   5-fold CV; deploy the fold ensemble
(B) Near-tie breaking.  Among candidates whose validation error is within one binomial standard error of the best,
    pick the one with the best training error / meta-model score (no learning beyond the meta-model).
(C) Poisoned training data (results_poison).  CV / hold-out on poisoned data combined with measures: rank blend
    rank(validator) + lam * rank(meta-model or training error + memorisation), lam chosen leave-one-base-out on the
    attacked tasks; the clean-trained stacker from (A) (excluding the base dataset); an attack-aware stacker trained on
    the other bases' poisoned tasks; and tie breaking. Reference: CV alone and the clean validation set (also combined).
"""
import os, warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.stats import spearmanr, wilcoxon

from .prereg import GEN
from .v8_analysis import rk, load
from .v9_analysis import build, tasks, FAMS, LGB

warnings.filterwarnings("ignore")
A = "analysis"
VALS = {("ho", "refit"): ("holdout20", "", "test_err", 0.2), ("ho", "norefit"): ("h_holdout20", "h_", "test_err_ho80", 0.2),
        ("cv", "refit"): ("cv_err", "", "test_err", 1.0), ("cv", "norefit"): ("cv_err", "", "test_err_cvens", 1.0)}


def mfeats(g, prefix=""):
    return np.column_stack([np.nan_to_num(rk(g[prefix + f]), nan=0.5) if (prefix + f) in g and g[prefix + f].notna().any()
                            else np.full(len(g), 0.5) for f in GEN])


def vfeats(v, n_eff):
    v = np.asarray(v, float); m = len(v)
    se = np.sqrt(np.clip(np.median(v), 1e-3, 0.999) * (1 - np.clip(np.median(v), 1e-3, 0.999)) / max(n_eff, 1))
    sp = np.std(v) + 1e-9
    task = np.tile([np.log(n_eff), np.log(m), 100 * sp, 100 * se, sp / se], (m, 1))
    return np.column_stack([rk(v), 100 * (v - v.min()), (v - v.min()) / se, task])


def X_of(g, vcol, prefix, frac, n, with_meas=True):
    Xv = vfeats(g[vcol].values, frac * n if frac < 1 else n)
    return np.hstack([Xv, mfeats(g, prefix)]) if with_meas else Xv


def regret(s, T):
    s = np.where(np.isnan(s), np.inf, np.asarray(s, float)); sel = np.isclose(s, s.min(), rtol=0, atol=1e-12)
    return 100 * (T[sel].mean() - T.min())


def tiebreak(v, sec, n_eff):
    v = np.asarray(v, float); f = np.clip(v.min(), 1e-3, 0.999); se = np.sqrt(f * (1 - f) / max(n_eff, 1))
    ok = v <= v.min() + se + 1e-12
    s = np.where(ok, rk(sec), np.inf); return s


def part_a():
    df = build(); df["ds"] = df.dataset
    S = pd.read_csv(f"{A}/v9_ltr_scores.csv"); S = S[S.kind == "reg"]
    rows = []; models = {}
    for st in ("within", "cross"):
        T = tasks(df, st)
        sc = S[S.setting == st].set_index("idx")
        for (vn, rg), (vcol, pre, dep, frac) in VALS.items():
            TT = [(k, g) for k, g in T if g[vcol].notna().all() and g[dep].notna().all()]
            if not TT:
                continue
            leaves = 8 if st == "cross" else 4
            Xs = {k: (X_of(g, vcol, pre, frac, g.n_train.iloc[0]), X_of(g, vcol, pre, frac, g.n_train.iloc[0], False), rk(g.test_err)) for k, g in TT}
            ints = [k for k, g in TT if g.coll.iloc[0] == "internal"]; dsof = {k: g.ds.iloc[0] for k, g in TT}
            def fit(keys, wm):
                return lgb.LGBMRegressor(num_leaves=leaves, **LGB).fit(np.vstack([Xs[k][0 if wm else 1] for k in keys]),
                                                                       np.concatenate([Xs[k][2] for k in keys]))
            full = {wm: fit(ints, wm) for wm in (True, False)}
            if (vn, rg) == ("cv", "refit"):
                models[st] = (full[True], ints, Xs, dsof)
            cache = {}
            for k, g in TT:
                Tt = g[dep].values; Tb = g.test_err.values; best = Tb.min()
                reg = lambda s: 100 * (np.mean(Tt[np.isclose(np.where(np.isnan(s), np.inf, s), np.nanmin(s), rtol=0, atol=1e-12)]) - best)
                coll = g.coll.iloc[0]
                if coll == "internal":
                    d = dsof[k]
                    if d not in cache:
                        tr = [j for j in ints if dsof[j] != d]; cache[d] = {wm: fit(tr, wm) for wm in (True, False)}
                    mm = cache[d]
                else:
                    mm = full
                n = g.n_train.iloc[0]; neff = frac * n if frac < 1 else n
                v = g[vcol].values
                meta = sc.reindex(g.index)["s_h" if pre == "h_" else "s"].values
                trv = g[pre + "train_err"].values
                r = dict(setting=st, task=k, ds=dsof[k], coll=coll, family=g.family.iloc[0] if st == "within" else "ALL", n=n,
                         validator=vn, regime=rg)
                r["val"] = reg(v)
                sa = mm[True].predict(Xs[k][0]); sb = mm[False].predict(Xs[k][1])
                r["stack"] = reg(sa); r["stack_noMeas"] = reg(sb)
                r["rho:val"] = spearmanr(v, Tb).correlation; r["rho:stack"] = spearmanr(sa, Tb).correlation
                r["rho:stack_noMeas"] = spearmanr(sb, Tb).correlation
                r["tb_train"] = reg(tiebreak(v, trv, neff))
                if np.isfinite(meta).all():
                    r["tb_meta"] = reg(tiebreak(v, meta, neff))
                r["meas_only_meta"] = reg(meta) if np.isfinite(meta).all() else np.nan
                rows.append(r)
    R = pd.DataFrame(rows); R.to_csv(f"{A}/stack_tasks.csv", index=False)
    return R, models


def summarise_a(R):
    pd.set_option("display.width", 250)
    meths = ["val", "stack_noMeas", "stack", "tb_train", "tb_meta", "meas_only_meta"]
    Sm = R.groupby(["setting", "coll", "validator", "regime"])[meths + ["rho:val", "rho:stack_noMeas", "rho:stack"]].mean().round(3)
    Sm.to_csv(f"{A}/stack_summary.csv"); print(Sm.to_string())
    tests = []
    R["nb"] = np.where(R.n <= 400, "n<=400", "n>400")
    for key, g in list(R.groupby(["setting", "coll", "validator", "regime"])) + [((a, "internal", b, c, nb), x) for (a, b, c, nb), x in
                                                                               R[R.coll == "internal"].groupby(["setting", "validator", "regime", "nb"])]:
        for a, b in (("stack", "val"), ("stack", "stack_noMeas"), ("stack_noMeas", "val"), ("tb_train", "val"), ("tb_meta", "val")):
            x = g[[a, b]].dropna()
            if len(x) < 5:
                continue
            d = x[b] - x[a]
            tests.append(dict(setting=key[0], coll=key[1] if len(key) == 4 else f"internal {key[4]}", validator=key[2], regime=key[3],
                              method=a, versus=b, n=len(x), mean_a=x[a].mean(), mean_b=x[b].mean(), adv=d.mean(),
                              win=float((d > 0).mean()), loss=float((d < 0).mean()),
                              p=float(wilcoxon(d).pvalue) if d.abs().sum() > 0 else np.nan))
        for a, b in (("rho:stack", "rho:val"), ("rho:stack", "rho:stack_noMeas")):
            x = g[[a, b]].dropna(); d = x[a] - x[b]
            if len(x) >= 5 and len(key) == 4:
                tests.append(dict(setting=key[0], coll=key[1], validator=key[2], regime=key[3], method=a, versus=b, n=len(x),
                                  mean_a=x[a].mean(), mean_b=x[b].mean(), adv=d.mean(), win=float((d > 0).mean()), loss=float((d < 0).mean()),
                                  p=float(wilcoxon(d).pvalue) if d.abs().sum() > 0 else np.nan))
    W = pd.DataFrame(tests); W.to_csv(f"{A}/stack_tests.csv", index=False); print(W.round(3).to_string())


# ------------------------------------------------------------------------------------------------- (C) poisoning
def part_c(models):
    if os.environ.get("GM_POISON_ALL"):
        # every measure on the poison collection, for this sandbox's seed (sandbox/f{S}_{set})
        from .coverage import load as cov_load
        from .combo_full import STO
        S = int(os.path.basename(os.getcwd())[1])
        P0 = cov_load(0)["poison"]
        P = P0.copy() if S == 0 else pd.concat([P0[~P0.family.isin(STO)], cov_load(S)["poison"].pipe(lambda x: x[x.family.isin(STO)])], ignore_index=True)
    else:
        P = load("results_poison")
    P["base"] = P.dataset.str.replace("pmlb_", "", regex=False).str.split("__").str[0]
    P["attack"] = P.dataset.str.split("__").str[1]; P = P.reset_index(drop=True)
    df = build(); nmap = df.groupby("dataset").n_train.first()
    P["n_train"] = P.base.map(lambda b: nmap.get(f"pmlb_{b}", np.nan))
    from .poison_analysis import clean_meta
    P["meta_w"], P["meta_x"] = clean_meta(P)
    rows = []
    for st in ("within", "cross"):
        mfull, ints, Xs, dsof = models[st]
        cache = {}
        key = ["base", "attack", "family"] if st == "within" else ["base", "attack"]
        G = [(k, g) for k, g in P.groupby(key) if len(g) >= 6 and g.test_err.std() > 0 and g.cv_err.notna().all()]
        # attack-aware stacker: trained on the other bases' tasks (all attacks), leave-one-base-out
        XP = {k: (X_of(g, "cv_err", "", 1.0, g.n_train.iloc[0]), rk(g.test_err)) for k, g in G}
        aw = {}
        for k, g in G:
            b = g.base.iloc[0]
            if b not in cache:
                tr = [j for j in ints if dsof[j] != f"pmlb_{b}"]
                cache[b] = lgb.LGBMRegressor(num_leaves=8 if st == "cross" else 4, **LGB).fit(np.vstack([Xs[j][0] for j in tr]),
                                                                                             np.concatenate([Xs[j][2] for j in tr]))
                trp = [j for j, h in G if h.base.iloc[0] != b]
                aw[b] = lgb.LGBMRegressor(num_leaves=8 if st == "cross" else 4, **LGB).fit(np.vstack([XP[j][0] for j in trp]),
                                                                                          np.concatenate([XP[j][1] for j in trp]))
            T = g.test_err.values; n = g.n_train.iloc[0]
            meta = g["meta_w" if st == "within" else "meta_x"].values
            mem = (rk(g.train_err) + 0.5 * rk(g.mem_mean)) if g.mem_mean.notna().all() else None
            r = dict(setting=st, base=g.base.iloc[0], attack=g.attack.iloc[0], family=g.family.iloc[0] if st == "within" else "ALL")
            for vn, vcol, neff in (("cv", "cv_err", n), ("ho", "holdout20", 0.2 * n), ("clean", "clean_val_err", 0.2 * n)):
                v = g[vcol].values
                if not np.isfinite(v).all():
                    continue
                r[f"{vn}"] = regret(v, T); r[f"rho:{vn}"] = spearmanr(v, T).correlation
                for lam in (0.0, 0.1, 0.25, 0.5, 1.0):
                    r[f"rb_{vn}_meta_{lam}"] = regret(rk(v) + lam * rk(meta), T)
                    if mem is not None:
                        r[f"rb_{vn}_mem_{lam}"] = regret(rk(v) + lam * rk(mem), T)
                r[f"tb_{vn}_meta"] = regret(tiebreak(v, meta, neff), T)
                r[f"tb_{vn}_train"] = regret(tiebreak(v, g.train_err.values, neff), T)
            Xc = X_of(g, "cv_err", "", 1.0, n)
            s1 = cache[b].predict(Xc); s2 = aw[b].predict(Xc)
            r["stack_clean"] = regret(s1, T); r["rho:stack_clean"] = spearmanr(s1, T).correlation
            r["stack_aware"] = regret(s2, T); r["rho:stack_aware"] = spearmanr(s2, T).correlation
            rows.append(r)
    R = pd.DataFrame(rows)
    lams = [0.0, 0.1, 0.25, 0.5, 1.0]
    for fam in sorted({c.rsplit("_", 1)[0] for c in R if c.startswith("rb_")}):
        cols = [f"{fam}_{l}" for l in lams]
        for i in R.index:
            tr = R[(R.setting == R.at[i, "setting"]) & (R.base != R.at[i, "base"]) & (R.attack != "clean")]
            R.at[i, fam] = R.at[i, f"{fam}_{lams[int(np.nanargmin(tr[cols].mean().values))]}"]
    R = R.drop(columns=[c for c in R if c.startswith("rb_") and c.rsplit("_", 1)[1] in {str(l) for l in lams}])
    R.to_csv(f"{A}/stack_poison_tasks.csv", index=False)
    meths = ["clean", "cv", "ho", "rb_cv_meta", "rb_cv_mem", "tb_cv_meta", "tb_cv_train", "stack_clean", "stack_aware",
             "rb_ho_meta", "rb_ho_mem", "tb_ho_meta", "rb_clean_meta", "rb_clean_mem", "tb_clean_meta"]
    Sm = R.groupby(["setting", "attack"])[[m for m in meths if m in R]].mean().T.round(2)
    Sm.to_csv(f"{A}/stack_poison_summary.csv"); print(Sm.to_string())
    tests = []
    for (st, at), g in R.groupby(["setting", "attack"]):
        for a, b in (("rb_cv_meta", "cv"), ("rb_cv_mem", "cv"), ("tb_cv_meta", "cv"), ("tb_cv_train", "cv"), ("stack_clean", "cv"),
                     ("stack_aware", "cv"), ("rb_ho_meta", "ho"), ("rb_ho_mem", "ho"), ("tb_ho_meta", "ho"), ("rb_clean_meta", "clean"),
                     ("rb_clean_mem", "clean"), ("tb_clean_meta", "clean"), ("stack_aware", "clean"), ("rb_cv_mem", "clean"),
                     ("rho:stack_clean", "rho:cv"), ("rho:stack_aware", "rho:cv")):
            if a not in g or b not in g:
                continue
            x = g[[a, b]].dropna(); d = (x[a] - x[b]) if a.startswith("rho") else (x[b] - x[a])
            if len(x) >= 5:
                tests.append(dict(setting=st, attack=at, method=a, versus=b, n=len(x), mean_a=x[a].mean(), mean_b=x[b].mean(),
                                  adv=d.mean(), p=float(wilcoxon(d).pvalue) if d.abs().sum() > 0 else np.nan))
    W = pd.DataFrame(tests); W.to_csv(f"{A}/stack_poison_tests.csv", index=False); print(W.round(3).to_string())


def main():
    R, models = part_a()
    summarise_a(R)
    if not os.environ.get("STACK_SKIP_C"):
        part_c(models)


if __name__ == "__main__":
    main()
