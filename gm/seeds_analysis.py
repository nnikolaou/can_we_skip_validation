"""Five-seed robustness check (seed 0 = main runs; seeds 1-4 from runseeds.sh) for the stochastic families rf, gbm, mlp
on the original (excl. Fashion-MNIST), PMLB and external collections, plus the v8 (no-refit) and v7 (new measures) runs.

Only model training changes with the seed; data splits, configurations and the seeds of every measure are fixed.
Deterministic families (logreg, svm, knn, krr, tree) are taken from seed 0 when cross-family pools are formed
(their models do not depend on the training seed; tree only through tie-breaking).

For every seed separately we recompute the headline quantities, then report the seed-0 value, the mean and SD over
seeds 0-4, and flag quantities whose conclusion changes (sign, significance at 0.05, or ordering of the compared
strategies) in any seed or in the 5-seed mean. We also evaluate against the seed-AVERAGED test error of each
configuration, which removes training noise from the target (a noise-free 'configuration quality').
"""
import glob, os, warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.stats import spearmanr, wilcoxon

warnings.filterwarnings("ignore")
A = "analysis"
STO = ["rf", "gbm", "mlp"]
DET = ["logreg", "svm", "knn", "krr", "tree"]
GEN = ["train_err", "train_nll", "neg_margin10", "neg_margin_mean", "dof", "aic", "aicc", "bic", "flip_rate_s01", "flip_rate_s03",
       "input_sens", "rand_label_fit", "param_count"]
COMPLEX = ["dof", "rand_label_fit", "param_count", "dist_init", "log_prod_spec", "log_path_norm", "sum_fro", "mean_leaves"]
KEYS = ["dataset", "family", "config_id"]


def load(d, pattern="*.csv"):
    fs = [f for f in glob.glob(os.path.join(d, pattern)) if os.path.getsize(f) > 5]
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else pd.DataFrame()


def rk(v):
    v = pd.Series(v, dtype=float); r = v.rank(); return ((r - 1) / max(v.notna().sum() - 1, 1)).values


def base(seed):
    """Main (full-mode) records of one seed: stochastic families of that seed + deterministic families of seed 0."""
    o0 = load("results").merge(load("results_addon")[KEYS + [c for c in ("holdout20", "cv2", "gdf", "self_influence") if c]],
                               on=KEYS, how="left")
    o0 = o0[~o0.dataset.str.startswith("fmnist")]
    parts0 = [o0.assign(coll="internal"), load("results_pmlb").assign(coll="internal"), load("results_external").assign(coll="external")]
    d0 = pd.concat(parts0, ignore_index=True)
    if seed == 0:
        d = d0
    else:
        s = pd.concat([load(f"results_seeds/orig_s{seed}").assign(coll="internal"), load(f"results_seeds/pmlb_s{seed}").assign(coll="internal"),
                       load(f"results_seeds/ext_s{seed}").assign(coll="external")], ignore_index=True)
        if s.empty:
            return pd.DataFrame()
        done = set(map(tuple, s[["dataset", "family"]].drop_duplicates().values))
        d = pd.concat([d0[d0.family.isin(DET)], s], ignore_index=True)
        d = d[d.family.isin(DET) | d.set_index(["dataset", "family"]).index.isin(done)]
    meta = pd.read_csv(f"{A}/meta_all.csv").set_index("dataset")
    d["n_train"] = d.dataset.map(meta.n)
    d = d[d.family.isin(STO + DET)]
    d["oob"] = d.get("oob_err")
    return d.reset_index(drop=True)


def regret(score, T):
    s = np.asarray(score, float)
    if not np.isfinite(s).any():
        return np.nan
    s = np.where(np.isnan(s), np.inf, s)
    return 100 * (T[np.isclose(s, s.min(), rtol=0, atol=1e-12)].mean() - T.min())   # ties averaged, as in the paper


def lodo_meta(d, setting):
    """Leave-one-dataset-out LightGBM on GEN ranks (internal), trained on all internal for external; returns score per row."""
    out = pd.Series(np.nan, index=d.index)
    pools = STO if setting == "within" else ["ALL"]
    for pool in pools:
        dd = d if pool == "ALL" else d[d.family == pool]
        key = ["dataset"] if pool == "ALL" else ["dataset", "family"]
        T = [(k, g) for k, g in dd.groupby(key) if len(g) >= 6 and g.test_err.std() > 0]
        X = {k: np.column_stack([np.nan_to_num(rk(g[f]), nan=0.5) if f in g else np.full(len(g), 0.5) for f in GEN]) for k, g in T}
        Y = {k: rk(g.test_err) for k, g in T}
        ds_of = {k: g.dataset.iloc[0] for k, g in T}; coll = {k: g.coll.iloc[0] for k, g in T}
        internal = [k for k, _ in T if coll[k] == "internal"]
        cache = {}
        for k, g in T:
            hold = ds_of[k] if coll[k] == "internal" else "__ext__"
            if hold not in cache:
                tr = [j for j in internal if ds_of[j] != hold]
                cache[hold] = lgb.LGBMRegressor(n_estimators=150, learning_rate=0.05, num_leaves=8 if pool == "ALL" else 4, min_child_samples=20,
                                                subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1, n_jobs=2,
                                                random_state=0).fit(np.vstack([X[j] for j in tr]), np.concatenate([Y[j] for j in tr]))
            out[g.index] = cache[hold].predict(X[k])
    return out


def task_table(d, v7=None, v8=None, target="test_err"):
    """Per-task rho / regret of every measure and strategy, within families (stochastic only) and across families."""
    d = d.copy()
    d["meta_w"] = lodo_meta(d, "within"); d["meta_x"] = lodo_meta(d, "cross")
    if v7 is not None and not v7.empty:
        d = d.merge(v7[KEYS + [c for c in ("recon_auc", "mem_mean", "proto_frac", "sub_out_err") if c in v7]], on=KEYS, how="left")
    if v8 is not None and not v8.empty:
        d = d.merge(v8[KEYS + [c for c in ("test_err_ho80", "test_err_cvfold", "test_err_cvens") if c in v8]], on=KEYS, how="left")
    measures = [c for c in ["cv_err", "holdout20", "cv2", "oob", "meta_w"] + GEN + COMPLEX + ["recon_auc", "mem_mean", "proto_frac"] if c in d]
    rows = []
    for setting in ("within", "cross"):
        key = ["dataset", "family"] if setting == "within" else ["dataset"]
        for k, g in d.groupby(key):
            if setting == "within" and g.family.iloc[0] not in STO:
                continue
            if len(g) < 6 or g[target].std() == 0 or g.cv_err.isna().any():
                continue
            T = g[target].values
            G = g.test_err - g.train_err; share = G.var() / (G.var() + g.train_err.var() + 1e-12)
            r = dict(setting=setting, dataset=g.dataset.iloc[0], family=g.family.iloc[0] if setting == "within" else "ALL",
                     coll=g.coll.iloc[0], n=g.n_train.iloc[0], share=share)
            ms = measures if setting == "within" else ["cv_err", "holdout20", "train_err", "train_nll", "meta_x", "flip_rate_s03", "neg_margin_mean"]
            for m in ms:
                if m in g and g[m].notna().mean() >= 0.9 and g[m].std() > 0:
                    r[f"rho:{m}"] = spearmanr(g[m], T, nan_policy="omit").correlation; r[f"reg:{m}"] = regret(g[m].values, T)
            if "mem_mean" in g and g.mem_mean.notna().all():   # lambda as chosen leave-one-dataset-out in v7 (within 0.25, across 0.5)
                lam = 0.25 if setting == "within" else 0.5
                sc = rk(g.train_err) + lam * rk(g.mem_mean)
                r["rho:train+mem"] = spearmanr(sc, T).correlation; r["reg:train+mem"] = regret(sc, T)
            if setting == "within" and "recon_auc" in g and g.recon_auc.notna().all():
                r["rho:train+recon"] = spearmanr(rk(g.train_err) + 0.25 * rk(g.recon_auc), T).correlation
            if "test_err_cvens" in g and g.test_err_cvens.notna().all() and target == "test_err":
                i = int(np.argmin(g.cv_err.values)); j = int(np.nanargmin(g.holdout20.values)) if g.holdout20.notna().all() else None
                r.update({"nr:cv_refit": 100 * (T[i] - T.min()), "nr:cv_ens": 100 * (g.test_err_cvens.values[i] - T.min()),
                          "nr:cv_fold": 100 * (g.test_err_cvfold.values[i] - T.min())})
                if j is not None:
                    r.update({"nr:ho_refit": 100 * (T[j] - T.min()), "nr:ho_norefit": 100 * (g.test_err_ho80.values[j] - T.min())})
            rows.append(r)
    return pd.DataFrame(rows)


def summarise_seed(R):
    """Headline quantities from one seed's task table."""
    H = {}
    for st in ("within", "cross"):
        for coll in ("internal", "external"):
            x = R[(R.setting == st) & (R.coll == coll)]
            for c in [c for c in R if c.startswith(("rho:", "reg:", "nr:"))]:
                if c in x and x[c].notna().sum() >= 5:
                    H[(st, coll, "all", c)] = x[c].mean()
            if st == "within":
                for fam in STO:
                    y = x[x.family == fam]
                    for c in [c for c in R if c.startswith(("rho:", "reg:"))]:
                        if c in y and y[c].notna().sum() >= 5:
                            H[(st, coll, fam, c)] = y[c].mean()
                # regime: share of gap-dominated tasks; complexity right-direction rates by regime
                H[(st, coll, "all", "gap_share>0.5")] = (x.share > 0.5).mean()
                cm = [f"rho:{m}" for m in COMPLEX if f"rho:{m}" in x]
                if cm:
                    v = x.melt(id_vars=["share"], value_vars=cm).dropna()
                    H[(st, coll, "all", "complexity_right|gap")] = (v[v.share > 0.5].value > 0).mean()
                    H[(st, coll, "all", "complexity_right|fit")] = (v[v.share <= 0.5].value > 0).mean()
    return H


# paired claims: (setting, coll, family, a, b, "a>b" for rho (higher better) or "a<b" for regret (lower better))
CLAIMS = [
    ("within", "all", "all", "rho:cv_err", "rho:meta_w", ">", "CV ranks better than the within-family meta-model"),
    ("within", "all", "all", "rho:cv_err", "rho:train_err", ">", "CV ranks better than training error"),
    ("within", "all", "all", "rho:holdout20", "rho:train_err", ">", "a 20% hold-out ranks better than training error"),
    ("within", "all", "all", "rho:meta_w", "rho:train_err", ">", "the meta-model ranks better than training error"),
    ("within", "all", "rf", "rho:train_err", "rho:cv_err", ">", "RF: training error ranks better than CV (Table 17)"),
    ("within", "all", "rf", "reg:cv_err", "reg:train_err", "<", "RF: CV has lower regret than training error"),
    ("within", "all", "rf", "rho:oob", "rho:cv_err", "~", "RF: OOB ties CV"),
    ("within", "all", "all", "rho:recon_auc", None, ">0", "reconstruction disagreement ranks in the right direction"),
    ("within", "all", "all", "rho:mem_mean", None, "<0", "memorisation ranks backwards on its own"),
    ("within", "all", "all", "rho:rand_label_fit", None, "<0", "random-label fit ranks backwards"),
    ("within", "all", "all", "rho:dof", None, "<0", "effective dof ranks backwards"),
    ("within", "all", "all", "rho:train+mem", "rho:train_err", ">", "training error + memorisation beats training error"),
    ("within", "all", "all", "rho:train+recon", "rho:train_err", ">", "training error + reconstruction beats training error"),
    ("cross", "all", "all", "rho:train+mem", "rho:train_err", ">", "across families training error + memorisation beats training error"),
    ("within", "all", "all", "nr:cv_ens", "nr:cv_refit", "<=", "no refit: fold ensemble at least as good as refit CV"),
    ("within", "all", "all", "nr:ho_refit", "nr:ho_norefit", "<", "no refit: the 80% hold-out model is worse than refitting"),
    ("cross", "all", "all", "rho:meta_x", "rho:train_err", ">", "across families the meta-model ranks better than training error"),
    ("cross", "all", "all", "reg:meta_x", "reg:train_err", "<", "across families the meta-model has lower regret than training error"),
    ("cross", "all", "all", "rho:cv_err", "rho:meta_x", ">", "across families CV ranks better than the meta-model"),
]


def test_claims(R, seed):
    out = []
    for st, coll, fam, a, b, rel, text in CLAIMS:
        for c in ("internal", "external"):
            x = R[(R.setting == st) & (R.coll == c)]
            if fam != "all":
                x = x[x.family == fam]
            if a not in x or (b is not None and b not in x):
                continue
            if b is None:
                v = x[a].dropna()
                if len(v) < 5:
                    continue
                p = wilcoxon(v).pvalue; m = v.mean()
                ok = (m > 0) if rel == ">0" else (m < 0)
                out.append(dict(seed=seed, claim=text, coll=c, a=a, b="0", mean_a=m, mean_b=0, diff=m, p=p, holds=bool(ok and p < 0.05), direction=bool(ok)))
                continue
            y = x[[a, b]].dropna()
            if len(y) < 5:
                continue
            dlt = y[a] - y[b]; p = wilcoxon(dlt).pvalue if dlt.abs().sum() > 0 else 1.0
            if rel == ">":
                direction = dlt.mean() > 0; holds = direction and p < 0.05
            elif rel in ("<", "<="):
                direction = dlt.mean() < 0 if rel == "<" else dlt.mean() <= 0.05; holds = (direction and p < 0.05) if rel == "<" else direction
            else:   # "~": no significant difference
                direction = True; holds = p >= 0.05
            out.append(dict(seed=seed, claim=text, coll=c, a=a, b=b, mean_a=y[a].mean(), mean_b=y[b].mean(), diff=dlt.mean(), p=p,
                            holds=bool(holds), direction=bool(direction)))
    return pd.DataFrame(out)


def main():
    seeds = [int(x) for x in os.environ["SEEDS"].split(",")] if os.environ.get("SEEDS") else [s for s in range(5) if s == 0 or os.path.isdir(f"results_seeds/orig_s{s}")]
    Rs, Hs, Cs = {}, {}, []
    v7_0 = pd.concat([load("results_v7")], ignore_index=True); v8_0 = load("results_v8")
    for s in seeds:
        d = base(s)
        if d.empty:
            continue
        v7 = v7_0 if s == 0 else pd.concat([v7_0[v7_0.family.isin(DET)], load(f"results_seeds/v7_s{s}")], ignore_index=True)
        v8 = v8_0 if s == 0 else pd.concat([v8_0[v8_0.family.isin(DET)], load(f"results_seeds/v8_s{s}")], ignore_index=True)
        v7 = v7 if (s == 0 or os.path.isdir(f"results_seeds/v7_s{s}")) and os.environ.get("V7", "1") == "1" else None
        v8 = v8 if (s == 0 or os.path.isdir(f"results_seeds/v8_s{s}")) and os.environ.get("V8", "1") == "1" else None
        R = task_table(d, v7, v8); R["seed"] = s; Rs[s] = R
        Hs[s] = summarise_seed(R); Cs.append(test_claims(R, s))
        print("seed", s, "tasks", len(R), flush=True)
    # restrict all seeds to the common tasks so that seed comparisons are paired
    common = set.intersection(*[set(map(tuple, R[["setting", "dataset", "family"]].values)) for R in Rs.values()])
    allR = pd.concat([R[[tuple(t) in common for t in R[["setting", "dataset", "family"]].values]] for R in Rs.values()], ignore_index=True)
    allR.to_csv(f"{A}/seeds_tasks.csv", index=False)
    Hs = {s: summarise_seed(allR[allR.seed == s]) for s in Rs}
    Cs = pd.concat([test_claims(allR[allR.seed == s], s) for s in Rs], ignore_index=True)
    # seed-averaged ground truth: each seed's measures scored against the configuration's mean test error over seeds
    D = {s: base(s) for s in Rs}
    te = pd.concat([D[s][KEYS + ["test_err"]].assign(seed=s) for s in Rs]).groupby(KEYS).test_err.mean().rename("test_err_avg")
    Ravg = []
    for s in Rs:
        dd = D[s].merge(te.reset_index(), on=KEYS, how="left")
        v7 = None
        Rt = task_table(dd, None, None, target="test_err_avg"); Rt["seed"] = s; Ravg.append(Rt)
    Ravg = pd.concat(Ravg, ignore_index=True)
    Ravg = Ravg[[tuple(t) in common for t in Ravg[["setting", "dataset", "family"]].values]]
    Ravg.to_csv(f"{A}/seeds_tasks_avgtarget.csv", index=False)
    Ca = pd.concat([test_claims(Ravg[Ravg.seed == s], s) for s in Rs], ignore_index=True)
    Ca.to_csv(f"{A}/seeds_claims_avgtarget.csv", index=False)
    print("claims against the seed-averaged test error:")
    print(Ca.pivot_table(index=["claim", "coll"], columns="seed", values="holds", aggfunc="first").to_string())
    ka = [c for c in Ravg if c.startswith(("rho:", "reg:"))]
    cmp_ = pd.DataFrame({"own_seed": allR.groupby(["setting", "coll"])[ka].mean().stack(), "avg_target": Ravg.groupby(["setting", "coll"])[ka].mean().stack()})
    cmp_.to_csv(f"{A}/seeds_target_compare.csv"); print(cmp_.round(3).to_string())
    # 5-seed average of each task metric (averaging the task-level rho / regret over seeds)
    mcols = [c for c in allR if c.startswith(("rho:", "reg:", "nr:"))] + ["share"]
    avg = allR.groupby(["setting", "dataset", "family", "coll"], as_index=False)[mcols + ["n"]].mean()
    Cs = pd.concat([Cs, test_claims(avg, "mean")], ignore_index=True)
    # seed-averaged ground truth: configuration quality = mean test error over the 5 seeds
    H = pd.DataFrame(Hs); H.index.names = ["setting", "coll", "family", "quantity"]
    H["mean"] = H[[s for s in Rs]].mean(1); H["sd"] = H[[s for s in Rs]].std(1); H["delta_mean_vs_s0"] = H["mean"] - H[0]
    H.to_csv(f"{A}/seeds_summary.csv"); Cs.to_csv(f"{A}/seeds_claims.csv", index=False)
    # noise ceiling: rank agreement of test error between seeds, per task
    nc = []
    for (ds, fam), g0 in D[0][D[0].family.isin(STO)].groupby(["dataset", "family"]):
        for s in Rs:
            if s == 0:
                continue
            g = D[s][(D[s].dataset == ds) & (D[s].family == fam)].set_index("config_id").test_err
            x = g0.set_index("config_id").test_err.reindex(g.index)
            if len(g) >= 6 and x.notna().all():
                nc.append(dict(dataset=ds, family=fam, seed=s, rho=spearmanr(x, g).correlation, sd_pts=100 * (x - g).abs().mean()))
    NC = pd.DataFrame(nc); NC.to_csv(f"{A}/seeds_noise.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
    if not NC.empty:
        print(NC.groupby("family")[["rho", "sd_pts"]].mean().round(3))
    piv = Cs.pivot_table(index=["claim", "coll"], columns="seed", values="holds", aggfunc="first")
    print(piv.to_string())
    print(Cs[Cs.seed.isin([0, "mean"])].round(3).to_string())
    big = H[(H.delta_mean_vs_s0.abs() > 0.05) & H.index.get_level_values("quantity").str.startswith("rho:")]
    print("rho quantities whose 5-seed mean differs from seed 0 by > 0.05:"); print(big.round(3).to_string())
    big = H[(H.delta_mean_vs_s0.abs() > 0.5) & H.index.get_level_values("quantity").str.startswith(("reg:", "nr:"))]
    print("regret quantities differing by > 0.5 pts:"); print(big.round(2).to_string())


if __name__ == "__main__":
    main()
