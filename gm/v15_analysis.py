"""v15 analysis: measures from the earlier comprehensive studies (bootstrap .632/.632+, f-CMI, WAIC / PSIS-LOO,
mixup and augmentation consistency, hidden-layer margin distributions, latent-graph label variation, perturbation-
response scores, zero-cost NAS proxies, NTK condition number).

Outputs (analysis/):
  v15_single.csv   mean rho / regret per family (within), pooled over families, and across families, per collection
  v15_vscv.csv     task-level comparison of every new measure with 5-fold CV and with the 20% hold-out (Wilcoxon)
  v15_costs.csv    compute cost relative to the family's CV (median over candidates, and pooled ratio of sums)
  v15_regime.csv   complexity-type new measures by gap-variance share (decomposition check)
  v15_combos.csv   rank(training error) + lambda * rank(M), lambda chosen leave-one-dataset-out
  v15_meta.csv     LightGBM meta-models with and without the new training-data-only measures
"""
import glob, os
import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.stats import spearmanr, wilcoxon

from .analyze import task_scores, summarize, GENERIC, RESAMPLING, MIN_MODELS, regret
from .v7_analysis import load, rk, _partial

A = "analysis"
RES_NEW = ["boot632", "boot632p", "boot_loo_err", "fcmi_heldout_err"]
GEN_NEW = ["fcmi", "fcmi_bound", "fcmi_bound_err", "mix_err", "aug_err", "aug_flip"]
PROB_NEW = ["waic", "psis_loo"]
NN_NEW = ["neg_hmargin_q50", "neg_hmargin_q25", "lgg_var", "lgg_var_mean", "neg_gi", "neg_pal", "neg_gradnorm", "neg_snip",
          "neg_grasp", "neg_log_synflow", "neg_naswot", "log_ntk_cond"]
NEW = RES_NEW + GEN_NEW + PROB_NEW + NN_NEW
COMPLEXITY_NEW = ["fcmi", "fcmi_bound", "aug_flip", "neg_gi", "neg_pal", "neg_gradnorm", "neg_snip", "neg_grasp", "neg_log_synflow",
                  "neg_naswot", "log_ntk_cond"]
GEN = [m for m in GENERIC if m not in RESAMPLING]
TCOST = {"boot632": ["boot632", "boot632p", "boot_loo_err"], "fcmi": ["fcmi", "fcmi_bound", "fcmi_bound_err", "fcmi_heldout_err"],
         "mixaug": ["mix_err", "aug_err", "aug_flip"], "waic": ["waic", "psis_loo"], "nn_hmargin": ["neg_hmargin_q50", "neg_hmargin_q25"],
         "nn_lgg": ["lgg_var", "lgg_var_mean"], "nn_prc": ["neg_gi", "neg_pal"],
         "nn_nas": ["neg_gradnorm", "neg_snip", "neg_grasp", "neg_log_synflow", "neg_naswot"], "nn_ntk": ["log_ntk_cond"]}


def data():
    v = pd.concat([load("results_v15").assign(src="main"), load("results_v15_cnn").assign(src="cnn")], ignore_index=True)
    keep = ["dataset", "family", "config_id", "src"] + [c for c in v.columns if c in NEW or c.startswith("t_") and c != "t_train"]
    o = load("results").merge(load("results_addon")[["dataset", "family", "config_id", "holdout20"]], on=["dataset", "family", "config_id"], how="left")
    base = pd.concat([o.assign(coll="internal"), load("results_pmlb").assign(coll="internal"), load("results_external").assign(coll="external"),
                      load("results_cnn").assign(coll="cnn_tasks")], ignore_index=True)
    base["src"] = np.where(base.coll == "cnn_tasks", "cnn", "main")
    tcols = [c for c in keep if c.startswith("t_")]
    v = v[keep].rename(columns={c: c + "_v15" for c in tcols})
    df = base.merge(v, on=["dataset", "family", "config_id", "src"], how="inner")
    df["task"] = df.dataset + "/" + df.family
    return df


def single(df):
    rows = []
    for coll in ("internal", "external", "cnn_tasks"):
        d = df[df.coll == coll]
        if not len(d):
            continue
        meas = [m for m in NEW + GEN + ["cv_err", "holdout20", "loo_err", "oob_err"] if m in d and d[m].notna().any()]
        s = summarize(task_scores(d, meas)); s["coll"] = coll; s["setting"] = "within"; rows.append(s)
        pooled = s.groupby("measure").apply(lambda g: pd.Series(dict(mean_rho=np.average(g.mean_rho, weights=g.n_tasks),
                                            mean_regret=np.average(g.mean_regret, weights=g.n_tasks), n_tasks=g.n_tasks.sum()))).reset_index()
        pooled["family"] = "ALL(within)"; pooled["coll"] = coll; pooled["setting"] = "within-pooled"; rows.append(pooled)
        if coll != "cnn_tasks":
            dx = d.assign(task=d.dataset + "/ALL", family="ALL")
            mx = [m for m in meas if dx[m].notna().mean() > 0.95]
            sx = summarize(task_scores(dx, mx)); sx["coll"] = coll; sx["setting"] = "cross"; rows.append(sx)
    out = pd.concat(rows, ignore_index=True); out.to_csv(f"{A}/v15_single.csv", index=False)
    return out


def vs_cv(df):
    """Task-level: each new measure against 5-fold CV and the 20% hold-out (rank correlation and regret)."""
    rows = []
    for coll in ("internal", "external", "cnn_tasks"):
        for setting in ("within", "cross"):
            d = df[df.coll == coll]
            if setting == "cross":
                if coll == "cnn_tasks":
                    continue
                d = d.assign(task=d.dataset + "/ALL", family="ALL")
            meas = [m for m in NEW + ["train_err"] if m in d and d[m].notna().any()]
            if not len(d):
                continue
            ts = task_scores(d, meas + ["cv_err", "holdout20"])
            if not len(ts):
                continue
            piv_r = ts.pivot_table(index=["task", "family"], columns="measure", values="rho")
            piv_g = ts.pivot_table(index=["task", "family"], columns="measure", values="regret")
            for m in meas:
                for ref in ("cv_err", "holdout20"):
                    if m not in piv_r or ref not in piv_r:
                        continue
                    j = piv_r[[m, ref]].dropna(); k = piv_g[[m, ref]].dropna()
                    if len(j) < 5:
                        continue
                    for fam, jj in [("ALL", j)] + ([(f, j.xs(f, level="family", drop_level=False)) for f in j.index.get_level_values("family").unique()]
                                                   if setting == "within" else []):
                        kk = k.loc[k.index.intersection(jj.index)]
                        if len(jj) < 5:
                            continue
                        dr, dg = jj[m] - jj[ref], kk[m] - kk[ref]
                        rows.append(dict(coll=coll, setting=setting, family=fam, measure=m, ref=ref, n=len(jj), rho=jj[m].mean(), rho_ref=jj[ref].mean(),
                                         regret=100 * kk[m].mean(), regret_ref=100 * kk[ref].mean(), win=(dr > 0).mean(),
                                         p_rho=wilcoxon(dr).pvalue if dr.abs().sum() > 0 else np.nan,
                                         p_regret=wilcoxon(dg).pvalue if dg.abs().sum() > 0 else np.nan))
    out = pd.DataFrame(rows); out.to_csv(f"{A}/v15_vscv.csv", index=False)
    return out


def costs(df):
    """Cost of every new measure relative to the family's CV on the same candidate (t_cv_err of the main run:
    5-fold CV, 3-fold for networks). Median of per-candidate ratios, and ratio of sums, per family."""
    rows = []
    d = df[df.t_cv_err.notna() & (df.t_cv_err > 0)]
    for k, ms in TCOST.items():
        c = f"t_{k}_v15"
        if c not in d:
            continue
        x = d[d[c].notna()]
        for fam, g in list(x.groupby("family")) + [("ALL", x)]:
            if not len(g):
                continue
            r = g[c] / g.t_cv_err
            rows.append(dict(cost_of=k, measures=",".join(ms), family=fam, n=len(g), median_ratio=float(r.median()),
                             q25=float(r.quantile(0.25)), q75=float(r.quantile(0.75)), sum_ratio=float(g[c].sum() / g.t_cv_err.sum()),
                             median_seconds=float(g[c].median())))
    out = pd.DataFrame(rows); out.to_csv(f"{A}/v15_costs.csv", index=False)
    return out


def regime(df):
    rows = []
    for t, g in df[df.coll != "cnn_tasks"].groupby("task"):
        if len(g) < MIN_MODELS or g.test_err.std() == 0:
            continue
        G = g.test_err - g.train_err; sh = G.var() / (G.var() + g.train_err.var() + 1e-12)
        for m in COMPLEXITY_NEW + ["dof", "rand_label_fit"]:
            if m in g and g[m].notna().sum() >= MIN_MODELS and g[m].std() > 0:
                rows.append(dict(task=t, measure=m, share=sh, rho=spearmanr(g[m], g.test_err, nan_policy="omit").correlation,
                                 rho_gap=spearmanr(g[m], G, nan_policy="omit").correlation))
    r = pd.DataFrame(rows); r["gap_dominates"] = r.share > 0.5
    s = r.groupby(["measure", "gap_dominates"]).agg(rho=("rho", "mean"), right=("rho", lambda x: (x > 0).mean()),
                                                    rho_gap=("rho_gap", "mean"), n=("rho", "size")).reset_index()
    s.to_csv(f"{A}/v15_regime.csv", index=False)
    return s


def combos(df, grid=(-2, -1, -0.5, -0.25, 0, 0.25, 0.5, 1, 2)):
    rows = []
    for setting in ("within", "cross"):
        d = df if setting == "within" else df[df.coll != "cnn_tasks"].assign(task=df.dataset + "/ALL", family="ALL")
        tasks = [(t, g) for t, g in d.groupby("task") if len(g) >= MIN_MODELS and g.test_err.std() > 0]
        for m in [x for x in GEN_NEW + PROB_NEW + NN_NEW if x in d]:
            per = []
            for t, g in tasks:
                if g[m].notna().mean() < 0.9:
                    continue
                rt, rm = rk(g.train_err), np.nan_to_num(rk(g[m]), nan=0.5); T = g.test_err.values
                res = {lam: ((spearmanr(rt + lam * rm, T).correlation if np.std(rt + lam * rm) > 0 else 0.0), regret(rt + lam * rm, T)) for lam in grid}
                per.append(dict(dataset=g.dataset.iloc[0], coll=g.coll.iloc[0], family=g.family.iloc[0], res=res,
                                part=_partial(g[m].values, T, g.train_err.values)))
            if len(per) < 10:
                continue
            P = pd.DataFrame(per); internal = P[P.coll == "internal"]
            ch = []
            for _, r in P.iterrows():
                tr = internal[internal.dataset != r.dataset]
                lam = max(grid, key=lambda l: np.mean([x[l][0] for x in tr.res])) if len(tr) else 0
                ch.append(dict(coll=r.coll, lam=lam, rho=r.res[lam][0], regret=100 * r.res[lam][1], rho_train=r.res[0][0],
                               regret_train=100 * r.res[0][1], partial=r.part))
            C = pd.DataFrame(ch)
            for coll, g in C.groupby("coll"):
                pv = wilcoxon(g.rho - g.rho_train).pvalue if (g.rho - g.rho_train).abs().sum() > 0 else np.nan
                pg = wilcoxon(g.regret - g.regret_train).pvalue if (g.regret - g.regret_train).abs().sum() > 0 else np.nan
                rows.append(dict(setting=setting, coll=coll, measure=m, n=len(g), lam_mode=g.lam.mode().iat[0], rho_combo=g.rho.mean(),
                                 rho_train=g.rho_train.mean(), gain=(g.rho - g.rho_train).mean(), p=pv, regret_combo=g.regret.mean(),
                                 regret_train=g.regret_train.mean(), p_regret=pg, partial_given_train=np.nanmean(g.partial)))
    out = pd.DataFrame(rows); out.to_csv(f"{A}/v15_combos.csv", index=False)
    return out


def meta(df):
    out = []
    for setting in ("cross", "within"):
        d = df[df.coll.isin(["internal", "external"])]
        d = d.assign(task=d.dataset + "/ALL", family="ALL") if setting == "cross" else d
        base = [m for m in GEN if m in d]
        newf = [m for m in GEN_NEW if m in d and d[m].notna().mean() > 0.9 and m != "fcmi_bound_err"]
        tasks = [(t, g) for t, g in d.groupby("task") if len(g) >= MIN_MODELS and g.test_err.std() > 0]

        def X_(g, fs):
            return np.column_stack([np.nan_to_num(rk(g[f]), nan=0.5) if f in g else np.full(len(g), 0.5) for f in fs])
        for lab, fs in (("generic", base), ("generic + new", base + newf), ("training error + new", ["train_err"] + newf),
                        ("generic + .632+ bootstrap", base + ["boot632p"])):
            if any(f not in d for f in fs):
                continue
            res = []
            dsets = sorted({g.dataset.iloc[0] for _, g in tasks if g.coll.iloc[0] == "internal"})

            def fit(tr):
                X = np.vstack([X_(g, fs) for _, g in tr]); y = np.concatenate([rk(g.test_err) for _, g in tr])
                return lgb.LGBMRegressor(n_estimators=150, learning_rate=0.05, num_leaves=8 if setting == "cross" else 4, min_child_samples=20,
                                         subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1, n_jobs=1, random_state=0).fit(X, y)
            for ds in dsets:
                tr = [(t, g) for t, g in tasks if g.coll.iloc[0] == "internal" and g.dataset.iloc[0] != ds]
                te = [(t, g) for t, g in tasks if g.coll.iloc[0] == "internal" and g.dataset.iloc[0] == ds]
                mdl = fit(tr)
                for t, g in te:
                    p = mdl.predict(X_(g, fs)); res.append(dict(coll="internal", rho=spearmanr(p, g.test_err).correlation, regret=100 * regret(p, g.test_err.values)))
            mdl = fit([(t, g) for t, g in tasks if g.coll.iloc[0] == "internal"])
            for t, g in tasks:
                if g.coll.iloc[0] == "external":
                    p = mdl.predict(X_(g, fs)); res.append(dict(coll="external", rho=spearmanr(p, g.test_err).correlation, regret=100 * regret(p, g.test_err.values)))
            R = pd.DataFrame(res)
            for coll, g in R.groupby("coll"):
                out.append(dict(setting=setting, features=lab, coll=coll, rho=g.rho.mean(), regret=g.regret.mean(), n=len(g)))
    out = pd.DataFrame(out); out.to_csv(f"{A}/v15_meta.csv", index=False)
    return out


def main():
    df = data()
    print(len(df), "candidates with v15 measures")
    pd.set_option("display.width", 250)
    s = single(df)
    print(s[s.setting.isin(["within-pooled", "cross"])].pivot_table(index="measure", columns=["setting", "coll"], values="mean_rho").round(2).to_string())
    v = vs_cv(df); print(v[(v.family == "ALL")].round(3).to_string())
    print(costs(df).round(2).to_string())
    print(regime(df).round(3).to_string())
    print(combos(df).round(3).to_string())
    print(meta(df).round(3).to_string())


if __name__ == "__main__":
    main()
