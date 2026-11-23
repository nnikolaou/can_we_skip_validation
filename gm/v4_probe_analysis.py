"""v4 (2): does the gap between classical criteria in regression and in classification close when classification
models are judged by a ranking loss (AUROC) or by probability estimation (log-loss, Brier) instead of 0-1 error?

Joins results_probe/ (test and 5-fold-CV AUROC / Brier / NLL for the replayed configurations) with every measure
of the main runs (results/, results_pmlb/). For each target loss L and each measure M we compute the within-task
Spearman rho(M, L) and the regret in L; CV is always evaluated with the matching loss (cv_err, cv_nll, cv_brier,
cv_auc). Regression (squared error) results come from analysis/reg_summary_by_family.csv.
"""
import glob, os
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

from .analyze import task_scores, summarize, measure_cols, RESAMPLING
from .v2_analysis import RESAMPLING_V2

A = "analysis"
TARGETS = {"0-1 error": ("test_err", "cv_err"), "log-loss": ("test_nll", "cv_nll"),
           "Brier": ("test_brier", "cv_brier"), "AUROC": ("test_auc_neg", "cv_auc_neg")}
CLASSICAL = ["aic", "aicc", "bic", "tic", "neg_logml", "neg_laplace_logml", "aic_gdf"]
FIT = ["train_err", "train_nll", "train_brier", "train_auc_neg"]
FAM_MAP = {"logreg": "ridge", "knn": "knn", "krr": "krr", "tree": "tree", "rf": "rf", "gbm": "gbm", "mlp": "mlp"}


def load(d):
    fs = [f for f in glob.glob(os.path.join(d, "*.csv")) if os.path.getsize(f) > 5]
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)


def data():
    pr = load("results_probe")
    pr["test_auc_neg"] = -pr.test_auc; pr["cv_auc_neg"] = -pr.cv_auc
    pr = pr.rename(columns={"cv_err": "cv_err_probe"})
    orig = load("results").merge(load("results_addon")[["dataset", "family", "config_id", "aic_gdf", "bic_gdf"]],
                                 on=["dataset", "family", "config_id"], how="left")
    main = pd.concat([orig, load("results_pmlb")], ignore_index=True)
    drop = [c for c in main.columns if c in pr.columns and c not in ("dataset", "family", "config_id")]
    df = pr.merge(main.drop(columns=drop), on=["dataset", "family", "config_id"], how="inner")
    df["cv_err"] = df.cv_err_probe            # same folds as the other CV losses (identical to the main runs)
    df["task"] = df.dataset + "/" + df.family
    return df


def scores(df, measures, target, pool="task"):
    d = df.assign(test_err=df[target], gen_gap=df[target] - df.train_err)
    return task_scores(d, measures, group=pool)


def main():
    df = data()
    base = [m for m in measure_cols(df) if not m.startswith("t_") and m not in
            ("seed", "test_err_shift", "test_auc", "cv_auc", "test_err", "test_nll", "test_brier", "test_auc_neg",
             "cv_err_probe", "gen_gap", "fit_seconds")]
    nonres = [m for m in base if m not in RESAMPLING_V2 and not m.startswith("cv_")]
    rows, allsc = [], []
    for tname, (tcol, cvcol) in TARGETS.items():
        sub = df[df[tcol].notna()]
        sc = scores(sub, base, tcol); sc["target"] = tname; allsc.append(sc)
        s = summarize(sc)
        for fam, g in s.groupby("family"):
            gi = g.set_index("measure")
            nr = g[g.measure.isin(nonres)].sort_values("mean_rho", ascending=False)
            r = dict(target=tname, family=fam, n_tasks=int(gi.loc[cvcol, "n_tasks"]) if cvcol in gi.index else 0,
                     cv_matched=gi.mean_rho.get(cvcol, np.nan), cv_err=gi.mean_rho.get("cv_err", np.nan),
                     best_nonres=nr.measure.iloc[0] if len(nr) else None, best_nonres_rho=nr.mean_rho.iloc[0] if len(nr) else np.nan)
            for m in CLASSICAL + FIT + ["dof", "neg_margin_mean", "flip_rate_s03", "rand_label_fit", "loo_err", "oob_err"]:
                r[m] = gi.mean_rho.get(m, np.nan)
            cl = [m for m in CLASSICAL if np.isfinite(r.get(m, np.nan))]
            r["best_classical"] = max(cl, key=lambda m: r[m]) if cl else None
            r["best_classical_rho"] = max([r[m] for m in cl]) if cl else np.nan
            rows.append(r)
        # cross-family pool
        dx = sub.assign(task=sub.dataset + "/ALL", family="ALL")
        gen = [m for m in ["train_err", "train_nll", "train_brier", "train_auc_neg", "aic", "aicc", "bic", "dof", "neg_margin_mean",
                           "flip_rate_s03", "rand_label_fit", "cv_err", cvcol] if m in dx]
        scx = scores(dx, list(dict.fromkeys(gen)), tcol, pool="task"); scx["target"] = tname; allsc.append(scx)
        sx = summarize(scx).set_index("measure")
        r = dict(target=tname, family="ALL", cv_matched=sx.mean_rho.get(cvcol, np.nan), cv_err=sx.mean_rho.get("cv_err", np.nan),
                 n_tasks=int(sx.n_tasks.max()))
        for m in gen:
            r[m] = sx.mean_rho.get(m, np.nan)
        rows.append(r)
    out = pd.DataFrame(rows); out.to_csv(f"{A}/probe_summary.csv", index=False)
    sc = pd.concat(allsc); sc.to_csv(f"{A}/probe_task_scores.csv", index=False)

    # agreement between target losses (how differently do they rank the same candidates?)
    agr = []
    for t, g in df.groupby("task"):
        if len(g) < 6:
            continue
        for a in ("test_nll", "test_brier", "test_auc_neg"):
            if g[a].notna().sum() >= 6 and g[a].std() > 0 and g.test_err.std() > 0:
                agr.append(dict(task=t, family=g.family.iloc[0], target=a, rho_with_err=spearmanr(g.test_err, g[a], nan_policy="omit").correlation))
    agr = pd.DataFrame(agr); agr.to_csv(f"{A}/probe_target_agreement.csv", index=False)

    # paired tests: AIC (and best classical) vs matched CV, per target, on identical tasks
    tests = []
    for tname, (tcol, cvcol) in TARGETS.items():
        x = sc[(sc.target == tname) & (sc.family != "ALL")].pivot_table(index="task", columns="measure", values="rho")
        for m in ["aic", "aicc", "bic", "neg_logml", "neg_laplace_logml", "train_nll", "train_err"]:
            if m in x and cvcol in x:
                dd = (x[m] - x[cvcol]).dropna()
                if len(dd) > 5:
                    tests.append(dict(target=tname, measure=m, n=len(dd), mean_rho=x[m][dd.index].mean(), cv=x[cvcol][dd.index].mean(),
                                      gap=-dd.mean(), p=wilcoxon(dd).pvalue))
    # the same AIC tasks under 0-1 error vs log-loss: does the gap shrink?
    a = sc[(sc.measure == "aic") & (sc.family != "ALL")].pivot_table(index="task", columns="target", values="rho")
    c = {t: sc[(sc.measure == TARGETS[t][1]) & (sc.target == t) & (sc.family != "ALL")].set_index("task").rho for t in TARGETS}
    gaps = pd.DataFrame({t: c[t] - a[t] for t in TARGETS if t in a}).dropna()
    if len(gaps):
        for t in TARGETS:
            if t != "0-1 error":
                tests.append(dict(target=f"gap(0-1) - gap({t})", measure="aic", n=len(gaps), mean_rho=np.nan, cv=np.nan,
                                  gap=(gaps["0-1 error"] - gaps[t]).mean(), p=wilcoxon(gaps["0-1 error"] - gaps[t]).pvalue))
    pd.DataFrame(tests).to_csv(f"{A}/probe_tests.csv", index=False)

    # side-by-side with regression (squared error)
    reg = pd.read_csv(f"{A}/reg_summary_by_family.csv")
    comp = []
    for fam_c, fam_r in FAM_MAP.items():
        rr = reg[reg.family == fam_r].set_index("measure").mean_rho
        cl_r = {m: rr.get(m, np.nan) for m in ("aic", "aicc", "bic", "neg_logml", "aic_gdf")}
        comp.append(dict(family=fam_c, target="squared error (regression)", cv=rr.get("cv_err"), aic=cl_r["aic"], aicc=cl_r["aicc"], aic_gdf=cl_r["aic_gdf"],
                         bic=cl_r["bic"], evidence=cl_r["neg_logml"], train=rr.get("train_err"),
                         best_classical=np.nanmax(list(cl_r.values())) if np.isfinite(list(cl_r.values())).any() else np.nan))
        for tname, (tcol, cvcol) in TARGETS.items():
            o = out[(out.family == fam_c) & (out.target == tname)]
            if not len(o):
                continue
            o = o.iloc[0]
            ev = np.nanmax([o.get("neg_logml", np.nan), o.get("neg_laplace_logml", np.nan)])
            comp.append(dict(family=fam_c, target=tname, cv=o.cv_matched, aic=o.aic, aicc=o.aicc, bic=o.bic, evidence=ev, aic_gdf=o.get("aic_gdf", np.nan),
                             train=o.train_nll if tname in ("log-loss",) else o.train_err, best_classical=o.best_classical_rho))
    comp = pd.DataFrame(comp); comp["gap_cv_minus_best_classical"] = comp.cv - comp.best_classical
    comp.to_csv(f"{A}/probe_vs_regression.csv", index=False)
    print(comp.round(2).to_string())
    print(pd.DataFrame(tests).round(3).to_string())
    print(agr.groupby(["target"]).rho_with_err.describe().round(2))
    print(out[out.family == "ALL"].round(2).T.to_string())


if __name__ == "__main__":
    main()


def regime():
    """Decomposition T = E + G per target loss (E = the same loss on the training set): share of tasks where the gap
    dominates, and how often pure complexity measures rank correctly in each regime."""
    d = data(); rows = []
    for t, g in d[d.test_nll.notna()].groupby("task"):
        if len(g) < 6:
            continue
        for tgt, E, T in (("0-1 error", g.train_err, g.test_err), ("log-loss", g.train_nll, g.test_nll),
                          ("Brier", g.train_brier, g.test_brier)):
            G = T - E; sE, sG = E.std(), G.std()
            if sE + sG == 0:
                continue
            sh = sG ** 2 / (sG ** 2 + sE ** 2)
            for m in ["dof", "rand_label_fit", "param_count", "n_leaves"]:
                if m in g and g[m].notna().sum() > 5 and g[m].std() > 0:
                    rows.append(dict(task=t, family=g.family.iloc[0], target=tgt, share=sh, measure=m,
                                     rho=spearmanr(g[m], T, nan_policy="omit").correlation))
    r = pd.DataFrame(rows); r.to_csv(f"{A}/probe_decomposition.csv", index=False)
    r["gap_dominates"] = r.share > 0.5
    s1 = r.drop_duplicates(["task", "target"]).groupby("target").gap_dominates.mean().rename("frac_tasks_gap_dominates")
    s2 = r.groupby("target").rho.apply(lambda x: (x > 0).mean()).rename("complexity_right_all")
    s3 = r[r.gap_dominates].groupby("target").rho.apply(lambda x: (x > 0).mean()).rename("complexity_right_gapdom")
    s4 = r[~r.gap_dominates].groupby("target").rho.apply(lambda x: (x > 0).mean()).rename("complexity_right_other")
    s = pd.concat([s1, s2, s3, s4], axis=1); s.to_csv(f"{A}/probe_decomposition_summary.csv"); print(s.round(2))
    return s


if __name__ == "__main__":
    regime()
