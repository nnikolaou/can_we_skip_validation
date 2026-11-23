"""Analyses for extensions 5 (regression) and 6 (extrapolation shift). Run: python -m gm.v3_analysis [reg|hardshift]"""
import glob, os, sys
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

from .analyze import task_scores, summarize, measure_cols, RESAMPLING
from . import decomposition as D

A = "analysis"
RES_REG = set(RESAMPLING) | {"holdout20", "cv2"}


def load(d):
    fs = [f for f in glob.glob(os.path.join(d, "*.csv")) if os.path.getsize(f) > 5]
    df = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    df["task"] = df.dataset + "/" + df.family
    return df


def reg():
    df = load("results_reg")
    meas = [m for m in measure_cols(df) if not m.startswith("t_") and m not in ("source",)]
    sc = task_scores(df, meas); s = summarize(sc); s.to_csv(f"{A}/reg_summary_by_family.csv", index=False)
    rows = []
    for f, g in s.groupby("family"):
        nr = g[~g.measure.isin(RES_REG)].sort_values("mean_rho", ascending=False).iloc[0]
        cv = g[g.measure == "cv_err"].iloc[0]; te = g[g.measure == "train_err"].iloc[0]
        ho = g[g.measure == "holdout20"].iloc[0]
        ex = {m: g[g.measure == m].mean_rho.iloc[0] for m in ("loo_err", "gcv", "aic", "neg_logml", "oob_err", "gdf", "aic_gdf") if (g.measure == m).any()}
        rows.append(dict(family=f, best_measure=nr.measure, best_rho=nr.mean_rho, best_regret=nr.mean_regret, cv_rho=cv.mean_rho,
                         cv_regret=cv.mean_regret, ho_rho=ho.mean_rho, train_rho=te.mean_rho, n=int(cv.n_tasks), **ex))
    best = pd.DataFrame(rows); best.to_csv(f"{A}/reg_best.csv", index=False)
    # pooled across families
    dx = df.assign(task=df.dataset + "/ALL", family="ALL")
    gen = ["train_err", "aic", "bic", "cp", "dof", "input_sens", "rand_label_fit", "cv_err", "holdout20", "cv2", "gdf", "aic_gdf", "param_count"]
    scx = task_scores(dx, [m for m in gen if m in dx]); summarize(scx).to_csv(f"{A}/reg_crossfamily.csv", index=False)
    # decomposition on regression
    D.COMPLEXITY = D.COMPLEXITY + ["n_leaves"]
    r = D.analyse(df, "reg"); summ, tab = D.summary(r)
    tab.to_csv(f"{A}/reg_decomposition_bins.csv", index=False); pd.Series(summ).to_csv(f"{A}/reg_decomposition_summary.csv")
    print(best.round(3).to_string()); print(pd.Series(summ).round(3)); print(tab.round(3))
    print(summarize(scx)[["measure", "mean_rho", "mean_regret"]].round(3).to_string())


def hardshift():
    df = load("results_hardshift")
    meas = [m for m in measure_cols(df) if not m.startswith("t_") and m not in ("test_err_shift",)]
    a = task_scores(df, meas)
    b = task_scores(df.assign(test_err=df.test_err_shift, gen_gap=df.test_err_shift - df.train_err), meas)
    out = a.groupby("measure").agg(rho_iid=("rho", "mean"), regret_iid=("regret", "mean")).join(
        b.groupby("measure").agg(rho_shift=("rho", "mean"), regret_shift=("regret", "mean"), n=("rho", "size")))
    out["delta"] = out.rho_shift - out.rho_iid
    out = out[out.n >= 20].sort_values("rho_shift", ascending=False).reset_index()
    out.to_csv(f"{A}/hardshift.csv", index=False)
    sev = df.groupby("task").apply(lambda g: pd.Series(dict(
        agreement=spearmanr(g.test_err, g.test_err_shift).correlation,
        err_iid=g.test_err.min(), err_shift=g.test_err_shift.min(),
        cv_pick_regret_shift=100 * (g.test_err_shift.values[np.argmin(g.cv_err.values)] - g.test_err_shift.min()),
        oracle_iid_pick_regret_shift=100 * (g.test_err_shift.values[np.argmin(g.test_err.values)] - g.test_err_shift.min()))))
    sev.reset_index().to_csv(f"{A}/hardshift_severity.csv", index=False)
    piv = b.pivot_table(index="task", columns="measure", values="rho")
    p = {m: wilcoxon((piv[m] - piv["cv_err"]).dropna()).pvalue for m in ("train_err", "neg_margin_mean", "aic", "flip_rate_s03", "rand_label_fit")
         if m in piv and (piv[m] - piv["cv_err"]).dropna().abs().sum() > 0}
    print(out.head(30).round(3).to_string()); print(sev.describe().round(3)); print("p vs CV (shift):", {k: round(v, 4) for k, v in p.items()})
    pd.Series(p).to_csv(f"{A}/hardshift_pvalues.csv")


if __name__ == "__main__":
    for s in (sys.argv[1:] or ["reg", "hardshift"]):
        globals()[s]()
