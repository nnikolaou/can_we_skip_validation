"""Full-measure-set analysis of the Tier 1 collections (CNN tasks, fixed-loss MLP/CNN, label noise, poisoning), after
every measure round was run on them (runtier1.sh). Five seeds: stochastic families (rf, gbm, mlp, cnn) from each seed,
deterministic families reused from seed 0. Within-family tasks; per task Spearman rho with (clean) test error and regret;
seed means per task; summary means; paired Wilcoxon vs 5-fold CV over tasks, Holm-adjusted over all measures of a table.

Outputs (analysis_5seed/): tier1_long.csv (task x measure, seed means), tier1_summary.csv, tier1_vs_cv.csv
Groups: cnn_tasks; fixedloss_mlp (+ the same 8 datasets' MLPs trained for fixed epochs: fixedepochs_mlp);
fixedloss_cnn (+ fixedepochs_cnn: same datasets, CNN collection); label_noise by level; poison by attack.
"""
from gm._root import ROOT as _ROOT, TMP as _TMP
import numpy as np, pandas as pd
from scipy.stats import spearmanr, wilcoxon
from .coverage import load, measures, FAMN, META

R = _ROOT
STO = {"rf", "gbm", "mlp", "cnn", "mlp_fixedloss", "cnn_fixedloss"}
T1 = ["cnn_tasks", "fixedloss_mlp", "fixedloss_cnn", "label_noise", "poison"]
DROP = {"consensus_v2", "test_err", "train_err_x", "gen_gap", "clean_val_err_x"}


def regret(s, T):
    s = np.where(np.isnan(s), np.inf, np.asarray(s, float))
    if not np.isfinite(s).any():
        return np.nan
    sel = np.isclose(s, s.min(), rtol=0, atol=1e-12)
    return 100 * (T[sel].mean() - T.min())


def holm(p):
    p = np.asarray(p, float); o = np.argsort(np.where(np.isnan(p), 2, p)); m = np.isfinite(p).sum()
    adj = np.full(len(p), np.nan); run = 0.0
    for r, i in enumerate(o):
        if not np.isfinite(p[i]):
            continue
        run = max(run, min(1.0, (m - r) * p[i])); adj[i] = run
    return adj


def frames():
    import os
    NS = int(os.environ.get("T1_SEEDS", "5"))
    F = {S: load(S) for S in range(NS)}
    out = {}
    for S in range(NS):
        fr = {}
        for c in T1 + ["internal"]:
            f0 = F[0][c]
            if S == 0:
                fr[c] = f0
            else:
                fs = F[S][c]
                det = f0[~f0.family.isin(STO)]
                sto = fs[fs.family.isin(STO)] if len(fs) else fs
                fr[c] = pd.concat([det, sto], ignore_index=True)
        out[S] = fr
    return out, measures(F[0])


def task_scores(df, M, group_of):
    rows = []
    for (ds, fam), g in df.groupby(["dataset", "family"]):
        T = g.test_err.values.astype(float)
        if len(g) < 4 or np.nanstd(T) < 1e-9:
            continue
        grp = group_of(ds, fam)
        for m in M:
            if m not in g:
                continue
            x = pd.to_numeric(g[m], errors="coerce").values
            if np.isnan(x).mean() > 0.1 or np.nanstd(x) == 0:
                continue
            x = np.where(np.isnan(x), np.nanmedian(x), x)
            rows.append(dict(group=grp, dataset=ds, family=FAMN.get(fam, fam), task=f"{ds}/{fam}", measure=m,
                             rho=spearmanr(x, T).correlation, regret=regret(x, T)))
    return rows


def main():
    FR, M = frames()
    M = [m for m in M if m not in DROP] + ["clean_val_err"]
    fl_ds = None
    allrows = []
    for S, fr in FR.items():
        rows = []
        rows += task_scores(fr["cnn_tasks"], M, lambda d, f: "cnn_tasks")
        rows += task_scores(fr["fixedloss_mlp"], M, lambda d, f: "fixedloss_mlp")
        fl_ds = set(fr["fixedloss_mlp"].dataset)
        fe = fr["internal"]; fe = fe[(fe.family == "mlp") & fe.dataset.isin(fl_ds)]
        rows += task_scores(fe, M, lambda d, f: "fixedepochs_mlp")
        rows += task_scores(fr["fixedloss_cnn"], M, lambda d, f: "fixedloss_cnn")
        flc = set(fr["fixedloss_cnn"].dataset)
        rows += task_scores(fr["cnn_tasks"][fr["cnn_tasks"].dataset.isin(flc)], M, lambda d, f: "fixedepochs_cnn")
        rows += task_scores(fr["label_noise"], M, lambda d, f: "noise" + d.split("trnoise")[-1])
        rows += task_scores(fr["poison"], M, lambda d, f: "poison_" + d.split("__")[-1])
        for r in rows:
            r["seed"] = S
        allrows += rows
    L = pd.DataFrame(allrows)
    P = L.groupby(["group", "dataset", "family", "task", "measure"]).agg(rho=("rho", "mean"), regret=("regret", "mean"), ns=("seed", "nunique")).reset_index()
    P.to_csv(f"{R}/analysis_5seed/tier1_long.csv", index=False)
    S_ = P.groupby(["group", "measure"]).agg(rho=("rho", "mean"), regret=("regret", "mean"), n=("rho", "size")).reset_index()
    S_.to_csv(f"{R}/analysis_5seed/tier1_summary.csv", index=False)
    tests = []
    for g, h in P.groupby("group"):
        W = h.pivot_table(index="task", columns="measure", values="rho"); G = h.pivot_table(index="task", columns="measure", values="regret")
        if "cv_err" not in W:
            continue
        rr = []
        for m in W.columns:
            if m == "cv_err":
                continue
            j = W[[m, "cv_err"]].dropna(); k = G[[m, "cv_err"]].dropna()
            if len(j) < 5:
                continue
            d = j[m] - j.cv_err; e = k[m] - k.cv_err
            rr.append(dict(group=g, measure=m, n=len(j), rho=j[m].mean(), rho_cv=j.cv_err.mean(), regret=k[m].mean(), regret_cv=k.cv_err.mean(),
                           p_rho=wilcoxon(d).pvalue if d.abs().sum() > 0 else np.nan, p_reg=wilcoxon(e).pvalue if e.abs().sum() > 0 else np.nan))
        if rr:
            t = pd.DataFrame(rr); t["q_rho"] = holm(t.p_rho.values); t["q_reg"] = holm(t.p_reg.values); tests.append(t)
    T = pd.concat(tests, ignore_index=True)
    T.to_csv(f"{R}/analysis_5seed/tier1_vs_cv.csv", index=False)
    pd.set_option("display.width", 220); pd.set_option("display.max_rows", 400)
    for g, t in T.groupby("group"):
        print("==", g); print(t.sort_values("rho", ascending=False).head(12).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
