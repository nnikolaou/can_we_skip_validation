"""Full-measure-set analysis of the Tier 2 (robustness) collections: 40-candidate sets, covariate/extrapolation shift
(in-distribution and shifted test error), re-splits. Same conventions as gm.tier1_analysis (five seeds, deterministic
families reused, Holm vs CV). Outputs analysis_5seed/tier2_{long,summary,vs_cv}.csv"""
from gm._root import ROOT as _ROOT, TMP as _TMP
import os
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
from .coverage import load, measures
from .tier1_analysis import task_scores, holm, STO, DROP

R = _ROOT
T2 = ["large_40cand", "shift", "resplit"]


def main():
    NS = int(os.environ.get("T2_SEEDS", "5"))
    F = {S: load(S) for S in range(NS)}
    M = [m for m in measures(F[0]) if m not in DROP]
    rows = []
    for S in range(NS):
        for c in T2:
            f0 = F[0][c]
            if S == 0:
                fr = f0
            else:
                fs = F[S][c]
                fr = pd.concat([f0[~f0.family.isin(STO)], fs[fs.family.isin(STO)] if len(fs) else fs], ignore_index=True)
            if c == "shift":
                r1 = task_scores(fr, M, lambda d, f: "shift_iid")
                r2 = task_scores(fr.assign(test_err=fr.test_err_shift), M, lambda d, f: "shift_extrapolation")
                rr = r1 + r2
            else:
                rr = task_scores(fr, M, lambda d, f, c=c: c)
            for r in rr:
                r["seed"] = S
            rows += rr
    L = pd.DataFrame(rows)
    P = L.groupby(["group", "dataset", "family", "task", "measure"]).agg(rho=("rho", "mean"), regret=("regret", "mean")).reset_index()
    P.to_csv(f"{R}/analysis_5seed/tier2_long.csv", index=False)
    S_ = P.groupby(["group", "measure"]).agg(rho=("rho", "mean"), regret=("regret", "mean"), n=("rho", "size")).reset_index()
    S_.to_csv(f"{R}/analysis_5seed/tier2_summary.csv", index=False)
    out = []
    for g, h in P.groupby("group"):
        W = h.pivot_table(index="task", columns="measure", values="rho"); G = h.pivot_table(index="task", columns="measure", values="regret")
        rr = []
        for m in W.columns:
            if m == "cv_err" or "cv_err" not in W:
                continue
            j = W[[m, "cv_err"]].dropna(); k = G[[m, "cv_err"]].dropna()
            if len(j) < 5:
                continue
            d = j[m] - j.cv_err; e = k[m] - k.cv_err
            rr.append(dict(group=g, measure=m, n=len(j), rho=j[m].mean(), rho_cv=j.cv_err.mean(), regret=k[m].mean(), regret_cv=k.cv_err.mean(),
                           p_rho=wilcoxon(d).pvalue if d.abs().sum() > 0 else np.nan, p_reg=wilcoxon(e).pvalue if e.abs().sum() > 0 else np.nan))
        t = pd.DataFrame(rr); t["q_rho"] = holm(t.p_rho.values); t["q_reg"] = holm(t.p_reg.values); out.append(t)
    T = pd.concat(out, ignore_index=True); T.to_csv(f"{R}/analysis_5seed/tier2_vs_cv.csv", index=False)
    pd.set_option("display.width", 200)
    for g, t in T.groupby("group"):
        print("==", g, "CV", round(t.rho_cv.iloc[0], 2)); print(t.sort_values("rho", ascending=False).head(10)[["measure", "n", "rho", "regret", "q_rho"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
