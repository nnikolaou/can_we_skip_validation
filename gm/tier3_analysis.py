"""Full-measure-set analysis of the Tier 3 collections after gm.tier3_dd / tier3_zoo / tier3_reg (runtier3.sh).

Selection problems (tasks), five seeds, per task Spearman rho with test error and regret; seed means per task; summary
means; paired Wilcoxon vs 5-fold CV over tasks, Holm-adjusted over all measures of a group (as gm.tier1_analysis).
  regression     dataset x family (12 configurations); test error = test MSE on standardised targets, regret in 100 x MSE;
                 seeds 1-4 for rf / gbm / mlp, deterministic families from seed 0
  dd_<model>     double-descent sweep: tasks = dataset x noise level (0 / 20%) for each model (17 random-feature widths, 16 MLP widths),
                 every seed its own feature / training seed and noise draw
  zoo            target task (66 frozen extractors + logistic probe), extractors retrained per seed
Consensus criterion (DD, zoo): LF = D + pibar (1 - (K-1)/K D), consensus = plurality of the task's modal predictions
(selection-set consensus, the variant that worked best in our grids; claude/v17_consensus_V2.md).
Outputs (analysis_5seed/): tier3_long.csv, tier3_summary.csv, tier3_vs_cv.csv
"""
from gm._root import ROOT as _ROOT, TMP as _TMP
import glob, os
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from .coverage import load, measures, FAMN
from .tier1_analysis import regret, holm
from .v16_analysis import dec
from .v17_consensus import consensus_ref, lf

R = _ROOT
STO_REG = {"rf", "gbm", "mlp"}
DROP = {"test_err", "train_err_x", "gen_gap", "test_err_check", "test_err_shift"}


def consensus_dd_zoo(seed):
    """consensus criterion per candidate, keyed like the coverage frames (dataset, family, config_id)."""
    out = []
    fs = glob.glob(f"{R}/results_dd_t3/*.csv")
    D = pd.concat([pd.read_csv(f, dtype={"p2a": str, "p2b": str, "p2f": str}) for f in fs], ignore_index=True) if fs else pd.DataFrame()
    if len(D):
        D = D[D.seed == seed]
        D = D.assign(family=D.model.map({"rf": "randfeat", "mlp": "mlp"}), config_id=D.noise.astype(str) + "_" + D.width.astype(str),
                     dataset=D.dataset.astype(str) + "_s" + str(seed), task=D.model + "|" + D.noise.astype(str))
        out.append(D)
    zf = f"{R}/results_zoo_t3/zoo_t3.csv" if seed == 0 else f"{R}/results_zoo_t3/zoo_t3_s{seed}.csv"
    if os.path.exists(zf):
        Z = pd.read_csv(zf, dtype={"p2a": str, "p2b": str, "p2f": str})
        out.append(Z.assign(family="probe", dataset=Z.target.astype(str), config_id=Z.extractor.astype(str), task="zoo"))
    rows = []
    for A in out:
        for (ds, tk), g in A.groupby(["dataset", "task"]):
            P = [(dec(a), dec(b), dec(f)) for a, b, f in zip(g.p2a, g.p2b, g.p2f)]
            if any(p is None for t in P for p in t):
                continue
            A_ = np.array([t[0] for t in P]); B_ = np.array([t[1] for t in P]); F_ = np.array([t[2] for t in P])
            M = np.where(A_ == B_, A_, F_); pis = 0.5 * (A_ != B_).mean(1); K = int(M.max()) + 1
            c = consensus_ref(M, K, "cand")
            for k_, v in zip(g[["dataset", "family", "config_id"]].astype(str).itertuples(index=False), lf(M, pis, c, K)):
                rows.append(dict(dataset=k_[0], family=k_[1], config_id=k_[2], consensus_v2=float(v)))
    return pd.DataFrame(rows)


def frames():
    F = {S: load(S) for S in range(5)}
    out = {}
    for S in range(5):
        reg = F[S]["regression"]
        if S > 0:
            f0 = F[0]["regression"]
            reg = pd.concat([f0[~f0.family.isin(STO_REG)], reg[reg.family.isin(STO_REG)]], ignore_index=True)
        cons = consensus_dd_zoo(S)
        fr = {"regression": reg}
        for c in ("double_descent", "zoo"):
            f = F[S][c].drop(columns=["consensus_v2"], errors="ignore")
            for k in ("dataset", "family", "config_id"):
                f[k] = f[k].astype(str)
            fr[c] = f.merge(cons, on=["dataset", "family", "config_id"], how="left") if len(cons) else f
        out[S] = fr
    return out, measures(F[0])


def scores(df, M, task_of):
    rows = []
    df = df.assign(_task=[task_of(r) for r in df.itertuples(index=False)])
    for (grp, task), g in df.groupby("_task"):
        T = pd.to_numeric(g.test_err, errors="coerce").values.astype(float)
        if len(g) < 4 or np.nanstd(T) < 1e-12:
            continue
        for m in M:
            if m not in g:
                continue
            x = pd.to_numeric(g[m], errors="coerce").values
            if np.isnan(x).mean() > 0.1 or np.nanstd(x) == 0:
                continue
            x = np.where(np.isnan(x), np.nanmedian(x), x)
            rows.append(dict(group=grp, task=task, measure=m, rho=spearmanr(x, T).correlation, regret=regret(x, T)))
    return rows


def main():
    FR, M = frames()
    M = [m for m in M if m not in DROP] + ["consensus_v2"]
    M = list(dict.fromkeys(M))
    allrows = []
    for S, fr in FR.items():
        rows = scores(fr["regression"], M, lambda r: ("regression", f"{r.dataset}/{r.family}"))
        dd = fr["double_descent"]
        rows += scores(dd, M, lambda r: (f"dd_{r.family}",
                                         f"{r.dataset.rsplit('_s', 1)[0]}/{r.config_id.split('_')[0]}/{r.family}"))
        rows += scores(fr["zoo"], M, lambda r: ("zoo", r.dataset))
        for r in rows:
            r["seed"] = S
        allrows += rows
    L = pd.DataFrame(allrows)
    P = L.groupby(["group", "task", "measure"]).agg(rho=("rho", "mean"), regret=("regret", "mean"), ns=("seed", "nunique")).reset_index()
    os.makedirs(f"{R}/analysis_5seed", exist_ok=True)
    P.to_csv(f"{R}/analysis_5seed/tier3_long.csv", index=False)
    S_ = P.groupby(["group", "measure"]).agg(rho=("rho", "mean"), regret=("regret", "mean"), n=("rho", "size")).reset_index()
    S_.to_csv(f"{R}/analysis_5seed/tier3_summary.csv", index=False)
    from scipy.stats import wilcoxon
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
    T.to_csv(f"{R}/analysis_5seed/tier3_vs_cv.csv", index=False)
    pd.set_option("display.width", 220); pd.set_option("display.max_rows", 400)
    for g, t in T.groupby("group"):
        print("==", g, "CV rho", round(t.rho_cv.iloc[0], 3), "regret", round(t.regret_cv.iloc[0], 2))
        print(t.sort_values("rho", ascending=False).head(12)[["measure", "n", "rho", "regret", "q_rho", "q_reg"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
