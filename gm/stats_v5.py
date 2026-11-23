"""v5 item 6: statistical robustness.

(a) Friedman test and Nemenyi critical-difference (CD) analysis of the generic measures over all within-family
    tasks (rank 1 = highest rho), plus the same for cross-family selection.
(b) Cluster bootstrap over DATASETS (1,000 resamples) for mean rho and mean regret of every generic measure.
(c) Test-set noise ceiling: replicate each candidate's test error as Binomial(n_test, err)/n_test and compute the
    Spearman correlation between the observed and replicated rankings (an upper bound on achievable rho given a
    finite test set; independence across candidates overstates the noise, so this is conservative).
(d) Repeated outer splits (results_resplit/): PMLB datasets with two further train/test partitions and the same
    configurations; split-to-split agreement of per-task rho and of family-level means.
"""
import glob, os
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, friedmanchisquare, studentized_range

from .analyze import task_scores, summarize, MIN_MODELS

A = "analysis"
GEN = ["cv_err", "cv2", "holdout20", "preq_err", "train_err", "train_nll", "neg_margin10", "neg_margin_mean", "aic", "aicc",
       "bic", "dof", "flip_rate_s01", "flip_rate_s03", "input_sens", "rand_label_fit", "param_count"]


def load(d):
    fs = [f for f in glob.glob(os.path.join(d, "*.csv")) if os.path.getsize(f) > 5]
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)


def data():
    o = load("results")
    ad = load("results_addon")[["dataset", "family", "config_id", "cv2", "holdout20", "preq_err"]]
    o = o.merge(ad, on=["dataset", "family", "config_id"], how="left")
    df = pd.concat([o, load("results_pmlb")], ignore_index=True)
    df = df[df.family != "cnn"]; df["task"] = df.dataset + "/" + df.family
    return df


def cd_analysis(sc, label, measures, alpha=0.05):
    P = sc.pivot_table(index="task", columns="measure", values="rho")[measures].dropna()
    R = P.rank(axis=1, ascending=False)
    k, N = len(measures), len(P)
    stat, p = friedmanchisquare(*[P[m].values for m in measures])
    q = studentized_range.ppf(1 - alpha, k, np.inf) / np.sqrt(2)
    cd = q * np.sqrt(k * (k + 1) / (6 * N))
    avg = R.mean().sort_values()
    out = pd.DataFrame(dict(setting=label, measure=avg.index, avg_rank=avg.values, N=N, k=k, cd=cd, friedman_p=p))
    return out


def cluster_bootstrap(sc, label, B=1000, seed=0):
    rng = np.random.RandomState(seed); dsets = sc.dataset.unique(); rows = []
    by = {d: g for d, g in sc.groupby("dataset")}
    stats = []
    for b in range(B):
        pick = rng.choice(dsets, len(dsets), replace=True)
        x = pd.concat([by[d] for d in pick]); stats.append(x.groupby("measure")[["rho", "regret"]].mean())
    S = pd.concat(stats, keys=range(B))
    for m, g in S.groupby(level=1):
        rows.append(dict(setting=label, measure=m, rho=sc[sc.measure == m].rho.mean(), rho_lo=g.rho.quantile(0.025),
                         rho_hi=g.rho.quantile(0.975), regret=100 * sc[sc.measure == m].regret.mean(),
                         regret_lo=100 * g.regret.quantile(0.025), regret_hi=100 * g.regret.quantile(0.975)))
    return pd.DataFrame(rows)


def n_test_table():
    path = f"{A}/n_test.csv"
    if os.path.exists(path):
        return pd.read_csv(path).set_index("dataset").n_test
    from .data import all_datasets, pmlb_dataset, PMLB_NAMES
    rows = [dict(dataset=d["name"], n_test=len(d["yte"])) for d in all_datasets()]
    rows += [dict(dataset=f"pmlb_{n}", n_test=len(pmlb_dataset(n)["yte"])) for n in PMLB_NAMES]
    t = pd.DataFrame(rows); t.to_csv(path, index=False)
    return t.set_index("dataset").n_test


def noise_ceiling(df, R=200, seed=0):
    nt = n_test_table(); rng = np.random.RandomState(seed); rows = []
    for t, g in df.groupby("task"):
        if len(g) < MIN_MODELS or g.test_err.std() == 0 or g.dataset.iloc[0] not in nt.index:
            continue
        n = int(nt[g.dataset.iloc[0]]); e = g.test_err.values
        reps = [spearmanr(e, rng.binomial(n, e) / n).correlation for _ in range(R)]
        rows.append(dict(task=t, family=g.family.iloc[0], n_test=n, ceiling=np.nanmean(reps), spread=e.max() - e.min()))
    return pd.DataFrame(rows)


def resplit():
    if not os.path.isdir("results_resplit"):
        return None
    r = load("results_resplit"); r["split"] = r.dataset.str.extract(r"__split(\d)").astype(int)
    r["dataset"] = r.dataset.str.replace(r"__split\d", "", regex=True)
    p = load("results_pmlb"); p = p[p.family.isin(r.family.unique())]; p["split"] = 0
    keep = [c for c in GEN if c in r and c in p]
    allx = pd.concat([p, r], ignore_index=True); allx["task"] = allx.dataset + "/" + allx.family
    rows = []
    for s, g in allx.groupby("split"):
        sc = task_scores(g, keep + ["loo_err", "oob_err", "neg_logml", "sv_frac"]); sc["split"] = s; rows.append(sc)
    sc = pd.concat(rows); sc.to_csv(f"{A}/resplit_task_scores.csv", index=False)
    piv = sc.pivot_table(index=["task", "measure"], columns="split", values="rho").dropna()
    fam = sc.groupby(["split", "family", "measure"]).rho.mean().unstack("split").dropna()
    res = dict(task_level_agreement=float(np.mean([spearmanr(piv[a], piv[b]).correlation for a, b in ((0, 1), (0, 2), (1, 2)) if a in piv and b in piv])),
               family_level_agreement=float(np.mean([spearmanr(fam[a], fam[b]).correlation for a, b in ((0, 1), (0, 2), (1, 2)) if a in fam and b in fam])),
               task_rho_sd_across_splits=float(piv.std(axis=1).median()),
               family_rho_sd_across_splits=float(fam.std(axis=1).median()), family_rho_sd_max=float(fam.std(axis=1).max()),
               n_task_measure=len(piv), n_family_measure=len(fam))
    # test-error ranking agreement between splits for the same configurations
    agr = []
    for t, g in allx.groupby("task"):
        w = g.pivot_table(index="config_id", columns="split", values="test_err").dropna()
        if len(w) >= 6 and w.shape[1] >= 2:
            agr.append(np.mean([spearmanr(w[a], w[b]).correlation for a in w for b in w if a < b]))
    res["test_ranking_agreement_across_splits"] = float(np.nanmean(agr))
    # does the ordering of measures within a family survive? best non-resampling measure per family per split
    pd.Series(res).to_csv(f"{A}/resplit_summary.csv"); fam.to_csv(f"{A}/resplit_family.csv")
    print(pd.Series(res).round(3))
    return res


def main():
    df = data()
    sc = task_scores(df, [m for m in GEN if m in df]); sc.to_csv(f"{A}/stats_task_scores.csv", index=False)
    dx = df.assign(task=df.dataset + "/ALL", family="ALL")
    scx = task_scores(dx, [m for m in GEN if m in dx])
    cdw = cd_analysis(sc[sc.measure.isin(GEN)], "within-family", [m for m in GEN if m not in ("dof", "param_count", "holdout20", "cv2", "preq_err")])
    cdw2 = cd_analysis(sc, "within-family (with cheap resampling)", ["cv_err", "cv2", "holdout20", "preq_err", "train_err", "train_nll",
                                                                    "neg_margin_mean", "aicc", "flip_rate_s03", "rand_label_fit"])
    cdx = cd_analysis(scx, "cross-family", ["cv_err", "cv2", "holdout20", "preq_err", "train_err", "train_nll", "neg_margin10",
                                             "neg_margin_mean", "aic", "aicc", "bic", "dof", "flip_rate_s03", "input_sens", "rand_label_fit"])
    cd = pd.concat([cdw, cdw2, cdx]); cd.to_csv(f"{A}/stats_cd.csv", index=False)
    bw = cluster_bootstrap(sc, "within-family"); bx = cluster_bootstrap(scx, "cross-family")
    bs = pd.concat([bw, bx]); bs.to_csv(f"{A}/stats_bootstrap.csv", index=False)
    nc = noise_ceiling(df); nc.to_csv(f"{A}/stats_noise_ceiling.csv", index=False)
    print(cd.groupby("setting")[["N", "k", "cd", "friedman_p"]].first())
    print(cd.round(2).to_string())
    print(bs.round(3).to_string())
    print("noise ceiling:", nc.ceiling.describe().round(3).to_dict())
    print(nc.groupby("family").ceiling.mean().round(3))
    resplit()


if __name__ == "__main__":
    main()
