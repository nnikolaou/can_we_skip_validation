"""Extension 2: why complexity measures rank test error backwards.

Test error decomposes as T = E + G (training error + generalization gap). For any measure M,
the Pearson correlation obeys the identity
    corr(M, T) = (s_E corr(M, E) + s_G corr(M, G)) / s_T ,
so a measure that tracks the gap (corr(M,G) > 0) but rises as training error falls (corr(M,E) < 0)
predicts test error in the right direction iff
    corr(M, G) / (-corr(M, E)) > s_E / s_G .
We test the identity's implication empirically: complexity measures should help exactly in tasks where the
gap varies more across candidates than training error does (high gap-variance share).
"""
import glob, os
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr

COMPLEXITY = ["dof", "param_count", "rand_label_fit", "n_leaves", "sum_fro", "dist_init", "log_prod_spec",
              "log_spec_complexity", "log_path_norm", "radius_margin", "input_sens", "self_influence", "gdf", "llc"]


def load_dirs(dirs):
    fs = [f for d in dirs for f in glob.glob(os.path.join(d, "*.csv")) if os.path.getsize(f) > 5]
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)


def analyse(df, label, out="analysis"):
    rows = []
    for (ds, fam), g in df.groupby(["dataset", "family"]):
        if len(g) < 6 or g.test_err.std() == 0:
            continue
        sE, sG, sT = g.train_err.std(), g.gen_gap.std(), g.test_err.std()
        share = sG ** 2 / (sG ** 2 + sE ** 2 + 1e-12)
        for m in COMPLEXITY:
            if m not in g or g[m].notna().sum() < 6 or g[m].std() == 0:
                continue
            h = g[g[m].notna()]
            rE = pearsonr(h[m], h.train_err)[0] if h.train_err.std() > 0 else 0.0
            rG = pearsonr(h[m], h.gen_gap)[0] if h.gen_gap.std() > 0 else 0.0
            rT = pearsonr(h[m], h.test_err)[0]
            ident = (h.train_err.std() * rE + h.gen_gap.std() * rG) / h.test_err.std()
            cond = (rG / max(-rE, 1e-9) > sE / max(sG, 1e-12)) if rE < 0 else (rG > 0 or rE > 0)
            rows.append(dict(set=label, dataset=ds, family=fam, measure=m, rE=rE, rG=rG, rT=rT, identity=ident,
                             spearman_T=spearmanr(h[m], h.test_err).correlation, gap_share=share,
                             ratio_sE_sG=sE / max(sG, 1e-12), predicted_helpful=bool(cond)))
    r = pd.DataFrame(rows)
    r.to_csv(f"{out}/decomposition_{label}.csv", index=False)
    return r


def summary(r):
    r = r.dropna(subset=["rT"])
    out = {"pairs": len(r), "identity_max_abs_err": float((r.rT - r.identity).abs().max()),
           "frac_rE_negative": float((r.rE < 0).mean()), "frac_rG_positive": float((r.rG > 0).mean()),
           "condition_accuracy_sign_rT": float(((r.rT > 0) == r.predicted_helpful).mean()),
           "spearman(gap_share, spearman_T)": float(spearmanr(r.gap_share, r.spearman_T).correlation)}
    bins = pd.cut(r.gap_share, [0, 0.1, 0.25, 0.5, 0.75, 1.0], include_lowest=True)
    tab = r.groupby(bins, observed=True).agg(mean_spearman_T=("spearman_T", "mean"), frac_positive=("rT", lambda x: (x > 0).mean()),
                                             n=("rT", "size")).reset_index()
    tab["gap_share"] = tab.gap_share.astype(str)
    return out, tab




def detector(df, est="holdout20", out="analysis"):
    """Can the regime be detected without test data? Estimate each candidate's gap as (est - train_err),
    compute the estimated gap-variance share per task, and check whether share_est > 0.5 predicts that
    complexity measures rank test error in the right direction."""
    r = analyse(df, "detector_tmp", out)
    sh = {}
    for (ds, fam), g in df.groupby(["dataset", "family"]):
        if est not in g or g[est].isna().any() or len(g) < 6:
            continue
        ge = g[est] - g.train_err
        sE, sG = g.train_err.std(), ge.std()
        sh[(ds, fam)] = sG ** 2 / (sG ** 2 + sE ** 2 + 1e-12)
    r["share_est"] = [sh.get((a, b), np.nan) for a, b in zip(r.dataset, r.family)]
    r = r.dropna(subset=["share_est"])
    res = {"pairs": len(r), "spearman(share_true, share_est)": float(spearmanr(r.gap_share, r.share_est).correlation),
           "P(rT>0 | share_est>0.5)": float((r[r.share_est > 0.5].rT > 0).mean()),
           "P(rT>0 | share_est<=0.5)": float((r[r.share_est <= 0.5].rT > 0).mean()),
           "n(share_est>0.5)": int((r.share_est > 0.5).sum())}
    os.remove(f"{out}/decomposition_detector_tmp.csv")
    return res


if __name__ == "__main__":
    dirs = [d for d in ["results", "results_pmlb"] if os.path.isdir(d)]
    det = detector(load_dirs(["results_pmlb"]))
    pd.Series(det).to_csv("analysis/decomposition_detector.csv"); print(pd.Series(det).round(3).to_string())
    r = analyse(load_dirs(dirs), "all")
    s, tab = summary(r)
    tab.to_csv("analysis/decomposition_bins.csv", index=False)
    pd.Series(s).to_csv("analysis/decomposition_summary.csv")
    print(pd.Series(s).round(3).to_string()); print(tab.round(3).to_string())
