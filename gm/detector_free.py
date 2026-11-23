"""v5 items 3-4: a regime detector that needs no validation data, and theory checks.

(3) Validation-free detector. The regime of Section 6 is "the generalization gap dominates the variation among
candidates" (share s_G^2/(s_G^2+s_E^2) > 1/2). The hold-out detector estimates each candidate's gap from a
hold-out set. Here we estimate it from TRAINING DATA ONLY:
   plug-in   G_i ~ kappa * self_influence_i (label-perturbation GDF: the fraction of flipped training labels the
             refitted model follows, a covariance-penalty estimate of optimism) or ~ kappa * Rademacher-style
             capacity (random-label fit); share computed from these and the training errors.
   learned   a classifier (logistic regression / LightGBM) on training-data-only statistics of the candidate set
             and of the data, trained leave-one-dataset-out to predict share > 1/2.
Evaluation over (dataset, family) tasks of the original + PMLB collections, against the hold-out detector (raw and
debiased) on the same tasks: AUROC/accuracy for share>1/2, and P(complexity measure ranks correctly | flagged).

(4) Theory checks.
   (a) Generalised threshold. From corr(M,T) s_T = s_E corr(M,E) + s_G corr(M,G), with a = corr(M,G) > 0 and
       b = -corr(M,E) > 0, corr(M,T) > 0 iff share > b^2/(a^2+b^2). The 1/2 rule is the case a = b. We report
       how often the 1/2 rule and the generalised rule predict the sign of the SPEARMAN correlation used in the paper.
   (b) Finite-sample detector. With binomial hold-out noise, E[s^2_Ghat] = s^2_G + mean_i h_i(1-h_i)/n_val (Lemma 1),
       so the debiased share is consistent; a parametric bootstrap gives a lower confidence bound (LCB). Declaring
       the gap-dominated regime only when LCB_0.05 > 1/2 controls false declarations at about 5%.
"""
import glob, os
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from .decomposition import analyse

A = "analysis"


def load(d):
    fs = [f for f in glob.glob(os.path.join(d, "*.csv")) if os.path.getsize(f) > 5]
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)


def data():
    o = load("results")
    ad = load("results_addon")[["dataset", "family", "config_id", "self_influence", "holdout20"]]
    o = o.merge(ad, on=["dataset", "family", "config_id"], how="left")
    df = pd.concat([o, load("results_pmlb")], ignore_index=True)
    df = df[df.family != "cnn"]
    meta = meta_table()
    return df, meta


def meta_table():
    path = f"{A}/meta_all.csv"
    if os.path.exists(path):
        return pd.read_csv(path).set_index("dataset")
    from .meta import data_meta
    from .data import pmlb_dataset, PMLB_NAMES
    m = pd.read_csv("data_meta.csv")
    p = pd.DataFrame([data_meta(pmlb_dataset(n)) for n in PMLB_NAMES])
    out = pd.concat([m, p], ignore_index=True); out.to_csv(path, index=False)
    return out.set_index("dataset")


def task_features(g, meta_row):
    E = g.train_err.values; n = meta_row["n"]
    si = g.self_influence.values if "self_influence" in g else np.full(len(g), np.nan)
    rl = g.rand_label_fit.values if "rand_label_fit" in g else np.full(len(g), np.nan)
    f = dict(sE=np.std(E, ddof=1), meanE=E.mean(), frac_interp=np.mean(E <= 1e-9), log_n=np.log10(n),
             log_n_over_d=meta_row["log_n_over_d"], n_classes=meta_row["n_classes"], fisher_f1=meta_row["fisher_f1"],
             n1=meta_row["n1_boundary"], linear_train_err=meta_row["linear_train_err"],
             sd_selfinf=np.nanstd(si, ddof=1), corr_E_selfinf=_c(E, si), sd_rand=np.nanstd(rl, ddof=1), corr_E_rand=_c(E, rl),
             flip_sd=np.nanstd(g.flip_rate_s03.values, ddof=1) if "flip_rate_s03" in g else np.nan,
             corr_E_flip=_c(E, g.flip_rate_s03.values) if "flip_rate_s03" in g else np.nan)
    for k in (0.25, 0.5, 1.0):
        sG = np.nanstd(k * si, ddof=1); f[f"share_si_{k}"] = sG ** 2 / (sG ** 2 + f["sE"] ** 2 + 1e-12)
    return f


def _c(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    return spearmanr(a[ok], b[ok]).correlation if ok.sum() > 3 and np.std(a[ok]) > 0 and np.std(b[ok]) > 0 else 0.0


def holdout_shares(g, n):
    if "holdout20" not in g or g.holdout20.isna().any():
        return np.nan, np.nan, np.nan
    nval = 0.2 * n; h = g.holdout20.values; E = g.train_err.values
    sG2 = np.var(h - E, ddof=1); sE2 = np.var(E, ddof=1); noise = np.mean(h * (1 - h)) / nval
    raw = sG2 / (sG2 + sE2 + 1e-12); deb = max(sG2 - noise, 0) / (max(sG2 - noise, 0) + sE2 + 1e-12)
    rng = np.random.RandomState(0); bs = []
    for _ in range(200):                      # parametric bootstrap of the hold-out errors
        hb = rng.binomial(int(round(nval)), np.clip(h, 1e-3, 1 - 1e-3)) / round(nval)
        s2 = np.var(hb - E, ddof=1); nb = np.mean(hb * (1 - hb)) / nval
        bs.append(max(s2 - nb, 0) / (max(s2 - nb, 0) + sE2 + 1e-12))
    # LCB: debiased share minus the bootstrap spread below its centre
    lcb = deb - (np.mean(bs) - np.percentile(bs, 5))
    return raw, deb, lcb


def main():
    df, meta = data()
    rows = []
    for (ds, fam), g in df.groupby(["dataset", "family"]):
        if len(g) < 6 or g.test_err.std() == 0 or ds not in meta.index:
            continue
        G = g.test_err - g.train_err; sE, sG = g.train_err.std(), G.std()
        share = sG ** 2 / (sG ** 2 + sE ** 2 + 1e-12)
        f = task_features(g, meta.loc[ds]); raw, deb, lcb = holdout_shares(g, meta.loc[ds, "n"])
        rows.append(dict(dataset=ds, family=fam, share=share, gap_dominates=share > 0.5, ho_raw=raw, ho_deb=deb, ho_lcb=lcb, **f))
    T = pd.DataFrame(rows)
    feats = [c for c in T.columns if c not in ("dataset", "family", "share", "gap_dominates", "ho_raw", "ho_deb", "ho_lcb")]
    fam_dum = pd.get_dummies(T.family, prefix="fam").astype(float)
    X = pd.concat([T[feats], fam_dum], axis=1).fillna(0).values; y = T.gap_dominates.values.astype(int)
    p_lr, p_gb = np.zeros(len(T)), np.zeros(len(T))
    import lightgbm as lgb
    for d in T.dataset.unique():
        tr = (T.dataset != d).values
        sc = StandardScaler().fit(X[tr])
        p_lr[~tr] = LogisticRegression(C=0.3, max_iter=2000).fit(sc.transform(X[tr]), y[tr]).predict_proba(sc.transform(X[~tr]))[:, 1]
        p_gb[~tr] = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=4, min_child_samples=10,
                                       verbose=-1).fit(X[tr], y[tr]).predict_proba(X[~tr])[:, 1]
    T["p_learned_lr"], T["p_learned_gbm"] = p_lr, p_gb
    T.to_csv(f"{A}/detfree_tasks.csv", index=False)
    # evaluation against the true sign of complexity measures
    dec = analyse(df, "detfree_tmp"); os.remove(f"{A}/decomposition_detfree_tmp.csv")
    dec = dec.merge(T, on=["dataset", "family"], how="inner", suffixes=("", "_t"))
    dets = {"hold-out (raw)": ("ho_raw", 0.5), "hold-out (debiased)": ("ho_deb", 0.5), "hold-out (LCB, 5%)": ("ho_lcb", 0.5),
            "plug-in GDF (kappa=1)": ("share_si_1.0", 0.5), "plug-in GDF (kappa=0.5)": ("share_si_0.5", 0.5),
            "learned, logistic (no validation)": ("p_learned_lr", 0.5), "learned, LightGBM (no validation)": ("p_learned_gbm", 0.5)}
    out = []
    for name, (col, thr) in dets.items():
        ok = T[col].notna()
        flag_t = T.loc[ok, col] > thr
        okd = dec[col].notna(); flag = dec.loc[okd, col] > thr; rt = dec.loc[okd, "spearman_T"] > 0
        out.append(dict(detector=name, tasks=int(ok.sum()), auroc=roc_auc_score(T.loc[ok, "gap_dominates"], T.loc[ok, col]),
                        accuracy=float((flag_t == T.loc[ok, "gap_dominates"]).mean()),
                        recall=float(flag_t[T.loc[ok, "gap_dominates"]].mean()), flagged=int(flag_t.sum()),
                        precision_regime=float(T.loc[ok][flag_t].gap_dominates.mean()) if flag_t.any() else np.nan,
                        P_right_flagged=float(rt[flag].mean()) if flag.any() else np.nan,
                        P_right_unflagged=float(rt[~flag].mean()), pairs=int(okd.sum())))
    base = T.gap_dominates.mean()
    out.append(dict(detector="base rate (always 'training error dominates')", tasks=len(T), auroc=0.5, accuracy=1 - base,
                    recall=0.0, flagged=0, precision_regime=np.nan, P_right_flagged=np.nan,
                    P_right_unflagged=float((dec.spearman_T > 0).mean()), pairs=len(dec)))
    res = pd.DataFrame(out); res.to_csv(f"{A}/detfree_summary.csv", index=False)
    # same comparison restricted to tasks where the hold-out detector is available
    sub = T[T.ho_raw.notna()]
    comp = {c: roc_auc_score(sub.gap_dominates, sub[c]) for c in ("ho_raw", "ho_deb", "p_learned_lr", "p_learned_gbm", "share_si_1.0")}
    pd.Series(comp).to_csv(f"{A}/detfree_auroc_common.csv")
    # feature importance of the learned logistic detector (full fit, standardised coefficients)
    sc = StandardScaler().fit(X); lr = LogisticRegression(C=0.3, max_iter=2000).fit(sc.transform(X), y)
    coef = pd.Series(lr.coef_[0], list(feats) + list(fam_dum.columns)).sort_values(key=abs, ascending=False)
    coef.to_csv(f"{A}/detfree_coef.csv")
    print(res.round(3).to_string()); print(pd.Series(comp).round(3)); print(coef.head(10).round(2))
    theory_checks(dec)
    return res


def theory_checks(dec):
    """(4a) generalised threshold vs the 1/2 rule, judged against the sign of Spearman rho(M, T)."""
    d = dec[(dec.rE < 0) & (dec.rG > 0)].copy()
    thr = d.rE ** 2 / (d.rE ** 2 + d.rG ** 2)
    d["rule_half"] = d.gap_share > 0.5; d["rule_gen"] = d.gap_share > thr
    pos = d.spearman_T > 0; posP = d.rT > 0
    res = dict(pairs=len(d), frac_all_pairs=len(d) / len(dec),
               acc_half_spearman=float((d.rule_half == pos).mean()), acc_gen_spearman=float((d.rule_gen == pos).mean()),
               acc_gen_pearson=float((d.rule_gen == posP).mean()), median_threshold=float(thr.median()),
               iqr_threshold_lo=float(thr.quantile(0.25)), iqr_threshold_hi=float(thr.quantile(0.75)),
               frac_threshold_above_half=float((thr > 0.5).mean()),
               sign_agree_pearson_spearman=float((pos == posP).mean()))
    pd.Series(res).to_csv(f"{A}/theory_generalised_threshold.csv"); print(pd.Series(res).round(3))
    return res


if __name__ == "__main__":
    main()
