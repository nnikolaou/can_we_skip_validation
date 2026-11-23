"""Poisoning scenario analysis (results_poison/). Target: error on the CLEAN test set.

Per (base dataset, attack, family) task and across families per (base, attack): rank correlation and selection regret of
  - estimators computed on the poisoned training data: 5-fold CV, 20% hold-out, 2-fold CV, training error / NLL, the
    generic measures, exact shortcuts (OOB, LOO), atypicality measures (memorisation, harmful-point fraction, fraction of
    training points on the wrong side of the boundary, prototype size)
  - a meta-model on generic-measure ranks trained on the CLEAN internal collections excluding the base dataset
  - 'fit + atypicality': rank(training error) + lambda * rank(memorisation or harmful-point fraction), lambda chosen
    leave-one-base-out
  - reference: a CLEAN validation set of the same size as the poisoned hold-out
Regimes: refit (deploy the full-data model); for the hold-outs, regret of the refit model (the no-refit 80% model is not
recorded in this run). Also: attack success rate (ASR) of the backdoor for the model each strategy selects, and whether
atypicality measures detect poisoned training sets (AUROC, attacked vs clean variant of the same base, family, config)
and poisoned points (point-level AUROC of memorisation and negative data value).
"""
import glob, os, warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.stats import spearmanr, wilcoxon
from sklearn.metrics import roc_auc_score

from .prereg import GEN
from .v8_analysis import rk, load
from .v9_analysis import FAMS, LGB

warnings.filterwarnings("ignore")
A = "analysis"
ATYP = ["mem_mean", "value_negfrac", "neg_margin_frac", "proto_frac"]
EST = ["clean_val_err", "cv_err", "holdout20", "cv2", "train_err", "train_nll", "neg_margin_mean", "flip_rate_s03", "input_sens",
       "rand_label_fit", "dof", "oob_err", "loo_err"] + ATYP


def regret(s, T):
    s = np.where(np.isnan(s), np.inf, np.asarray(s, float)); sel = np.isclose(s, s.min(), rtol=0, atol=1e-12)
    return 100 * (T[sel].mean() - T.min()), sel


def feats(g):
    return np.column_stack([np.nan_to_num(rk(g[f]), nan=0.5) if f in g and g[f].notna().any() else np.full(len(g), 0.5) for f in GEN])


def clean_meta(P):
    """Per-family (and cross-family) meta-models trained on clean internal tasks, leaving out each poison base."""
    from .v9_analysis import build, tasks
    df = build(); df = df[df.coll == "internal"]
    out = pd.Series(np.nan, index=P.index); outx = pd.Series(np.nan, index=P.index)
    for base in P.base.unique():
        hold = f"pmlb_{base}"
        for pool in FAMS + ["ALL"]:
            d = df if pool == "ALL" else df[df.family == pool]
            T = [(k, g) for k, g in tasks(d, "within" if pool != "ALL" else "cross") if g.dataset.iloc[0] != hold]
            if not T:
                continue
            m = lgb.LGBMRegressor(num_leaves=8 if pool == "ALL" else 4, **LGB).fit(np.vstack([feats(g) for _, g in T]),
                                                                                   np.concatenate([rk(g.test_err) for _, g in T]))
            if pool == "ALL":
                for _, g in P[P.base == base].groupby("attack"):
                    outx[g.index] = m.predict(feats(g))
            else:
                for _, g in P[(P.base == base) & (P.family == pool)].groupby("attack"):
                    out[g.index] = m.predict(feats(g))
    return out, outx


def main():
    P = load("results_poison")
    P["base"] = P.dataset.str.replace("pmlb_", "", regex=False).str.split("__").str[0]
    P["attack"] = P.dataset.str.split("__").str[1]
    P = P.reset_index(drop=True)
    P["meta_w"], P["meta_x"] = clean_meta(P)
    rows = []
    for setting in ("within", "cross"):
        key = ["base", "attack", "family"] if setting == "within" else ["base", "attack"]
        for k, g in P.groupby(key):
            if len(g) < 6 or g.test_err.std() == 0:
                continue
            T = g.test_err.values
            r = dict(setting=setting, base=k[0], attack=k[1], family=k[2] if setting == "within" else "ALL")
            ests = EST + (["meta_w"] if setting == "within" else ["meta_x"])
            for m in ests:
                if m in g and g[m].notna().mean() >= 0.9 and g[m].std() > 0:
                    r[f"rho:{m}"] = spearmanr(g[m], T, nan_policy="omit").correlation
                    reg, sel = regret(g[m].values, T); r[f"reg:{m}"] = reg
                    if "asr" in g and g.asr.notna().all():
                        r[f"asr:{m}"] = float(g.asr.values[sel].mean())
            if "asr" in g and g.asr.notna().all():
                r["asr:best"] = float(g.asr.values[T == T.min()].mean()); r["asr:mean"] = g.asr.mean()
            for a in ("mem_mean", "value_negfrac"):
                if a in g and g[a].notna().all():
                    for lam in (0.0, 0.25, 0.5, 1.0, -0.25, -0.5):
                        s = rk(g.train_err) + lam * rk(g[a]); r[f"fa_{a}_{lam}"] = regret(s, T)[0]; r[f"far_{a}_{lam}"] = spearmanr(s, T).correlation
            rows.append(r)
    R = pd.DataFrame(rows)
    # fit + atypicality: choose lambda leave-one-base-out (by mean rho)
    for a in ("mem_mean", "value_negfrac"):
        lams = [0.0, 0.25, 0.5, 1.0, -0.25, -0.5]
        for st in ("within", "cross"):
            m = R.setting == st
            for i in R[m].index:
                tr = R[m & (R.base != R.at[i, "base"]) & (R.attack != "clean")]
                lam = lams[int(np.nanargmax([tr[f"far_{a}_{l}"].mean() for l in lams]))]
                R.at[i, f"rho:train+{a}"] = R.at[i, f"far_{a}_{lam}"]; R.at[i, f"reg:train+{a}"] = R.at[i, f"fa_{a}_{lam}"]
    R = R.drop(columns=[c for c in R if c.startswith(("fa_", "far_"))])
    R.to_csv(f"{A}/poison_tasks.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 300)
    show = ["clean_val_err", "cv_err", "holdout20", "cv2", "oob_err", "loo_err", "train_err", "train_nll", "meta_w", "meta_x",
            "train+mem_mean", "train+value_negfrac"] + ATYP + ["neg_margin_mean", "rand_label_fit", "dof"]
    rho = R.groupby(["setting", "attack"])[[f"rho:{m}" for m in show if f"rho:{m}" in R]].mean().T.round(3)
    reg = R.groupby(["setting", "attack"])[[f"reg:{m}" for m in show if f"reg:{m}" in R]].mean().T.round(2)
    rho.to_csv(f"{A}/poison_rho.csv"); reg.to_csv(f"{A}/poison_regret.csv")
    print(rho.to_string()); print(reg.to_string())
    asr = R[R.attack == "bd05"].groupby("setting")[[c for c in R if c.startswith("asr:")]].mean().T.round(3)
    asr.to_csv(f"{A}/poison_asr.csv"); print(asr.to_string())
    # tests: each estimator vs CV and vs clean validation, per attack; and attack penalty (attacked minus clean)
    tests = []
    for (st, at), g in R.groupby(["setting", "attack"]):
        for a, b in [("cv_err", "clean_val_err"), ("holdout20", "clean_val_err"), ("train_err", "cv_err"), ("meta_w", "cv_err"),
                     ("meta_x", "cv_err"), ("train+mem_mean", "train_err"), ("train+value_negfrac", "train_err"), ("oob_err", "cv_err"),
                     ("meta_w", "train_err"), ("meta_x", "train_err")]:
            for kind in ("rho", "reg"):
                x = g[[f"{kind}:{a}", f"{kind}:{b}"]].dropna() if f"{kind}:{a}" in g and f"{kind}:{b}" in g else pd.DataFrame()
                if len(x) < 5:
                    continue
                d = (x.iloc[:, 0] - x.iloc[:, 1]) * (1 if kind == "rho" else -1)
                tests.append(dict(setting=st, attack=at, method=a, versus=b, metric=kind, n=len(x), mean_a=x.iloc[:, 0].mean(), mean_b=x.iloc[:, 1].mean(),
                                  adv=d.mean(), p=float(wilcoxon(d).pvalue) if d.abs().sum() > 0 else np.nan))
    pen = []
    for st in ("within", "cross"):
        c = R[(R.setting == st) & (R.attack == "clean")].set_index(["base", "family"])
        for at in ("flipB10", "flipC30", "bd05"):
            x = R[(R.setting == st) & (R.attack == at)].set_index(["base", "family"])
            for m in show:
                for kind in ("rho", "reg"):
                    col = f"{kind}:{m}"
                    if col in x and col in c:
                        j = x[[col]].join(c[[col]], rsuffix="_c").dropna()
                        if len(j) >= 5:
                            pen.append(dict(setting=st, attack=at, measure=m, metric=kind, attacked=j[col].mean(), clean=j[col + "_c"].mean(),
                                            change=(j[col] - j[col + "_c"]).mean(), p=float(wilcoxon(j[col] - j[col + "_c"]).pvalue)
                                            if (j[col] - j[col + "_c"]).abs().sum() > 0 else np.nan))
    W = pd.DataFrame(tests); W.to_csv(f"{A}/poison_tests.csv", index=False); print(W.round(3).to_string())
    PEN = pd.DataFrame(pen); PEN.to_csv(f"{A}/poison_penalty.csv", index=False)
    print(PEN[PEN.measure.isin(["clean_val_err", "cv_err", "holdout20", "train_err", "meta_w", "meta_x", "mem_mean"])].round(3).to_string())
    # detection of poisoned training sets: attacked vs clean variant of the same (base, family, config)
    det = []
    c0 = P[P.attack == "clean"].set_index(["base", "family", "config_id"])
    for at in ("flipB10", "flipC30", "bd05"):
        x = P[P.attack == at].set_index(["base", "family", "config_id"])
        for m in ATYP + ["train_err", "cv_err", "holdout20", "neg_margin_mean", "flip_rate_s03"]:
            j = x[[m]].join(c0[[m]], rsuffix="_c").dropna()
            if len(j) > 20:
                yv = np.r_[np.ones(len(j)), np.zeros(len(j))]; sv = np.r_[j[m].values, j[m + "_c"].values]
                det.append(dict(attack=at, measure=m, auroc=roc_auc_score(yv, sv), paired_up=float((j[m] > j[m + "_c"]).mean())))
        for m in ("mem_auc_poison", "value_auc_poison"):
            if m in x:
                det.append(dict(attack=at, measure=m, auroc=x[m].mean(), paired_up=np.nan))
    DET = pd.DataFrame(det); DET.to_csv(f"{A}/poison_detection.csv", index=False); print(DET.round(3).to_string())
    print(P.groupby("attack")[["test_err", "fit_poison", "asr", "mem_poison", "mem_clean_pts"]].mean().round(3))


if __name__ == "__main__":
    main()
