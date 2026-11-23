"""v8 analysis: (a) refit vs no-refit deployment; (b) tuning the hyperparameters of measures.

(a) For every task we deploy the candidate chosen by each strategy and record the test error of what is actually
    deployed: full-data models for training-data-only measures (and for CV / hold-out WITH refit), the 80% model for
    a hold-out WITHOUT refit, and the fold models (single, or their ensemble) for CV WITHOUT refit. Regret is measured
    against the best full-data candidate. Results are split by training-set size.
(b) For each measure with a hyperparameter, the value is chosen leave-one-dataset-out within each family (internal
    collections), applied unchanged to the external collection, and compared with the default and with oracles.
"""
import glob, os
import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

from .analyze import MIN_MODELS, GENERIC, RESAMPLING

A = "analysis"


def load(d):
    fs = [f for f in glob.glob(os.path.join(d, "*.csv")) if os.path.getsize(f) > 5]
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else pd.DataFrame()


def rk(v):
    v = pd.Series(v, dtype=float); r = v.rank(); return ((r - 1) / max(v.notna().sum() - 1, 1)).values


def data():
    v8 = load("results_v8")
    o = load("results").merge(load("results_addon")[["dataset", "family", "config_id", "gdf", "self_influence", "holdout20", "cv2"]],
                              on=["dataset", "family", "config_id"], how="left")
    base = pd.concat([o.assign(coll="internal"), load("results_pmlb").assign(coll="internal"), load("results_external").assign(coll="external")],
                     ignore_index=True)
    keep = [c for c in v8.columns if c not in base.columns or c in ("dataset", "family", "config_id")]
    df = base.merge(v8[keep], on=["dataset", "family", "config_id"], how="inner")
    meta = pd.read_csv(f"{A}/meta_all.csv").set_index("dataset")
    from .meta import data_meta
    from .data import pmlb_dataset, EXTERNAL_NAMES
    if not set(df.dataset) <= set(meta.index):
        extra = pd.DataFrame([data_meta(pmlb_dataset(n)) for n in EXTERNAL_NAMES]).set_index("dataset")
        meta = pd.concat([meta, extra[~extra.index.isin(meta.index)]]); meta.reset_index().to_csv(f"{A}/meta_all.csv", index=False)
    df["n_train"] = df.dataset.map(meta.n)
    if os.environ.get("GM_FULLFEAT"):          # merge the full measure set (one file per training seed; gm.combo_schemes_full)
        ff = pd.read_csv(os.environ["GM_FULLFEAT"])
        for k in ("dataset", "family", "config_id"):
            ff[k] = ff[k].astype(str)
        key = df[["dataset", "family", "config_id"]].astype(str)
        add = [c for c in ff.columns if c not in ("dataset", "family", "config_id") and c not in df.columns]
        m = key.merge(ff[["dataset", "family", "config_id"] + add], on=["dataset", "family", "config_id"], how="left")
        for c in add:
            df[c] = m[c].values
    return df


def meta_scores(df):
    """Meta-model scores: leave-one-dataset-out predictions for internal tasks (v2 study, LightGBM on ranks) and the
    frozen pre-registered meta-models for the external tasks."""
    s = pd.Series(np.nan, index=df.index); sx = pd.Series(np.nan, index=df.index)
    pr = pd.read_csv(f"{A}/v2_lodo_predictions.csv")
    pr = pr[pr.strategy == "gbm|rank"]
    for lab, target in (("cross-family", sx),):
        p = pr[pr.label == lab].set_index(["dataset", "family", "config_id"]).score
        target[:] = [p.get((a, b, c), np.nan) for a, b, c in zip(df.dataset, df.family, df.config_id)]
    pw = pr[pr.label != "cross-family"].set_index(["dataset", "family", "config_id"]).score
    s[:] = [pw.get((a, b, c), np.nan) for a, b, c in zip(df.dataset, df.family, df.config_id)]
    gen = [m for m in GENERIC if m not in RESAMPLING]
    ext = df.coll == "external"
    for (ds, fam), g in df[ext].groupby(["dataset", "family"]):
        m = joblib.load(f"{A}/prereg/meta_{fam}.joblib")
        s[g.index] = m.predict(np.column_stack([np.nan_to_num(rk(g[f]), nan=0.5) if f in g else np.full(len(g), 0.5) for f in gen]))
    mx = joblib.load(f"{A}/prereg/meta_cross-family.joblib")
    for ds, g in df[ext].groupby("dataset"):
        sx[g.index] = mx.predict(np.column_stack([np.nan_to_num(rk(g[f]), nan=0.5) if f in g else np.full(len(g), 0.5) for f in gen]))
    return s, sx


def norefit(df):
    df = df.copy(); df["meta_w"], df["meta_x"] = meta_scores(df)
    df["shortcut"] = np.where(df.family == "rf", df.get("oob_err"), np.where(df.family.isin(["knn", "krr"]), df.get("loo_err"), np.nan))
    rows = []
    for setting in ("within", "cross"):
        key = ["dataset", "family"] if setting == "within" else ["dataset"]
        for k, g in df.groupby(key):
            if len(g) < MIN_MODELS or g.test_err.std() == 0 or g.cv_err.isna().any():
                continue
            T = g.test_err.values; best = T.min()
            def pick(col):
                v = g[col].values.astype(float)
                vv = np.where(np.isnan(v), np.inf, v); return np.where(np.isclose(vv, vv.min(), rtol=0, atol=1e-12))[0] if np.isfinite(v).any() else None   # ties averaged
            r = dict(setting=setting, task="/".join(np.atleast_1d(k)), coll=g.coll.iloc[0], family=g.family.iloc[0] if setting == "within" else "ALL",
                     n_train=g.n_train.iloc[0])
            i = pick("cv_err")
            r.update(cv_refit=np.mean(T[i]) - best, cv_norefit_fold=np.mean(g.test_err_cvfold.values[i]) - best, cv_norefit_ens=np.mean(g.test_err_cvens.values[i]) - best)
            i = pick("holdout20")
            if i is not None:
                r.update(ho_refit=np.mean(T[i]) - best, ho_norefit=np.mean(g.test_err_ho80.values[i]) - best)
            for col, nm in (("train_err", "train_err"), ("train_nll", "train_nll"), ("shortcut", "shortcut"),
                            ("meta_w" if setting == "within" else "meta_x", "meta")):
                if col in g and g[col].notna().all() and g[col].std() > 0:
                    i = pick(col); r[nm] = np.mean(T[i]) - best
            # deploying the CV-chosen configuration's fold ensemble vs the best full-data model at all
            r["ens_vs_full_best"] = g.test_err_cvens.min() - best
            rows.append(r)
    R = pd.DataFrame(rows)
    for c in ("cv_refit", "cv_norefit_fold", "cv_norefit_ens", "ho_refit", "ho_norefit", "train_err", "train_nll", "shortcut", "meta", "ens_vs_full_best"):
        if c in R:
            R[c] = 100 * R[c]
    R["n_bin"] = pd.cut(R.n_train, [0, 400, 999, 1e9], labels=["n<=400", "400<n<1000", "n>=1000"])
    R.to_csv(f"{A}/v8_norefit_tasks.csv", index=False)
    cols = ["cv_refit", "cv_norefit_fold", "cv_norefit_ens", "ho_refit", "ho_norefit", "train_err", "train_nll", "shortcut", "meta"]
    s1 = R.groupby(["setting", "coll"])[cols].mean().round(3)
    s2 = R.groupby(["setting", "n_bin"], observed=True)[cols].mean().round(3)
    # win rates of measure-based strategies against no-refit resampling (ties count half)
    wins = []
    for (st, coll), g in R.groupby(["setting", "coll"]):
        for meas in ("train_err", "meta", "shortcut"):
            for ref in ("ho_norefit", "cv_norefit_fold", "ho_refit", "cv_refit"):
                x = g[[meas, ref]].dropna()
                if len(x) >= 5:
                    d = x[ref] - x[meas]
                    wins.append(dict(setting=st, coll=coll, measure=meas, versus=ref, n=len(x), win=float((d > 0).mean() + 0.5 * (d == 0).mean()),
                                     mean_adv=float(d.mean()), p=float(wilcoxon(d).pvalue) if d.abs().sum() > 0 else np.nan))
    W = pd.DataFrame(wins)
    s1.to_csv(f"{A}/v8_norefit_summary.csv"); s2.to_csv(f"{A}/v8_norefit_by_n.csv"); W.to_csv(f"{A}/v8_norefit_wins.csv", index=False)
    print(s1.to_string()); print(s2.to_string()); print(W.round(3).to_string())
    return R


GRIDS = {
    "flip rate (noise sigma)": ({f"flip_s{s}": s for s in (0.03, 0.1, 0.3, 0.6, 1.0)}, "flip_s0.3"),
    "input sensitivity (step eps)": ({f"insens_e{e}": e for e in (0.01, 0.1, 0.5)}, "insens_e0.1"),
    "margin (percentile q)": ({**{f"negmargin_q{q}": q for q in (0, 1, 5, 10, 25, 50)}, "neg_margin_mean": "mean"}, "negmargin_q10"),
    "GDF / self-influence (perturbed fraction)": ({"selfinf_p0.02": 0.02, "self_influence": 0.1, "selfinf_p0.3": 0.3}, "self_influence"),
    "random-label fit (randomised fraction)": ({"randfit_p0.25": 0.25, "randfit_p0.5": 0.5, "rand_label_fit": 1.0}, "rand_label_fit"),
    "information criterion (penalty c)": ({f"gic_c{c}": c for c in (0.125, 0.25, 0.5, 1, 2, 4, 8)}, "gic_c1"),
    "AIC with GDF (penalty c)": ({f"gicg_c{c}": c for c in (0.125, 0.25, 0.5, 1, 2, 4, 8)}, "gicg_c1"),
    "G-LMC (ridge lambda, scaling)": ({f"glmc_l{l}{s}": f"{l}{s}" for l in (0.0001, 0.001, 0.01, 0.1, 1.0) for s in ("", "_std")}, "glmc_l0.01"),
}


def tuning(df):
    df = df.copy()
    for c in (0.125, 0.25, 0.5, 1, 2, 4, 8):
        df[f"gic_c{c}"] = df.train_nll + c * df.dof / df.n_train
        if "gdf" in df:
            df[f"gicg_c{c}"] = df.train_nll + c * df.gdf / df.n_train
    rows, detail = [], []
    for gname, (grid, default) in GRIDS.items():
        cols = [c for c in grid if c in df and df[c].notna().any()]
        if default not in cols or len(cols) < 2:
            continue
        for fam, d in df.groupby("family"):
            per = []
            for (ds, coll), g in d.groupby(["dataset", "coll"]):
                if len(g) < MIN_MODELS or g.test_err.std() == 0:
                    continue
                r = {c: (spearmanr(g[c], g.test_err, nan_policy="omit").correlation if g[c].notna().sum() >= MIN_MODELS and g[c].std() > 0 else np.nan)
                     for c in cols}
                per.append(dict(dataset=ds, coll=coll, **r))
            P = pd.DataFrame(per)
            if P.empty or P[default].notna().sum() < 5:
                continue
            I = P[P.coll == "internal"]
            tuned = []
            for _, r in P.iterrows():
                tr = I[I.dataset != r.dataset]
                best = tr[cols].mean().idxmax() if len(tr) else default
                tuned.append(dict(coll=r.coll, default=r[default], tuned=r[best], choice=best,
                                  fam_oracle=np.nan, task_oracle=np.nanmax([r[c] for c in cols])))
            Tn = pd.DataFrame(tuned)
            for coll, g in Tn.groupby("coll"):
                fo = P[P.coll == coll][cols].mean().max()
                d_ = (g.tuned - g.default).dropna()
                rows.append(dict(grid=gname, family=fam, coll=coll, n=len(g), default=g.default.mean(), tuned=g.tuned.mean(),
                                 gain=d_.mean(), p=wilcoxon(d_).pvalue if d_.abs().sum() > 0 else np.nan, family_oracle=fo,
                                 task_oracle=g.task_oracle.mean(), modal_choice=g.choice.mode().iat[0], best_value_overall=P[P.coll == coll][cols].mean().idxmax()))
    R = pd.DataFrame(rows); R.to_csv(f"{A}/v8_tuning.csv", index=False)
    S = R.groupby(["grid", "coll"]).apply(lambda g: pd.Series(dict(default=np.average(g.default, weights=g.n), tuned=np.average(g.tuned, weights=g.n),
                                                                   family_oracle=np.average(g.family_oracle, weights=g.n),
                                                                   task_oracle=np.average(g.task_oracle, weights=g.n), tasks=g.n.sum()))).reset_index()
    S["gain"] = S.tuned - S.default; S.to_csv(f"{A}/v8_tuning_summary.csv", index=False)
    print(S.round(3).to_string()); print(R.round(3).to_string())
    # does any tuned measure now beat training error or approach CV within its family?
    return R


def main():
    df = data(); print(df.groupby("coll").size().to_dict())
    norefit(df); tuning(df)


if __name__ == "__main__":
    main()
