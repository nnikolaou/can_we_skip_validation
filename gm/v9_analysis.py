"""v9: three new ways of combining measures, evaluated in the refit and the no-refit regime.

(2) Learning to rank.  Meta-models on within-task ranks of the 13 generic training-data-only measures (GEN), trained
    leave-one-dataset-out on the internal collections (and on all internal datasets for the external collection):
      reg        LightGBM regression on the within-task rank of test error (the pre-registered meta-model)
      lambdarank LightGBM LambdaRank, graded relevance = 10 rank bins (top-heavy gain 2^rel - 1)
      lr_regret  LambdaRank, relevance graded by regret: rel = max(0, 10 - round(2 * regret in points))
      xendcg     LightGBM rank_xendcg on the rank bins
(1) Regime-gated mixture of experts (within families).  Two experts trained only on training tasks whose TRUE
    gap-variance share is <= 1/2 (E_fit) or > 1/2 (E_gap), plus E_all on all tasks (all pooled over families with
    family indicators). A gate routes each held-out task: validation-free detector (LODO logistic; frozen detector on
    the external collection), hold-out share estimate (debiased), or the true share (oracle upper bound). Hard and
    soft (probability-weighted ranks) gating.
(5) Measure-guided hold-out (empirical-Bayes / Fay-Herriot shrinkage, a regression control variate).  Within a task,
    regress the hold-out errors H_j on a covariate built from training-data-only measures (training error; the LODO
    meta-model score; both), then shrink each H_j towards the fitted value f_j with weight
    w_j = tau^2 / (tau^2 + sigma_j^2), sigma_j^2 = f_j (1 - f_j) / m_val (binomial noise), tau^2 = method-of-moments
    residual variance. Select argmin of f_j + w_j (H_j - f_j). The same with 5-fold CV (sigma_j^2 = f(1-f)/n).

Regimes.  Refit: candidates trained on all n; measures from those models; hold-out / CV choose a configuration that is
refit; deployed = full-data model. No refit: every candidate is trained ONCE; either on all n (measures only, deployed
= full model) or on 80% (measures of the 80% model from results_v9 + its 20% hold-out error; deployed = the 80% model),
or as CV fold models (deployed = fold ensemble). Regret always against the best full-data candidate (as in v8).
"""
import glob, os, warnings
import joblib
import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.stats import spearmanr, wilcoxon

from .analyze import MIN_MODELS
from .prereg import GEN
from .v8_analysis import data as v8_data, rk, load

warnings.filterwarnings("ignore")
A = "analysis"
FAMS = ["logreg", "svm", "knn", "krr", "tree", "rf", "gbm", "mlp"]
LGB = dict(n_estimators=150, learning_rate=0.05, min_child_samples=20, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
           verbose=-1, n_jobs=int(os.environ.get("GM_LGB_JOBS", 2)), random_state=0)


def build():
    df = v8_data()
    df = df[df.family.isin(FAMS)].reset_index(drop=True)
    v9 = load("results_v9")
    if not v9.empty:
        keep = ["dataset", "family", "config_id"] + [c for c in GEN if c in v9] + ["holdout20", "holdout20_nll", "n_val"]
        v9 = v9[[c for c in keep if c in v9]].rename(columns={c: "h_" + c for c in keep[3:]})
        df = df.merge(v9, on=["dataset", "family", "config_id"], how="left")
    if os.environ.get("GM_NOREFIT_FULLMEAS"):
        # no-refit regime: measures score the full-data model (as everywhere in the paper); only the validator (the 20%
        # hold-out of the 80% model) and the deployed model differ
        for f in GEN:
            if f in df:
                df["h_" + f] = df[f]
    df["shortcut"] = np.where(df.family == "rf", df.get("oob_err"), np.where(df.family.isin(["knn", "krr"]), df.get("loo_err"), np.nan))
    return df


def tasks(df, setting):
    key = ["dataset", "family"] if setting == "within" else ["dataset"]
    out = []
    for k, g in df.groupby(key):
        if len(g) >= MIN_MODELS and g.test_err.std() > 0 and g.cv_err.notna().all():
            out.append(("/".join(np.atleast_1d(k)), g))
    return out


def feats(g, prefix=""):
    return np.column_stack([np.nan_to_num(rk(g[prefix + f]), nan=0.5) if (prefix + f) in g and g[prefix + f].notna().any()
                            else np.full(len(g), 0.5) for f in GEN])


def labels(g, kind):
    r = rk(g.test_err)
    if kind == "bins":
        return np.floor(10 * (1 - r) + 1e-9).astype(int)
    reg = 100 * (g.test_err.values - g.test_err.min())
    return np.clip(10 - np.round(2 * reg), 0, 10).astype(int)


def fit_model(kind, T, fam_onehot=None):
    X = np.vstack([feats(g) for _, g in T])
    if fam_onehot is not None:
        X = np.hstack([X, np.vstack([np.tile([g.family.iloc[0] == f for f in FAMS], (len(g), 1)) for _, g in T]).astype(float)])
    leaves = 8 if fam_onehot is None and T and T[0][1].family.nunique() > 1 else 4
    if kind == "reg":
        y = np.concatenate([rk(g.test_err) for _, g in T])
        return lgb.LGBMRegressor(num_leaves=leaves, **LGB).fit(X, y)
    y = np.concatenate([labels(g, "regret" if kind == "lr_regret" else "bins") for _, g in T])
    grp = [len(g) for _, g in T]
    obj = "rank_xendcg" if kind == "xendcg" else "lambdarank"
    return lgb.LGBMRanker(objective=obj, num_leaves=leaves, label_gain=[2 ** i - 1 for i in range(11)], **LGB).fit(X, y, group=grp)


def score(model, kind, g, prefix="", fam_onehot=False):
    X = feats(g, prefix)
    if fam_onehot:
        X = np.hstack([X, np.tile([g.family.iloc[0] == f for f in FAMS], (len(g), 1)).astype(float)])
    s = model.predict(X)
    return s if kind == "reg" else -s       # lower = better


# ----------------------------------------------------------------------------------------------- (2) learning to rank
KINDS = ["reg", "lambdarank", "lr_regret", "xendcg"]
LAMS = [0.0, 0.1, 0.25, 0.5, 1.0]


def ltr(df):
    out = []
    for setting in ("within", "cross"):
        pools = FAMS if setting == "within" else ["ALL"]
        for pool in pools:
            d = df if pool == "ALL" else df[df.family == pool]
            T = tasks(d, setting)
            Ti = [(k, g) for k, g in T if g.coll.iloc[0] == "internal"]; Te = [(k, g) for k, g in T if g.coll.iloc[0] == "external"]
            dsets = sorted({g.dataset.iloc[0] for _, g in Ti})
            for kind in KINDS:
                folds = [(ds, [t for t in Ti if t[1].dataset.iloc[0] != ds], [t for t in Ti if t[1].dataset.iloc[0] == ds]) for ds in dsets]
                folds.append(("__external__", Ti, Te))
                for ds, tr, te in folds:
                    if not te:
                        continue
                    m = fit_model(kind, tr)
                    for k, g in te:
                        s = score(m, kind, g)
                        sh = score(m, kind, g, "h_") if "h_train_err" in g and g.h_train_err.notna().all() else np.full(len(g), np.nan)
                        out.append(pd.DataFrame(dict(setting=setting, kind=kind, task=k, idx=g.index, s=s, s_h=sh)))
            print("ltr", setting, pool, flush=True)
    S = pd.concat(out, ignore_index=True)
    S.to_csv(f"{A}/v9_ltr_scores.csv", index=False)
    return S


# ------------------------------------------------------------------------------------------------- (1) gated experts
def shares(df):
    """True share, validation-free detector probability and hold-out (debiased) share per (dataset, family)."""
    from .detector_free import holdout_shares
    dt = pd.read_csv(f"{A}/detfree_tasks.csv").set_index(["dataset", "family"])
    pdx = pd.read_csv(f"{A}/prereg_detector.csv").drop_duplicates(["dataset", "family"]).set_index(["dataset", "family"])
    rows = []
    for (ds, fam), g in df.groupby(["dataset", "family"]):
        G = g.test_err - g.train_err; share = G.var() / (G.var() + g.train_err.var() + 1e-12)
        n = g.n_train.iloc[0]
        _, deb, _ = holdout_shares(g, n)
        if (ds, fam) in dt.index:
            pf = dt.loc[(ds, fam), "p_learned_lr"]
        elif (ds, fam) in pdx.index:
            pf = pdx.loc[(ds, fam), "p_det"]
        else:
            pf = np.nan
        hdeb = np.nan
        if "h_holdout20" in g and g.h_holdout20.notna().all():
            gh = g.assign(holdout20=g.h_holdout20, train_err=g.h_train_err); _, hdeb, _ = holdout_shares(gh, n)
        rows.append(dict(dataset=ds, family=fam, share=share, p_free=pf, ho_deb=deb, ho_deb_h=hdeb))
    return pd.DataFrame(rows).set_index(["dataset", "family"])


def gated(df, SH):
    out = []
    T = tasks(df, "within")
    Ti = [(k, g) for k, g in T if g.coll.iloc[0] == "internal"]; Te = [(k, g) for k, g in T if g.coll.iloc[0] == "external"]
    sh = lambda g: SH.loc[(g.dataset.iloc[0], g.family.iloc[0]), "share"]
    dsets = sorted({g.dataset.iloc[0] for _, g in Ti})
    folds = [(ds, [t for t in Ti if t[1].dataset.iloc[0] != ds], [t for t in Ti if t[1].dataset.iloc[0] == ds]) for ds in dsets]
    folds.append(("__external__", Ti, Te))
    for ds, tr, te in folds:
        if not te:
            continue
        E = {"all": fit_model("reg", tr, True), "fit": fit_model("reg", [t for t in tr if sh(t[1]) <= 0.5], True),
             "gap": fit_model("reg", [t for t in tr if sh(t[1]) > 0.5], True)}
        for k, g in te:
            row = dict(task=k, idx=g.index)
            for e, m in E.items():
                row[f"E_{e}"] = score(m, "reg", g, fam_onehot=True)
                row[f"E_{e}_h"] = score(m, "reg", g, "h_", True) if "h_train_err" in g and g.h_train_err.notna().all() else np.nan
            out.append(pd.DataFrame(row))
        print("gate fold", ds, flush=True)
    S = pd.concat(out, ignore_index=True)
    S.to_csv(f"{A}/v9_gate_scores.csv", index=False)
    return S


# ------------------------------------------------------------------------------------ (5) measure-guided hold-out
def eb_select(H, Z, m_val):
    """Fay-Herriot shrinkage of noisy errors H towards a within-task regression on covariates Z. Returns estimates."""
    H = np.asarray(H, float); n = len(H)
    Zc = np.column_stack([np.ones(n)] + [np.asarray(z, float) for z in Z])
    ok = np.all(np.isfinite(Zc), 1)
    if ok.sum() < Zc.shape[1] + 3:
        return H
    beta, *_ = np.linalg.lstsq(Zc[ok], H[ok], rcond=None)
    f = np.clip(Zc @ beta, 1e-3, 1 - 1e-3); f[~ok] = H[~ok]
    s2 = f * (1 - f) / m_val
    p = Zc.shape[1]
    tau2 = max(np.sum((H - f)[ok] ** 2) / max(ok.sum() - p, 1) - np.mean(s2[ok]), 0.0)
    w = tau2 / (tau2 + s2)
    return f + w * (H - f)


def evaluate(df, S, G, SH):
    S = S.set_index("idx"); G = G.set_index("idx")
    rows = []
    for setting in ("within", "cross"):
        for k, g in tasks(df, setting):
            T = g.test_err.values; best = T.min(); n = g.n_train.iloc[0]; coll = g.coll.iloc[0]
            def reg(i, col="test_err"):
                return 100 * (np.mean(g[col].values[i]) - best)
            def pick(v):
                v = np.asarray(v, float)
                vv = np.where(np.isnan(v), np.inf, v); return np.where(np.isclose(vv, vv.min(), rtol=0, atol=1e-12))[0] if np.isfinite(v).any() else None   # ties averaged
            r = dict(setting=setting, task=k, coll=coll, family=g.family.iloc[0] if setting == "within" else "ALL", n_train=n)
            have_h = "h_train_err" in g and g.h_train_err.notna().all() and g.h_holdout20.notna().all()
            # ---- baselines
            i = pick(g.cv_err); r.update(cv_refit=reg(i), cv_ens=reg(i, "test_err_cvens"))
            i = pick(g.holdout20); r.update(ho_refit=reg(i), ho_norefit=reg(i, "test_err_ho80"))
            r["train_err"] = reg(pick(g.train_err))
            if g.shortcut.notna().all():
                r["shortcut"] = reg(pick(g.shortcut))
            # ---- (2) learning to rank (scores computed on full-data models; and on 80% models for the no-refit hold-out)
            for kind in KINDS:
                x = S[(S.setting == setting) & (S.kind == kind)].reindex(g.index)
                if x.s.notna().all():
                    i = pick(x.s); r[f"ltr_{kind}"] = reg(i)
                    r[f"rho_{kind}"] = spearmanr(x.s, T).correlation
                    r[f"top1_{kind}"] = float(np.mean(T[i] == best))
            r["rho_train_err"] = spearmanr(g.train_err, T).correlation
            # ---- (5) measure-guided hold-out and CV
            m_val = max(int(round(0.2 * n)), 1)
            xs = S[(S.setting == setting) & (S.kind == "reg")].reindex(g.index)
            covs = {"tr": [g.train_err.values], "meta": [xs.s.values], "both": [g.train_err.values, xs.s.values]}
            for nm, Z in covs.items():
                r[f"eb_{nm}_refit"] = reg(pick(eb_select(g.holdout20.values, Z, m_val)))
                r[f"ebcv_{nm}_refit"] = reg(pick(eb_select(g.cv_err.values, Z, n)))
                r[f"ebcv_{nm}_ens"] = reg(pick(eb_select(g.cv_err.values, Z, n)), "test_err_cvens")
            # rank blends: rank(estimate) + lam * rank(measure covariate); lam chosen leave-one-dataset-out in summarise()
            for lam in LAMS:
                for cn, cv in (("tr", g.train_err.values), ("meta", xs.s.values)):
                    r[f"rb_{cn}_ho_refit_{lam}"] = reg(pick(rk(g.holdout20) + lam * rk(cv)))
                    r[f"rb_{cn}_cv_refit_{lam}"] = reg(pick(rk(g.cv_err) + lam * rk(cv)))
                    r[f"rb_{cn}_cv_ens_{lam}"] = reg(pick(rk(g.cv_err) + lam * rk(cv)), "test_err_cvens")
                if have_h:
                    for cn, cv in (("tr", g.h_train_err.values), ("meta", xs.s_h.values)):
                        r[f"rb_{cn}_ho_norefit_{lam}"] = reg(pick(rk(g.h_holdout20) + lam * rk(cv)), "test_err_ho80")
            if have_h:
                covh = {"tr": [g.h_train_err.values], "meta": [xs.s_h.values], "both": [g.h_train_err.values, xs.s_h.values]}
                hv = g.h_holdout20.values
                r["ho80_measures_only_tr"] = reg(pick(g.h_train_err), "test_err_ho80")
                for nm, Z in covh.items():
                    r[f"eb_{nm}_norefit"] = reg(pick(eb_select(hv, Z, m_val)), "test_err_ho80")
            # ---- (1) gated experts (within)
            if setting == "within":
                y = G.reindex(g.index)
                key = (g.dataset.iloc[0], g.family.iloc[0]); sh = SH.loc[key]
                r.update(share=sh.share, p_free=sh.p_free, ho_deb=sh.ho_deb, ho_deb_h=sh.ho_deb_h)
                if y.E_all.notna().all():
                    r["E_all"] = reg(pick(y.E_all))
                    for gate, val in (("free", sh.p_free), ("ho", sh.ho_deb), ("oracle", sh.share)):
                        if np.isfinite(val):
                            r[f"gate_{gate}"] = reg(pick(y.E_gap if val > 0.5 else y.E_fit))
                            pw = float(np.clip(val, 0, 1))
                            r[f"soft_{gate}"] = reg(pick((1 - pw) * rk(y.E_fit) + pw * rk(y.E_gap)))
                    r["E_fit"] = reg(pick(y.E_fit)); r["E_gap"] = reg(pick(y.E_gap))
                    if have_h and y.E_all_h.notna().all():
                        r["E_all_h"] = reg(pick(y.E_all_h), "test_err_ho80")
                        if np.isfinite(sh.ho_deb_h):
                            r["gate_ho_h"] = reg(pick(y.E_gap_h if sh.ho_deb_h > 0.5 else y.E_fit_h), "test_err_ho80")
                        if np.isfinite(sh.p_free):
                            r["gate_free_h"] = reg(pick(y.E_gap_h if sh.p_free > 0.5 else y.E_fit_h), "test_err_ho80")
            rows.append(r)
    R = pd.DataFrame(rows)
    R["n_bin"] = pd.cut(R.n_train, [0, 400, 999, 1e9], labels=["n<=400", "400<n<1000", "n>=1000"])
    R.to_csv(f"{A}/v9_tasks.csv", index=False)
    return R


def lodo_lambda(R):
    """For each rank-blend family choose lam minimising mean regret on the OTHER internal datasets (external: all internal)."""
    R = R.copy(); R["ds"] = R.task.str.split("/").str[0]; chosen = []
    fams = sorted({c.rsplit("_", 1)[0] for c in R if c.startswith("rb_")})
    for st in ("within", "cross"):
        m = R.setting == st
        for f in fams:
            cols = [f"{f}_{l}" for l in LAMS]
            I = R[m & (R.coll == "internal")]
            for i in R[m].index:
                tr = I[I.ds != R.at[i, "ds"]]
                lam = LAMS[int(np.nanargmin(tr[cols].mean().values))]
                R.at[i, f] = R.at[i, f"{f}_{lam}"]
                if R.at[i, "coll"] == "external":
                    chosen.append(dict(setting=st, blend=f, lam=lam))
    pd.DataFrame(chosen).drop_duplicates().to_csv(f"{A}/v9_blend_lambda.csv", index=False)
    return R.drop(columns=[c for c in R if c.startswith("rb_") and c.rsplit("_", 1)[1] in {str(l) for l in LAMS}] + ["ds"])


def summarise(R):
    R = lodo_lambda(R)
    reg_cols = [c for c in R.columns if not c.startswith(("rho_", "top1_")) and c not in
                ("setting", "task", "coll", "family", "n_train", "n_bin", "share", "p_free", "ho_deb", "ho_deb_h")]
    s1 = R.groupby(["setting", "coll"])[reg_cols].mean().T.round(2)
    s2 = R.groupby(["setting", "n_bin"], observed=True)[reg_cols].mean().T.round(2)
    rho = R.groupby(["setting", "coll"])[[c for c in R if c.startswith(("rho_", "top1_"))]].mean().T.round(3)
    s1.to_csv(f"{A}/v9_regret_summary.csv"); s2.to_csv(f"{A}/v9_regret_by_n.csv"); rho.to_csv(f"{A}/v9_rho_summary.csv")
    tests = []
    pairs = [("ltr_lambdarank", "ltr_reg"), ("ltr_lr_regret", "ltr_reg"), ("ltr_xendcg", "ltr_reg"), ("ltr_lr_regret", "train_err"),
             ("gate_free", "E_all"), ("gate_ho", "E_all"), ("gate_oracle", "E_all"), ("soft_free", "E_all"), ("soft_ho", "E_all"),
             ("gate_free", "train_err"), ("gate_ho_h", "E_all_h"), ("gate_free_h", "E_all_h"),
             ("eb_tr_refit", "ho_refit"), ("eb_meta_refit", "ho_refit"), ("eb_both_refit", "ho_refit"), ("eb_both_refit", "cv_refit"),
             ("eb_tr_norefit", "ho_norefit"), ("eb_meta_norefit", "ho_norefit"), ("eb_both_norefit", "ho_norefit"),
             ("eb_both_norefit", "cv_ens"), ("eb_tr_norefit", "cv_ens"), ("ebcv_both_refit", "cv_refit"), ("ebcv_both_ens", "cv_ens"),
             ("ho80_measures_only_tr", "ho_norefit"),
             ("rb_tr_ho_refit", "ho_refit"), ("rb_meta_ho_refit", "ho_refit"), ("rb_tr_ho_norefit", "ho_norefit"),
             ("rb_meta_ho_norefit", "ho_norefit"), ("rb_tr_cv_refit", "cv_refit"), ("rb_meta_cv_refit", "cv_refit"),
             ("rb_tr_cv_ens", "cv_ens"), ("rb_meta_cv_ens", "cv_ens"), ("rb_meta_ho_norefit", "cv_ens"), ("rb_meta_ho_refit", "cv_refit"),
             ("gate_free", "E_fit"), ("gate_ho", "E_fit")]
    for (st, coll), g in R.groupby(["setting", "coll"]):
        for a, b in pairs:
            if a in g and b in g:
                x = g[[a, b]].dropna()
                if len(x) >= 5:
                    d = x[b] - x[a]
                    tests.append(dict(setting=st, coll=coll, method=a, versus=b, n=len(x), win=float((d > 0).mean() + 0.5 * (d == 0).mean()),
                                      mean_adv=float(d.mean()), p=float(wilcoxon(d).pvalue) if d.abs().sum() > 0 else np.nan))
    for nb, g in R[R.setting == "within"].groupby("n_bin", observed=True):
        for a, b in (("eb_both_refit", "ho_refit"), ("eb_both_norefit", "ho_norefit"), ("eb_tr_norefit", "ho_norefit"), ("gate_free", "E_all"),
                     ("rb_meta_ho_refit", "ho_refit"), ("rb_meta_ho_norefit", "ho_norefit"), ("rb_tr_ho_norefit", "ho_norefit"), ("gate_ho", "E_all")):
            if a in g and b in g:
                x = g[[a, b]].dropna()
                if len(x) >= 5:
                    d = x[b] - x[a]
                    tests.append(dict(setting="within", coll=str(nb), method=a, versus=b, n=len(x), win=float((d > 0).mean() + 0.5 * (d == 0).mean()),
                                      mean_adv=float(d.mean()), p=float(wilcoxon(d).pvalue) if d.abs().sum() > 0 else np.nan))
    W = pd.DataFrame(tests); W.to_csv(f"{A}/v9_tests.csv", index=False)
    w = R[(R.setting == "within") & R.E_all.notna()].assign(gap=lambda x: x.share > 0.5)
    gr = w.groupby(["coll", "gap"])[["E_all", "E_fit", "E_gap", "gate_free", "gate_ho", "gate_oracle", "soft_free", "train_err", "ho_refit"]].mean().round(2)
    gr["tasks"] = w.groupby(["coll", "gap"]).size(); gr.to_csv(f"{A}/v9_gate_by_regime.csv"); print(gr.to_string())
    acc = w.assign(free_ok=(w.p_free > 0.5) == w.gap, ho_ok=(w.ho_deb > 0.5) == w.gap).groupby("coll")[["free_ok", "ho_ok"]].mean(); print(acc)
    pd.set_option("display.width", 250)
    print(s1.to_string()); print(s2.to_string()); print(rho.to_string()); print(W.round(3).to_string())


def main():
    df = build()
    S = ltr(df) if not os.environ.get("V9_REUSE") else pd.read_csv(f"{A}/v9_ltr_scores.csv")
    SH = shares(df)
    G = gated(df, SH) if not os.environ.get("V9_REUSE") else pd.read_csv(f"{A}/v9_gate_scores.csv")
    R = evaluate(df, S, G, SH)
    summarise(R)


if __name__ == "__main__":
    main()
