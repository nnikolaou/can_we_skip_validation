"""v7 analysis: do excess-complexity, reconstruction, change-set, memorisation and data-valuation measures capture
generalization -- alone, or in combination with training error and the other measures?

Collections: internal = original + PMLB; external = the 18 pre-registered external datasets (the new measures were
NOT pre-registered; the external collection serves as a replication set).
"""
import ast, glob, os, re
import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.stats import spearmanr, wilcoxon

from .analyze import task_scores, summarize, GENERIC, RESAMPLING, MIN_MODELS, regret

A = "analysis"
NEW_NOTRAIN = ["glmc_dperp_ref", "glmc_dperp_self", "glmc_frac_ref", "glmc_gated", "proto_frac", "excess_mdl"]
NEW_RETRAIN = ["recon_auc", "recon_f95", "recon_f99", "flipchg_neg_f", "flipchg_auc", "remchg_neg_f", "remchg_auc",
               "mem_mean", "mem_frac50", "value_negfrac", "value_gini"]
RESID_OF = ["recon_auc", "proto_frac", "mem_mean", "flipchg_auc", "remchg_auc", "glmc_dperp_ref", "dof", "rand_label_fit", "gdf"]
NEW = NEW_NOTRAIN + NEW_RETRAIN + [f"excess_{m}" for m in RESID_OF] + ["sub_out_err"]
GEN = [m for m in GENERIC if m not in RESAMPLING]


def load(d):
    fs = [f for f in glob.glob(os.path.join(d, "*.csv")) if os.path.getsize(f) > 5]
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else pd.DataFrame()


def rk(v):
    v = pd.Series(v, dtype=float); r = v.rank(); return ((r - 1) / max(v.notna().sum() - 1, 1)).values


def data():
    v7 = pd.concat([load("results_v7").assign(src="main"), load("results_v7_cnn").assign(src="cnn")], ignore_index=True)
    keep = ["dataset", "family", "config_id", "src"] + [c for c in v7.columns if c in NEW_NOTRAIN + NEW_RETRAIN + ["sub_out_err", "glmc_dim"] or c.startswith("t_")
                                                and c in ("t_glmc", "t_proto", "t_recon", "t_flipchg", "t_remchg", "t_memval")]
    o = load("results").merge(load("results_addon")[["dataset", "family", "config_id", "gdf", "preq_codelen", "holdout20", "cv2", "preq_err"]],
                              on=["dataset", "family", "config_id"], how="left")
    base = pd.concat([o.assign(coll="internal"), load("results_pmlb").assign(coll="internal"), load("results_external").assign(coll="external"),
                      load("results_cnn").assign(coll="cnn_tasks")], ignore_index=True)
    v7 = v7.rename(columns={"t_train": "t_train_v7"}); keep.append("t_train_v7")
    base["src"] = np.where(base.coll == "cnn_tasks", "cnn", "main")
    df = base.merge(v7[keep], on=["dataset", "family", "config_id", "src"], how="inner")
    df["task"] = df.dataset + "/" + df.family
    df["glmc_frac_ref"] = df.glmc_dperp_ref / df.glmc_dim if "glmc_dim" in df else np.nan
    df["excess_mdl"] = df.preq_codelen * np.log(2) - df.train_nll if "preq_codelen" in df else np.nan
    # derived, per task: G-LMC gated by losslessness (train err <= 5%): lossless candidates first, ranked by D_perp;
    # the rest after them, ranked by training error.  Residualised ('excess') complexity given training error.
    parts = []
    for t, g in df.groupby("task"):
        g = g.copy()
        if g.glmc_dperp_ref.notna().all():
            ll = g.train_err <= 0.05
            g["glmc_gated"] = np.where(ll, rk(g.glmc_dperp_ref) if ll.any() else 0, 2 + rk(g.train_err))
        r_tr = rk(g.train_err)
        for m in RESID_OF:
            if m in g and g[m].notna().sum() >= MIN_MODELS and g[m].std() > 0 and np.std(r_tr) > 0:
                r = rk(g[m]); ok = np.isfinite(r)
                b = np.polyfit(r_tr[ok], r[ok], 1); g[f"excess_{m}"] = r - np.polyval(b, r_tr)
        parts.append(g)
    return pd.concat(parts, ignore_index=True)


def single(df):
    rows = []
    for coll in ("internal", "external", "cnn_tasks"):
        d = df[df.coll == coll]
        if not len(d):
            continue
        meas = [m for m in NEW + GEN + ["cv_err", "holdout20", "loo_err", "oob_err"] if m in d and d[m].notna().any()]
        s = summarize(task_scores(d, meas)); s["coll"] = coll; s["setting"] = "within"; rows.append(s)
        pooled = s.groupby("measure").apply(lambda g: pd.Series(dict(mean_rho=np.average(g.mean_rho, weights=g.n_tasks),
                                            mean_regret=np.average(g.mean_regret, weights=g.n_tasks), n_tasks=g.n_tasks.sum()))).reset_index()
        pooled["family"] = "ALL(within)"; pooled["coll"] = coll; pooled["setting"] = "within-pooled"; rows.append(pooled)
        if coll != "cnn_tasks":
            dx = d.assign(task=d.dataset + "/ALL", family="ALL")
            mx = [m for m in meas if dx[m].notna().mean() > 0.95]
            sx = summarize(task_scores(dx, mx)); sx["coll"] = coll; sx["setting"] = "cross"; rows.append(sx)
    out = pd.concat(rows, ignore_index=True); out.to_csv(f"{A}/v7_single.csv", index=False)
    return out


def combos(df, grid=(-2, -1, -0.5, -0.25, 0, 0.25, 0.5, 1, 2)):
    """score = rank(train_err) + lam * rank(M), lam chosen leave-one-dataset-out (internal), applied as is to external."""
    rows = []
    for setting in ("within", "cross"):
        d = df if setting == "within" else df.assign(task=df.dataset + "/ALL", family="ALL")
        tasks = [(t, g) for t, g in d.groupby("task") if len(g) >= MIN_MODELS and g.test_err.std() > 0]
        for m in [x for x in NEW if x in d] + ["dof", "rand_label_fit", "gdf", "flip_rate_s03", "neg_margin_mean", "train_nll"]:
            if m not in d:
                continue
            per = []
            for t, g in tasks:
                if g[m].notna().mean() < 0.9:
                    continue
                rt, rm = rk(g.train_err), np.nan_to_num(rk(g[m]), nan=0.5); T = g.test_err.values
                res = {}
                for lam in grid:
                    s = rt + lam * rm
                    res[lam] = (spearmanr(s, T).correlation if np.std(s) > 0 else 0.0, regret(s, T))
                per.append(dict(task=t, dataset=g.dataset.iloc[0], coll=g.coll.iloc[0], family=g.family.iloc[0], res=res,
                                part=_partial(g[m].values, T, g.train_err.values)))
            if len(per) < 10:
                continue
            P = pd.DataFrame(per); internal = P[P.coll == "internal"]
            chosen = []
            for _, r in P.iterrows():
                tr = internal[internal.dataset != r.dataset]
                lam = max(grid, key=lambda l: np.mean([x[l][0] for x in tr.res])) if len(tr) else 0
                chosen.append(dict(coll=r.coll, family=r.family, lam=lam, rho=r.res[lam][0], regret=100 * r.res[lam][1],
                                   rho_train=r.res[0][0], regret_train=100 * r.res[0][1], partial=r.part))
            C = pd.DataFrame(chosen)
            for coll, g in C.groupby("coll"):
                if coll == "cnn_tasks" and setting == "cross":
                    continue
                pv = wilcoxon(g.rho - g.rho_train).pvalue if (g.rho - g.rho_train).abs().sum() > 0 else np.nan
                rows.append(dict(setting=setting, coll=coll, measure=m, n=len(g), lam_mode=g.lam.mode().iat[0], rho_combo=g.rho.mean(),
                                 rho_train=g.rho_train.mean(), gain=(g.rho - g.rho_train).mean(), p=pv,
                                 regret_combo=g.regret.mean(), regret_train=g.regret_train.mean(), partial_given_train=g.partial.mean()))
    out = pd.DataFrame(rows); out.to_csv(f"{A}/v7_combos.csv", index=False)
    return out


def _partial(m, t, e):
    from scipy.stats import rankdata
    ok = np.isfinite(m) & np.isfinite(t)
    if ok.sum() < MIN_MODELS:
        return np.nan
    m, t, e = (rankdata(v[ok]) for v in (m, t, e))
    if np.std(e) == 0:
        return np.corrcoef(m, t)[0, 1] if np.std(m) > 0 else np.nan
    rm = m - np.polyval(np.polyfit(e, m, 1), e); rt = t - np.polyval(np.polyfit(e, t, 1), e)
    return np.corrcoef(rm, rt)[0, 1] if rm.std() > 0 and rt.std() > 0 else np.nan


def meta(df):
    """Does adding the new families to the meta-model help? LightGBM on within-task ranks, LODO on internal, and
    trained on all internal then applied to external."""
    out = []
    for setting in ("cross", "within"):
        d = df[df.coll.isin(["internal", "external"])]
        d = d.assign(task=d.dataset + "/ALL", family="ALL") if setting == "cross" else d
        base = [m for m in GEN if m in d]; newf = [m for m in NEW_NOTRAIN + NEW_RETRAIN if m in d and d[m].notna().mean() > 0.6]
        tasks = [(t, g) for t, g in d.groupby("task") if len(g) >= MIN_MODELS and g.test_err.std() > 0]
        def X_(g, fs):
            return np.column_stack([np.nan_to_num(rk(g[f]), nan=0.5) if f in g else np.full(len(g), 0.5) for f in fs])
        memf = [m for m in newf if m.startswith(("mem_", "value_"))]; recf = [m for m in newf if m not in memf]
        for lab, fs in (("generic", base), ("generic + new", base + newf), ("generic + reconstruction/change/G-LMC/prototypes", base + recf),
                        ("generic + memorisation/value", base + memf), ("new only", newf), ("training error + new", ["train_err"] + newf),
                        ("generic + 2-fold CV", base + ["cv2"]), ("generic + new + 2-fold CV", base + newf + ["cv2"])):
            if any(f not in d for f in fs):
                continue
            res = []
            dsets = sorted({g.dataset.iloc[0] for _, g in tasks if g.coll.iloc[0] == "internal"})
            def fit(tr):
                X = np.vstack([X_(g, fs) for _, g in tr]); y = np.concatenate([rk(g.test_err) for _, g in tr])
                return lgb.LGBMRegressor(n_estimators=150, learning_rate=0.05, num_leaves=8 if setting == "cross" else 4, min_child_samples=20,
                                         subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1, n_jobs=1, random_state=0).fit(X, y)
            for ds in dsets:      # internal LODO
                tr = [(t, g) for t, g in tasks if g.coll.iloc[0] == "internal" and g.dataset.iloc[0] != ds]
                te = [(t, g) for t, g in tasks if g.coll.iloc[0] == "internal" and g.dataset.iloc[0] == ds]
                mdl = fit(tr)
                for t, g in te:
                    p = mdl.predict(X_(g, fs)); res.append(dict(coll="internal", rho=spearmanr(p, g.test_err).correlation, regret=100 * regret(p, g.test_err.values)))
            mdl = fit([(t, g) for t, g in tasks if g.coll.iloc[0] == "internal"])
            for t, g in tasks:
                if g.coll.iloc[0] == "external":
                    p = mdl.predict(X_(g, fs)); res.append(dict(coll="external", rho=spearmanr(p, g.test_err).correlation, regret=100 * regret(p, g.test_err.values)))
            R = pd.DataFrame(res)
            for coll, g in R.groupby("coll"):
                out.append(dict(setting=setting, features=lab, coll=coll, rho=g.rho.mean(), regret=g.regret.mean(), n=len(g)))
    out = pd.DataFrame(out); out.to_csv(f"{A}/v7_meta.csv", index=False)
    return out


def regime(df):
    """Decomposition check for the new complexity-type measures: do they rank correctly when the gap dominates?"""
    rows = []
    for t, g in df[df.coll != "cnn_tasks"].groupby("task"):
        if len(g) < MIN_MODELS or g.test_err.std() == 0:
            continue
        G = g.test_err - g.train_err; sh = G.var() / (G.var() + g.train_err.var() + 1e-12)
        for m in ["recon_auc", "proto_frac", "mem_mean", "flipchg_auc", "remchg_auc", "glmc_dperp_ref", "value_gini", "dof", "rand_label_fit"]:
            if m in g and g[m].notna().sum() >= MIN_MODELS and g[m].std() > 0:
                rows.append(dict(task=t, measure=m, share=sh, rho=spearmanr(g[m], g.test_err, nan_policy="omit").correlation,
                                 rho_gap=spearmanr(g[m], G, nan_policy="omit").correlation))
    r = pd.DataFrame(rows); r["gap_dominates"] = r.share > 0.5
    s = r.groupby(["measure", "gap_dominates"]).agg(rho=("rho", "mean"), right=("rho", lambda x: (x > 0).mean()),
                                                    rho_gap=("rho_gap", "mean"), n=("rho", "size")).reset_index()
    s.to_csv(f"{A}/v7_regime.csv", index=False)
    return s


def glmc_within_arch(df):
    """G-LMC's claimed scope: within a fixed architecture (same width and depth), among (near-)lossless networks.
    Pairwise ordering accuracy over same-architecture pairs whose test errors differ by >= 1 point."""
    rows = []
    d = df[df.family.isin(["mlp", "cnn"]) & df.glmc_dperp_ref.notna()]
    for t, g in d.groupby("task"):
        cf = [ast.literal_eval(re.sub(r"np\.\w+\(([^)]*)\)", r"\1", c)) for c in g.config]
        arch = [(c.get("width"), c.get("depth")) for c in cf]; T = g.test_err.values
        for lossless_only in (False, True):
            ok = (g.train_err.values <= 0.05) if lossless_only else np.ones(len(g), bool)
            for m in ["glmc_dperp_ref", "glmc_dperp_self", "train_err", "train_nll", "cv_err", "proto_frac", "neg_margin_mean", "flip_rate_s03"]:
                if m not in g:
                    continue
                v = g[m].values.astype(float)
                for i in range(len(g)):
                    for j in range(i + 1, len(g)):
                        if arch[i] == arch[j] and ok[i] and ok[j] and abs(T[i] - T[j]) >= 0.01 and np.isfinite(v[i]) and np.isfinite(v[j]) and v[i] != v[j]:
                            rows.append(dict(coll=g.coll.iloc[0], task=t, lossless_only=lossless_only, measure=m, correct=(v[i] - v[j]) * (T[i] - T[j]) > 0))
    r = pd.DataFrame(rows)
    s = r.groupby(["lossless_only", "measure"]).agg(acc=("correct", "mean"), pairs=("correct", "size"), tasks=("task", "nunique")).reset_index()
    s.to_csv(f"{A}/v7_glmc_arch.csv", index=False)
    return s


def zoo():
    z = pd.read_csv("results_zoo/zoo.csv")
    if "glmc_dperp_ref" not in z:
        return None
    z["glmc_frac_ref"] = z.glmc_dperp_ref / z.glmc_dim; rows = []
    for setting, key in (("all extractors", None), ("same architecture", "arch")):
        for t, g in z.groupby(["target"] + ([key] if key else [])):
            for m in ["glmc_dperp_ref", "glmc_dperp_self", "glmc_frac_ref", "proto_frac", "neg_logme", "ridge_loo", "train_err", "cv_err"]:
                if g[m].std() > 0:
                    rows.append(dict(setting=setting, measure=m, rho=spearmanr(g[m], g.test_err).correlation,
                                     regret=100 * regret(g[m].values, g.test_err.values)))
    s = pd.DataFrame(rows).groupby(["setting", "measure"]).agg(rho=("rho", "mean"), regret=("regret", "mean"), n=("rho", "size")).reset_index()
    s.to_csv(f"{A}/v7_zoo.csv", index=False)
    return s


def costs(df):
    tc = {"t_glmc": "G-LMC", "t_proto": "prototype size", "t_recon": "reconstruction", "t_flipchg": "label-flip change set",
          "t_remchg": "removal change set", "t_memval": "memorisation / value"}
    d = df[df.coll == "internal"]
    ref = d.cv_err.notna()
    cv_time = (5 * d.t_train_v7).where(d.family != "mlp", 3 * d.t_train_v7)
    out = {v: float(d[k].sum() / cv_time.sum()) for k, v in tc.items() if k in d and cv_time is not None}
    pd.Series(out).to_csv(f"{A}/v7_costs.csv"); return out


def main():
    df = data(); print(df.groupby("coll").size().to_dict(), df.task.nunique(), "tasks")
    s = single(df)
    show = ["cv_err", "train_err", "train_nll"] + [m for m in NEW if m in s.measure.unique()] + ["dof", "rand_label_fit", "gdf"]
    for (coll, st), g in s[s.setting.isin(["within-pooled", "cross"])].groupby(["coll", "setting"]):
        print("\n==", coll, st); print(g.set_index("measure").reindex(show)[["mean_rho", "mean_regret", "n_tasks"]].dropna(how="all").round(3).to_string())
    fam = s[(s.setting == "within") & (s.coll == "internal") & s.measure.isin(NEW + ["train_err", "cv_err"])].pivot(index="measure", columns="family", values="mean_rho")
    print(fam.round(2).to_string())
    c = combos(df); print(c.sort_values(["setting", "coll", "gain"], ascending=[True, True, False]).round(3).to_string())
    print(meta(df).round(3).to_string())
    print(regime(df).round(3).to_string())
    print(glmc_within_arch(df).round(3).to_string())
    print(zoo()); print(costs(df))


if __name__ == "__main__":
    main()
