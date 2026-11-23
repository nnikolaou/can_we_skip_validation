"""v16 analysis: expressed information V (V2 from disjoint halves; training-data-only thirds variant) and the label-free
consensus criterion of the GLMC/TMLR paper, in the benchmark's collections and regimes.

Outputs (analysis/):
  v16_single.csv   rho / regret within families (per family and pooled) and across families, per collection
  v16_vscv.csv     task-level comparison with CV / hold-out / training error (Wilcoxon)
  v16_interp.csv   inside tasks: interpolating vs non-interpolating candidates (>= 4 each), measures evaluated per side
  v16_regime.csv   by gap-variance share of the task (fit- vs gap-dominated)
  v16_noise.csv    label-noise intervention collection, by injected noise level
  v16_dd.csv       double-descent sweep: rho / regret below, above and over the whole sweep
  v16_costs.csv    cost relative to the family's CV
"""
import glob, os
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

from .v7_analysis import load

A = "analysis"
V = ["v2", "v2r2", "v2tr", "v2s", "v2r2s", "v2trs", "lf", "lftr", "cv2_v16"]
REF = ["cv_err", "holdout20", "train_err", "train_nll", "flip_rate_s03", "neg_margin_mean", "dof", "rand_label_fit"]
ALPH = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
DEC = {c: i for i, c in enumerate(ALPH)}
MIN = 6


def dec(s):
    return np.array([DEC[c] for c in str(s)[1:]], int) if isinstance(s, str) and s.startswith("p") else None


def regret(s, T):
    s = np.where(np.isnan(s), np.inf, np.asarray(s, float))
    if not np.isfinite(s).any():
        return np.nan
    sel = np.isclose(s, s.min(), rtol=0, atol=1e-12)
    return 100 * (T[sel].mean() - T.min())


def consensus(g, a, b, f, weights=None):
    """Label-free criterion LF_j = D_j + pi_j (1 - (K-1)/K D_j) over the candidates of one task."""
    P = [(dec(x), dec(y), dec(z)) for x, y, z in zip(g[a], g[b], g[f])]
    if any(p is None for t in P for p in t) or len({len(t[0]) for t in P}) != 1:
        return np.full(len(g), np.nan)
    A_ = np.array([t[0] for t in P]); B_ = np.array([t[1] for t in P]); F_ = np.array([t[2] for t in P])
    K = int(max(A_.max(), B_.max(), F_.max())) + 1
    mode = np.where(A_ == B_, A_, F_)                       # modal prediction of 2 copies, ties broken by the full model
    pi = 0.5 * (A_ != B_).mean(1)                           # mean off-mode probability (R = 2)
    w = np.ones(len(g)) if weights is None else np.asarray(weights, float)
    votes = np.zeros((K, mode.shape[1]))
    for j in range(len(g)):
        votes[mode[j], np.arange(mode.shape[1])] += w[j]
    c = votes.argmax(0)
    D = (mode != c).mean(1)
    return D + pi * (1 - (K - 1) / K * D)


def base_frames():
    o = load("results").merge(load("results_addon")[["dataset", "family", "config_id", "holdout20"]], on=["dataset", "family", "config_id"], how="left")
    return {"main": pd.concat([o.assign(coll="internal"), load("results_pmlb").assign(coll="internal"),
                               load("results_external").assign(coll="external")], ignore_index=True),
            "fixedloss": load("results_fixedloss").assign(coll="fixedloss"), "noise": load("results_noise").assign(coll="noise"),
            "cnn": load("results_cnn").assign(coll="cnn_tasks"), "cnn_fixedloss": load("results_cnn_fixedloss").assign(coll="cnn_fixedloss")}


def data():
    B = base_frames()
    src = {"main": "results_v16", "fixedloss": "results_v16_fixedloss", "noise": "results_v16_noise", "cnn": "results_v16_cnn",
           "cnn_fixedloss": "results_v16_cnn_fixedloss"}
    parts = []
    for k, d in src.items():
        v = load(d)
        if not len(v):
            continue
        keep = ["dataset", "family", "config_id"] + [c for c in v.columns if c in V or c.startswith("p2") or c.startswith("p3")
                                                     or c in ("t_v2", "t_v2r2", "t_v2tr")]
        b = B[k].drop(columns=[c for c in B[k].columns if c in V], errors="ignore")
        parts.append(b.merge(v[keep], on=["dataset", "family", "config_id"], how="inner"))
    df = pd.concat(parts, ignore_index=True)
    df["task"] = df.dataset + "/" + df.family
    # label-free collapse screen: entropy of the full model's predicted classes on the unlabelled pool; a candidate whose
    # predictions collapse (< half the largest such entropy among all candidates on the dataset) predicts (nearly) one
    # class at fresh inputs, i.e. has large modal bias, which V cannot see. v2s / v2r2s rank such candidates last.
    def hpred(x):
        p = dec(x)
        if p is None:
            return np.nan
        q = np.bincount(p) / len(p); q = q[q > 0]
        return float(-(q * np.log2(q)).sum())
    df["hpred"] = df.p2f.map(hpred) if "p2f" in df else np.nan
    hmax = df.groupby(["coll", "dataset"]).hpred.transform("max")
    df["collapsed"] = df.hpred < 0.5 * hmax
    for m in ("v2", "v2r2", "v2tr"):
        df[m + "s"] = np.where(df.collapsed, df[m] + 10, df[m])
    # consensus criteria within each task (pool and thirds versions)
    df["lf"] = np.nan; df["lftr"] = np.nan; df["lf_x"] = np.nan; df["lftr_x"] = np.nan
    for t, g in df.groupby(["coll", "task"]):
        df.loc[g.index, "lf"] = consensus(g, "p2a", "p2b", "p2f")
        df.loc[g.index, "lftr"] = consensus(g, "p3a", "p3b", "p3f")
    for (coll, ds), g in df[df.coll.isin(["internal", "external"])].groupby(["coll", "dataset"]):
        w = 1.0 / g.family.map(g.family.value_counts())          # one vote per family
        df.loc[g.index, "lf_x"] = consensus(g, "p2a", "p2b", "p2f", w.values)
        df.loc[g.index, "lftr_x"] = consensus(g, "p3a", "p3b", "p3f", w.values)
    return df


def scores(d, meas, group="task"):
    rows = []
    for t, g in d.groupby(group):
        T = g.test_err.values
        if len(g) < MIN or np.std(T) < 1e-9:
            continue
        for m in meas:
            if m not in g or g[m].notna().mean() < 0.9 or g[m].std() == 0:
                continue
            rows.append(dict(task=t, family=g.family.iloc[0] if group == "task" else "ALL", measure=m,
                             rho=spearmanr(g[m], T, nan_policy="omit").correlation, regret=regret(g[m].values, T)))
    return pd.DataFrame(rows)


def summarize(sc):
    return sc.groupby(["family", "measure"]).agg(rho=("rho", "mean"), regret=("regret", "mean"), n=("rho", "size")).reset_index()


def single(df):
    out = []
    for coll, d in df.groupby("coll"):
        meas = [m for m in V + REF if m in d]
        sc = scores(d, meas)
        if not len(sc):
            continue
        s = summarize(sc); s["coll"] = coll; s["setting"] = "within"; out.append(s)
        p = sc.groupby("measure").agg(rho=("rho", "mean"), regret=("regret", "mean"), n=("rho", "size")).reset_index()
        p["family"] = "ALL(within)"; p["coll"] = coll; p["setting"] = "within-pooled"; out.append(p)
        if coll in ("internal", "external"):
            dx = d.assign(task=d.dataset + "/ALL", family="ALL", lf=d.lf_x, lftr=d.lftr_x)
            sx = summarize(scores(dx, [m for m in meas if dx[m].notna().mean() > 0.9])); sx["coll"] = coll; sx["setting"] = "cross"; out.append(sx)
    o = pd.concat(out, ignore_index=True); o.to_csv(f"{A}/v16_single.csv", index=False)
    return o


def vs(df):
    rows = []
    for coll, d in df.groupby("coll"):
        for setting in ("within", "cross"):
            if setting == "cross":
                if coll not in ("internal", "external"):
                    continue
                d2 = d.assign(task=d.dataset + "/ALL", family="ALL", lf=d.lf_x, lftr=d.lftr_x)
            else:
                d2 = d
            sc = scores(d2, [m for m in V + REF if m in d2])
            if not len(sc):
                continue
            R = sc.pivot_table(index="task", columns="measure", values="rho"); G = sc.pivot_table(index="task", columns="measure", values="regret")
            for m in V:
                for ref in ("cv_err", "holdout20", "train_err"):
                    if m not in R or ref not in R:
                        continue
                    j = R[[m, ref]].dropna(); k = G[[m, ref]].dropna()
                    if len(j) < 5:
                        continue
                    dr, dg = j[m] - j[ref], k[m] - k[ref]
                    rows.append(dict(coll=coll, setting=setting, measure=m, ref=ref, n=len(j), rho=j[m].mean(), rho_ref=j[ref].mean(),
                                     regret=k[m].mean(), regret_ref=k[ref].mean(), win=(dr > 0).mean(),
                                     p_rho=wilcoxon(dr).pvalue if dr.abs().sum() > 0 else np.nan,
                                     p_regret=wilcoxon(dg).pvalue if dg.abs().sum() > 0 else np.nan))
    o = pd.DataFrame(rows); o.to_csv(f"{A}/v16_vscv.csv", index=False)
    return o


def interp(df, mn=4):
    """Inside tasks: measures among interpolating candidates (training error 0) and among the others."""
    rows = []
    d = df[df.coll.isin(["internal", "external", "cnn_tasks", "noise"])]
    for (coll, t), g in d.groupby(["coll", "task"]):
        ip = g.train_err == 0
        if ip.sum() < mn or (~ip).sum() < mn:
            continue
        for side, h in (("interp", g[ip]), ("non-interp", g[~ip])):
            T = h.test_err.values
            if np.std(T) == 0:
                continue
            for m in V + REF:
                if m in h and h[m].notna().all() and h[m].std() > 0:
                    rows.append(dict(coll=coll, task=t, family=g.family.iloc[0], side=side, measure=m,
                                     rho=spearmanr(h[m], T).correlation, regret=regret(h[m].values, T)))
    r = pd.DataFrame(rows)
    s = r.groupby(["side", "measure"]).agg(rho=("rho", "mean"), regret=("regret", "mean"), n=("rho", "size")).reset_index()
    tests = []
    for side, h in r.groupby("side"):
        P = h.pivot_table(index="task", columns="measure", values="rho"); Q = h.pivot_table(index="task", columns="measure", values="regret")
        for m in V:
            for ref in ("cv_err", "holdout20", "train_nll", "flip_rate_s03"):
                if m in P and ref in P:
                    j = P[[m, ref]].dropna(); k = Q[[m, ref]].dropna()
                    if len(j) >= 5 and (j[m] - j[ref]).abs().sum() > 0:
                        tests.append(dict(side=side, measure=m, ref=ref, n=len(j), rho=j[m].mean(), rho_ref=j[ref].mean(),
                                          regret=k[m].mean(), regret_ref=k[ref].mean(), p_rho=wilcoxon(j[m] - j[ref]).pvalue,
                                          p_regret=wilcoxon(k[m] - k[ref]).pvalue if (k[m] - k[ref]).abs().sum() > 0 else np.nan))
    s.to_csv(f"{A}/v16_interp.csv", index=False); pd.DataFrame(tests).to_csv(f"{A}/v16_interp_tests.csv", index=False)
    by_fam = r.groupby(["side", "family", "measure"]).agg(rho=("rho", "mean"), n=("rho", "size")).reset_index()
    by_fam.to_csv(f"{A}/v16_interp_family.csv", index=False)
    return s, pd.DataFrame(tests)


def interp_cross(df, mn=4):
    """Paper's setting: choose among interpolating candidates of ALL families on one dataset (cross-family pool restricted
    to candidates with zero training error; at least `mn` candidates from at least two families)."""
    rows = []
    d = df[df.coll.isin(["internal", "external", "noise"])]
    for (coll, ds), g in d.groupby(["coll", "dataset"]):
        h = g[g.train_err == 0]
        if len(h) < mn or h.family.nunique() < 2 or h.test_err.std() == 0:
            continue
        h = h.copy()
        w = 1.0 / h.family.map(h.family.value_counts())
        h["lf_i"] = consensus(h, "p2a", "p2b", "p2f", w.values)       # consensus among the interpolators only
        h["lftr_i"] = consensus(h, "p3a", "p3b", "p3f", w.values)
        T = h.test_err.values
        for m in V + ["lf_x", "lftr_x", "lf_i", "lftr_i"] + REF:
            if m in h and h[m].notna().all() and h[m].std() > 0:
                rows.append(dict(coll=coll, dataset=ds, m=len(h), fams=h.family.nunique(), measure=m, rho=spearmanr(h[m], T).correlation,
                                 regret=regret(h[m].values, T)))
    r = pd.DataFrame(rows)
    if not len(r):
        return r, r
    s = r.groupby(["coll", "measure"]).agg(rho=("rho", "mean"), regret=("regret", "mean"), n=("rho", "size")).reset_index()
    tests = []
    for coll, h in list(r.groupby("coll")) + [("all", r)]:
        P = h.pivot_table(index=["coll", "dataset"], columns="measure", values="rho"); Q = h.pivot_table(index=["coll", "dataset"], columns="measure", values="regret")
        for m in ["v2", "v2r2", "v2tr", "v2s", "v2r2s", "v2trs", "lf_i", "lftr_i", "lf_x"]:
            for ref in ("cv_err", "holdout20", "cv2_v16"):
                if m in P and ref in P:
                    j = P[[m, ref]].dropna(); k = Q[[m, ref]].dropna()
                    if len(j) >= 5 and (k[m] - k[ref]).abs().sum() > 0:
                        tests.append(dict(coll=coll, measure=m, ref=ref, n=len(j), rho=j[m].mean(), rho_ref=j[ref].mean(), regret=k[m].mean(),
                                          regret_ref=k[ref].mean(), p_rho=wilcoxon(j[m] - j[ref]).pvalue if (j[m] - j[ref]).abs().sum() > 0 else np.nan,
                                          p_regret=wilcoxon(k[m] - k[ref]).pvalue))
    s.to_csv(f"{A}/v16_interp_cross.csv", index=False); pd.DataFrame(tests).to_csv(f"{A}/v16_interp_cross_tests.csv", index=False)
    return s, pd.DataFrame(tests)


def regime(df):
    rows = []
    for (coll, t), g in df[df.coll.isin(["internal", "external"])].groupby(["coll", "task"]):
        if len(g) < MIN or g.test_err.std() == 0:
            continue
        G = g.test_err - g.train_err; sh = G.var() / (G.var() + g.train_err.var() + 1e-12)
        fi = (g.train_err == 0).mean()
        for m in V + REF:
            if m in g and g[m].notna().mean() >= 0.9 and g[m].std() > 0:
                rows.append(dict(task=t, measure=m, share=sh, frac_interp=fi, rho=spearmanr(g[m], g.test_err, nan_policy="omit").correlation,
                                 regret=regret(g[m].values, g.test_err.values)))
    r = pd.DataFrame(rows)
    r["regime"] = np.where(r.share > 0.5, "gap-dominated", "fit-dominated")
    r["interp_group"] = pd.cut(r.frac_interp, [-0.01, 0.0, 0.5, 0.999, 1.0], labels=["none", "<=half", ">half", "all"])
    s = pd.concat([r.groupby(["regime", "measure"]).agg(rho=("rho", "mean"), regret=("regret", "mean"), n=("rho", "size")).reset_index().rename(columns={"regime": "group"}),
                   r.groupby(["interp_group", "measure"], observed=True).agg(rho=("rho", "mean"), regret=("regret", "mean"), n=("rho", "size")).reset_index().rename(columns={"interp_group": "group"})])
    s.to_csv(f"{A}/v16_regime.csv", index=False)
    return s


def noise(df):
    d = df[df.coll == "noise"].copy()
    if not len(d):
        return pd.DataFrame()
    d["level"] = d.dataset.str.extract(r"trnoise(\d+)")[0].astype(float)
    sc = scores(d, [m for m in V + REF if m in d])
    sc["level"] = sc.task.str.extract(r"trnoise(\d+)")[0].astype(float)
    s = sc.groupby(["level", "measure"]).agg(rho=("rho", "mean"), regret=("regret", "mean"), n=("rho", "size")).reset_index()
    s.to_csv(f"{A}/v16_noise.csv", index=False)
    return s


def dd():
    v = load("results_dd_v16")
    if not len(v):
        return pd.DataFrame()
    b = load("results_dd")
    d = b.merge(v[["model", "dataset", "noise", "seed", "width", "v2", "v2r2", "v2tr", "cv2_v16"]], on=["model", "dataset", "noise", "seed", "width"])
    rows = []
    for (mdl, ds, nz, sd), g in d.groupby(["model", "dataset", "noise", "seed"]):
        g = g.sort_values("width")
        over = g.params_per_nC >= 1          # interpolation threshold, as in gm.dd_analysis
        for side, h in (("all", g), ("under", g[~over]), ("over", g[over])):
            T = h.test_err.values
            if len(h) < 3 or np.std(T) == 0:
                continue
            for m in ["v2", "v2r2", "v2tr", "cv2_v16", "cv_err", "holdout20", "train_err", "flip_rate_s03", "input_sens"]:
                if m in h and h[m].notna().all() and h[m].std() > 0:
                    rows.append(dict(model=mdl, dataset=ds, noise=nz, seed=sd, side=side, measure=m, rho=spearmanr(h[m], T).correlation,
                                     regret=regret(h[m].values, T)))
    r = pd.DataFrame(rows)
    s = r.groupby(["model", "noise", "side", "measure"]).agg(rho=("rho", "mean"), regret=("regret", "mean"), n=("rho", "size")).reset_index()
    s.to_csv(f"{A}/v16_dd.csv", index=False)
    return s


def poison_v16():
    """Expressed information when the training data are poisoned (results_poison: clean / boundary flips / class flips /
    backdoor); target = CLEAN test error. Compared with CV and hold-out on the poisoned data and a clean validation set."""
    v = load("results_v16_poison"); b = load("results_poison")
    if not len(v):
        return pd.DataFrame(), pd.DataFrame()
    keep = ["dataset", "family", "config_id"] + [c for c in v.columns if c in ("v2", "v2r2", "v2tr", "cv2_v16") or c[:2] in ("p2", "p3")]
    d = b.merge(v[keep], on=["dataset", "family", "config_id"], how="inner")
    d["attack"] = d.dataset.str.split("__").str[1]; d["task"] = d.dataset + "/" + d.family
    def hp(x):
        p = dec(x); q = np.bincount(p) / len(p); q = q[q > 0]; return float(-(q * np.log2(q)).sum())
    d["hpred"] = d.p2f.map(hp); hmax = d.groupby("dataset").hpred.transform("max"); col = d.hpred < 0.5 * hmax
    for m in ("v2", "v2r2"):
        d[m + "s"] = np.where(col, d[m] + 10, d[m])
    d["lf"] = np.nan
    for t, g in d.groupby("task"):
        d.loc[g.index, "lf"] = consensus(g, "p2a", "p2b", "p2f")
    M = ["v2", "v2r2", "v2s", "v2r2s", "lf", "cv2_v16", "cv_err", "holdout20", "clean_val_err", "train_err"]
    rows, tests = [], []
    for (att, setting), _ in [((a, s_), None) for a in sorted(d.attack.unique()) for s_ in ("within", "interp-cross")]:
        dd_ = d[d.attack == att]
        if setting == "within":
            sc = scores(dd_, [m for m in M if m in dd_])
        else:
            parts = []
            for ds, g in dd_.groupby("dataset"):
                h = g[g.train_err == 0]
                if len(h) >= 4 and h.family.nunique() >= 2 and h.test_err.std() > 0:
                    parts.append(h.assign(task=ds + "/interp"))
            if not parts:
                continue
            sc = scores(pd.concat(parts), [m for m in M if m in dd_], group="task")
        if not len(sc):
            continue
        for m, g in sc.groupby("measure"):
            rows.append(dict(attack=att, setting=setting, measure=m, rho=g.rho.mean(), regret=g.regret.mean(), n=len(g)))
        R = sc.pivot_table(index="task", columns="measure", values="rho"); G = sc.pivot_table(index="task", columns="measure", values="regret")
        for m in ("v2s", "v2r2s", "lf"):
            for ref in ("cv_err", "clean_val_err", "holdout20", "cv2_v16"):
                if m in R and ref in R:
                    j = R[[m, ref]].dropna(); k = G[[m, ref]].dropna()
                    if len(j) >= 5:
                        tests.append(dict(attack=att, setting=setting, measure=m, ref=ref, n=len(j), rho=j[m].mean(), rho_ref=j[ref].mean(),
                                          regret=k[m].mean(), regret_ref=k[ref].mean(),
                                          p_rho=wilcoxon(j[m] - j[ref]).pvalue if (j[m] - j[ref]).abs().sum() > 0 else np.nan,
                                          p_regret=wilcoxon(k[m] - k[ref]).pvalue if (k[m] - k[ref]).abs().sum() > 0 else np.nan))
    r, t = pd.DataFrame(rows), pd.DataFrame(tests)
    r.to_csv(f"{A}/v16_poison.csv", index=False); t.to_csv(f"{A}/v16_poison_tests.csv", index=False)
    return r, t


def costs(df):
    d = df[df.t_cv_err.notna() & (df.t_cv_err > 0) & df.coll.isin(["internal", "external", "cnn_tasks"])]
    rows = []
    for c in ("t_v2", "t_v2r2", "t_v2tr"):
        for fam, g in list(d.groupby("family")) + [("ALL", d)]:
            r = g[c] / g.t_cv_err
            rows.append(dict(cost_of=c, family=fam, median_ratio=r.median(), sum_ratio=g[c].sum() / g.t_cv_err.sum(), n=len(g)))
    o = pd.DataFrame(rows); o.to_csv(f"{A}/v16_costs.csv", index=False)
    return o


def main():
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 400)
    df = data(); print(len(df), "candidates")
    s = single(df)
    print(s[s.setting != "within"].pivot_table(index="measure", columns=["setting", "coll"], values="rho").round(2).to_string())
    print(vs(df).round(3).to_string())
    a, t = interp(df); print(a.pivot_table(index="measure", columns="side", values=["rho", "regret"]).round(2).to_string()); print(t.round(3).to_string())
    ic, it = interp_cross(df)
    if len(ic):
        print(ic.pivot_table(index="measure", columns="coll", values=["rho", "regret"]).round(2).to_string()); print(it.round(3).to_string())
    print(regime(df).pivot_table(index="measure", columns="group", values="rho").round(2).to_string())
    print(noise(df).pivot_table(index="measure", columns="level", values="rho").round(2).to_string() if (df.coll == "noise").any() else "")
    x = dd()
    if len(x):
        print(x.pivot_table(index=["model", "noise", "measure"], columns="side", values=["rho", "regret"]).round(2).to_string())
    print(costs(df).round(2).to_string())
    pr, pt = poison_v16()
    if len(pr):
        print(pr.pivot_table(index="measure", columns=["setting", "attack"], values=["rho", "regret"]).round(2).to_string()); print(pt.round(3).to_string())


if __name__ == "__main__":
    main()
