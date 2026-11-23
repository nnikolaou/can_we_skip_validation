"""Meta-models over the FULL measure set (every measure round), after the Tier 1-3 coverage runs.

Same protocol as the meta-models of the main study (Section "Meta-models"): features are within-task ranks of the measures
(NaN -> 0.5), target the within-task rank of test error; internal data (49 datasets) leave-one-dataset-out; external data
(18 datasets) scored by a model trained on all internal data (these models are not among the artefacts frozen for the
external test). Five training seeds: stochastic families (rf, gbm, mlp, cnn) from each seed, deterministic families from
seed 0; per-task seed means.

Settings
  cross   one task per dataset: all candidates of all families
  within  one task per (dataset, family); one model per family (CNNs: too few datasets, skipped as before)
Feature sets
  first   the 13 measures defined for every family (cross) and, within families, the measures of the original
          runs with >80% coverage in the family -- re-fitted here with the same code, as the reference
  free    every non-resampling measure that needs at most one extra fit of the candidate (as random-label fit and GDF do):
          the primary, training-data-only variant
  all     free + measures that refit each candidate on several subsets or resamples (prequential code length,
          reconstruction size, change sets, memorisation and data values, f-CMI and its bound, expressed information V2,
          the consensus criterion)
Learners: LightGBM (150 trees, as in the main study's frozen models) and a CART regression tree (depth <= 5); plus a
printable depth-3 tree (cross-family) to see which measures a small combination uses.
Outputs analysis_5seed/combo_full_{tasks,summary,tests,rule}.csv
"""
from gm._root import ROOT as _ROOT, TMP as _TMP
import os, sys, glob
import numpy as np, pandas as pd
from scipy.stats import spearmanr, wilcoxon
from sklearn.tree import DecisionTreeRegressor, export_text
import lightgbm as lgb
from .coverage import load, measures, META
from .analyze import measure_cols, load as load_first, RESAMPLING as RES_FIRST, GENERIC
from .v16_analysis import dec
from .v17_consensus import consensus_ref, lf
from .tier1_analysis import regret as regret_pts

R = _ROOT
STO = {"rf", "gbm", "mlp", "cnn"}
KEY = ["dataset", "family", "config_id"]
RESAMP = {"cv_err", "holdout10", "holdout20", "cv2", "cv_sub30", "loo_err", "loo_sq", "oob_err", "gcv", "cp", "preq_err", "lc_extrap",
          "boot632", "boot632p", "boot_loo_err", "fcmi_heldout_err", "cv2_v16", "sub_out_err", "clean_val_err"}
MULTI = {"preq_codelen", "recon_auc", "recon_f95", "recon_f99", "flipchg_auc", "flipchg_neg_f", "remchg_auc", "remchg_neg_f",
         "mem_mean", "mem_frac50", "value_negfrac", "value_gini", "fcmi", "fcmi_bound", "fcmi_bound_err", "v2", "v2r2", "v2tr",
         "consensus_v2"}
NONMEAS = {"test_err", "test_nll", "gen_gap", "test_err_shift", "train_err_x", "t_train", "fit_seconds", "t_specific", "consensus_v2"}
GEN13 = [m for m in GENERIC if m not in RES_FIRST]


def first_round_measures():
    df = load_first()
    return [m for m in measure_cols(df) if m not in RES_FIRST and not m.startswith("t_") and m not in NONMEAS]


def v16_codes(seed):
    """p2a/p2b/p2f codes per candidate: deterministic families from results_v16, stochastic ones from the seed's v16 run."""
    def rd(d):
        fs = glob.glob(f"{R}/{d}/*.csv")
        return pd.concat([pd.read_csv(f, dtype={"p2a": str, "p2b": str, "p2f": str}, usecols=lambda c: c in KEY + ["p2a", "p2b", "p2f"])
                          for f in fs], ignore_index=True) if fs else pd.DataFrame()
    b = rd("results_v16")
    if seed > 0:
        s = rd(f"results_seeds2/v16_s{seed}")
        b = pd.concat([b[~b.family.isin(STO)], s[s.family.isin(STO)]], ignore_index=True) if len(s) else b
    for k in KEY:
        b[k] = b[k].astype(str)
    return b.drop_duplicates(KEY)


def add_consensus(df, codes):
    d = df.merge(codes, on=KEY, how="left")
    d["cons_task"] = np.nan; d["cons_ds"] = np.nan
    for col, keys in (("cons_task", ["dataset", "family"]), ("cons_ds", ["dataset"])):
        for _, g in d.groupby(keys):
            P = [(dec(a), dec(b), dec(f)) for a, b, f in zip(g.p2a, g.p2b, g.p2f)]
            ok = [i for i, t in enumerate(P) if all(p is not None for p in t)]
            if len(ok) < 3 or len({len(P[i][0]) for i in ok}) != 1:
                continue
            A_ = np.array([P[i][0] for i in ok]); B_ = np.array([P[i][1] for i in ok]); F_ = np.array([P[i][2] for i in ok])
            M = np.where(A_ == B_, A_, F_); pis = 0.5 * (A_ != B_).mean(1); K = int(M.max()) + 1
            d.loc[g.index[ok], col] = lf(M, pis, consensus_ref(M, K, "cand"), K)
    return d.drop(columns=["p2a", "p2b", "p2f"])


def frames(seed):
    F0 = load(0); FS = F0 if seed == 0 else load(seed)
    codes = v16_codes(seed)
    out = {}
    for c in ("internal", "external"):
        f0 = F0[c]
        f = f0 if seed == 0 else pd.concat([f0[~f0.family.isin(STO)], FS[c][FS[c].family.isin(STO)]], ignore_index=True)
        for k in KEY:
            f[k] = f[k].astype(str)
        f = f.drop(columns=["consensus_v2"], errors="ignore")
        out[c] = add_consensus(f.reset_index(drop=True), codes)
    return out, measures(F0)


def rk(x):
    x = pd.to_numeric(pd.Series(x), errors="coerce")
    r = x.rank(); n = x.notna().sum()
    return ((r - 1) / max(n - 1, 1)).values


def X_(g, fs):
    return np.column_stack([np.nan_to_num(rk(g[f]), nan=0.5) if f in g else np.full(len(g), 0.5) for f in fs])


def learners(setting):
    return {"lgbm": lambda: lgb.LGBMRegressor(n_estimators=150, learning_rate=0.05, num_leaves=8 if setting == "cross" else 4,
                                               min_child_samples=20, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                                               verbose=-1, n_jobs=1, random_state=0),
            "cart": lambda: DecisionTreeRegressor(max_depth=5, min_samples_leaf=30, random_state=0)}


def run_pool(tasks_int, tasks_ext, fs, setting, pool, fset, seed, rows):
    for lname, mk in learners(setting).items():
        dsets = sorted({g.dataset.iloc[0] for _, g in tasks_int})
        def fit(tr):
            X = np.vstack([X_(g, fs) for _, g in tr]); y = np.concatenate([rk(g.test_err) for _, g in tr])
            return mk().fit(X, y)
        for ds in dsets:
            tr = [(t, g) for t, g in tasks_int if g.dataset.iloc[0] != ds]
            te = [(t, g) for t, g in tasks_int if g.dataset.iloc[0] == ds]
            m = fit(tr)
            for t, g in te:
                p = m.predict(X_(g, fs)); T = g.test_err.values.astype(float)
                rows.append(dict(seed=seed, coll="internal", setting=setting, pool=pool, fset=fset, learner=lname, task=t,
                                 rho=spearmanr(p, T).correlation if np.std(p) > 0 else 0.0, regret=regret_pts(p, T), nfeat=len(fs)))
        m = fit(tasks_int)
        for t, g in tasks_ext:
            p = m.predict(X_(g, fs)); T = g.test_err.values.astype(float)
            rows.append(dict(seed=seed, coll="external", setting=setting, pool=pool, fset=fset, learner=lname, task=t,
                             rho=spearmanr(p, T).correlation if np.std(p) > 0 else 0.0, regret=regret_pts(p, T), nfeat=len(fs)))


def refs(tasks, setting, pool, seed, rows, coll):
    for t, g in tasks:
        T = g.test_err.values.astype(float)
        for nm, col in (("CV", "cv_err"), ("training error", "train_err"), ("training NLL", "train_nll")):
            if col in g and g[col].notna().mean() > 0.9:
                x = pd.to_numeric(g[col], errors="coerce").fillna(g[col].median()).values
                rows.append(dict(seed=seed, coll=coll, setting=setting, pool=pool, fset="ref", learner=nm, task=t,
                                 rho=spearmanr(x, T).correlation if np.std(x) > 0 else 0.0, regret=regret_pts(x, T), nfeat=1))


def main():
    seeds = [int(s) for s in os.environ.get("COMBO_SEEDS", "0,1,2,3,4").split(",")]
    FIRST = set(first_round_measures())
    rows, rule = [], []
    for S in seeds:
        fr, M = frames(S)
        cand = [m for m in M if m not in RESAMP and m not in NONMEAS and not m.startswith("t_") and m not in META] + ["cons_task", "cons_ds"]
        for setting in ("cross", "within"):
            I = fr["internal"]; E = fr["external"]
            if setting == "cross":
                I = I.assign(task=I.dataset + "/ALL", fam="ALL"); E = E.assign(task=E.dataset + "/ALL", fam="ALL")
                pools = {"ALL": (I, E)}
            else:
                I = I.assign(task=I.dataset + "/" + I.family, fam=I.family); E = E.assign(task=E.dataset + "/" + E.family, fam=E.family)
                pools = {f: (I[I.fam == f], E[E.fam == f]) for f in sorted(I.fam.unique()) if I[I.fam == f].dataset.nunique() >= 10}
            for pool, (Ip, Ep) in pools.items():
                ti = [(t, g) for t, g in Ip.groupby("task") if len(g) >= 6 and g.test_err.std() > 0]
                te = [(t, g) for t, g in Ep.groupby("task") if len(g) >= 6 and g.test_err.std() > 0]
                cov = lambda m: Ip[m].notna().mean() if m in Ip else 0
                cons = "cons_ds" if setting == "cross" else "cons_task"
                elig = [m for m in cand if cov(m) > 0.8 and m not in ("cons_task", "cons_ds")]
                fs_first = [m for m in GEN13 if m in Ip] if setting == "cross" else [m for m in FIRST if m in Ip and cov(m) > 0.8]
                fs_free = fs_first + [m for m in elig if m not in MULTI and m not in fs_first]
                fs_all = fs_free + [m for m in elig if m in MULTI] + ([cons] if cov(cons) > 0.8 else [])
                for fset, fs in (("first", fs_first), ("free", fs_free), ("all", fs_all)):
                    run_pool(ti, te, fs, setting, pool, fset, S, rows)
                refs(ti, setting, pool, S, rows, "internal"); refs(te, setting, pool, S, rows, "external")
                if setting == "cross":
                    for fset, fs in (("first", fs_first), ("free", fs_free), ("all", fs_all)):
                        X = np.vstack([X_(g, fs) for _, g in ti]); y = np.concatenate([rk(g.test_err) for _, g in ti])
                        tr = DecisionTreeRegressor(max_depth=3, min_samples_leaf=50, random_state=0).fit(X, y)
                        used = [fs[i] for i in sorted(set(tr.tree_.feature[tr.tree_.feature >= 0]))]
                        rule.append(dict(seed=S, fset=fset, nfeat=len(fs), used=" ".join(used), tree=export_text(tr, feature_names=list(fs))))
                print(S, setting, pool, {k: len(v) for k, v in (("first", fs_first), ("free", fs_free), ("all", fs_all))}, flush=True)
        pd.DataFrame([r for r in rows if r["seed"] == S]).to_csv(f"{R}/analysis_5seed/combo_full_tasks_s{S}.csv", index=False)
        pd.DataFrame([r for r in rule if r["seed"] == S]).to_csv(f"{R}/analysis_5seed/combo_full_rule_s{S}.csv", index=False)
        print("SEED DONE", S, flush=True)


def summarise():
    L = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{R}/analysis_5seed/combo_full_tasks_s*.csv"))], ignore_index=True)
    rule = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{R}/analysis_5seed/combo_full_rule_s*.csv"))], ignore_index=True)
    print("seeds", sorted(L.seed.unique()))
    P = L.groupby(["coll", "setting", "pool", "fset", "learner", "task"]).agg(rho=("rho", "mean"), regret=("regret", "mean"), nfeat=("nfeat", "mean")).reset_index()
    P.to_csv(f"{R}/analysis_5seed/combo_full_tasks.csv", index=False)
    P["grp"] = np.where(P.setting == "cross", "cross", "within")
    Sm = P.groupby(["coll", "grp", "fset", "learner"]).agg(rho=("rho", "mean"), regret=("regret", "mean"), n=("task", "size"), nfeat=("nfeat", "mean")).reset_index()
    Sm.to_csv(f"{R}/analysis_5seed/combo_full_summary.csv", index=False)
    tests = []
    for (coll, grp, ln), h in P[P.fset != "ref"].groupby(["coll", "grp", "learner"]):
        W = h.pivot_table(index="task", columns="fset", values="rho"); G = h.pivot_table(index="task", columns="fset", values="regret")
        ref = P[(P.coll == coll) & (P.grp == grp) & (P.fset == "ref")]
        for a, b in (("free", "first"), ("all", "free"), ("all", "first")):
            if a in W and b in W:
                j = W[[a, b]].dropna(); k = G[[a, b]].dropna()
                tests.append(dict(coll=coll, grp=grp, learner=ln, a=a, b=b, n=len(j), rho_a=j[a].mean(), rho_b=j[b].mean(),
                                  p_rho=wilcoxon(j[a] - j[b]).pvalue if (j[a] - j[b]).abs().sum() > 0 else np.nan,
                                  reg_a=k[a].mean(), reg_b=k[b].mean(), p_reg=wilcoxon(k[a] - k[b]).pvalue if (k[a] - k[b]).abs().sum() > 0 else np.nan))
        for a in ("first", "free", "all"):
            for rn in ("CV", "training error", "training NLL"):
                rr = ref[ref.learner == rn].set_index("task"); x = h[h.fset == a].set_index("task")
                j = x[["rho", "regret"]].join(rr[["rho", "regret"]], rsuffix="_r", how="inner")
                if len(j) >= 5:
                    tests.append(dict(coll=coll, grp=grp, learner=ln, a=a, b=rn, n=len(j), rho_a=j.rho.mean(), rho_b=j.rho_r.mean(),
                                      p_rho=wilcoxon(j.rho - j.rho_r).pvalue, reg_a=j.regret.mean(), reg_b=j.regret_r.mean(),
                                      p_reg=wilcoxon(j.regret - j.regret_r).pvalue))
    pd.DataFrame(tests).to_csv(f"{R}/analysis_5seed/combo_full_tests.csv", index=False)
    pd.DataFrame(rule).to_csv(f"{R}/analysis_5seed/combo_full_rule.csv", index=False)
    pd.set_option("display.width", 200)
    print(Sm.round(3).to_string(index=False))


if __name__ == "__main__":
    summarise() if len(sys.argv) > 1 and sys.argv[1] == "summary" else main()
