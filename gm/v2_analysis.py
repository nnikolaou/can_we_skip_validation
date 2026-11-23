"""Analyses for the v2 extensions (cost, cheap baselines, seeds, interventions, shift, transfer, cascades,
replication on PMLB). Run after the v2 runs:  python -m gm.v2_analysis  [section ...]
Outputs go to analysis/v2_*.csv.
"""
import glob, os, sys, warnings
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

from .analyze import task_scores, summarize, measure_cols, regret, RESAMPLING, GENERIC, MIN_MODELS

warnings.filterwarnings("ignore")
A = "analysis"
NEW_BASELINES = ["cv_err", "holdout10", "holdout20", "cv2", "cv_sub30", "lc_extrap", "preq_err", "preq_codelen"]
NEW_MEASURES = ["self_influence", "gdf", "aic_gdf", "bic_gdf", "llc"]
RESAMPLING_V2 = set(RESAMPLING) | {"holdout10", "holdout20", "cv2", "cv_sub30", "lc_extrap", "preq_err", "preq_codelen"}


def load(d):
    fs = [f for f in glob.glob(os.path.join(d, "*.csv")) if os.path.getsize(f) > 5]
    if not fs:
        return pd.DataFrame()
    df = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    df["task"] = df.dataset + "/" + df.family
    return df


def merged_original():
    """v1 results joined with the add-on columns computed later on the same models."""
    v1, add = load("results"), load("results_addon")
    if add.empty:
        return v1
    keep = ["dataset", "family", "config_id"] + [c for c in add.columns if c not in v1.columns and c != "task"]
    return v1.merge(add[keep], on=["dataset", "family", "config_id"], how="left")


def all_v2():
    o = merged_original(); o["collection"] = "original"
    p = load("results_pmlb"); p["collection"] = "pmlb"
    return pd.concat([o, p], ignore_index=True)


# ------------------------------------------------------------------ 1. cost-aware evaluation
NN_COST = {"t_nn_norms": ["sum_fro", "log_prod_fro", "log_prod_spec", "log_spec_complexity", "stable_rank_sum",
                          "dist_init", "log_path_norm"],
           "t_nn_margins_fisher_rao": ["log_spec_complexity_over_margin", "log_prod_spec_over_margin",
                                       "log_fro_over_margin", "log_path_over_margin", "fisher_rao"],
           "t_nn_flatness_sharpness": ["log_pacbayes_flat", "log_pacbayes_mag_flat", "log_sharpness"],
           "t_nn_grad_stats_laplace_tic_hessian": ["grad_var", "neg_gsnr", "neg_laplace_logml", "eff_dim_hutch",
                                                   "hess_trace", "hess_top_eig", "tic"],
           "t_nn_ww_alpha": ["ww_alpha", "ww_alpha_hat"], "t_nn_rep_dbi": ["rep_dbi"],
           "t_nn_jacobian_norm": ["jacobian_norm"], "t_nn_training_dynamics": ["sotl", "steps_to_ce01"],
           "t_nn_llc": ["llc"]}
GEN_COST = {"t_fit_stats": ["train_err", "train_nll", "neg_margin10", "neg_margin_mean", "aic", "aicc", "bic", "dof"],
            "t_flip_rate": ["flip_rate_s01", "flip_rate_s03"], "t_input_sens": ["input_sens"],
            "t_rand_label_fit": ["rand_label_fit"], "t_cv_err": ["cv_err"], "t_holdout10": ["holdout10"],
            "t_holdout20": ["holdout20"], "t_cv2": ["cv2"], "t_cv_sub30": ["cv_sub30"],
            "t_prequential": ["preq_err", "preq_codelen", "lc_extrap"], "t_gdf": ["self_influence", "gdf", "aic_gdf", "bic_gdf"]}


def cost_of(df, m):
    for t, ms in {**GEN_COST, **NN_COST}.items():
        if m in ms and t in df:
            c = df[t].copy()
            if t in ("t_nn_margins_fisher_rao",):
                c = c + df.get("t_nn_norms", 0)
            return c
    return df["t_specific"] if "t_specific" in df else pd.Series(np.nan, index=df.index)


def cost_eval():
    df = load("results_pmlb")
    meas = [m for m in measure_cols(df) if not m.startswith("t_") and m not in ("seed", "test_err_shift")]
    sc = task_scores(df, meas)
    rows = []
    for fam, g in df.groupby("family"):
        for m in meas:
            if g[m].notna().mean() < 0.8:
                continue
            rel = (cost_of(g, m) / g.t_cv_err).replace([np.inf, -np.inf], np.nan)
            s = sc[(sc.family == fam) & (sc.measure == m)]
            if len(s):
                rows.append(dict(family=fam, measure=m, rel_cost=float(rel.median()), mean_rho=s.rho.mean(),
                                 mean_regret=s.regret.mean(), n_tasks=len(s)))
    out = pd.DataFrame(rows); out.to_csv(f"{A}/v2_cost.csv", index=False)
    pooled = out.groupby("measure").agg(rel_cost=("rel_cost", "median"), mean_rho=("mean_rho", "mean"),
                                        mean_regret=("mean_regret", "mean"), n_fam=("family", "size")).reset_index()
    pooled.sort_values("mean_rho", ascending=False).to_csv(f"{A}/v2_cost_pooled.csv", index=False)
    return out, pooled


# ------------------------------------------------------------------ 2. cheap baselines & new measures
def baselines():
    df = all_v2()
    ms = [m for m in NEW_BASELINES + NEW_MEASURES + ["train_err"] if m in df]
    sc = task_scores(df, ms)
    sc["collection"] = sc.dataset.map(df.drop_duplicates("dataset").set_index("dataset").collection)
    s = sc.groupby(["family", "measure"]).agg(mean_rho=("rho", "mean"), mean_regret=("regret", "mean"),
                                              n=("rho", "size")).reset_index()
    s.to_csv(f"{A}/v2_baselines_by_family.csv", index=False)
    o = sc.groupby("measure").agg(mean_rho=("rho", "mean"), median_rho=("rho", "median"),
                                  mean_regret=("regret", "mean"), frac_pos=("rho", lambda x: (x > 0).mean()),
                                  n=("rho", "size")).reset_index().sort_values("mean_rho", ascending=False)
    # paired test of each baseline vs 5-fold CV
    piv = sc.pivot_table(index="task", columns="measure", values="rho")
    o["p_vs_cv"] = [wilcoxon((piv[m] - piv["cv_err"]).dropna()).pvalue if m != "cv_err" and (piv[m] - piv["cv_err"]).dropna().abs().sum() > 0 else np.nan
                    for m in o.measure]
    o.to_csv(f"{A}/v2_baselines.csv", index=False)
    sc.to_csv(f"{A}/v2_baselines_task_scores.csv", index=False)
    return o, s


# ------------------------------------------------------------------ 3. seeds
def seeds():
    v1 = load("results")
    fams = ["rf", "gbm", "mlp", "tree"]
    ss = [v1[v1.family.isin(fams) & ~v1.dataset.str.startswith("fmnist")].assign(seed=0)]
    for s in (1, 2):
        d = load(f"results_seed{s}")
        if not d.empty:
            ss.append(d.assign(seed=s))
    df = pd.concat(ss, ignore_index=True)
    meas = [m for m in measure_cols(df) if not m.startswith("t_") and m not in ("seed", "test_err_shift")]
    # (a) noise ceiling: rank agreement of test error between seeds
    rows = []
    for t, g in df.groupby("task"):
        piv = g.pivot_table(index="config_id", columns="seed", values="test_err")
        if piv.shape[1] < 2 or len(piv) < 6:
            continue
        cs = [spearmanr(piv[a], piv[b]).correlation for a in piv for b in piv if a < b]
        sd = g.groupby("config_id").test_err.std().mean(); spread = g.groupby("config_id").test_err.mean().std()
        rows.append(dict(task=t, family=g.family.iloc[0], test_rank_agreement=np.nanmean(cs), seed_sd=sd,
                         between_config_sd=spread))
    ceil = pd.DataFrame(rows); ceil.to_csv(f"{A}/v2_seed_ceiling.csv", index=False)
    # (b) per-seed rho and its spread; (c) seed-averaged measures vs seed-averaged test error
    per = []
    for s, g in df.groupby("seed"):
        sc = task_scores(g, meas); sc["seed"] = s; per.append(sc)
    per = pd.concat(per)
    stab = per.groupby(["family", "measure", "seed"]).rho.mean().unstack()
    stab["mean"] = stab.mean(1); stab["sd_across_seeds"] = stab[[c for c in stab.columns if isinstance(c, (int, np.integer))]].std(1)
    stab.reset_index().to_csv(f"{A}/v2_seed_stability.csv", index=False)
    avg = df.groupby(["dataset", "family", "config_id"])[list(dict.fromkeys(meas + ["test_err", "train_err", "gen_gap"]))].mean().reset_index()
    avg["task"] = avg.dataset + "/" + avg.family
    sca = task_scores(avg, meas)
    comp = sca.groupby(["family", "measure"]).rho.mean().rename("rho_seed_avg").reset_index().merge(
        per[per.seed == 0].groupby(["family", "measure"]).rho.mean().rename("rho_seed0").reset_index())
    comp.to_csv(f"{A}/v2_seed_average.csv", index=False)
    return ceil, stab, comp


# ------------------------------------------------------------------ 4. interventions
def noise_intervention():
    df = load("results_noise")
    if df.empty:
        return None
    df["base"] = df.dataset.str.split("__").str[0]
    df["noise"] = df.dataset.str.extract(r"trnoise(\d+)").astype(float)[0] / 100
    meas = [m for m in measure_cols(df) if not m.startswith("t_") and m not in ("seed", "test_err_shift", "noise")]
    sc = task_scores(df, meas)
    sc = sc.merge(df.drop_duplicates("dataset")[["dataset", "base", "noise"]], on="dataset")
    out = sc.groupby(["measure", "noise"]).agg(mean_rho=("rho", "mean"), mean_regret=("regret", "mean"),
                                               n=("rho", "size")).reset_index()
    out.to_csv(f"{A}/v2_noise.csv", index=False)
    fam = sc.groupby(["family", "measure", "noise"]).rho.mean().reset_index()
    fam.to_csv(f"{A}/v2_noise_by_family.csv", index=False)
    return out


def fixedloss():
    fl = load("results_fixedloss"); v1 = load("results")
    if fl.empty:
        return None
    mlp = v1[(v1.family == "mlp") & v1.dataset.isin(fl.dataset.unique())]
    meas = [m for m in measure_cols(fl) if not m.startswith("t_") and m not in ("seed", "test_err_shift")]
    a = task_scores(fl, meas).groupby("measure").agg(rho_fixedloss=("rho", "mean"), n=("rho", "size"))
    b = task_scores(mlp, [m for m in meas if m in mlp]).groupby("measure").agg(rho_fixedepochs=("rho", "mean"))
    out = a.join(b).reset_index().sort_values("rho_fixedloss", ascending=False)
    out["train_err_spread_fixedloss"] = fl.groupby("task").train_err.std().mean()
    out["train_err_spread_fixedepochs"] = mlp.groupby("task").train_err.std().mean()
    out.to_csv(f"{A}/v2_fixedloss.csv", index=False)
    return out


# ------------------------------------------------------------------ 5. covariate shift
def shift():
    df = all_v2()
    df = df[df.test_err_shift.notna()] if "test_err_shift" in df else df.iloc[0:0]
    if df.empty:
        return None
    meas = [m for m in measure_cols(df) if not m.startswith("t_") and m not in ("seed", "test_err_shift")]
    a = task_scores(df, meas)
    b = task_scores(df.assign(test_err=df.test_err_shift, gen_gap=df.test_err_shift - df.train_err), meas)
    out = a.groupby("measure").rho.mean().rename("rho_iid").to_frame().join(
        b.groupby("measure").agg(rho_shift=("rho", "mean"), regret_shift=("regret", "mean"), n=("rho", "size")))
    out["delta"] = out.rho_shift - out.rho_iid
    out = out[out.n >= 50].sort_values("rho_shift", ascending=False).reset_index()
    out.to_csv(f"{A}/v2_shift.csv", index=False)
    sev = df.groupby("task").apply(lambda g: spearmanr(g.test_err, g.test_err_shift).correlation).rename("iid_vs_shift_rank_agreement")
    sev.reset_index().to_csv(f"{A}/v2_shift_severity.csv", index=False)
    return out


# ------------------------------------------------------------------ 6. meta-model transfer, enlarged LODO, cascades
def _feats(g, ms):
    from .metamodel import task_arrays
    return task_arrays(g, ms)


def _fit_models(X, y, groups):
    from .metamodel import fit_predict
    return X, y, groups


def meta_predictions(df, ms, split_fn, label, learners=(("ridge", "ztask"), ("tree", "rank"), ("gbm", "rank"))):
    """Generic train/test meta-model evaluation; split_fn(task_df_row) -> 'train'|'test'|None per task.
    Returns per-model predictions for the test tasks."""
    from .metamodel import task_arrays, fit_predict
    tasks = {}
    for k, g in df.groupby("task"):
        if len(g) < MIN_MODELS or g.test_err.std() == 0:
            continue
        d = task_arrays(g, ms); d["g"] = g; tasks[k] = d
    rows = []
    for fold, (tr, te) in split_fn(tasks).items():
        if not tr or not te:
            continue
        for learner, rep in learners:
            Xtr = np.vstack([tasks[k][rep] for k in tr]); ytr = np.concatenate([tasks[k]["y"] for k in tr])
            gtr = np.concatenate([[i] * len(tasks[k]["y"]) for i, k in enumerate(tr)])
            Xte = np.vstack([tasks[k][rep] for k in te])
            p, _, _ = fit_predict(learner, Xtr, ytr, gtr, Xte, rep)
            off = 0
            for k in te:
                g = tasks[k]["g"]; n = len(g)
                for j, (_, r) in enumerate(g.iterrows()):
                    rows.append(dict(label=label, fold=fold, task=k, dataset=r.dataset, family=r.family,
                                     config_id=r.config_id, strategy=f"{learner}|{rep}", score=p[off + j],
                                     test_err=r.test_err, cv_err=r.get("cv_err", np.nan), train_err=r.train_err))
                off += n
    return pd.DataFrame(rows)


def task_eval(pred):
    rows = []
    for (lab, st, t), g in pred.groupby(["label", "strategy", "task"]):
        rows.append(dict(label=lab, strategy=st, task=t, family=g.family.iloc[0],
                         rho=spearmanr(g.score, g.test_err).correlation if g.score.std() > 0 else 0.0,
                         regret=regret(g.score.values, g.test_err.values),
                         rho_cv=spearmanr(g.cv_err, g.test_err).correlation,
                         rho_train=spearmanr(g.train_err, g.test_err).correlation if g.train_err.std() > 0 else 0.0))
    return pd.DataFrame(rows)


def transfer():
    o = load("results"); p = load("results_pmlb")
    df = pd.concat([o, p], ignore_index=True)
    gen = [m for m in GENERIC if m not in RESAMPLING]
    out = []
    # (a) cross-family selection: train on synthetic datasets, test on real ones (v1 real + PMLB)
    dx = df.assign(task=df.dataset + "/ALL", family="ALL")
    def syn2real(tasks):
        tr = [k for k in tasks if k.startswith("syn_")]; te = [k for k in tasks if not k.startswith("syn_")]
        return {"syn->real": (tr, te)}
    out.append(meta_predictions(dx, gen, syn2real, "cross-family: synthetic->real"))
    # (b) within family, one shared model: leave one FAMILY out
    fams = sorted(df.family.unique())
    def lofo(tasks):
        return {f: ([k for k in tasks if not k.endswith("/" + f)], [k for k in tasks if k.endswith("/" + f)]) for f in fams}
    out.append(meta_predictions(df, gen, lofo, "within-family: leave-one-family-out"))
    # (c) within family, synthetic -> real, per family with all family measures
    for f in [x for x in fams if x != "cnn"]:
        g = df[df.family == f]
        ms = [m for m in measure_cols(g) if m not in RESAMPLING_V2 and not m.startswith("t_") and m not in ("seed", "test_err_shift")
              and g[m].notna().mean() > 0.8]
        out.append(meta_predictions(g, ms, syn2real, f"{f}: synthetic->real"))
    pred = pd.concat(out); pred.to_csv(f"{A}/v2_transfer_predictions.csv", index=False)
    ev = task_eval(pred); ev.to_csv(f"{A}/v2_transfer_tasks.csv", index=False)
    s = ev.groupby(["label", "strategy"]).agg(rho=("rho", "mean"), regret=("regret", "mean"), rho_cv=("rho_cv", "mean"),
                                              rho_train=("rho_train", "mean"), n=("rho", "size")).reset_index()
    s.to_csv(f"{A}/v2_transfer.csv", index=False)
    return s


def lodo_enlarged():
    """Cross-family and within-family meta-models, leave-one-dataset-out over v1 + PMLB datasets."""
    o = load("results"); p = load("results_pmlb")
    df = pd.concat([o, p], ignore_index=True)
    gen = [m for m in GENERIC if m not in RESAMPLING]
    def lodo(tasks):
        dsn = sorted({k.split("/")[0] for k in tasks})
        return {d: ([k for k in tasks if k.split("/")[0] != d], [k for k in tasks if k.split("/")[0] == d]) for d in dsn}
    dx = df.assign(task=df.dataset + "/ALL", family="ALL")
    out = [meta_predictions(dx, gen, lodo, "cross-family")]
    for f in [x for x in sorted(df.family.unique()) if x != "cnn"]:
        g = df[df.family == f]
        ms = [m for m in measure_cols(g) if m not in RESAMPLING_V2 and not m.startswith("t_") and m not in ("seed", "test_err_shift")
              and g[m].notna().mean() > 0.8]
        out.append(meta_predictions(g, ms, lodo, f))
    pred = pd.concat(out); pred.to_csv(f"{A}/v2_lodo_predictions.csv", index=False)
    ev = task_eval(pred); ev["collection"] = np.where(ev.task.str.startswith("pmlb_"), "pmlb", "original")
    ev.to_csv(f"{A}/v2_lodo_tasks.csv", index=False)
    s = ev.groupby(["label", "strategy"]).agg(rho=("rho", "mean"), regret=("regret", "mean"), rho_cv=("rho_cv", "mean"),
                                              rho_train=("rho_train", "mean"), n=("rho", "size")).reset_index()
    s.to_csv(f"{A}/v2_lodo.csv", index=False)
    return s


def cascades():
    """Shortlist the top-k candidates by a cheap score, then pick the best by CV among them.
    Cost = k / m of full CV cost (cheap score cost ~0); regret in test-error points."""
    pred = pd.read_csv(f"{A}/v2_lodo_predictions.csv")
    rows = []
    for (lab, st, t), g in pred.groupby(["label", "strategy", "task"]):
        m = len(g)
        for scorer, sc in [(st, g.score.values), ("train_err", g.train_err.values)]:
            order = np.argsort(sc + 1e-9 * np.arange(m))
            for k in [1, 2, 3, 5, 8, m]:
                k_ = min(k, m); short = order[:k_]
                pick = short[np.argmin(g.cv_err.values[short])] if k_ > 1 else short[0]
                rows.append(dict(label=lab, meta=st, scorer=scorer, task=t, k=k if k < m else "all",
                                 cost_frac=k_ / m if k_ > 1 else 0.0,
                                 regret=g.test_err.values[pick] - g.test_err.min()))
    c = pd.DataFrame(rows).drop_duplicates(["label", "scorer", "task", "k"])
    s = c.groupby(["label", "scorer", "k"]).agg(cost_frac=("cost_frac", "mean"), regret=("regret", "mean"),
                                                n=("regret", "size")).reset_index()
    s.to_csv(f"{A}/v2_cascades.csv", index=False)
    return s


# ------------------------------------------------------------------ 7. replication of RQ1 on PMLB
def replication():
    p = load("results_pmlb")
    meas = [m for m in measure_cols(p) if not m.startswith("t_") and m not in ("seed", "test_err_shift")]
    sc = task_scores(p, meas); s = summarize(sc); s.to_csv(f"{A}/v2_pmlb_summary_by_family.csv", index=False)
    v1 = pd.read_csv(f"{A}/summary_by_family.csv")
    j = s.merge(v1[["family", "measure", "mean_rho"]], on=["family", "measure"], suffixes=("_pmlb", "_v1"))
    j.to_csv(f"{A}/v2_replication.csv", index=False)
    r = spearmanr(j.mean_rho_pmlb, j.mean_rho_v1).correlation
    px = p.assign(task=p.dataset + "/ALL", family="ALL")
    scx = task_scores(px, [m for m in GENERIC if m in px]); summarize(scx).to_csv(f"{A}/v2_pmlb_crossfamily.csv", index=False)
    return r, j


def hindsight_enlarged():
    """Best single non-resampling measure in hindsight on v1 + PMLB tasks (baseline for the enlarged LODO)."""
    o = load("results"); p = load("results_pmlb"); df = pd.concat([o, p], ignore_index=True)
    rows = []
    gen = [m for m in GENERIC if m not in RESAMPLING]
    dx = df.assign(task=df.dataset + "/ALL", family="ALL")
    pools = [("cross-family", dx, gen)] + [(f, df[df.family == f], None) for f in sorted(df.family.unique()) if f != "cnn"]
    for lab, g, ms in pools:
        ms = ms or [m for m in measure_cols(g) if m not in RESAMPLING_V2 and not m.startswith("t_")
                    and m not in ("test_err_shift",) and g[m].notna().mean() > 0.8]
        sc = task_scores(g, ms); n = sc.task.nunique()
        cov = sc.groupby("measure").task.nunique() >= 0.9 * n
        s = sc[sc.measure.isin(cov[cov].index)].groupby("measure").agg(rho=("rho", "mean"), regret=("regret", "mean"))
        b = s.rho.idxmax()
        rows.append(dict(label=lab, best_measure=b, rho=s.loc[b, "rho"], regret=s.loc[b, "regret"], n_tasks=n))
    out = pd.DataFrame(rows); out.to_csv(f"{A}/v2_lodo_hindsight.csv", index=False)
    return out


SECTIONS = {"cost": cost_eval, "baselines": baselines, "seeds": seeds, "noise": noise_intervention,
            "fixedloss": fixedloss, "shift": shift, "transfer": transfer, "lodo": lodo_enlarged,
            "cascades": cascades, "replication": replication, "hindsight": hindsight_enlarged}

if __name__ == "__main__":
    for name in (sys.argv[1:] or list(SECTIONS)):
        print("=" * 20, name)
        res = SECTIONS[name]()
        if isinstance(res, tuple):
            for x in res:
                print(x if not isinstance(x, pd.DataFrame) else x.head(30).round(3).to_string())
        elif isinstance(res, pd.DataFrame):
            print(res.head(40).round(3).to_string())
