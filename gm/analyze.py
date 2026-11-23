"""Analysis: (1) per-task rank correlation & selection regret, (2) conditional meta-analysis,
(3) learned / unsupervised combinations evaluated leave-one-dataset-out.

Convention: every measure is oriented so that LOWER = predicted BETTER generalization.
"""
import glob, os, warnings
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, kendalltau, wilcoxon
from sklearn.linear_model import Ridge, LogisticRegression

warnings.filterwarnings("ignore")
ID_COLS = {"dataset", "family", "config_id", "config", "test_err", "test_nll", "gen_gap", "fit_seconds", "task"}
RESAMPLING = {"cv_err", "loo_err", "oob_err", "loo_sq", "gcv", "cp"}
# measures that are just restatements/duplicates kept out of the ranking tables
DROP = {"pacbayes_flat", "pacbayes_mag_flat", "dof_ratio", "sotl_mean", "eff_dim_diagF"}
GENERIC = ["train_err", "train_nll", "neg_margin10", "neg_margin_mean", "dof", "aic", "aicc", "bic",
           "flip_rate_s01", "flip_rate_s03", "input_sens", "rand_label_fit", "cv_err", "param_count"]
MIN_MODELS = 6


def load(res_dir="results"):
    df = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(res_dir, "*.csv")) if os.path.getsize(f) > 5])
    df["task"] = df["dataset"] + "/" + df["family"]
    return df


def measure_cols(df):
    return [c for c in df.columns if c not in ID_COLS and c not in DROP and pd.api.types.is_numeric_dtype(df[c]) and c not in ("collection", "seed", "config_id")]


def regret(m, t):
    best = np.nanmin(m)
    sel = t[np.isclose(m, best)]
    return float(np.mean(sel) - np.min(t))


def task_scores(df, measures, group="task"):
    rows = []
    for task, g in df.groupby(group):
        t = g["test_err"].values
        if len(g) < MIN_MODELS or np.std(t) < 1e-9:
            continue
        for m in measures:
            v = g[m].values.astype(float)
            ok = np.isfinite(v)
            if ok.sum() < MIN_MODELS or np.nanstd(v[ok]) < 1e-12:
                continue
            rho = spearmanr(v[ok], t[ok]).correlation
            tau = kendalltau(v[ok], t[ok]).correlation
            rg = regret(v[ok], t[ok])
            span = t[ok].max() - t[ok].min()
            rho_gap = spearmanr(v[ok], g["gen_gap"].values[ok]).correlation
            rows.append(dict(task=task, dataset=g["dataset"].iloc[0],
                             family=g["family"].iloc[0] if group == "task" else "ALL",
                             measure=m, rho=rho, tau=tau, regret=rg, norm_regret=rg / span if span > 0 else 0,
                             rho_gap=rho_gap, n_models=int(ok.sum())))
    return pd.DataFrame(rows)


def summarize(sc):
    agg = sc.groupby(["family", "measure"]).agg(
        mean_rho=("rho", "mean"), median_rho=("rho", "median"), sd_rho=("rho", "std"),
        mean_tau=("tau", "mean"), frac_pos=("rho", lambda x: np.mean(x > 0)),
        mean_regret=("regret", "mean"), mean_norm_regret=("norm_regret", "mean"),
        mean_rho_gap=("rho_gap", "mean"), n_tasks=("rho", "size")).reset_index()
    return agg.sort_values(["family", "mean_rho"], ascending=[True, False])


# ---------------------------------------------------------------------- (2) conditions
def task_meta(df, data_meta):
    rows = []
    for task, g in df.groupby("task"):
        rows.append(dict(task=task, dataset=g.dataset.iloc[0], family=g.family.iloc[0],
                         frac_interpolating=float(np.mean(g.train_err <= 1e-9)),
                         median_train_err=float(g.train_err.median()),
                         min_test_err=float(g.test_err.min()),
                         test_err_spread=float(g.test_err.std() / (g.test_err.mean() + 1e-9)),
                         log_median_params_per_n=float(np.log10(g.param_count.median() / g.dataset.map(
                             data_meta.set_index("dataset").n).iloc[0])) if "param_count" in g and g.param_count.notna().any() else np.nan,
                         median_gen_gap=float(g.gen_gap.median())))
    tm = pd.DataFrame(rows).merge(data_meta, on="dataset", how="left")
    return tm


META_FEATS = ["log_n", "log_n_over_d", "n_classes", "intrinsic_dim", "fisher_f1", "n1_boundary", "linear_train_err",
              "true_label_noise", "frac_interpolating", "median_train_err", "min_test_err", "test_err_spread",
              "log_median_params_per_n", "median_gen_gap"]


def conditional(sc, tm, min_tasks=12):
    m = sc.merge(tm, on=["task", "dataset", "family"], how="left")
    rows = []
    for meas, g in m.groupby("measure"):
        if len(g) < min_tasks:
            continue
        for f in META_FEATS:
            ok = g[f].notna() & g["rho"].notna()
            if ok.sum() < min_tasks or g.loc[ok, f].std() == 0:
                continue
            r, p = spearmanr(g.loc[ok, f], g.loc[ok, "rho"])
            rows.append(dict(measure=meas, meta_feature=f, spearman=r, p=p, n_tasks=int(ok.sum())))
    out = pd.DataFrame(rows)
    if len(out):  # Benjamini-Hochberg
        p = out.p.values; o = np.argsort(p); q = np.empty_like(p)
        q[o] = np.minimum.accumulate((p[o] * len(p) / (np.arange(len(p)) + 1))[::-1])[::-1]
        out["q_bh"] = np.clip(q, 0, 1)
    return out


def subgroup_table(sc, tm, measures, splits):
    m = sc.merge(tm, on=["task", "dataset", "family"], how="left")
    rows = []
    for name, cond in splits.items():
        g = m[cond(m)]
        for meas in measures:
            x = g[g.measure == meas].rho
            if len(x) >= 4:
                rows.append(dict(condition=name, measure=meas, mean_rho=x.mean(), n_tasks=len(x)))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------- (3) combinations
def rank_features(g, measures):
    F = np.full((len(g), len(measures)), 0.5)
    for j, m in enumerate(measures):
        v = g[m].values.astype(float)
        ok = np.isfinite(v)
        if ok.sum() > 1:
            r = pd.Series(v[ok]).rank().values
            F[ok, j] = (r - 1) / max(ok.sum() - 1, 1)
    t = pd.Series(g.test_err.values).rank().values
    return F, (t - 1) / max(len(t) - 1, 1)


def _eval(score, g):
    t = g.test_err.values
    return spearmanr(score, t).correlation, regret(score, t)


def combos_lodo(df, measures, label):
    """Leave-one-dataset-out evaluation of combination strategies for one pool of tasks."""
    tasks = {k: g for k, g in df.groupby("task") if len(g) >= MIN_MODELS and g.test_err.std() > 0}
    if len(tasks) < 6:
        return pd.DataFrame()
    feats = {k: rank_features(g, measures) for k, g in tasks.items()}
    ds_of = {k: g.dataset.iloc[0] for k, g in tasks.items()}
    rows = []
    for held in sorted(set(ds_of.values())):
        tr = [k for k in tasks if ds_of[k] != held]
        te = [k for k in tasks if ds_of[k] == held]
        if not te:
            continue
        # mean training-task Spearman of each single measure (orientation fixed a priori)
        rho_tr = np.array([np.nanmean([spearmanr(feats[k][0][:, j], feats[k][1]).correlation
                                       if np.std(feats[k][0][:, j]) > 0 else np.nan for k in tr])
                           for j in range(len(measures))])
        rho_tr = np.nan_to_num(rho_tr, nan=-1)
        order = np.argsort(-rho_tr)
        Xtr = np.vstack([feats[k][0] for k in tr]); ytr = np.concatenate([feats[k][1] for k in tr])
        ridge = Ridge(alpha=1.0).fit(Xtr, ytr)
        # pairwise ranking (RankNet-style logistic on feature differences)
        rng = np.random.RandomState(0); D, L = [], []
        for k in tr:
            Fk, tk = feats[k]
            for _ in range(200):
                i, j = rng.randint(len(tk), size=2)
                if tk[i] != tk[j]:
                    D.append(Fk[i] - Fk[j]); L.append(int(tk[i] > tk[j]))
        pair = LogisticRegression(C=1.0, max_iter=2000).fit(np.array(D), np.array(L))
        # greedy forward selection of a small rank-average subset
        sel = []
        for _ in range(3):
            best, bj = -2, None
            for j in range(len(measures)):
                if j in sel:
                    continue
                s = sel + [j]
                sc_ = np.nanmean([spearmanr(feats[k][0][:, s].mean(1), feats[k][1]).correlation for k in tr])
                if sc_ > best:
                    best, bj = sc_, j
            sel.append(bj)
        for k in te:
            Fk, _ = feats[k]; g = tasks[k]
            strategies = {
                "best_single(train-chosen)": Fk[:, order[0]],
                "rank_avg_top3": Fk[:, order[:3]].mean(1),
                "rank_avg_top5": Fk[:, order[:5]].mean(1),
                "rank_avg_all": Fk.mean(1),
                "ridge_on_ranks": ridge.predict(Fk),
                "pairwise_logistic": Fk @ pair.coef_[0],
                "greedy_subset(<=3)": Fk[:, sel].mean(1),
                "train_err": Fk[:, measures.index("train_err")] if "train_err" in measures else np.zeros(len(Fk)),
            }
            for s, score in strategies.items():
                rho, rg = _eval(score, g)
                rows.append(dict(pool=label, held_out=held, task=k, strategy=s, rho=rho, regret=rg,
                                 chosen_single=measures[order[0]], greedy=",".join(measures[j] for j in sel)))
    return pd.DataFrame(rows)


def main(res_dir="results", out_dir="analysis"):
    os.makedirs(out_dir, exist_ok=True)
    df = load(res_dir)
    dm = pd.read_csv("data_meta.csv")
    meas = measure_cols(df)
    # orientation: confirm every column is "lower is better" by construction (see README); nothing flipped here
    sc = task_scores(df, meas)
    sc.to_csv(f"{out_dir}/task_scores.csv", index=False)
    summ = summarize(sc); summ.to_csv(f"{out_dir}/summary_by_family.csv", index=False)
    # cross-family: pool every model on a dataset, generic measures only
    gen = [m for m in GENERIC if m in df.columns]
    scx = task_scores(df.assign(task=df.dataset), gen, group="dataset")
    scx.to_csv(f"{out_dir}/task_scores_crossfamily.csv", index=False)
    summarize(scx).to_csv(f"{out_dir}/summary_crossfamily.csv", index=False)
    # overall ranking of measures across all within-family tasks
    overall = sc.groupby("measure").agg(mean_rho=("rho", "mean"), frac_pos=("rho", lambda x: np.mean(x > 0)),
                                        mean_norm_regret=("norm_regret", "mean"), n_tasks=("rho", "size"),
                                        n_families=("family", "nunique")).reset_index().sort_values("mean_rho", ascending=False)
    overall.to_csv(f"{out_dir}/overall.csv", index=False)
    # (2)
    tm = task_meta(df, dm); tm.to_csv(f"{out_dir}/task_meta.csv", index=False)
    cond = conditional(sc, tm); cond.to_csv(f"{out_dir}/conditional.csv", index=False)
    # (3)
    combos = []
    for fam, g in df.groupby("family"):
        fm = [m for m in meas if g[m].notna().mean() > 0.8]
        combos.append(combos_lodo(g, fm, f"{fam}|all"))
        combos.append(combos_lodo(g, [m for m in fm if m not in RESAMPLING], f"{fam}|no_resampling"))
    dx = df.assign(task=df.dataset + "/ALL", family="ALL")
    combos.append(combos_lodo(dx, gen, "ALL|all"))
    combos.append(combos_lodo(dx, [m for m in gen if m not in RESAMPLING], "ALL|no_resampling"))
    cb = pd.concat([c for c in combos if len(c)]) if any(len(c) for c in combos) else pd.DataFrame(columns=["pool", "strategy", "rho"])
    cb.to_csv(f"{out_dir}/combinations_lodo.csv", index=False)
    print(overall.head(25).round(3).to_string())
    print(cb.groupby(["pool", "strategy"]).rho.mean().unstack().round(3).to_string())


if __name__ == "__main__":
    main()
