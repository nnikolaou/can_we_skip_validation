"""Extension 4: larger candidate sets (up to 40 per task) and a robust, environment-wise evaluation.

(a) Mean Spearman rho per family/measure with 40 candidates, and how much the per-task estimate tightens
    relative to 12-candidate subsets (repeated subsampling).
(b) Robust evaluation in the spirit of Dziugaite et al. (2020): an 'environment' is a task together with one
    hyperparameter; its pairs are candidates that differ only in that hyperparameter and whose test errors
    differ by at least 1 point. For each measure we compute the fraction of pairs ordered correctly per
    environment, then report the mean and the worst decile over environments.
"""
import ast, glob, os, re
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .analyze import measure_cols, task_scores, summarize, RESAMPLING

A = "analysis"


def load(d):
    fs = [f for f in glob.glob(os.path.join(d, "*.csv")) if os.path.getsize(f) > 5]
    df = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    df["task"] = df.dataset + "/" + df.family
    return df


def subsample_precision(df, meas, k=12, reps=50, seed=0):
    rng = np.random.RandomState(seed); rows = []
    for t, g in df.groupby("task"):
        if len(g) < 30:
            continue
        for m in meas:
            if g[m].notna().sum() < 30 or g[m].std() == 0:
                continue
            full = spearmanr(g[m], g.test_err, nan_policy="omit").correlation
            subs = []
            for _ in range(reps):
                h = g.iloc[rng.choice(len(g), k, replace=False)]
                if h[m].std() > 0 and h.test_err.std() > 0:
                    subs.append(spearmanr(h[m], h.test_err, nan_policy="omit").correlation)
            rows.append(dict(task=t, family=g.family.iloc[0], measure=m, rho40=full, rho12_mean=np.mean(subs),
                             rho12_sd=np.std(subs)))
    return pd.DataFrame(rows)


def environments(df, meas, min_diff=0.01):
    rows = []
    for t, g in df.groupby("task"):
        cfgs = [ast.literal_eval(re.sub(r"np\.\w+\(([^)]*)\)", r"\1", c)) for c in g.config]
        keys = [k for k in cfgs[0] if k not in ("arch",) and len({str(c.get(k)) for c in cfgs}) > 1]
        T = g.test_err.values
        for h in keys:
            pairs = []
            for i in range(len(cfgs)):
                for j in range(i + 1, len(cfgs)):
                    if all(str(cfgs[i].get(q)) == str(cfgs[j].get(q)) for q in keys if q != h) and str(cfgs[i].get(h)) != str(cfgs[j].get(h)):
                        if abs(T[i] - T[j]) >= min_diff:
                            pairs.append((i, j))
            if len(pairs) < 3:
                continue
            for m in meas:
                v = g[m].values.astype(float)
                ok = [(i, j) for i, j in pairs if np.isfinite(v[i]) and np.isfinite(v[j]) and v[i] != v[j]]
                if len(ok) < 3:
                    continue
                acc = np.mean([(v[i] - v[j]) * (T[i] - T[j]) > 0 for i, j in ok])
                rows.append(dict(task=t, family=g.family.iloc[0], hyperparameter=h, measure=m, accuracy=acc, pairs=len(ok)))
    return pd.DataFrame(rows)


def main():
    df = load("results_large")
    meas = [m for m in measure_cols(df) if not m.startswith("t_") and m not in ("test_err_shift",)]
    sc = task_scores(df, meas); s = summarize(sc); s.to_csv(f"{A}/large_summary.csv", index=False)
    prec = subsample_precision(df, [m for m in meas if m in ("cv_err", "train_err", "neg_margin_mean", "aic", "flip_rate_s03",
                                                           "rand_label_fit", "dof", "oob_err", "loo_err")])
    prec.to_csv(f"{A}/large_precision.csv", index=False)
    env = environments(df, meas); env.to_csv(f"{A}/large_environments.csv", index=False)
    rob = env.groupby("measure").agg(mean_acc=("accuracy", "mean"), worst_decile=("accuracy", lambda x: np.percentile(x, 10)),
                                     envs=("accuracy", "size")).reset_index().sort_values("mean_acc", ascending=False)
    rob.to_csv(f"{A}/large_robust.csv", index=False)
    print("candidates per task:", df.groupby("task").size().describe().round(1).to_dict())
    print(prec.groupby("measure")[["rho40", "rho12_mean", "rho12_sd"]].mean().round(3))
    print(rob.head(25).round(3).to_string())
    v1 = pd.read_csv(f"{A}/summary_by_family.csv")
    j = s.merge(v1[["family", "measure", "mean_rho"]], on=["family", "measure"], suffixes=("_40", "_12"))
    print("agreement with 12-candidate results:", round(spearmanr(j.mean_rho_40, j.mean_rho_12).correlation, 3), len(j))
    j.to_csv(f"{A}/large_vs_v1.csv", index=False)


if __name__ == "__main__":
    main()
