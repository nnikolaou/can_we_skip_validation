"""Score a new generalization measure on the benchmark.

Usage:
  python benchmark/score.py --column <existing_column>                # score a column already in the table
  python benchmark/score.py --scores my_scores.csv                     # CSV with dataset,family,config_id,seed,score
Lower score = predicted better model. Reports, per family and pooled, the mean Spearman correlation with test
error across the candidates of each task, mean selection regret (test-error points) and the same numbers for the
reference baselines (5-fold CV, training error).
"""
import argparse
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

KEY = ["collection", "dataset", "family", "seed"]


def evaluate(df, col, min_models=6):
    rows = []
    for k, g in df.groupby(KEY):
        g = g[g[col].notna()]
        if len(g) < min_models or g.test_err.std() == 0 or g[col].std() == 0:
            continue
        best = g[col].min(); sel = g.test_err[np.isclose(g[col], best)].mean()
        rows.append(dict(zip(KEY, k), rho=spearmanr(g[col], g.test_err).correlation,
                         regret=100 * (sel - g.test_err.min())))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", default="benchmark/genmeasures_bench.csv.gz")
    ap.add_argument("--column"); ap.add_argument("--scores")
    ap.add_argument("--collections", default="original,pmlb", help="comma list; default = main tasks")
    a = ap.parse_args()
    df = pd.read_csv(a.bench, low_memory=False)
    df = df[df.collection.isin(a.collections.split(","))]
    col = a.column
    if a.scores:
        s = pd.read_csv(a.scores)
        df = df.merge(s, on=["dataset", "family", "config_id", "seed"], how="left"); col = "score"
    out = []
    for name in [col, "cv_err", "train_err"]:
        r = evaluate(df, name)
        if len(r):
            t = r.groupby("family").agg(rho=("rho", "mean"), regret=("regret", "mean"), tasks=("rho", "size"))
            t.loc["ALL"] = [r.rho.mean(), r.regret.mean(), len(r)]
            t.columns = pd.MultiIndex.from_product([[name], t.columns]); out.append(t)
    print(pd.concat(out, axis=1).round(3).to_string())
