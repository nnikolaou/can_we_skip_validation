"""Leaderboard: every measure column in the benchmark, scored with the protocol of the paper.
Run from the repository root:  python benchmark/leaderboard.py   ->  benchmark/leaderboard.csv, benchmark/leaderboard.md
Within-family: tasks = (collection, dataset, family, seed) of the main collections (original, pmlb).
Cross-family: tasks = (collection, dataset, seed), all families pooled. Lower measure value = predicted better."""
import numpy as np
import pandas as pd
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from score import evaluate

RESAMPLING = {"cv_err", "loo_err", "oob_err", "loo_sq", "gcv", "cp", "holdout10", "holdout20", "cv2", "cv_sub30", "preq_err",
              "lc_extrap", "cv_auc", "cv_brier", "cv_nll"}
RETRAIN = {"recon_auc", "recon_f95", "recon_f99", "flipchg_neg_f", "flipchg_auc", "remchg_neg_f", "remchg_auc", "mem_mean", "mem_frac50",
           "value_negfrac", "value_gini", "sub_out_err", "gdf", "self_influence", "rand_label_fit", "aic_gdf", "bic_gdf", "preq_codelen"}
SKIP = {"glmc_dim", "test_err", "test_err_shift", "test_nll", "gen_gap", "config_id", "seed", "test_auc", "test_brier", "fit_seconds",
        "t_train", "train_auc_neg", "train_brier"}

df = pd.read_csv("benchmark/genmeasures_bench.csv.gz", low_memory=False)
df = df[df.collection.isin(["original", "pmlb"])]
cols = [c for c in df.columns if c not in SKIP and not c.startswith("t_") and pd.api.types.is_numeric_dtype(df[c])
        and df[c].notna().mean() > 0.02]
rows = []
dx = df.assign(family="ALL")
for c in cols:
    w = evaluate(df, c); x = evaluate(dx, c) if df[c].notna().mean() > 0.5 else pd.DataFrame()
    if len(w) < 20:
        continue
    rows.append(dict(measure=c, type="resampling" if c in RESAMPLING else ("training data only, retrains" if c in RETRAIN else "training data only"),
                     within_rho=w.rho.mean(), within_regret=w.regret.mean(), within_tasks=len(w),
                     families=w.family.nunique(), cross_rho=x.rho.mean() if len(x) else np.nan,
                     cross_regret=x.regret.mean() if len(x) else np.nan))
lb = pd.DataFrame(rows).sort_values("within_rho", ascending=False)
lb.to_csv("benchmark/leaderboard.csv", index=False)
with open("benchmark/leaderboard.md", "w") as f:
    f.write("# Leaderboard (within-family mean Spearman rho with test error; regret in test-error points)\n\n")
    f.write("| # | measure | type | within rho | within regret | tasks | families | cross-family rho | cross regret |\n|---|---|---|---|---|---|---|---|---|\n")
    for i, r in enumerate(lb.itertuples(), 1):
        f.write(f"| {i} | `{r.measure}` | {r.type} | {r.within_rho:.3f} | {r.within_regret:.2f} | {r.within_tasks} | {r.families} | "
                f"{'' if pd.isna(r.cross_rho) else f'{r.cross_rho:.3f}'} | {'' if pd.isna(r.cross_regret) else f'{r.cross_regret:.2f}'} |\n")
print(lb.head(25).round(3).to_string())
