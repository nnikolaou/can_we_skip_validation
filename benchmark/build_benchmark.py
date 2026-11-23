"""Assemble every trained model from all runs into one tidy benchmark table.
Run from the repository root:  python benchmark/build_benchmark.py
Output: benchmark/genmeasures_bench.csv.gz (one row per trained model; columns documented in benchmark/README.md)."""
import glob, os
import numpy as np
import pandas as pd

def load(d, collection):
    fs = [f for f in glob.glob(os.path.join(d, "*.csv")) if os.path.getsize(f) > 5]
    if not fs:
        return pd.DataFrame()
    df = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    df["collection"] = collection
    return df

v1 = load("results", "original")
add = load("results_addon", "original")
if not add.empty:
    extra = ["dataset", "family", "config_id"] + [c for c in add.columns if c not in v1.columns]
    v1 = v1.merge(add[extra], on=["dataset", "family", "config_id"], how="left")
parts = [v1.assign(seed=0), load("results_pmlb", "pmlb")]
for s in (1, 2):
    parts.append(load(f"results_seed{s}", f"original_seed{s}"))
parts += [load("results_noise", "intervention_label_noise"), load("results_fixedloss", "intervention_fixed_loss"),
          load("results_large", "large_40cand"), load("results_hardshift", "extrapolation_shift"), load("results_cnn", "cnn_tasks"),
          load("results_resplit", "pmlb_resplit"), load("results_external", "external_preregistered"),
          load("results_cnn_fixedloss", "cnn_tasks_fixed_loss")]
bench = pd.concat([p for p in parts if not p.empty], ignore_index=True)
# alternative target losses (v4 probe runs): attach test/CV AUROC, Brier, log-loss to the matching original/PMLB models
pr = load("results_probe", "probe")
if not pr.empty:
    pcols = [c for c in ("test_auc", "test_brier", "cv_auc", "cv_brier", "cv_nll", "train_brier", "train_auc_neg") if c in pr]
    bench = bench.merge(pr[["dataset", "family", "config_id"] + pcols], on=["dataset", "family", "config_id"], how="left")
    bench.loc[~bench.collection.isin(["original", "pmlb"]), pcols] = np.nan
v7a, v7b = load("results_v7", "v7"), load("results_v7_cnn", "v7")
if not v7a.empty:
    v7cols = [c for c in pd.concat([v7a, v7b]).columns if (c not in bench.columns or c in ("dataset", "family", "config_id"))
              and c not in ("collection", "config", "seed", "fit_seconds")]
    newc = [c for c in v7cols if c not in ("dataset", "family", "config_id")]
    parts_ = []
    for coll, src in (("original", v7a), ("pmlb", v7a), ("external_preregistered", v7a), ("cnn_tasks", v7b)):
        b = bench[bench.collection == coll]
        parts_.append(b.merge(src[[c for c in v7cols if c in src]], on=["dataset", "family", "config_id"], how="left"))
    bench = pd.concat(parts_ + [bench[~bench.collection.isin(["original", "pmlb", "external_preregistered", "cnn_tasks"])]], ignore_index=True)
v8 = load("results_v8", "v8")
if not v8.empty:   # no-refit test errors and measure-hyperparameter grids (v8)
    v8cols = ["dataset", "family", "config_id"] + [c for c in v8.columns if c not in bench.columns and c not in ("collection", "config", "seed", "fit_seconds")]
    v8 = v8[v8cols].drop_duplicates(["dataset", "family", "config_id"])
    m = bench.collection.isin(["original", "pmlb", "external_preregistered"])
    bench = pd.concat([bench[m].merge(v8, on=["dataset", "family", "config_id"], how="left"), bench[~m]], ignore_index=True)
bench["seed"] = bench["seed"].fillna(0).astype(int)
front = ["collection", "dataset", "family", "config_id", "seed", "config", "test_err", "test_err_shift", "test_nll",
         "train_err", "gen_gap"]
bench = bench[[c for c in front if c in bench] + sorted(c for c in bench if c not in front)]
os.makedirs("benchmark", exist_ok=True)
bench.to_csv("benchmark/genmeasures_bench.csv.gz", index=False, compression="gzip")
print(bench.shape, bench.groupby("collection").size().to_dict())
# companion tables
reg = load("results_reg", "regression")
if not reg.empty:
    reg.to_csv("benchmark/genmeasures_bench_regression.csv.gz", index=False, compression="gzip"); print("regression", reg.shape)
if os.path.exists("results_zoo/zoo.csv"):
    pd.read_csv("results_zoo/zoo.csv").to_csv("benchmark/genmeasures_bench_zoo.csv.gz", index=False, compression="gzip")
fl = pd.concat([load("results_fidelity", "fidelity"), load("results_fidelity_large", "fidelity_large_40cand"),
                load("results_fidelity2", "fidelity_rung_statistics_40cand")], ignore_index=True)
if not fl.empty:
    fl.to_csv("benchmark/genmeasures_bench_fidelity.csv.gz", index=False, compression="gzip"); print("fidelity", fl.shape)
