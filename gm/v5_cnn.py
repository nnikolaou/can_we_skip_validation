"""v5 item 2 (CPU scale): convolutional networks on seven image tasks, 30 configurations each, all deep-learning
measures. Output: analysis/cnn_summary.csv, analysis/cnn_interp.csv (networks with <= 1% training error),
analysis/cnn_decomp.csv."""
import glob, os
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from .analyze import task_scores, summarize, measure_cols

A = "analysis"


def main():
    fs = [f for f in glob.glob("results_cnn/*.csv") if os.path.getsize(f) > 5]
    df = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True); df["task"] = df.dataset + "/" + df.family
    meas = [m for m in measure_cols(df) if not m.startswith("t_") and m not in ("seed", "test_err_shift", "test_nll", "gen_gap")]
    s = summarize(task_scores(df, meas)).sort_values("mean_rho", ascending=False); s.to_csv(f"{A}/cnn_summary.csv", index=False)
    it = df[df.train_err <= 0.01]
    si = summarize(task_scores(it, meas)).sort_values("mean_rho", ascending=False) if len(it) else pd.DataFrame()
    si.to_csv(f"{A}/cnn_interp.csv", index=False)
    rows = []
    for t, g in df.groupby("task"):
        G = g.test_err - g.train_err; sh = G.var() / (G.var() + g.train_err.var())
        rows.append(dict(task=t, n=len(g), share=sh, best=g.test_err.min(), spread=g.test_err.max() - g.test_err.min(),
                         frac_interp=(g.train_err <= 0.01).mean()))
    d = pd.DataFrame(rows); d.to_csv(f"{A}/cnn_decomp.csv", index=False)
    print(len(df), "models,", df.task.nunique(), "tasks"); print(d.round(3).to_string())
    print(s[["measure", "mean_rho", "mean_regret", "frac_pos", "n_tasks"]].round(3).to_string())
    print("interpolating subset:", len(it), it.task.nunique()); print(si[["measure", "mean_rho", "n_tasks"]].head(15).round(3).to_string() if len(si) else "")


if __name__ == "__main__":
    main()


def fixedloss():
    """v6: the same CNN configurations trained to a fixed training loss (cross-entropy 0.05, at most 150 epochs)."""
    fe = pd.concat([pd.read_csv(f) for f in glob.glob("results_cnn/*.csv")], ignore_index=True)
    fl = pd.concat([pd.read_csv(f) for f in glob.glob("results_cnn_fixedloss/*.csv") if os.path.getsize(f) > 5], ignore_index=True)
    fe = fe[fe.dataset.isin(fl.dataset.unique())]
    meas = [m for m in measure_cols(fl) if not m.startswith("t_") and m not in ("seed", "test_err_shift", "test_nll", "gen_gap")]
    out = {}
    for lab, d in (("fixed epochs", fe), ("fixed loss", fl)):
        d = d.assign(task=d.dataset + "/cnn", family="cnn")
        out[lab] = summarize(task_scores(d, meas)).set_index("measure").mean_rho
        out[lab + " train-err spread"] = d.groupby("dataset").train_err.agg(lambda x: x.max() - x.min()).mean()
    s = pd.DataFrame({k: v for k, v in out.items() if not k.endswith("spread")})
    s["delta"] = s["fixed loss"] - s["fixed epochs"]; s = s.sort_values("fixed loss", ascending=False)
    s.to_csv(f"{A}/cnn_fixedloss.csv")
    pd.Series({k: v for k, v in out.items() if k.endswith("spread")}).to_csv(f"{A}/cnn_fixedloss_spread.csv")
    print(s.round(3).to_string()); print({k: round(v, 3) for k, v in out.items() if k.endswith("spread")})
    return s


if __name__ == "__main__" and os.path.isdir("results_cnn_fixedloss"):
    fixedloss()
