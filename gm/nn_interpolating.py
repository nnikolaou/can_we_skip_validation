"""Deep-learning measures restricted to (near-)interpolating networks (train error <= 1%)."""
import pandas as pd
import gm.analyze as A
df = A.load(); meas = A.measure_cols(df)
nn = df[df.family.isin(["mlp", "cnn"]) & (df.train_err <= 0.01)]
A.MIN_MODELS = 5
sc = A.task_scores(nn, [m for m in meas if nn[m].notna().mean() > 0.8])
out = sc.groupby("measure").agg(mean_rho=("rho", "mean"), mean_rho_gap=("rho_gap", "mean"), n_tasks=("rho", "size"),
                                frac_pos=("rho", lambda x: (x > 0).mean())).sort_values("mean_rho", ascending=False)
out.to_csv("analysis/nn_interpolating.csv")
print(len(nn), "models;", sc.task.nunique(), "tasks"); print(out.round(2).head(12).to_string())
