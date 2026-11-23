"""Figure for the double-descent sweep: mean curves (over datasets and seeds) of test error, training error, 5-fold CV
and three gap-tracking measures, each min-max scaled within its sweep, against parameters / (n x classes)."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .dd_analysis import load

D = load()
D["x"] = D.params_per_nC.round(2) if True else D.params_per_nC
fig, ax = plt.subplots(2, 2, figsize=(9, 6.2), sharey=True); ax = ax.ravel()
SER = {"rf": [("test_err", "test error", "k", "-"), ("train_err", "training error", "0.55", ":"), ("cv_err", "5-fold CV", "#1f5fbf", "-"),
              ("norm", "readout norm", "#c0392b", "--"), ("flip_rate_s03", "flip rate", "#e67e22", "-."), ("param_count", "parameter count", "#7f8c8d", "--")],
       "mlp": [("test_err", "test error", "k", "-"), ("train_err", "training error", "0.55", ":"), ("cv_err", "5-fold CV", "#1f5fbf", "-"),
               ("log_pacbayes_mag_flat", "PAC-Bayes flatness", "#c0392b", "--"), ("flip_rate_s03", "flip rate", "#e67e22", "-."),
               ("param_count", "parameter count", "#7f8c8d", "--")]}
k = 0
for mdl, name in (("rf", "Random features"), ("mlp", "One-hidden-layer MLP")):
    for nz in (0.0, 0.2):
        a = ax[k]; k += 1
        G = D[(D.model == mdl) & (D.noise == nz)].copy()
        for col, lab, c, ls in SER[mdl]:
            def scale(s):
                s = np.log(s) if col == "param_count" else s
                return (s - s.min()) / (s.max() - s.min() + 1e-12)
            G["v"] = G.groupby(["dataset", "seed"])[col].transform(scale)
            G["xr"] = G.groupby(["dataset", "seed"]).cumcount()
            M = G.groupby("width" if mdl == "mlp" else "ratio").agg(x=("params_per_nC", "median"), v=("v", "mean")).sort_values("x")
            a.plot(M.x, M.v, color=c, ls=ls, lw=2 if col == "test_err" else 1.4, label=lab)
        a.axvline(1, color="0.7", lw=0.8)
        a.set_xscale("log"); a.set_title(f"{name}, {int(100 * nz)}% label noise", fontsize=9)
        a.set_xlabel("parameters / ($n\\times$classes)", fontsize=8); a.tick_params(labelsize=7)
        if k in (1, 3):
            a.set_ylabel("min-max scaled (mean over tasks)", fontsize=8)
        if k in (2, 4):
            a.legend(fontsize=6.5, frameon=False, loc="upper right")
plt.tight_layout()
plt.savefig("paper/figures/fig_dd.pdf"); plt.savefig("analysis/fig_dd.png", dpi=110)
