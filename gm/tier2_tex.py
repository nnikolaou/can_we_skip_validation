"""Supp table for the Tier 2 (robustness) collections with every measure group -> mlj/tb/robust_full.tex, macros in
mlj/tables/tier2_numbers.tex"""
from gm._root import ROOT as _ROOT, TMP as _TMP
import numpy as np, pandas as pd
import gm.tier1_tex as t1

R = _ROOT
t1.S = pd.read_csv(f"{R}/analysis_5seed/tier2_summary.csv")
t1.T = pd.read_csv(f"{R}/analysis_5seed/tier2_vs_cv.csv")
G = ["large_40cand", "resplit", "shift_iid", "shift_extrapolation"]
ROWS = [("Resampling", ["cv_err", "holdout20", "cv2", "boot632p"]),
        ("Fit statistics", ["train_err", "train_nll", "mix_err"]),
        ("Complexity and stability", ["dof", "flip_rate_s03"]),
        ("Refit-based complexity", ["fcmi", "v2", "mem_mean", "gdf"]),
        ("Fit + complexity", ["fcmi_bound_err"])]
t1.table(G, ROWS, cols=("rho", "regret"), out=f"{R}/mlj/tb/robust_full.tex")
D = {}
for g, k in zip(G, ("L", "R", "I", "X")):
    for m, n in (("cv_err", "Cv"), ("boot632p", "Boot"), ("fcmi_bound_err", "Fcb"), ("v2", "V"), ("train_err", "Tr"), ("holdout20", "Ho")):
        v = t1.val(g, m); D[f"tT{n}{k}"] = "--" if not np.isfinite(v) else f"{v:.2f}"
open(f"{R}/mlj/tables/tier2_numbers.tex", "w").write("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in D.items()))
print(open(f"{R}/mlj/tb/robust_full.tex").read())
