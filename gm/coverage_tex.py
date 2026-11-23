"""LaTeX coverage table for the supplement (measure group x collection: measures run / measures defined) -> mlj/tb/coverage.tex"""
from gm._root import ROOT as _ROOT, TMP as _TMP
import pandas as pd
R = _ROOT
L = pd.read_csv(f"{R}/analysis/coverage_long.csv", keep_default_na=False)
COLS = [("internal", "Int."), ("external", "Ext."), ("cnn_tasks", "CNN"), ("fixedloss_mlp", "FL-MLP"), ("fixedloss_cnn", "FL-CNN"),
        ("label_noise", "Noise"), ("poison", "Poison"), ("large_40cand", "40 cand."), ("shift", "Shift"), ("resplit", "Resplit"),
        ("regression", "Regr."), ("double_descent", "DD"), ("zoo", "Zoo")]
SHORT = {"Information criteria, evidence and consensus": "Information criteria, evidence, consensus", "Capacity, degrees of freedom and expressed information": "Capacity, dof, expressed information", "Excess complexity, reconstruction, change sets, memorisation, valuation": "Training-data structure", "Transferability (pretrained models)": "Transferability"}
ORDER = ["Validation and resampling", "Fit statistics", "Information criteria, evidence and consensus", "Capacity, degrees of freedom and expressed information", "Stability and sensitivity", "Norms and margins (networks)", "Flatness and curvature (networks)", "Representation (PGDL)", "Zero-cost NAS proxies", "Information-theoretic", "Excess complexity, reconstruction, change sets, memorisation, valuation", "Transferability (pretrained models)"]
rows = []
for g in ORDER:
    h = L[L.group == g]
    cells = []
    for c, _ in COLS:
        x = h[h.collection == c]
        d = (x.status != "n/a").sum(); r = x.status.isin(["full", "partial"]).sum()
        cells.append("--" if d == 0 else (f"{r}/{d}" if r < d else f"\\textbf{{{r}}}"))
    rows.append(SHORT.get(g, g).replace("&", "\\&") + " & " + " & ".join(cells) + " \\\\")
open(f"{R}/mlj/tb/coverage.tex", "w").write("\n".join(rows) + "\n")
print("\n".join(rows))
