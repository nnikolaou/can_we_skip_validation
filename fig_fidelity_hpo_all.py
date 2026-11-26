"""Supplementary figures 'fidelity' and 'hpo' regenerated from the five-seed analysis (analysis_5seed); the fidelity
figure adds the depth-3 tree and the meta-model on every training-data-only measure (regret and approximate cost as in
the Supplementary table 'Selection strategies')."""
import sys
from gm._root import ROOT as R
sys.path.insert(0, f"{R}/paper")
import pandas as pd
import make_figures as mf

mf.A = f"{R}/analysis_5seed"; mf.OUT = f"{R}/paper/figures"
# every-measure learned strategies (Supp. table 'Selection strategies'; cost: training all candidates + measures)
EXTRA = {"within-family": [("depth-3 tree, every measure", 105, 1.61), ("meta-model, every measure", 105, 1.01)],
         "cross-family": [("depth-3 tree, every measure", 95, 5.07), ("meta-model, every measure", 95, 3.01)]}


def fidelity():
    s = pd.read_csv(f"{mf.A}/fidelity_summary.csv")
    rows = []
    for st, L in EXTRA.items():
        for lab, c, r in L:
            rows.append(dict(setting=st, method=lab, cost_rel=c / 100, regret=r))
    pd.concat([s, pd.DataFrame(rows)], ignore_index=True).to_csv(f"{R}/analysis_5seed/allm/fidelity_summary_all.csv", index=False)
    orig = mf.pd.read_csv
    def rc(path, *a, **k):
        if path.endswith("fidelity_summary.csv"):
            path = f"{R}/analysis_5seed/allm/fidelity_summary_all.csv"
        return orig(path, *a, **k)
    mf.pd.read_csv = rc
    src = mf.fig_fidelity.__code__
    # add the two learned strategies to the plotted set
    import types
    g = dict(mf.fig_fidelity.__globals__)
    code = open(f"{R}/paper/make_figures.py").read()
    start = code.index("def fig_fidelity():"); end = code.index("def fig_shap():")
    body = code[start:end].replace('"rule -> CV5 (k=8)": ("rule→CV, k=8", RED, "v")}',
        '"rule -> CV5 (k=8)": ("rule→CV, k=8", RED, "v"), "depth-3 tree, every measure": ("depth-3 tree, every measure", RED, "P"),'
        ' "meta-model, every measure": ("meta-model, every measure", RED, "*")}')
    body = body.replace('"rule -> CV5 (k=8)": (4, -8), "CV5": (-30, 5)}', '"rule -> CV5 (k=8)": (4, -8), "CV5": (-30, 5), "depth-3 tree, every measure": (5, 2), "meta-model, every measure": (5, -6)}')
    body = body.replace("a.scatter(x, y, color=col, marker=mk, s=22,", "a.scatter(x, y, color=col, marker=mk, s=48 if mk in 'P*' else 22,")
    body = body.replace('("depth-3 tree, every measure", RED, "P")', '("tree, every measure", RED, "P")').replace('("meta-model, every measure", RED, "*")', '("meta-model,\\nevery measure", RED, "*")')
    exec(body, g)
    g["fig_fidelity"]()
    mf.pd.read_csv = orig


if __name__ == "__main__":
    fidelity()
    mf.fig_hpo()
    print("done")
