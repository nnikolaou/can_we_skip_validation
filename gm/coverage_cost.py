"""Gap list by measure round x collection, with an estimate of the CPU time needed to fill it (median per-candidate time of
that round by family, measured on the internal data, x candidates of the collection, x 5 seeds for the stochastic families).
-> analysis/coverage_gaps.csv"""
from gm._root import ROOT as _ROOT, TMP as _TMP
import glob
import numpy as np, pandas as pd
R = _ROOT
L = pd.read_csv(f"{R}/analysis/coverage_long.csv")
ROUND_SRC = {"addon": "results_addon", "v7": "results_v7", "v15": "results_v15", "v16": "results_v16"}
def rd(d): return pd.concat([pd.read_csv(f, low_memory=False) for f in glob.glob(f"{R}/{d}/*.csv")], ignore_index=True)
cols = {}; tmed = {}
for r, d in ROUND_SRC.items():
    x = rd(d); t = [c for c in x.columns if c.startswith("t_") and c != "t_train"]
    x["tt"] = x[t].sum(axis=1); tmed[r] = x.groupby("family").tt.median().to_dict()
    cols[r] = set(x.columns)
p = rd("results_pmlb"); t = [c for c in p.columns if c.startswith("t_nn")]; p["tt"] = p[t].sum(axis=1); tmed["nn"] = p.groupby("family").tt.median().to_dict()
NN = set(L[L.group.str.contains("networks|PGDL", regex=True) & ~L.measure.isin(cols["v15"])].measure)
def rnd(m):
    for r in ("v16", "v15", "v7", "addon"):
        if m in cols[r] or (r == "v16" and m == "consensus_v2"):
            return r
    return "nn" if m in NN else "base"
L["round"] = L.measure.map(rnd)
G = L[L.status == "GAP"]
# candidates per collection by family (seed 0)
from gm.coverage import load, FAMN
F0 = load(0)
rows = []
for (c, r), g in G.groupby(["collection", "round"]):
    fam_counts = F0[c].family.map(lambda x: FAMN.get(x, x)).value_counts().to_dict()
    defined = set().union(*[set(s.split(",")) for s in g.defined_families.fillna("")])
    sec = 0.0
    for f, n in fam_counts.items():
        if f in defined or c in ("regression", "zoo", "double_descent"):
            med = tmed.get(r, {}).get(f, tmed.get(r, {}).get("mlp" if f in ("randfeat",) else "logreg", 0.5))
            sec += n * med * (5 if f in ("rf", "gbm", "mlp", "cnn", "randfeat") else 1)
    rows.append(dict(collection=c, round=r, n_measures=len(g), measures=" ".join(sorted(g.measure)), est_cpu_hours=sec / 3600))
O = pd.DataFrame(rows).sort_values(["collection", "round"])
O.to_csv(f"{R}/analysis/coverage_gaps.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 120)
print(O.round(1).to_string(index=False)); print("total h", O.est_cpu_hours.sum().round(1))
