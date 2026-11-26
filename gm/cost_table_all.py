"""Supplementary table: compute cost and mean rho of every measure (the data of the main-text figure 'Ranking quality
against compute cost'), from analysis_5seed/allm/cost_all.csv. Output: mlj/tb/cost_all.tex (longtable rows)."""
from gm._root import ROOT as _ROOT, TMP as _TMP
import pandas as pd
R = _ROOT
from gm.fig_heatmap_all import NAME, SHORTG
from gm.coverage import GOF

DUP = {"pacbayes_flat", "pacbayes_mag_flat"}
EXTRA_NAME = {"dof_ratio": "effective dof$/n$", "mean_leaves": "mean leaves per tree", "depth": "tree depth"}
EXTRA_GROUP = {"mean_leaves": "Capacity, degrees of freedom and expressed information", "depth": "Capacity, degrees of freedom and expressed information",
               "cons_task": "Information criteria, evidence and consensus"}


def main():
    c = pd.read_csv(f"{R}/analysis_5seed/allm/cost_all.csv")
    c = c[~c.measure.isin(DUP)]
    p = c.groupby("measure").agg(cost=("rel_cost", "median"), rho=("mean_rho", "mean"), nf=("family", "size")).reset_index()
    p["group"] = p.measure.map(lambda m: SHORTG.get(EXTRA_GROUP.get(m, GOF.get(m, "")), EXTRA_GROUP.get(m, GOF.get(m, "Other"))))
    p["name"] = p.measure.map(lambda m: EXTRA_NAME.get(m, NAME.get(m, m.replace("_", r"\_"))))
    p = p.sort_values(["group", "cost"])
    L = []
    for g, h in p.groupby("group", sort=False):
        L.append(f"\\multicolumn{{4}}{{@{{}}l}}{{\\emph{{{g}}}}} \\\\")
        for _, r in h.iterrows():
            cost = f"{r.cost:.3f}" if r.cost < 0.1 else f"{r.cost:.2f}"
            L.append(f"\\quad {r['name']} & {int(r.nf)} & {cost} & {r.rho:.2f} \\\\")
    open(f"{R}/mlj/tb/cost_all.tex", "w").write("\n".join(L) + "\n")
    print(len(p), "measures")


if __name__ == "__main__":
    main()
