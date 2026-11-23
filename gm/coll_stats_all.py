"""Every measure on one collection (five seeds; per-task seed means): mean rho, regret, frac rho>0, and mean rho among
interpolating candidates (training error <= 1%, >= 4 such candidates). Usage: python -m gm.coll_stats_all <collection>
Output analysis_5seed/allm/coll_<collection>.csv"""
from gm._root import ROOT as _ROOT, TMP as _TMP
import sys
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from .coverage import load, META, GOF
from .combo_full import NONMEAS, regret_pts

R = _ROOT


def main(coll):
    rows = []
    for S in range(5):
        F = load(S)[coll]
        ms = [m for m in F.columns if m in GOF and m not in NONMEAS and m not in META]
        for (ds, fam), g in F.groupby(["dataset", "family"]):
            T = g.test_err.values.astype(float)
            if len(g) < 6 or np.std(T) == 0:
                continue
            it = g.train_err.values <= 0.01
            for m in ms:
                x = pd.to_numeric(g[m], errors="coerce")
                if x.notna().mean() < 0.9 or not (x.std() > 0):
                    continue
                xv = x.fillna(x.median()).values
                ri = np.nan
                if it.sum() >= 4 and np.std(T[it]) > 0 and np.std(xv[it]) > 0:
                    ri = spearmanr(xv[it], T[it]).correlation
                rows.append(dict(seed=S, dataset=ds, family=fam, measure=m, rho=spearmanr(xv, T).correlation, regret=regret_pts(xv, T), rho_int=ri))
        print(coll, S, flush=True)
    D = pd.DataFrame(rows).groupby(["dataset", "family", "measure"])[["rho", "regret", "rho_int"]].mean().reset_index()
    D.to_csv(f"{R}/analysis_5seed/allm/coll_{coll}.csv", index=False)
    print(D.groupby("measure")[["rho", "regret", "rho_int"]].mean().sort_values("rho", ascending=False).round(2).to_string())


if __name__ == "__main__":
    main(sys.argv[1])
