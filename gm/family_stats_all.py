"""Per-task scores of every measure on the internal data (original and PMLB collections), five seeds: Spearman rho with
test error and with the gap, and selection regret, within families and across families (pooled per dataset).
Same scoring rule as gm.heatmap_all. Output analysis_5seed/allm/famstats_tasks.csv (per task, seed means)."""
from gm._root import ROOT as _ROOT, TMP as _TMP
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from .combo_full import frames, NONMEAS, regret_pts
from .coverage import META, GOF
from .heatmap_all import orig_datasets

R = _ROOT


def score(g, ms):
    T = g.test_err.values.astype(float); G = (g.test_err - g.train_err).values.astype(float)
    out = {}
    if len(g) < 6 or np.std(T) == 0:
        return out
    for m in ms:
        if m not in g:
            continue
        x = pd.to_numeric(g[m], errors="coerce")
        if x.notna().mean() < 0.9 or not (x.std() > 0):
            continue
        x = x.fillna(x.median()).values
        out[m] = (spearmanr(x, T).correlation, spearmanr(x, G).correlation if np.std(G) > 0 else np.nan, regret_pts(x, T))
    return out


def main():
    od = orig_datasets(); rows = []
    for S in range(5):
        fr, M = frames(S)
        ms = [m for m in M if m in GOF and m not in NONMEAS and m not in META and GOF[m] != "Transferability (pretrained models)"] + ["cons_task"]
        I = fr["internal"]
        for (ds, fam), g in I.groupby(["dataset", "family"]):
            for m, (r, rg, reg) in score(g, ms).items():
                rows.append(dict(seed=S, setting="within", dataset=ds, family=fam, measure=m, rho=r, rho_gap=rg, regret=reg))
        for ds, g in I.groupby("dataset"):
            for m, (r, rg, reg) in score(g, ms).items():
                rows.append(dict(seed=S, setting="pooled", dataset=ds, family="pooled", measure=m, rho=r, rho_gap=rg, regret=reg))
        print("seed", S, flush=True)
    D = pd.DataFrame(rows)
    T = D.groupby(["setting", "dataset", "family", "measure"])[["rho", "rho_gap", "regret"]].mean().reset_index()
    T["coll"] = np.where(T.dataset.isin(od), "original", "pmlb")
    T.to_csv(f"{R}/analysis_5seed/allm/famstats_tasks.csv", index=False)


if __name__ == "__main__":
    main()
