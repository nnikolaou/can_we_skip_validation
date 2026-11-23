"""Figure 1 with every measure: mean within-task Spearman rho with test error per family on the original collection
(25 datasets; CNN: 3 image tasks) and pooled over all families per dataset, five training seeds (stochastic families per
seed, deterministic from seed 0; per-task seed means). A measure is scored on a task when it is available for >= 90% of
the candidates (missing values set to the task median). Output analysis_5seed/allm/heatmap_{fam,pooled}.csv"""
from gm._root import ROOT as _ROOT, TMP as _TMP
import glob, os
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from .combo_full import frames, NONMEAS
from .coverage import META, GOF

R = _ROOT
OUT = f"{R}/analysis_5seed/allm"


def orig_datasets():
    d = set()
    for f in glob.glob(f"{R}/results/*.csv"):
        d |= set(pd.read_csv(f, usecols=["dataset"]).dataset)
    return d


def score(g, ms):
    T = g.test_err.values.astype(float); G = (g.test_err - g.train_err).values.astype(float)
    out = {}
    if len(g) < 6 or np.std(T) == 0:
        return out
    for m in ms:
        if m not in g:
            continue
        x = pd.to_numeric(g[m], errors="coerce")
        if x.notna().mean() < 0.9 or x.std() == 0 or not np.isfinite(x.std()):
            continue
        x = x.fillna(x.median()).values
        out[m] = (spearmanr(x, T).correlation, spearmanr(x, G).correlation if np.std(G) > 0 else np.nan)
    return out


def main():
    od = orig_datasets()
    rows = []
    for S in range(5):
        fr, M = frames(S)
        ms = [m for m in M if m in GOF and m not in NONMEAS and m not in META and GOF[m] != "Transferability (pretrained models)"] + ["cons_task"]
        I = fr["internal"]; I = I[I.dataset.isin(od)]
        for (ds, fam), g in I.groupby(["dataset", "family"]):
            for m, (r, rg) in score(g, ms).items():
                rows.append(dict(seed=S, setting="within", dataset=ds, family=fam, measure=m, rho=r, rho_gap=rg))
        for ds, g in I.groupby("dataset"):
            for m, (r, rg) in score(g, ms).items():
                rows.append(dict(seed=S, setting="pooled", dataset=ds, family="pooled", measure=m, rho=r, rho_gap=rg))
        print("seed", S, len(rows), flush=True)
    D = pd.DataFrame(rows)
    T = D.groupby(["setting", "dataset", "family", "measure"])[["rho", "rho_gap"]].mean().reset_index()
    os.makedirs(OUT, exist_ok=True)
    T.to_csv(f"{OUT}/heatmap_tasks.csv", index=False)
    S_ = T.groupby(["family", "measure"]).agg(mean_rho=("rho", "mean"), mean_rho_gap=("rho_gap", "mean"),
                                               frac_pos=("rho", lambda x: (x > 0).mean()), n_tasks=("rho", "size")).reset_index()
    S_.to_csv(f"{OUT}/heatmap_summary.csv", index=False)
    print(S_.pivot(index="measure", columns="family", values="mean_rho").round(2).to_string())


if __name__ == "__main__":
    main()
