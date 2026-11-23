"""Expressed information (V2, v16) for every candidate of the double-descent sweep (gm.dd_sweep): the same datasets,
noise levels, seeds and widths; rows keyed like results_dd. Output results_dd_v16/<model>_<dataset>_<noise>_<seed>.csv."""
import os, sys
import numpy as np
import pandas as pd
from .dd_sweep import DATASETS, NOISE, N, RF_RATIOS, MLP_WIDTHS, load, RFC, jobs
from .v16_measures import v16_measures

OUT = "results_dd_v16"


def run(mdl, name, noise, seed):
    ds = load(name, noise, seed); X, y, C = ds["Xtr"], ds["ytr"], ds["n_classes"]
    n, d = X.shape; rows = []
    if mdl == "rf":
        for r in RF_RATIOS:
            p = max(1, int(round(r * n)))
            fit_fn = lambda A, b, p=p: RFC(d, p, C, 1000 + seed).fit(A, b)
            row = dict(model="rf", dataset=f"pmlb_{name}", noise=noise, seed=seed, width=p)
            row.update({k: v for k, v in v16_measures(None, fit_fn, X, y, ds, "rf").items() if not k.startswith("p")})
            rows.append(row)
    else:
        from .nn import train
        ds["seed"] = seed
        for w in MLP_WIDTHS:
            cfg = dict(arch="mlp", width=w, depth=1, lr=0.05, batch=32, wd=0.0, dropout=0.0, epochs=300)
            fit_fn = lambda A, b, cfg=cfg: train(cfg, A, b, ds, seed=seed)
            row = dict(model="mlp", dataset=f"pmlb_{name}", noise=noise, seed=seed, width=w)
            row.update({k: v for k, v in v16_measures(None, fit_fn, X, y, ds, "mlp").items() if not k.startswith("p")})
            rows.append(row); print(name, noise, seed, w, round(row["v2"], 3), flush=True)
    return rows


def main(shard=0, nshard=1):
    os.makedirs(OUT, exist_ok=True)
    for i, (mdl, d, z, s) in enumerate(jobs()):
        if i % nshard != shard:
            continue
        f = f"{OUT}/{mdl}_{d}_{int(100 * z)}_{s}.csv"
        if os.path.exists(f):
            continue
        pd.DataFrame(run(mdl, d, z, s)).to_csv(f, index=False); print("done", f, flush=True)


if __name__ == "__main__":
    sh, ns = map(int, (sys.argv[1] if len(sys.argv) > 1 else "0/1").split("/"))
    main(sh, ns)
