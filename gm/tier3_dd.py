"""Tier 3 coverage, double-descent sweep: every later measure round on every candidate of gm.dd_sweep (same datasets,
noise levels, seeds and widths; rows keyed like results_dd).

  addon  cheap resampling (10%/20% hold-out, 2-fold CV, 3-fold CV on 30%), prequential error / code length, learning-curve
         extrapolation, label-perturbation GDF / self-influence (+ AIC/BIC with GDF where an NLL exists)
  v7     prototype size, reconstruction from subsets, change sets, memorisation, data valuation (+ excess complexity, MLPs)
  v15    .632 / .632+ bootstrap, f-CMI (+ bound), mixup and augmentation error; MLPs: hidden-layer margins, latent-graph
         variation, perturbation-response, zero-cost NAS proxies, NTK condition number, WAIC / PSIS-LOO on the read-out
  v16    expressed information V2 (+ repeat, held-out-training variant) with the encoded predictions needed for the
         consensus criterion (p2a, p2b, p2f)

Random-features models expose scores (minimum-norm least-squares read-out, no probabilities), so they are treated like
kernel ridge: measures that need probabilities (NLL, code length, WAIC) are not defined for them.
Output: results_dd_t3/<model>_<dataset>_<noise>_<seed>.csv (resumable).
Usage: python -m gm.tier3_dd i/k
"""
import os, sys, time
import numpy as np
import pandas as pd
from .dd_sweep import DATASETS, NOISE, RF_RATIOS, MLP_WIDTHS, load, RFC, jobs
from .generic import extra_measures, nll_sum
from .v7_measures import v7_measures
from .v15_measures import v15_measures
from .v16_measures import v16_measures

OUT = "results_dd_t3"


def measures(model, fit_fn, X, y, ds, fam_v7, fam_v15, has_proba, cfg):
    out = {}
    nll = nll_sum(model.predict_proba(X), y) if has_proba else None
    out.update(extra_measures(model, fit_fn, X, y, ds["n_classes"], has_proba, nll, seed=0))
    out.update(v7_measures(model, fit_fn, X, y, ds, fam_v7))
    out.update(v15_measures(model, fit_fn, X, y, ds, fam_v15, cfg, seed=0))
    t = time.perf_counter()
    out.update(v16_measures(model, fit_fn, X, y, ds, fam_v15, seed=0))
    out["t_v16_total"] = time.perf_counter() - t
    return out


def run(mdl, name, noise, seed):
    ds = load(name, noise, seed); X, y, C = ds["Xtr"], ds["ytr"], ds["n_classes"]
    ds["seed"] = seed; ds.pop("_glmc_ref", None)
    n, d = X.shape; rows = []
    if mdl == "rf":
        for r in RF_RATIOS:
            p = max(1, int(round(r * n)))
            fit_fn = lambda A, b, p=p: RFC(d, p, C, 1000 + seed).fit(A, b)
            t0 = time.perf_counter(); m = fit_fn(X, y)
            row = dict(model="rf", dataset=f"pmlb_{name}", noise=noise, seed=seed, width=p)
            row.update(measures(m, fit_fn, X, y, ds, "krr", "randfeat", False, {}))
            row["t_t3_total"] = time.perf_counter() - t0
            rows.append(row)
    else:
        from .nn import train
        part = f"{OUT}/{mdl}_{name}_{int(100 * noise)}_{seed}.csv.partial"
        if os.path.exists(part) and os.path.getsize(part) > 5:
            rows = pd.read_csv(part, dtype={c: str for c in ("p2a", "p2b", "p2f", "p3a", "p3b", "p3f")}).to_dict("records")
        done = {int(r["width"]) for r in rows}
        for w in MLP_WIDTHS:
            if w in done:
                continue
            cfg = dict(arch="mlp", width=w, depth=1, lr=0.05, batch=32, wd=0.0, dropout=0.0, epochs=300)
            fit_fn = lambda A, b, cfg=cfg: train(cfg, A, b, ds, seed=seed)
            t0 = time.perf_counter(); m = fit_fn(X, y)
            row = dict(model="mlp", dataset=f"pmlb_{name}", noise=noise, seed=seed, width=w)
            row.update(measures(m, fit_fn, X, y, ds, "mlp", "mlp", True, cfg))
            row["t_t3_total"] = time.perf_counter() - t0
            rows.append(row); pd.DataFrame(rows).to_csv(part, index=False)
            print(mdl, name, noise, seed, w, f"{row['t_t3_total']:.0f}s", flush=True)
    return rows


def main(shard=0, nshard=1):
    os.makedirs(OUT, exist_ok=True)
    J = jobs()
    J = [j for j in J if j[0] == "rf"] + [j for j in J if j[0] == "mlp"]      # cheap random-features jobs first
    for i, (mdl, dname, z, s) in enumerate(J):
        if i % nshard != shard:
            continue
        f = f"{OUT}/{mdl}_{dname}_{int(100 * z)}_{s}.csv"
        if os.path.exists(f):
            continue
        pd.DataFrame(run(mdl, dname, z, s)).to_csv(f, index=False); print("done", f, flush=True)
        if os.path.exists(f + ".partial"):
            os.remove(f + ".partial")


if __name__ == "__main__":
    sh, ns = map(int, (sys.argv[1] if len(sys.argv) > 1 else "0/1").split("/"))
    main(sh, ns)
