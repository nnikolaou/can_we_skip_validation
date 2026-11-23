"""Tier 3 coverage, model zoo: every measure defined for the logistic-regression probe, on every (target, extractor)
candidate of gm.zoo, for the five zoo seeds (extractors retrained per seed exactly as in gm.zoo).

A candidate is the pipeline  image -> frozen extractor features -> standardisation -> L2 logistic regression (C = 1).
Refit-based measures refit the standardisation and the probe on the subset (the extractor stays frozen); input-space
measures (flip rate at sigma 0.1, input sensitivity, mixup, augmentation by one-pixel shifts) perturb the IMAGES.
  generic  training NLL, margins (10th percentile), degrees of freedom of the probe (trace of the regularised hat
           matrix), AICc, flip rate (sigma 0.1), input sensitivity, label-perturbation GDF
  probe    logistic-regression measures of the main study: TIC, Laplace evidence, Hessian trace / top eigenvalue,
           effective dimension, parameter count, squared weight norm, radius-margin, WAIC / PSIS-LOO
  addon, v7 (no excess-complexity: not a network), v15 (bootstrap, f-CMI, mixup / augmentation), v16 (V2 + consensus codes)
Output: results_zoo_t3/zoo_t3.csv (seed 0) and zoo_t3_s<seed>.csv; keyed (target, extractor).
Usage: GM_SEED=s python -m gm.tier3_zoo [i/k]
"""
import os, sys, time
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .zoo import sources, targets, build_zoo, feats
from .classical import Logistic
from .generic import generic_measures, extra_measures, nll_sum
from .v7_measures import v7_measures
from .v15_measures import v15_measures, logreg_waic
from .v16_measures import v16_measures

OUT = "results_zoo_t3"
SHAPE = (14, 14)


class Probe:
    def __init__(self, net):
        self.net = net

    def _f(self, X):
        return feats(self.net, np.asarray(X, np.float32).reshape(-1, *SHAPE))[0]

    def fit(self, X, y):
        F = self._f(X); self.sc = StandardScaler().fit(F)
        self.lr = LogisticRegression(C=1.0, max_iter=2000).fit(np.nan_to_num(self.sc.transform(F)), y)
        self.classes_ = self.lr.classes_
        return self

    def z(self, X):
        return np.nan_to_num(self.sc.transform(self._f(X)))

    def predict(self, X):
        return self.lr.predict(self.z(X))

    def predict_proba(self, X):
        return self.lr.predict_proba(self.z(X))


def score(ext, Xtr, ytr, Xte, yte):
    n = len(ytr); X = Xtr.reshape(n, -1).astype(np.float32); C = int(max(ytr.max(), yte.max())) + 1
    ds = dict(n_classes=C, Xte=Xte.reshape(len(yte), -1).astype(np.float32), img_shape=(1,) + SHAPE, seed=0)
    fit_fn = lambda A, b: Probe(ext["net"]).fit(A, b)
    t0 = time.perf_counter(); m = fit_fn(X, ytr); t_fit = time.perf_counter() - t0
    row = dict(test_err_check=float(np.mean(m.predict(ds["Xte"]) != yte)))
    # probe-specific measures on the standardised features (same quantities as for logistic regression in the main study)
    t = time.perf_counter(); Z = m.z(X); pipe = make_pipeline(m.lr)
    spec, dof, _ = Logistic().specific(pipe, {"C": 1.0, "poly": 1}, Z, ytr, ds)
    row.update(spec); row["t_probe_specific"] = time.perf_counter() - t + t_fit
    t = time.perf_counter()
    try:
        row.update(logreg_waic(pipe, Z, ytr))
    except Exception as e:
        print("waic failed", e, flush=True)
    row["t_waic"] = time.perf_counter() - t + t_fit
    g = generic_measures(m, fit_fn, X, ytr, C, dof=dof, has_proba=True, do_cv=False, do_rand=False, seed=0)
    row.update({k: v for k, v in g.items() if k not in ("train_err",)})
    nll = nll_sum(m.predict_proba(X), ytr)
    row.update(extra_measures(m, fit_fn, X, ytr, C, True, nll, seed=0))
    row.update(v7_measures(m, fit_fn, X, ytr, ds, "logreg"))
    row.update(v15_measures(m, fit_fn, X, ytr, ds, "probe", {}, seed=0))
    t = time.perf_counter(); row.update(v16_measures(m, fit_fn, X, ytr, ds, "probe", seed=0)); row["t_v16_total"] = time.perf_counter() - t
    row["t_t3_total"] = time.perf_counter() - t0
    return row


def main(shard=0, nshard=1):
    seed = int(os.environ.get("GM_SEED", "0"))
    os.makedirs(OUT, exist_ok=True)
    out = f"{OUT}/zoo_t3.csv" if seed == 0 else f"{OUT}/zoo_t3_s{seed}.csv"
    part = f"{out}.part{shard}"
    if os.path.exists(out):
        return
    cache = f"{OUT}/zoo_nets_s{seed}.pt"
    S = sources(); T = targets()
    if os.path.exists(cache):
        zoo = torch.load(cache, weights_only=False)
    else:
        zoo = build_zoo(S, seed); torch.save(zoo, cache)
    rows = pd.read_csv(part).to_dict("records") if os.path.exists(part) else []
    done = {(r["target"], r["extractor"]) for r in rows}
    jobs = [(t, e) for t in T for e in range(len(zoo))]
    for i, (tname, ei) in enumerate(jobs):
        ext = zoo[ei]
        if i % nshard != shard or (tname, ext["name"]) in done:
            continue
        Xtr, ytr, Xte, yte = T[tname]
        r = score(ext, Xtr, ytr, Xte, yte); r.update(target=tname, extractor=ext["name"], seed=seed)
        rows.append(r); pd.DataFrame(rows).to_csv(part, index=False)
        print(seed, tname, ext["name"], f"{r['t_t3_total']:.1f}s", flush=True)
    # merge shards when all are complete
    parts = [f"{out}.part{j}" for j in range(nshard)]
    if all(os.path.exists(p) for p in parts):
        A = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
        if len(A) == len(jobs):
            A.to_csv(out, index=False)
            for p in parts:
                os.remove(p)


if __name__ == "__main__":
    sh, ns = map(int, (sys.argv[1] if len(sys.argv) > 1 else "0/1").split("/"))
    main(sh, ns)
