"""v14 (part B): a controlled double-descent sweep through the interpolation threshold.

Two model types, each swept in width at a fixed training-set size n = 400 on four PMLB datasets (magic, spambase,
satimage, segmentation), with 0% or 20% symmetric label noise injected into the TRAINING labels (test labels clean):
  rf   random-features classifier: z = ReLU(W x / sqrt(d)), W Gaussian and fixed; minimum-norm least-squares readout on
       centred one-hot targets (the classical double-descent model; interpolation threshold at p = n features);
       p / n in {0.05, ..., 20}; three feature seeds
  mlp  one-hidden-layer ReLU network, SGD with momentum, no weight decay or dropout, 300 epochs (batch 32, cosine
       schedule); width 1 ... 1024; one seed
Every candidate gets the generic measures of the main study (training error, margins, flip rates, input sensitivity,
random-label fit, 5-fold CV), a 20% hold-out, parameter count, degrees of freedom, a label-perturbation GDF score and a
norm; MLPs also get all network-specific measures (norms, margin-normalised bounds, flatness, sharpness, curvature, ...).
Rows: results_dd/<model>_<dataset>_<noise>_<seed>.csv (resumable).
"""
import os, sys, time, warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
OUT = "results_dd"
DATASETS = ["magic", "spambase", "satimage", "segmentation"]
NOISE = [0.0, 0.2]
N = 400
RF_RATIOS = [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.85, 0.95, 1.0, 1.05, 1.2, 1.5, 2, 3, 5, 10, 20]
MLP_WIDTHS = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 128, 256, 512, 1024]


def load(name, noise, seed=0):
    from .data import pmlb_dataset
    from sklearn.model_selection import train_test_split
    ds = dict(pmlb_dataset(name))
    X, y = ds["Xtr"], ds["ytr"]
    if len(y) > N:
        X, _, y, _ = train_test_split(X, y, train_size=N, stratify=y, random_state=seed)
    C = int(max(ds["ytr"].max(), ds["yte"].max())) + 1
    y = y.copy()
    if noise > 0:
        rng = np.random.RandomState(100 + seed)
        idx = rng.choice(len(y), int(round(noise * len(y))), replace=False)
        y[idx] = (y[idx] + rng.randint(1, C, len(idx))) % C
    ds.update(Xtr=X.astype(np.float32), ytr=y, n_classes=C, name=f"pmlb_{name}")
    return ds


class RFC:
    """Random-features classifier with a minimum-norm least-squares readout."""

    def __init__(self, d, p, C, seed):
        self.W = np.random.RandomState(seed).randn(d, p).astype(np.float64) / np.sqrt(d)
        self.C, self.p, self.seed = C, p, seed

    def feats(self, X):
        return np.maximum(np.asarray(X, float) @ self.W, 0.0)

    def fit(self, X, y):
        Z = self.feats(X)
        Y = np.eye(self.C)[y] - 1.0 / self.C
        self.B = np.linalg.lstsq(Z, Y, rcond=None)[0]
        return self

    def scores(self, X):
        return self.feats(X) @ self.B

    def predict(self, X):
        return self.scores(X).argmax(1)


def holdout(fit_fn, X, y, seed=0):
    from .generic import _strat_split
    tr, va = _strat_split(y, 0.2, seed)
    return float(np.mean(fit_fn(X[tr], y[tr]).predict(X[va]) != y[va]))


def gdf(fit_fn, model, X, y, C, frac=0.1, seed=0):
    """Fraction of label-perturbed training points whose prediction follows the new label (x n)."""
    rng = np.random.RandomState(seed + 5)
    idx = rng.choice(len(y), max(1, int(round(frac * len(y)))), replace=False)
    y2 = y.copy(); y2[idx] = (y2[idx] + rng.randint(1, C, len(idx))) % C
    p2 = np.asarray(fit_fn(X, y2).predict(X[idx]))
    return float(np.mean(p2 == y2[idx]))


def readout_flatness(model, X, y, target=0.1):
    base = np.mean(model.predict(X) != y); B0 = model.B.copy(); s0 = np.sqrt(np.mean(B0 ** 2)) + 1e-12
    rng = np.random.RandomState(0); lo, hi = -6.0, 1.0
    for _ in range(12):
        mid = (lo + hi) / 2; errs = []
        for _ in range(3):
            model.B = B0 + rng.randn(*B0.shape) * (10 ** mid) * s0
            errs.append(np.mean(model.predict(X) != y))
        model.B = B0
        if np.mean(errs) - base > target:
            hi = mid
        else:
            lo = mid
    return float(-2 * lo)      # log10 of 1/sigma^2 (higher = sharper)


def run_rf(name, noise, seed):
    from .generic import generic_measures
    ds = load(name, noise, seed); X, y, C = ds["Xtr"], ds["ytr"], ds["n_classes"]
    n, d = X.shape
    rows = []
    for r in RF_RATIOS:
        p = max(1, int(round(r * n)))
        fit_fn = lambda A, b, p=p: RFC(d, p, C, 1000 + seed).fit(A, b)
        t0 = time.perf_counter(); m = fit_fn(X, y)
        row = dict(model="rf", dataset=f"pmlb_{name}", noise=noise, seed=seed, n=n, width=p, ratio=r,
                   param_count=p * C, params_per_nC=p / n)
        row.update(generic_measures(m, fit_fn, X, y, C, dof=min(p, n), has_proba=False, cv_k=5, seed=seed))
        row["test_err"] = float(np.mean(m.predict(ds["Xte"]) != ds["yte"]))
        row["holdout20"] = holdout(fit_fn, X, y, seed)
        row["gdf"] = gdf(fit_fn, m, X, y, C, seed=seed)
        row["norm"] = float(np.log(np.linalg.norm(m.B) + 1e-12))
        row["train_mse"] = float(np.mean((m.scores(X) - (np.eye(C)[y] - 1.0 / C)) ** 2))
        row["sharpness"] = readout_flatness(m, X, y)
        row["t_total"] = time.perf_counter() - t0
        rows.append(row)
    return rows


def run_mlp(name, noise, seed):
    from .generic import generic_measures
    from .nn import train, nn_specific
    ds = load(name, noise, seed); X, y, C = ds["Xtr"], ds["ytr"], ds["n_classes"]
    ds["seed"] = seed
    n, d = X.shape
    rows = []
    for w in MLP_WIDTHS:
        cfg = dict(arch="mlp", width=w, depth=1, lr=0.05, batch=32, wd=0.0, dropout=0.0, epochs=300)
        fit_fn = lambda A, b, cfg=cfg: train(cfg, A, b, ds, seed=seed)
        t0 = time.perf_counter(); m = fit_fn(X, y)
        spec = nn_specific(m, cfg, X, y, ds)
        P = spec["param_count"]
        row = dict(model="mlp", dataset=f"pmlb_{name}", noise=noise, seed=seed, n=n, width=w, params_per_nC=P / (n * C))
        row.update(spec)
        row.update(generic_measures(m, fit_fn, X, y, C, dof=spec.get("eff_dim_diagF", np.nan), has_proba=True, cv_k=5, seed=seed))
        row["test_err"] = float(np.mean(m.predict(ds["Xte"]) != ds["yte"]))
        row["holdout20"] = holdout(fit_fn, X, y, seed)
        row["gdf"] = gdf(fit_fn, m, X, y, C, seed=seed)
        row["t_total"] = time.perf_counter() - t0
        rows.append(row)
        print(name, noise, w, round(row["train_err"], 3), round(row["test_err"], 3), round(row["t_total"], 1), flush=True)
    return rows


def jobs():
    J = [("rf", d, z, s) for d in DATASETS for z in NOISE for s in (0, 1, 2)]
    J += [("mlp", d, z, 0) for d in DATASETS for z in NOISE]
    # five seeds: random-feature seeds 3-4 and MLP seeds 1-4 (training seed and noise draw)
    J += [("rf", d, z, s) for s in (3, 4) for d in DATASETS for z in NOISE]
    J += [("mlp", d, z, s) for s in (1, 2, 3, 4) for d in DATASETS for z in NOISE]
    return J


def main(shard=0, nshard=1):
    os.makedirs(OUT, exist_ok=True)
    for i, (mdl, d, z, s) in enumerate(jobs()):
        if i % nshard != shard:
            continue
        f = f"{OUT}/{mdl}_{d}_{int(100 * z)}_{s}.csv"
        if os.path.exists(f):
            continue
        rows = run_rf(d, z, s) if mdl == "rf" else run_mlp(d, z, s)
        pd.DataFrame(rows).to_csv(f, index=False)
        print("done", f, flush=True)


if __name__ == "__main__":
    a = sys.argv[1:] if len(sys.argv) > 1 else ["0/1"]
    sh, ns = map(int, a[0].split("/"))
    main(sh, ns)
