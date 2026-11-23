"""Extension 5: regression tasks (squared loss), where classical criteria are best founded.

Families: ridge (optionally degree-2 features), k-NN, kernel ridge (RBF), regression tree, random forest,
LightGBM, MLP. Targets are standardised with training statistics; errors are MSE on that scale.
Column names reuse the classification pipeline (train_err = training MSE, test_err = test MSE,
cv_err = 5-fold CV MSE, gen_gap = test - train) so that all analysis code applies unchanged.

Usage: python -m gm.regression [--shard i/k] [--out results_reg] [--datasets a,b]
"""
import argparse, copy, itertools, math, os, time, traceback, zlib, warnings
import numpy as np
import pandas as pd
from scipy.linalg import eigh
from sklearn.datasets import make_friedman1, make_friedman2, make_friedman3, make_regression
from sklearn.model_selection import train_test_split, KFold
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor, NearestNeighbors
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics.pairwise import rbf_kernel
import lightgbm as lgb
import torch, torch.nn as nn, torch.nn.functional as F

from .data import DATA_DIR

warnings.filterwarnings("ignore")
torch.set_num_threads(1)
PMLB_REG = ["1028_SWD", "1030_ERA", "1193_BNG_lowbwt", "197_cpu_act", "201_pol", "215_2dplanes", "218_house_8L",
            "225_puma8NH", "294_satellite_image", "344_mv", "503_wind", "529_pollen", "537_houses", "574_house_16H"]
URL = "https://media.githubusercontent.com/media/EpistasisLab/pmlb/master/datasets/{0}/{0}.tsv.gz"


# ------------------------------------------------------------------ data
def _finish(name, Xtr, ytr, Xte, yte, source, noise=None):
    sx = StandardScaler().fit(Xtr); my, sy = ytr.mean(), ytr.std() + 1e-12
    return dict(name=name, Xtr=sx.transform(Xtr).astype(np.float32), ytr=((ytr - my) / sy).astype(np.float32),
                Xte=sx.transform(Xte).astype(np.float32), yte=((yte - my) / sy).astype(np.float32),
                source=source, true_noise=noise, kind="tabular")


def reg_datasets():
    out = []
    for i, (n, noise) in enumerate([(200, 0.5), (1000, 0.5), (200, 3.0), (1000, 3.0)]):
        X, y = make_friedman1(n + 5000, n_features=10, noise=noise, random_state=200 + i)
        out.append(_finish(f"reg_friedman1_n{n}_s{noise}", X[:n], y[:n], X[n:], y[n:], "synthetic", noise))
    X, y = make_friedman2(5500, noise=100, random_state=210); out.append(_finish("reg_friedman2_n500", X[:500], y[:500], X[500:], y[500:], "synthetic"))
    X, y = make_friedman3(5500, noise=0.3, random_state=211); out.append(_finish("reg_friedman3_n500", X[:500], y[:500], X[500:], y[500:], "synthetic"))
    X, y = make_regression(5500, 50, n_informative=10, noise=20, random_state=212)
    out.append(_finish("reg_linear_n500_d50", X[:500], y[:500], X[500:], y[500:], "synthetic"))
    rng = np.random.RandomState(213); X = rng.randn(6000, 20); y = np.sin(3 * X[:, 0]) + X[:, 1] ** 2 - X[:, 2] * X[:, 3] + 0.5 * rng.randn(6000)
    out.append(_finish("reg_nonlinear_n1000_d20", X[:1000], y[:1000], X[1000:], y[1000:], "synthetic", 0.5))
    for nm in PMLB_REG:
        path = os.path.join(DATA_DIR, "pmlb", f"{nm}.tsv.gz")
        if not os.path.exists(path):
            import urllib.request
            os.makedirs(os.path.dirname(path), exist_ok=True); urllib.request.urlretrieve(URL.format(nm), path)
        df = pd.read_csv(path, sep="\t"); y = df.pop("target").values.astype(float); X = df.values.astype(float)
        ntr = min(1000, len(y) // 2)
        Xtr, Xte, ytr, yte = train_test_split(X, y, train_size=ntr, random_state=0)
        out.append(_finish(f"regpmlb_{nm}", Xtr, ytr, Xte[:5000], yte[:5000], "pmlb"))
    return out


def _sample(grid, k, rng):
    keys = list(grid); allc = list(itertools.product(*[grid[q] for q in keys]))
    idx = rng.choice(len(allc), min(k, len(allc)), replace=False)
    return [dict(zip(keys, allc[i])) for i in sorted(idx)]


# ------------------------------------------------------------------ linear smoothers (exact dof / LOO / GCV / evidence)
def smoother_stats(lam, U, y, alpha, pred_mean=True):
    """Kernel/ridge smoother with eigendecomposition K = U diag(lam) U^T and ridge alpha."""
    n = len(y); mu = y.mean() if pred_mean else 0.0; yc = y - mu
    s = lam / (lam + alpha); Uy = U.T @ yc
    fit = U @ (s * Uy) + mu
    h = (U ** 2) @ s + (1.0 / n if pred_mean else 0)
    dof = float(s.sum() + (1 if pred_mean else 0))
    r = y - fit; rss = float(r @ r)
    loo = float(np.mean((r / (1 - h)) ** 2))
    gcv = float(n * rss / max(n - dof, 1e-3) ** 2)
    quad = float(((Uy ** 2) / (lam + alpha)).sum())
    logml = -0.5 * n * np.log(quad / n) - 0.5 * np.log(lam + alpha).sum() - 0.5 * n * (1 + np.log(2 * np.pi))
    return dict(dof=dof, loo_err=loo, gcv=gcv, neg_logml=float(-logml / n), rss=rss)


TSEED = int(os.environ.get('GM_SEED', '0'))   # training seed (5-seed robustness); 0 = original runs


class RidgeFam:
    name = "ridge"
    def configs(self, ds, rng, k=12):
        d = ds["Xtr"].shape[1]
        return _sample(dict(alpha=list(10.0 ** np.arange(-3, 5)), poly=[1, 2] if d <= 12 else [1]), k, rng)
    def _feat(self, cfg, X):
        return PolynomialFeatures(2, include_bias=False).fit_transform(X) if cfg["poly"] == 2 else X
    def fit(self, cfg, X, y, ds):
        m = Ridge(alpha=cfg["alpha"]); Z = self._feat(cfg, X); m.fit(Z, y); m._cfg = cfg; m._fam = self
        m.predict_x = lambda Xq, m=m: m.predict(self._feat(m._cfg, Xq)); return m
    def specific(self, m, cfg, X, y, ds):
        Z = self._feat(cfg, X); Zc = Z - Z.mean(0)
        lam, U = np.linalg.eigh(Zc @ Zc.T); lam = np.clip(lam, 0, None)
        st = smoother_stats(lam, U, y, cfg["alpha"])
        return dict(loo_err=st["loo_err"], gcv=st["gcv"], neg_logml=st["neg_logml"], sum_fro=float((m.coef_ ** 2).sum()),
                    param_count=Z.shape[1] + 1), st["dof"]


class KRRFam:
    name = "krr"
    def configs(self, ds, rng, k=12):
        d = ds["Xtr"].shape[1]
        return _sample(dict(alpha=[1e-3, 1e-2, 1e-1, 1, 10, 100], gamma=[0.01 / d, 0.1 / d, 1 / d, 10 / d]), k, rng)
    def fit(self, cfg, X, y, ds):
        K = rbf_kernel(X, X, gamma=cfg["gamma"]); mu = y.mean()
        A = np.linalg.solve(K + cfg["alpha"] * np.eye(len(y)), y - mu)
        class M: pass
        m = M(); m.predict_x = lambda Xq: rbf_kernel(Xq, X, gamma=cfg["gamma"]) @ A + mu; return m
    def specific(self, m, cfg, X, y, ds):
        lam, U = eigh(rbf_kernel(X, X, gamma=cfg["gamma"])); lam = np.clip(lam, 0, None)
        st = smoother_stats(lam, U, y, cfg["alpha"])
        return dict(loo_err=st["loo_err"], gcv=st["gcv"], neg_logml=st["neg_logml"], param_count=len(y)), st["dof"]


class KNNFam:
    name = "knn"
    def configs(self, ds, rng, k=12):
        n = len(ds["ytr"]); return [dict(k=q) for q in sorted(set([1, 2, 3, 5, 9, 15, 25, 45, 75, 125, max(1, n // 8)])) if q < n // 2]
    def fit(self, cfg, X, y, ds):
        m = KNeighborsRegressor(n_neighbors=cfg["k"]).fit(X, y); m.predict_x = m.predict; return m
    def specific(self, m, cfg, X, y, ds):
        _, ind = NearestNeighbors(n_neighbors=cfg["k"] + 1).fit(X).kneighbors(X)
        loo = y[ind[:, 1:]].mean(1)
        return dict(loo_err=float(np.mean((y - loo) ** 2)), param_count=X.size), len(y) / cfg["k"]


class TreeFam:
    name = "tree"
    def configs(self, ds, rng, k=12):
        return _sample(dict(max_depth=[1, 2, 3, 5, 8, 12, None], min_samples_leaf=[1, 5, 20, 50]), k, rng)
    def fit(self, cfg, X, y, ds):
        m = DecisionTreeRegressor(random_state=TSEED, **cfg).fit(X, y); m.predict_x = m.predict; return m
    def specific(self, m, cfg, X, y, ds):
        L = m.get_n_leaves(); return dict(n_leaves=L, param_count=L), float(L)


class RFFam:
    name = "rf"
    def configs(self, ds, rng, k=12):
        return _sample(dict(max_depth=[2, 4, 8, None], max_features=[0.33, 0.66, 1.0], min_samples_leaf=[1, 5, 25]), k, rng)
    def fit(self, cfg, X, y, ds):
        m = RandomForestRegressor(n_estimators=100, oob_score=True, n_jobs=1, random_state=TSEED, **cfg).fit(X, y)
        m.predict_x = m.predict; return m
    def specific(self, m, cfg, X, y, ds):
        leaves = np.array([e.get_n_leaves() for e in m.estimators_])
        return dict(oob_err=float(np.mean((y - m.oob_prediction_) ** 2)), n_leaves=float(leaves.sum()), param_count=float(leaves.sum())), float(leaves.mean())


class GBMFam:
    name = "gbm"
    def configs(self, ds, rng, k=12):
        return _sample(dict(n_estimators=[20, 100, 400], learning_rate=[0.03, 0.1, 0.3], num_leaves=[4, 15, 63], min_child_samples=[5, 20]), k, rng)
    def fit(self, cfg, X, y, ds):
        m = lgb.LGBMRegressor(verbose=-1, n_jobs=1, random_state=TSEED, subsample=0.8, subsample_freq=1, **cfg)
        m.fit(X, y, eval_set=[(X, y)]); m.predict_x = m.predict; return m
    def specific(self, m, cfg, X, y, ds):
        curve = np.array(m.evals_result_["training"]["l2"])
        leaves = int(m.booster_.trees_to_dataframe()["left_child"].isna().sum())
        return dict(sotl=float(curve.sum()), n_leaves=leaves, param_count=leaves), float(leaves)


class MLPFam:
    name = "mlp"
    def configs(self, ds, rng, k=12):
        return _sample(dict(width=[32, 128, 512], depth=[1, 2, 3], lr=[0.003, 0.01], batch=[32, 128], wd=[0.0, 5e-4],
                            epochs=[10, 40, 120]), k, rng)
    def fit(self, cfg, X, y, ds):
        torch.manual_seed(TSEED)
        layers, h = [], X.shape[1]
        for _ in range(cfg["depth"]):
            layers += [nn.Linear(h, cfg["width"]), nn.ReLU()]; h = cfg["width"]
        net = nn.Sequential(*layers, nn.Linear(h, 1)); init = copy.deepcopy(net)
        opt = torch.optim.SGD(net.parameters(), lr=cfg["lr"], momentum=0.9, weight_decay=cfg["wd"])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg["epochs"])
        Xt, yt = torch.as_tensor(X), torch.as_tensor(y).view(-1, 1); g = torch.Generator().manual_seed(TSEED); curve = []
        for ep in range(cfg["epochs"]):
            perm = torch.randperm(len(y), generator=g); tot = 0
            for i in range(0, len(y), cfg["batch"]):
                b = perm[i:i + cfg["batch"]]; loss = F.mse_loss(net(Xt[b]), yt[b])
                opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * len(b)
            sched.step(); curve.append(tot / len(y))
            if not np.isfinite(curve[-1]):
                break
        class M: pass
        m = M(); m.net, m.init, m.curve = net, init, curve
        def pred(Xq, net=net):
            with torch.no_grad():
                return net(torch.as_tensor(np.asarray(Xq, np.float32))).numpy().ravel()
        m.predict_x = pred; return m
    def specific(self, m, cfg, X, y, ds):
        net = m.net; Ws = [p.detach() for p in net.parameters() if p.dim() > 1]
        fro = np.array([w.pow(2).sum().item() for w in Ws]); spec = np.array([torch.linalg.matrix_norm(w, 2).item() ** 2 for w in Ws])
        l21 = np.array([w.norm(dim=0).sum().item() for w in Ws])
        out = dict(sum_fro=float(fro.sum()), log_prod_spec=float(np.log(spec).sum()),
                   log_spec_complexity=float(0.5 * np.log(spec).sum() + 1.5 * np.log(np.sum((l21 / np.sqrt(spec)) ** (2 / 3)))),
                   dist_init=float(math.sqrt(sum(((a - b) ** 2).sum().item() for a, b in zip(net.parameters(), m.init.parameters())))),
                   sotl=float(np.sum(m.curve)), param_count=sum(p.numel() for p in net.parameters()))
        sq = copy.deepcopy(net)
        with torch.no_grad():
            for p in sq.parameters(): p.pow_(2)
            out["log_path_norm"] = float(np.log(abs(sq(torch.ones(1, X.shape[1])).item()) + 1e-12))
        Xs = torch.as_tensor(X[:1000]); ys = torch.as_tensor(y[:1000]).view(-1, 1)
        with torch.no_grad():
            base = F.mse_loss(net(Xs), ys).item()
        def mse_noisy(s, mag):
            vals = []
            g = torch.Generator().manual_seed(1)
            for _ in range(3):
                p2 = copy.deepcopy(net)
                with torch.no_grad():
                    for w in p2.parameters():
                        w.add_(torch.randn(w.shape, generator=g) * (s * (w.abs() + 1e-3) if mag else s))
                    vals.append(F.mse_loss(p2(Xs), ys).item())
            return np.mean(vals)
        for name, mag in [("log_pacbayes_flat", False), ("log_pacbayes_mag_flat", True)]:
            lo, hi = 1e-5, 2.0
            for _ in range(12):
                mid = math.sqrt(lo * hi)
                if mse_noisy(mid, mag) <= base + 0.1 * max(base, 0.05):
                    lo = mid
                else:
                    hi = mid
            out[name] = float(-2 * np.log(lo))
        return out, np.nan


FAMILIES = [RidgeFam(), KNNFam(), KRRFam(), TreeFam(), RFFam(), GBMFam(), MLPFam()]


# ------------------------------------------------------------------ generic regression measures
def mse(a, b):
    return float(np.mean((np.asarray(a) - np.asarray(b)) ** 2))


def cv_mse(fit_fn, X, y, k, seed=0):
    return float(np.mean([mse(fit_fn(X[a], y[a]).predict_x(X[b]), y[b]) for a, b in KFold(k, shuffle=True, random_state=seed).split(X)]))


def generic_reg(model, fit_fn, X, y, dof, is_nn):
    n = len(y); out = {}; t = time.perf_counter()
    f = model.predict_x(X); rss = float(((y - f) ** 2).sum()); out["train_err"] = rss / n
    if dof is not None and np.isfinite(dof):
        out["dof"] = dof
        out["aic"] = float(np.log(rss / n + 1e-12) + 2 * dof / n)
        out["aicc"] = float(out["aic"] + (2 * dof * (dof + 1) / (n * (n - dof - 1)) if n - dof - 1 > 0 else 1e6))
        out["bic"] = float(np.log(rss / n + 1e-12) + dof * np.log(n) / n)
        out["cp"] = float(rss / n + 2 * dof * (rss / max(n - dof, 1)) / n)
    out["t_fit_stats"] = time.perf_counter() - t
    rng = np.random.RandomState(0); Xs = X[:2000]
    t = time.perf_counter()
    U = rng.randn(*Xs.shape); U /= np.linalg.norm(U, axis=1, keepdims=True); U *= np.sqrt(X.shape[1])
    out["input_sens"] = float(np.abs(model.predict_x(Xs + 0.1 * U.astype(np.float32)) - model.predict_x(Xs)).mean() / 0.1)
    out["t_input_sens"] = time.perf_counter() - t
    t = time.perf_counter(); yp = rng.permutation(y); mp = fit_fn(X, yp)
    out["rand_label_fit"] = float(1 - mse(mp.predict_x(X), yp) / (yp.var() + 1e-12)); out["t_rand_label_fit"] = time.perf_counter() - t
    t = time.perf_counter(); out["cv_err"] = cv_mse(fit_fn, X, y, 3 if is_nn else 5); out["t_cv_err"] = time.perf_counter() - t
    t = time.perf_counter(); a, b = train_test_split(np.arange(n), test_size=0.2, random_state=0)
    out["holdout20"] = mse(fit_fn(X[a], y[a]).predict_x(X[b]), y[b]); out["t_holdout20"] = time.perf_counter() - t
    t = time.perf_counter(); out["cv2"] = cv_mse(fit_fn, X, y, 2); out["t_cv2"] = time.perf_counter() - t
    # Ye's generalized degrees of freedom: Gaussian label perturbation, two replicates
    t = time.perf_counter(); tau = 0.2 * y.std(); g = 0.0
    for r in range(2):
        d = np.random.RandomState(10 + r).randn(n).astype(np.float32) * tau
        g += float(((fit_fn(X, y + d).predict_x(X) - f) * d).sum() / tau ** 2) / 2
    out["gdf"] = g; out["aic_gdf"] = float(np.log(rss / n + 1e-12) + 2 * g / n); out["t_gdf"] = time.perf_counter() - t
    return out


def run(dss, out_dir, ncfg=12):
    os.makedirs(out_dir, exist_ok=True)
    for ds in dss:
        X, y, Xte, yte = ds["Xtr"], ds["ytr"], ds["Xte"], ds["yte"]
        for fam in FAMILIES:
            path = os.path.join(out_dir, f"{ds['name']}__{fam.name}.csv")
            if os.path.exists(path):
                continue
            rng = np.random.RandomState(zlib.crc32(f"{ds['name']}|{fam.name}".encode()))
            rows = []
            for ci, cfg in enumerate(fam.configs(ds, rng, ncfg)):
                t0 = time.time()
                try:
                    fit_fn = lambda Xa, ya, cfg=cfg: fam.fit(cfg, Xa, ya, ds)
                    m = fit_fn(X, y); t_train = time.time() - t0
                    t1 = time.time(); spec, dof = fam.specific(m, cfg, X, y, ds); t_spec = time.time() - t1
                    row = dict(dataset=ds["name"], family=fam.name, config_id=ci, config=str(cfg), source=ds["source"],
                               t_train=t_train, t_specific=t_spec, test_err=mse(m.predict_x(Xte), yte))
                    row.update(generic_reg(m, fit_fn, X, y, dof, fam.name == "mlp")); row.update(spec)
                    row["gen_gap"] = row["test_err"] - row["train_err"]; row["fit_seconds"] = time.time() - t0
                    rows.append(row)
                    print(f"[{ds['name']}/{fam.name}] cfg {ci} test={row['test_err']:.3f} train={row['train_err']:.3f} cv={row['cv_err']:.3f} ({row['fit_seconds']:.1f}s)", flush=True)
                except Exception as e:
                    print(f"[{ds['name']}/{fam.name}] cfg {ci} FAILED: {e}", flush=True); traceback.print_exc()
            pd.DataFrame(rows).to_csv(path, index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="results_reg"); ap.add_argument("--shard", default=None)
    ap.add_argument("--datasets", default=None); ap.add_argument("--families", default=None); a = ap.parse_args()
    if a.families:
        FAMILIES[:] = [f for f in FAMILIES if f.name in a.families.split(",")]
    dss = reg_datasets()
    if a.datasets:
        dss = [d for d in dss if d["name"] in a.datasets.split(",")]
    if a.shard:
        i, k = map(int, a.shard.split("/")); dss = dss[i::k]
    run(dss, a.out)
