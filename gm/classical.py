"""Classical and ensemble model families, each with family-specific measures.

Every family exposes:
    configs(ds, rng)          -> list of hyper-parameter dicts (the candidate set for model selection)
    fit(cfg, X, y, ds)        -> fitted model with predict / predict_proba or scores
    specific(model, cfg, X, y, ds) -> (dict of family-specific measures, dof, has_proba)
"""
import itertools
import numpy as np
from scipy.linalg import eigh
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics.pairwise import rbf_kernel
import lightgbm as lgb
import warnings

warnings.filterwarnings("ignore")
import os as _os
NCFG = int(_os.environ.get("GM_NCFG", 12))      # candidates per task (v3 large-candidate runs use 40)
BIG = NCFG > 12


def _sample(grid, k, rng):
    keys = list(grid)
    allc = list(itertools.product(*[grid[k_] for k_ in keys]))
    idx = rng.choice(len(allc), min(k, len(allc)), replace=False)
    return [dict(zip(keys, allc[i])) for i in sorted(idx)]


def _onehot(y, C):
    Y = np.zeros((len(y), C)); Y[np.arange(len(y)), y] = 1; return Y


# ------------------------------------------------------------------ logistic regression
class Logistic:
    name = "logreg"

    def configs(self, ds, rng):
        d = ds["Xtr"].shape[1]
        grid = dict(C=list(10.0 ** np.arange(-4, 4.5, 0.5)) if BIG else [1e-3, 1e-2, 1e-1, 1, 10, 100, 1e4],
                    poly=[1, 2] if d <= 15 else [1])
        return _sample(grid, NCFG, rng)

    def fit(self, cfg, X, y, ds):
        steps = [PolynomialFeatures(cfg["poly"], include_bias=False)] if cfg["poly"] > 1 else []
        m = make_pipeline(*steps, LogisticRegression(C=cfg["C"], max_iter=3000))
        return m.fit(X, y)

    def specific(self, model, cfg, X, y, ds):
        lr = model[-1]
        Z = X if cfg["poly"] == 1 else model[0].transform(X)
        n, p = Z.shape
        Z1 = np.hstack([Z, np.ones((n, 1))])
        P = model.predict_proba(X)
        C = P.shape[1]
        D = (p + 1) * C
        out = {}
        if D > 4000:
            return out, np.nan, True
        # Hessian of the summed NLL (multinomial) and gradient outer-product matrix J
        H = np.zeros((D, D)); J = np.zeros((D, D))
        R = P - _onehot(y, C)
        for a in range(C):
            for b in range(a, C):
                w = P[:, a] * ((a == b) - P[:, b])
                Hab = Z1.T @ (Z1 * w[:, None])
                Jab = Z1.T @ (Z1 * (R[:, a] * R[:, b])[:, None])
                sa, sb = slice(a * (p + 1), (a + 1) * (p + 1)), slice(b * (p + 1), (b + 1) * (p + 1))
                H[sa, sb] = Hab; H[sb, sa] = Hab.T
                J[sa, sb] = Jab; J[sb, sa] = Jab.T
        lam = np.tile(np.r_[np.full(p, 1.0 / cfg["C"]), 1e-6], C)
        Hr = H + np.diag(lam)
        ev = np.clip(np.linalg.eigvalsh(H), 0, None)
        Hr_inv = np.linalg.inv(Hr)
        dof = float(np.trace(H @ Hr_inv))
        nll = -np.log(np.clip(P[np.arange(n), y], 1e-12, 1)).sum()
        wnorm2 = float((lr.coef_ ** 2).sum())
        sign, logdet = np.linalg.slogdet(Hr)
        logml = -nll - 0.5 * wnorm2 / cfg["C"] - 0.5 * logdet + 0.5 * np.log(lam).sum()
        out["tic"] = float((nll + np.trace(Hr_inv @ J)) / n)
        out["neg_laplace_logml"] = float(-logml / n)
        out["hess_trace"] = float(ev.sum() / n)
        out["hess_top_eig"] = float(ev.max() / n)
        out["eff_dim_z1"] = float((ev / (ev + 1.0)).sum())
        out["param_count"] = D
        out["sum_fro"] = wnorm2
        R2 = float((Z ** 2).sum(1).max())
        out["radius_margin"] = R2 * wnorm2 / n
        return out, dof, True


# ------------------------------------------------------------------ RBF SVM
class SVM:
    name = "svm"

    def configs(self, ds, rng):
        d = ds["Xtr"].shape[1]
        grid = dict(C=[0.01, 0.1, 1, 10, 100, 1000] + ([0.03, 0.3, 3, 30] if BIG else []),
                    gamma=[0.01 / d, 0.1 / d, 1 / d, 10 / d, 100 / d] + ([0.03 / d, 0.3 / d, 3 / d] if BIG else []))
        return _sample(grid, NCFG, rng)

    def fit(self, cfg, X, y, ds):
        m = SVC(C=cfg["C"], gamma=cfg["gamma"], kernel="rbf", decision_function_shape="ovr")
        m.fit(X, y)
        C = len(np.unique(y))
        def scores(Xq, m=m):
            f = m.decision_function(Xq)
            return np.c_[-f, f] if f.ndim == 1 else f
        m.scores = scores
        return m

    def specific(self, model, cfg, X, y, ds):
        n = len(y)
        a = np.abs(model.dual_coef_)
        free = int(((a > 1e-8) & (a < cfg["C"] - 1e-8)).any(0).sum())
        out = {"sv_frac": len(model.support_) / n, "n_free_sv": free}
        # ||w||^2 summed over the one-vs-one sub-problems (libsvm dual_coef_ layout)
        Xs = X[model.support_]
        K = rbf_kernel(Xs, Xs, gamma=cfg["gamma"])
        nS = model.n_support_; start = np.r_[0, np.cumsum(nS)]
        nc = len(nS); w2 = 0.0
        for i in range(nc):
            for j in range(i + 1, nc):
                si, sj = np.arange(start[i], start[i + 1]), np.arange(start[j], start[j + 1])
                idx_ = np.r_[si, sj]
                coef = np.r_[model.dual_coef_[j - 1, si], model.dual_coef_[i, sj]]
                w2 += float(coef @ K[np.ix_(idx_, idx_)] @ coef)
        idx = np.random.RandomState(0).choice(n, min(n, 800), replace=False)
        Kx = rbf_kernel(X[idx], X[idx], gamma=cfg["gamma"])
        R2 = float((1 - 2 * Kx.mean(1) + Kx.mean()).max())
        out["radius_margin"] = R2 * w2 / n
        out["sum_fro"] = w2
        return out, float(len(model.support_)), False


# ------------------------------------------------------------------ k-NN
class KNN:
    name = "knn"

    def configs(self, ds, rng):
        n = len(ds["ytr"])
        ks = sorted(set([1, 2, 3, 5, 9, 15, 25, 45, 75, 125, max(1, n // 8)]))
        if BIG:
            ks = sorted(set(np.unique(np.round(np.geomspace(1, n // 4, NCFG)).astype(int)).tolist()))
        return [dict(k=k, w="uniform") for k in ks if k < n // 2]

    def fit(self, cfg, X, y, ds):
        m = KNeighborsClassifier(n_neighbors=cfg["k"], weights=cfg["w"])
        m.fit(X, y)
        m._C = int(y.max()) + 1
        return m

    def specific(self, model, cfg, X, y, ds):
        n = len(y); k = cfg["k"]; C = int(y.max()) + 1
        nn = NearestNeighbors(n_neighbors=k + 1).fit(X)
        _, ind = nn.kneighbors(X)
        ind = ind[:, 1:]                                    # exact leave-one-out neighbourhoods
        votes = np.zeros((n, C))
        for c in range(C):
            votes[:, c] = (y[ind] == c).sum(1)
        loo_pred = votes.argmax(1)
        return {"loo_err": float(np.mean(loo_pred != y)), "param_count": n * X.shape[1]}, n / k, True


# ------------------------------------------------------------------ kernel ridge (one-hot regression)
class KRRModel:
    def __init__(self, gamma, alpha):
        self.gamma, self.alpha = gamma, alpha

    def fit(self, X, y, full=False):
        self.X = X; n = len(y); C = int(y.max()) + 1
        Y = _onehot(y, C); self.mu = Y.mean(0); Yc = Y - self.mu
        K = rbf_kernel(X, X, gamma=self.gamma)
        if full:
            lam, U = eigh(K)
            lam = np.clip(lam, 0, None)
            self.lam, self.U, self.Yc = lam, U, Yc
            UtY = U.T @ Yc
            self.A = U @ (UtY / (lam + self.alpha)[:, None])
        else:
            self.A = np.linalg.solve(K + self.alpha * np.eye(n), Yc)
        return self

    def scores(self, Xq):
        return rbf_kernel(Xq, self.X, gamma=self.gamma) @ self.A + self.mu

    def predict(self, Xq):
        return self.scores(Xq).argmax(1)


class KRR:
    name = "krr"

    def configs(self, ds, rng):
        d = ds["Xtr"].shape[1]
        grid = dict(alpha=[1e-3, 1e-2, 1e-1, 1, 10, 100] + ([3e-3, 3e-2, 0.3, 3] if BIG else []),
                    gamma=[0.01 / d, 0.1 / d, 1 / d, 10 / d] + ([0.03 / d, 0.3 / d, 3 / d] if BIG else []))
        return _sample(grid, NCFG, rng)

    def fit(self, cfg, X, y, ds, full=False):
        return KRRModel(cfg["gamma"], cfg["alpha"]).fit(X, y, full=full)

    def specific(self, model, cfg, X, y, ds):
        model.fit(X, y, full=True)
        lam, U, Yc, a = model.lam, model.U, model.Yc, cfg["alpha"]
        n = len(y)
        s = lam / (lam + a)
        h = (U ** 2) @ s + 1.0 / n                          # hat diagonal (+ mean term)
        dof = float(s.sum() + 1)
        F = model.scores(X) - model.mu
        Res = Yc - F
        Floo = (Yc - Res / (1 - h)[:, None]) + model.mu
        rss = float((Res ** 2).sum())
        UtY = U.T @ Yc
        quad = ((UtY ** 2) / (lam + a)[:, None]).sum(0)
        logdet = np.log(lam + a).sum()
        logml = (-0.5 * n * np.log(quad / n) - 0.5 * logdet - 0.5 * n * (1 + np.log(2 * np.pi))).sum()
        sig2 = rss / max(n - dof, 1)
        out = {"loo_err": float(np.mean(Floo.argmax(1) != y)),
               "loo_sq": float(((Res / (1 - h)[:, None]) ** 2).sum() / n),
               "gcv": float(n * rss / max(n - dof, 1e-3) ** 2),
               "cp": float(rss / n + 2 * dof * sig2 / n),
               "neg_logml": float(-logml / n),
               "param_count": n * Yc.shape[1]}
        return out, dof, False


# ------------------------------------------------------------------ decision tree
class Tree:
    name = "tree"

    def configs(self, ds, rng):
        grid = dict(max_depth=[1, 2, 3, 5, 8, 12, None] + ([4, 6, 10, 16] if BIG else []),
                    min_samples_leaf=[1, 5, 20, 50] + ([2, 10] if BIG else []))
        return _sample(grid, NCFG, rng)

    def fit(self, cfg, X, y, ds):
        return DecisionTreeClassifier(random_state=ds.get('seed', 0), **cfg).fit(X, y)

    def specific(self, model, cfg, X, y, ds):
        C = int(y.max()) + 1
        L = model.get_n_leaves()
        return {"n_leaves": L, "depth": model.get_depth(), "param_count": L * C}, L * (C - 1), True


# ------------------------------------------------------------------ random forest
class RF:
    name = "rf"

    def configs(self, ds, rng):
        grid = dict(max_depth=[2, 4, 8, None], max_features=["sqrt", 0.5, 1.0], min_samples_leaf=[1, 5, 25])
        return _sample(grid, NCFG, rng)

    def fit(self, cfg, X, y, ds):
        return RandomForestClassifier(n_estimators=100, oob_score=True, n_jobs=1, random_state=ds.get('seed', 0), **cfg).fit(X, y)

    def specific(self, model, cfg, X, y, ds):
        C = int(y.max()) + 1
        leaves = np.array([e.get_n_leaves() for e in model.estimators_])
        return {"oob_err": 1 - model.oob_score_, "n_leaves": float(leaves.sum()),
                "mean_leaves": float(leaves.mean()), "param_count": float(leaves.sum() * C)}, \
            float(leaves.mean() * (C - 1)), True


# ------------------------------------------------------------------ gradient boosting
class GBM:
    name = "gbm"

    def configs(self, ds, rng):
        grid = dict(n_estimators=[20, 100, 400], learning_rate=[0.03, 0.1, 0.3], num_leaves=[4, 15, 63],
                    min_child_samples=[5, 20])
        return _sample(grid, NCFG, rng)

    def fit(self, cfg, X, y, ds):
        m = lgb.LGBMClassifier(verbose=-1, n_jobs=1, random_state=ds.get('seed', 0), subsample=0.8, subsample_freq=1, **cfg)
        m.fit(X, y, eval_set=[(X, y)])
        return m

    def specific(self, model, cfg, X, y, ds):
        C = int(y.max()) + 1
        ev = model.evals_result_["training"]
        curve = np.array(ev.get("multi_logloss", ev.get("binary_logloss")))
        below = np.where(curve < 0.1)[0]
        df = model.booster_.trees_to_dataframe()
        leaves = int((df["left_child"].isna()).sum())
        return {"sotl": float(curve.sum()), "sotl_mean": float(curve.mean()),
                "steps_to_ce01": float(below[0] + 1 if len(below) else 2 * len(curve)),
                "n_leaves": leaves, "param_count": leaves}, float(leaves), True


FAMILIES = [Logistic(), SVM(), KNN(), KRR(), Tree(), RF(), GBM()]
