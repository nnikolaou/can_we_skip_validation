"""Model-agnostic measures (need only predict / predict_proba or class scores on training data)."""
import numpy as np
from sklearn.model_selection import StratifiedKFold

EPS = 1e-6


def nll_sum(P, y):
    return float(-np.log(np.clip(P[np.arange(len(y)), y], EPS, 1.0)).sum())


def score_margin(S, y):
    """True-class score minus best other-class score, per sample."""
    S = np.asarray(S, dtype=float)
    true = S[np.arange(len(y)), y]
    S2 = S.copy(); S2[np.arange(len(y)), y] = -np.inf
    return true - S2.max(1)


def info_criteria(nll, dof, n):
    """AIC, AICc, BIC from summed NLL (nats) and effective degrees of freedom."""
    if nll is None or dof is None or not np.isfinite(nll) or not np.isfinite(dof):
        return dict(aic=np.nan, aicc=np.nan, bic=np.nan)
    aic = 2 * nll + 2 * dof
    aicc = aic + (2 * dof * (dof + 1) / (n - dof - 1) if n - dof - 1 > 0 else np.inf)
    return dict(aic=aic / n, aicc=aicc / n if np.isfinite(aicc) else 1e6, bic=(2 * nll + dof * np.log(n)) / n)


def stability(predict, X, sigma, rng, reps=2):
    """Fraction of training predictions that flip under isotropic Gaussian input noise."""
    base = predict(X)
    flips = [np.mean(predict(X + sigma * rng.randn(*X.shape).astype(X.dtype)) != base) for _ in range(reps)]
    return float(np.mean(flips))


def input_sensitivity(scorefn, X, rng, eps=0.1, reps=2):
    """Finite-difference input sensitivity E||f(x+eps*u)-f(x)||/eps, u random unit direction (scaled by sqrt(d))."""
    base = scorefn(X)
    out = []
    for _ in range(reps):
        U = rng.randn(*X.shape); U /= np.linalg.norm(U, axis=1, keepdims=True)
        U *= np.sqrt(X.shape[1])  # step of size eps per coordinate on average
        out.append(np.linalg.norm(scorefn(X + eps * U.astype(X.dtype)) - base, axis=1).mean() / eps)
    return float(np.mean(out))


def cv_error(fit_fn, X, y, k=5, seed=0):
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    errs = []
    for tr, va in skf.split(X, y):
        m = fit_fn(X[tr], y[tr])
        errs.append(np.mean(m.predict(X[va]) != y[va]))
    return float(np.mean(errs))


def random_label_fit(fit_fn, X, y, seed=0):
    """Normalised training accuracy on permuted labels (empirical Rademacher-style capacity probe)."""
    rng = np.random.RandomState(seed)
    yp = rng.permutation(y)
    m = fit_fn(X, yp)
    acc = np.mean(m.predict(X) == yp)
    maj = np.bincount(yp).max() / len(yp)
    return float((acc - maj) / (1 - maj + 1e-12))


import time as _time


class _Timer:
    """Accumulates wall-clock seconds per measure into a dict as t_<name>."""
    def __init__(self, out):
        self.out = out

    def __call__(self, name):
        timer = self
        class _C:
            def __enter__(self_):
                self_.t = _time.perf_counter()
            def __exit__(self_, *a):
                timer.out["t_" + name] = timer.out.get("t_" + name, 0.0) + _time.perf_counter() - self_.t
        return _C()


def generic_measures(model, fit_fn, X, y, n_classes, dof=None, has_proba=True, cv_k=5, seed=0,
                     do_cv=True, do_rand=True, max_eval=2000):
    """Measures defined for every family. `model` must expose predict, and predict_proba or scores.
    Wall-clock cost of each measure is recorded in columns t_<measure>."""
    rng = np.random.RandomState(seed)
    n = len(y)
    out = {}
    T = _Timer(out)
    with T("fit_stats"):
        pred = model.predict(X)
        out["train_err"] = float(np.mean(pred != y))
        if has_proba:
            P = model.predict_proba(X)
            nll = nll_sum(P, y)
            out["train_nll"] = nll / n
            S = P
        else:
            nll = None
            out["train_nll"] = np.nan
            S = model.scores(X)
        m = score_margin(S, y)
        out["neg_margin10"] = -float(np.percentile(m, 10))
        out["neg_margin_mean"] = -float(np.mean(m))
        out["dof"] = float(dof) if dof is not None else np.nan
        out["dof_ratio"] = out["dof"] / n
        out.update(info_criteria(nll, dof, n))
    idx = rng.choice(n, min(n, max_eval), replace=False)
    Xs = X[idx]
    scorefn = model.predict_proba if has_proba else model.scores
    with T("flip_rate"):
        out["flip_rate_s01"] = stability(model.predict, Xs, 0.1, rng)
        out["flip_rate_s03"] = stability(model.predict, Xs, 0.3, rng)
    with T("input_sens"):
        out["input_sens"] = input_sensitivity(scorefn, Xs, rng)
    if do_rand:
        with T("rand_label_fit"):
            out["rand_label_fit"] = random_label_fit(fit_fn, X, y, seed)
    if do_cv:
        with T("cv_err"):
            out["cv_err"] = cv_error(fit_fn, X, y, k=cv_k, seed=seed)
    return out


# --------------------------------------------------------------------------- v2 extensions
def _strat_split(y, frac, seed):
    from sklearn.model_selection import StratifiedShuffleSplit
    try:
        sss = StratifiedShuffleSplit(n_splits=1, test_size=frac, random_state=seed)
        return next(sss.split(np.zeros(len(y)), y))
    except ValueError:
        rng = np.random.RandomState(seed); p = rng.permutation(len(y)); k = int(frac * len(y))
        return p[k:], p[:k]


def _proba_full(m, Xq, C):
    """Class-probability matrix with C columns even if the model saw fewer classes."""
    P = m.predict_proba(Xq)
    cls = getattr(m, "classes_", None)
    if cls is None and hasattr(m, "steps"):
        cls = m[-1].classes_
    if cls is None or P.shape[1] == C:
        return P if P.shape[1] == C else None
    Q = np.full((len(Xq), C), 1e-6); Q[:, np.asarray(cls, int)] = P
    return Q / Q.sum(1, keepdims=True)


def _lc_extrapolate(sizes, errs, n):
    """Fit err(m) = a + b * m^-c to learning-curve points and extrapolate to n."""
    from scipy.optimize import curve_fit
    sizes, errs = np.asarray(sizes, float), np.asarray(errs, float)
    try:
        f = lambda m, a, b, c: a + b * np.power(m, -c)
        p, _ = curve_fit(f, sizes, errs, p0=[errs[-1] * 0.8, 1.0, 0.5],
                         bounds=([0, 0, 0.01], [1, 100, 3]), maxfev=5000)
        return float(np.clip(f(n, *p), 0, 1))
    except Exception:
        return float(errs[-1])


def extra_measures(model, fit_fn, X, y, n_classes, has_proba, nll_sum_train, seed=0):
    """Cheap resampling baselines, prequential code length, learning-curve extrapolation and a
    label-perturbation estimate of generalized degrees of freedom (Ye 1998). Timed per measure."""
    n = len(y); out = {}; T = _Timer(out)
    # single hold-out splits
    for frac, name in [(0.1, "holdout10"), (0.2, "holdout20")]:
        with T(name):
            tr, va = _strat_split(y, frac, seed)
            out[name] = float(np.mean(fit_fn(X[tr], y[tr]).predict(X[va]) != y[va]))
    with T("cv2"):
        out["cv2"] = cv_error(fit_fn, X, y, k=2, seed=seed)
    with T("cv_sub30"):                       # 3-fold CV on a 30% stratified subsample
        _, sub = _strat_split(y, 0.3, seed + 1)
        try:
            out["cv_sub30"] = cv_error(fit_fn, X[sub], y[sub], k=3, seed=seed)
        except Exception:
            out["cv_sub30"] = np.nan
    # prequential coding on stratified blocks of size n/16, n/16, n/8, n/4, n/2
    with T("prequential"):
        from sklearn.model_selection import StratifiedKFold
        try:
            folds = [te for _, te in StratifiedKFold(16, shuffle=True, random_state=seed).split(X, y)]
        except ValueError:
            folds = np.array_split(np.random.RandomState(seed).permutation(n), 16)
        order = np.concatenate(folds)
        bounds = [n // 16, n // 8, n // 4, n // 2, n]
        bits, errs, sizes, ok = 0.0, [], [], True
        bits += bounds[0] * np.log2(n_classes)   # first block coded uniformly
        for a, b in zip(bounds[:-1], bounds[1:]):
            tr, nx = order[:a], order[a:b]
            try:
                m = fit_fn(X[tr], y[tr])
                e = float(np.mean(m.predict(X[nx]) != y[nx])); errs.append(e); sizes.append(a)
                if has_proba:
                    P = _proba_full(m, X[nx], n_classes)
                    if P is None:
                        ok = False
                    else:
                        bits += -np.log2(np.clip(P[np.arange(len(nx)), y[nx]], 1e-6, 1)).sum()
            except Exception:
                ok = False
        out["preq_err"] = float(np.average(errs, weights=np.diff(bounds)[:len(errs)])) if errs else np.nan
        out["preq_codelen"] = float(bits / n) if (has_proba and ok) else np.nan
        out["lc_extrap"] = _lc_extrapolate(sizes, errs, n) if len(errs) >= 3 else np.nan
    # generalized degrees of freedom by label perturbation (self-influence)
    with T("gdf"):
        rng = np.random.RandomState(seed + 7)
        k = max(10, int(0.1 * n)); idx = rng.choice(n, k, replace=False)
        yp = y.copy()
        yp[idx] = (y[idx] + rng.randint(1, n_classes, k)) % n_classes
        try:
            base = model.predict(X[idx])
            mp = fit_fn(X, yp)
            follows = np.mean(mp.predict(X[idx]) == yp[idx]) - np.mean(base == yp[idx])
            out["self_influence"] = float(follows)
            out["gdf"] = float(follows * n)
            if nll_sum_train is not None:
                out["aic_gdf"] = (2 * nll_sum_train + 2 * out["gdf"]) / n
                out["bic_gdf"] = (2 * nll_sum_train + out["gdf"] * np.log(n)) / n
        except Exception:
            out["self_influence"] = np.nan
    return out
