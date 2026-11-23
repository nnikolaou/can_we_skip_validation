"""Extension 2: a small theoretical model of when complexity measures help selection, plus a debiased
regime detector.

Model. Nested least squares: y = x^T beta + eps, x ~ N(0, I_d), eps ~ N(0, sigma^2), coefficients
beta_j proportional to j^(-a) (normalised to ||beta|| = 1). Candidate p fits the first p features by OLS.
Classical random-design results give, for p < n - 1,
    E[train_p] = (sigma^2 + B_p)(1 - p/n),   E[test_p] = (sigma^2 + B_p)(1 + p/(n - p - 1)),
with B_p = sum_{j>p} beta_j^2 the squared bias. Hence the gap is G_p = (sigma^2 + B_p)(p/n + p/(n-p-1)).
Over a candidate grid of p, s_E is driven by the decay of B_p and s_G by sigma^2 p / n, so the
gap-variance share s_G^2/(s_G^2 + s_E^2) rises with sigma^2/n and falls with the amount of bias removed along
the path. Proposition 1 (paper) states that on a one-dimensional capacity path with affine E, G and M,
corr(M, T) = (s_G - s_E)/s_T, i.e. the sign is set by share > 1/2.

This script (i) checks the closed form against simulation, (ii) tests the share>1/2 rule in simulation,
(iii) adds a k-NN regression path, (iv) evaluates a debiased hold-out detector on the real runs.
"""
import glob, os
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

A = "analysis"


def closed_form(n, sigma, a, d=50, grid=(1, 2, 3, 5, 8, 12, 18, 25, 35, 45)):
    beta2 = np.arange(1, d + 1, dtype=float) ** (-2 * a); beta2 /= beta2.sum()
    P = np.array([p for p in grid if p < n - 2])
    B = np.array([beta2[p:].sum() for p in P])
    E = (sigma ** 2 + B) * (1 - P / n); T = (sigma ** 2 + B) * (1 + P / (n - P - 1)); G = T - E
    sE, sG = E.std(), G.std()
    return dict(share_cf=sG ** 2 / (sG ** 2 + sE ** 2), rhoMT_cf=np.corrcoef(P, T)[0, 1], P=P, E=E, G=G, T=T)


def simulate(n, sigma, a, d=50, reps=20, n_test=5000, seed=0, grid=(1, 2, 3, 5, 8, 12, 18, 25, 35, 45)):
    rng = np.random.RandomState(seed)
    beta = np.arange(1, d + 1, dtype=float) ** (-a); beta /= np.linalg.norm(beta)
    rows = []
    for r in range(reps):
        X = rng.randn(n, d); y = X @ beta + sigma * rng.randn(n)
        Xt = rng.randn(n_test, d); yt = Xt @ beta + sigma * rng.randn(n_test)
        P = [p for p in grid if p < n - 2]; E, T = [], []
        for p in P:
            w = np.linalg.lstsq(X[:, :p], y, rcond=None)[0]
            E.append(np.mean((y - X[:, :p] @ w) ** 2)); T.append(np.mean((yt - Xt[:, :p] @ w) ** 2))
        E, T = np.array(E), np.array(T); G = T - E; P = np.array(P, float)
        sE, sG = E.std(), G.std()
        rows.append(dict(n=n, sigma=sigma, a=a, rep=r, share=sG ** 2 / (sG ** 2 + sE ** 2),
                         rE=np.corrcoef(P, E)[0, 1], rG=np.corrcoef(P, G)[0, 1], rT=np.corrcoef(P, T)[0, 1],
                         spearman_T=spearmanr(P, T).correlation, model="nested OLS"))
    return rows


def simulate_knn(n, sigma, reps=20, n_test=5000, seed=0, d=5):
    from sklearn.neighbors import KNeighborsRegressor
    rng = np.random.RandomState(seed); rows = []
    f = lambda X: np.sin(2 * X[:, 0]) + X[:, 1] ** 2 / 2
    for r in range(reps):
        X = rng.randn(n, d); y = f(X) + sigma * rng.randn(n); Xt = rng.randn(n_test, d); yt = f(Xt) + sigma * rng.randn(n_test)
        ks = [k for k in (1, 2, 3, 5, 9, 15, 25, 45, 75) if k < n // 2]; cap = np.array([1.0 / k for k in ks])
        E, T = [], []
        for k in ks:
            m = KNeighborsRegressor(k).fit(X, y); E.append(np.mean((y - m.predict(X)) ** 2)); T.append(np.mean((yt - m.predict(Xt)) ** 2))
        E, T = np.array(E), np.array(T); G = T - E; sE, sG = E.std(), G.std()
        rows.append(dict(n=n, sigma=sigma, a=np.nan, rep=r, share=sG ** 2 / (sG ** 2 + sE ** 2),
                         rE=np.corrcoef(cap, E)[0, 1], rG=np.corrcoef(cap, G)[0, 1], rT=np.corrcoef(cap, T)[0, 1],
                         spearman_T=spearmanr(cap, T).correlation, model="k-NN (capacity 1/k)"))
    return rows


def debiased_detector(dirs=("results_pmlb",), est="holdout20"):
    """Hold-out gap estimates G_i = h_i - E_i carry binomial noise h_i(1-h_i)/n_val, which inflates s_G^2.
    Debiased share: (s_G^2 - mean noise var) / (s_G^2 - mean noise var + s_E^2), floored at 0."""
    from .decomposition import load_dirs, analyse
    df = load_dirs(list(dirs))
    r = analyse(df, "tmp_theory")
    os.remove(f"{A}/decomposition_tmp_theory.csv")
    sh = {}
    for (ds, fam), g in df.groupby(["dataset", "family"]):
        if est not in g or g[est].isna().any() or len(g) < 6:
            continue
        nval = 0.2 * 1000 if ds.startswith("pmlb_") else 0.2 * 1000  # n_train = 1000 on PMLB; adjusted below
        nval = 0.2 * float(g.get("n_train", pd.Series([1000])).iloc[0]) if "n_train" in g else nval
        ge = g[est] - g.train_err; sE2, sG2 = g.train_err.var(), ge.var()
        noise = float((g[est] * (1 - g[est])).mean() / nval)
        sh[(ds, fam)] = (sG2 / (sG2 + sE2 + 1e-12), max(sG2 - noise, 0) / (max(sG2 - noise, 0) + sE2 + 1e-12))
    r["share_raw"] = [sh.get((a, b), (np.nan, np.nan))[0] for a, b in zip(r.dataset, r.family)]
    r["share_deb"] = [sh.get((a, b), (np.nan, np.nan))[1] for a, b in zip(r.dataset, r.family)]
    r = r.dropna(subset=["share_raw"])
    res = {}
    for k in ("share_raw", "share_deb"):
        hi = r[k] > 0.5
        acc = ((r.rT > 0) == hi).mean()
        res[k] = dict(corr_true=spearmanr(r.gap_share, r[k]).correlation, P_pos_hi=(r[hi].rT > 0).mean(),
                      P_pos_lo=(r[~hi].rT > 0).mean(), n_hi=int(hi.sum()), sign_accuracy=acc)
    return pd.DataFrame(res).T


def empirical_share_vs_n():
    """Is the gap share larger for small n and high label noise, as the model predicts?"""
    d = pd.read_csv(f"{A}/decomposition_all.csv").drop_duplicates(["dataset", "family"])
    meta = pd.read_csv("data_meta.csv")[["dataset", "n", "true_label_noise"]]
    d = d.merge(meta, on="dataset", how="left")
    out = {"spearman(share, n) [original datasets]": spearmanr(d.gap_share, d.n, nan_policy="omit").correlation,
           "spearman(share, label noise) [synthetic]": spearmanr(d.gap_share, d.true_label_noise, nan_policy="omit").correlation}
    return out


if __name__ == "__main__":
    rows = []
    for n in (100, 200, 500, 2000):
        for sigma in (0.1, 0.3, 1.0, 2.0):
            for a in (0.5, 1.0, 2.0):
                rows += simulate(n, sigma, a, seed=n + int(10 * sigma) + int(10 * a))
            rows += simulate_knn(n, sigma, seed=n + int(100 * sigma))
    sim = pd.DataFrame(rows)
    cf = []
    for (n, sigma, a), g in sim[sim.model == "nested OLS"].groupby(["n", "sigma", "a"]):
        c = closed_form(n, sigma, a); cf.append(dict(n=n, sigma=sigma, a=a, share_cf=c["share_cf"], rhoMT_cf=c["rhoMT_cf"],
                                                      share_sim=g.share.mean(), rT_sim=g.rT.mean()))
    cf = pd.DataFrame(cf); cf.to_csv(f"{A}/theory_closed_form.csv", index=False)
    sim.to_csv(f"{A}/theory_simulation.csv", index=False)
    summ = {"OLS: corr(closed-form share, simulated share)": float(np.corrcoef(cf.share_cf, cf.share_sim)[0, 1]),
            "OLS: sign accuracy of share>1/2 rule": float(((sim[sim.model == 'nested OLS'].rT > 0) == (sim[sim.model == 'nested OLS'].share > 0.5)).mean()),
            "kNN: sign accuracy of share>1/2 rule": float(((sim[sim.model != 'nested OLS'].rT > 0) == (sim[sim.model != 'nested OLS'].share > 0.5)).mean()),
            "OLS: mean |rE|": float(sim[sim.model == 'nested OLS'].rE.abs().mean()), "OLS: mean rG": float(sim[sim.model == 'nested OLS'].rG.mean()),
            "kNN: mean |rE|": float(sim[sim.model != 'nested OLS'].rE.abs().mean()), "kNN: mean rG": float(sim[sim.model != 'nested OLS'].rG.mean())}
    summ.update(empirical_share_vs_n())
    pd.Series(summ).to_csv(f"{A}/theory_summary.csv")
    print(pd.Series(summ).round(3).to_string())
    print(cf.round(3).to_string())
    det = debiased_detector(); det.to_csv(f"{A}/theory_debiased_detector.csv"); print(det.round(3))
