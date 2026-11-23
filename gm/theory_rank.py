"""v6 item 6: rank-based theory checks and a finite-sample regime detector.

(a) Proposition 3 (paper): if, across candidates, (M, E, G) are jointly Gaussian -- or, for Kendall's tau, jointly
    elliptical -- then Spearman's and Kendall's correlations between M and T = E + G have the sign of
    a s_G - b s_E (a = corr(M,G), b = -corr(M,E)), because rho_S = (6/pi) arcsin(r/2) and tau = (2/pi) arcsin(r)
    are increasing in the Pearson correlation r. We check how often the Pearson-identity sign equals the Spearman and
    Kendall signs, overall and in task-measure pairs whose candidate values pass a normality screen.
(b) Theorem 1 (paper): finite-sample regime detector. With hold-out errors h_hat_i of m candidates on n_val held-out
    points, the empirical-Bernstein bound (Maurer & Pontil 2009) and a union bound give |h_hat_i - h_i| <= eps_i for
    all i with probability >= 1 - delta. The sample standard deviation is 1/sqrt(m-1)-Lipschitz in the Euclidean norm,
    so s_G >= s_Ghat - ||eps||_2/sqrt(m-1) =: L; declaring "gap dominates" when L^2/(L^2 + s_E^2) > 1/2 is wrong with
    probability at most delta. We report how many tasks it flags, its error rate, and the hold-out size each task
    would need for the bound to certify its regime.
"""
import glob, os
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, kendalltau, shapiro

from .decomposition import COMPLEXITY

A = "analysis"


def load(d):
    fs = [f for f in glob.glob(os.path.join(d, "*.csv")) if os.path.getsize(f) > 5]
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)


def data():
    o = load("results").merge(load("results_addon")[["dataset", "family", "config_id", "holdout20"]], on=["dataset", "family", "config_id"], how="left")
    df = pd.concat([o, load("results_pmlb")], ignore_index=True)
    return df[df.family != "cnn"]


def rank_signs(df):
    rows = []
    for (ds, fam), g in df.groupby(["dataset", "family"]):
        if len(g) < 8 or g.test_err.std() == 0:
            continue
        E, T = g.train_err.values, g.test_err.values; G = T - E
        for m in COMPLEXITY:
            if m not in g or g[m].notna().sum() < len(g) or g[m].std() == 0 or np.std(E) == 0 or np.std(G) == 0:
                continue
            M = g[m].values.astype(float)
            a, b = np.corrcoef(M, G)[0, 1], -np.corrcoef(M, E)[0, 1]
            ident = a * G.std() - b * E.std()
            try:
                gauss = min(shapiro(M).pvalue, shapiro(E).pvalue, shapiro(G).pvalue) > 0.05
            except Exception:
                gauss = False
            rows.append(dict(dataset=ds, family=fam, measure=m, ident=ident, spearman=spearmanr(M, T).correlation,
                             kendall=kendalltau(M, T).correlation, gaussian_screen=gauss))
    r = pd.DataFrame(rows).dropna()
    out = {}
    for lab, sub in (("all", r), ("passes normality screen", r[r.gaussian_screen]), ("fails screen", r[~r.gaussian_screen])):
        out[lab] = dict(pairs=len(sub), spearman_agree=float((np.sign(sub.ident) == np.sign(sub.spearman)).mean()),
                        kendall_agree=float((np.sign(sub.ident) == np.sign(sub.kendall)).mean()))
    return r, out


def bernstein_eps(h, n, delta):
    """Empirical-Bernstein half-width for a mean of n Bernoulli draws with empirical mean h (Maurer & Pontil 2009)."""
    V = h * (1 - h) * n / max(n - 1, 1); L = np.log(4 / delta)   # two-sided: delta/2 per side
    return np.sqrt(2 * V * L / n) + 7 * L / (3 * (n - 1))


def finite_sample(df, n_train_col=None, delta=0.05):
    from .detector_free import meta_table
    meta = meta_table(); rows = []
    for (ds, fam), g in df.groupby(["dataset", "family"]):
        if len(g) < 6 or g.test_err.std() == 0 or g.holdout20.isna().any() or ds not in meta.index:
            continue
        m = len(g); nval = int(round(0.2 * meta.loc[ds, "n"])); h = g.holdout20.values; E = g.train_err.values
        sE = E.std(ddof=1); sGh = (h - E).std(ddof=1)
        eps = bernstein_eps(h, nval, delta / m); Lb = max(sGh - np.linalg.norm(eps) / np.sqrt(m - 1), 0)
        lb_share = Lb ** 2 / (Lb ** 2 + sE ** 2 + 1e-12)
        G = g.test_err.values - E; true_share = G.var(ddof=1) / (G.var(ddof=1) + E.var(ddof=1) + 1e-12)
        # hold-out size needed to certify (holding s_Ghat, s_E and the h_i fixed): smallest n with L^2 > s_E^2
        need = np.nan
        if sGh > sE:
            for n_ in np.unique(np.logspace(1.5, 7, 120).astype(int)):
                L_ = sGh - np.linalg.norm(bernstein_eps(h, n_, delta / m)) / np.sqrt(m - 1)
                if L_ > sE:
                    need = n_; break
        rows.append(dict(dataset=ds, family=fam, m=m, n_val=nval, lb_share=lb_share, flagged=lb_share > 0.5,
                         true_share=true_share, gap_dominates=true_share > 0.5, n_val_needed=need))
    return pd.DataFrame(rows)


def main():
    df = data()
    r, out = rank_signs(df); r.to_csv(f"{A}/theory_rank_pairs.csv", index=False)
    pd.DataFrame(out).T.to_csv(f"{A}/theory_rank_summary.csv")
    fs = finite_sample(df); fs.to_csv(f"{A}/theory_finite_sample.csv", index=False)
    gd = fs[fs.gap_dominates]
    summ = dict(tasks=len(fs), flagged=int(fs.flagged.sum()), false_flags=int((fs.flagged & ~fs.gap_dominates).sum()),
                gap_dominated=int(fs.gap_dominates.sum()), median_n_val=float(fs.n_val.median()),
                certifiable_at_some_n=int(gd.n_val_needed.notna().sum()),
                median_n_val_needed=float(gd.n_val_needed.median()), q25_n_val_needed=float(gd.n_val_needed.quantile(0.25)))
    pd.Series(summ).to_csv(f"{A}/theory_finite_sample_summary.csv")
    print(pd.DataFrame(out).T.round(3)); print(pd.Series(summ))


if __name__ == "__main__":
    main()
