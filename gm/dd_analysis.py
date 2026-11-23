"""v14 (part B) analysis: which measures track test error on each side of the interpolation threshold?

Task = (model type, dataset, noise level, seed): one width sweep. For every measure: Spearman rho with test error and
selection regret over the whole sweep, and separately over the under-parameterised side (p < n for random features;
parameters < n x classes for MLPs) and the over-parameterised side; also the gap-variance share of each side.
"""
import glob
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

A = "analysis"
COMMON = ["cv_err", "holdout20", "train_err", "neg_margin_mean", "dof", "param_count", "flip_rate_s03", "input_sens",
          "rand_label_fit", "gdf"]
RFM = ["norm", "sharpness"]
MLPM = ["train_nll", "sum_fro", "log_prod_spec", "log_spec_complexity_over_margin", "log_path_over_margin", "dist_init",
        "log_pacbayes_mag_flat", "log_sharpness", "hess_trace", "neg_laplace_logml"]
LABEL = {"cv_err": "5-fold CV", "holdout20": "20\\% hold-out", "train_err": "training error", "train_nll": "training NLL",
         "neg_margin_mean": "mean margin", "dof": "degrees of freedom", "param_count": "parameter count",
         "flip_rate_s03": "flip rate", "input_sens": "input sensitivity", "rand_label_fit": "random-label fit", "gdf": "GDF",
         "norm": "readout norm", "sharpness": "readout sharpness", "sum_fro": "sum of Frobenius norms",
         "log_prod_spec": "product of spectral norms", "log_spec_complexity_over_margin": "spectral complexity$/\\gamma^2$",
         "log_path_over_margin": "path norm$/\\gamma^2$", "dist_init": "distance from initialisation",
         "log_pacbayes_mag_flat": "PAC-Bayes flatness (mag.)", "log_sharpness": "worst-case sharpness",
         "hess_trace": "Hessian trace", "neg_laplace_logml": "Laplace evidence"}


def regret(s, T):
    s = np.where(np.isnan(s), np.inf, np.asarray(s, float))
    if not np.isfinite(s).any():
        return np.nan
    sel = np.isclose(s, s.min(), rtol=0, atol=1e-12)
    return 100 * (T[sel].mean() - T.min())


def ev(g, meas):
    T = g.test_err.values; E = g.train_err.values; G = T - E
    sE, sG = E.std(ddof=1), G.std(ddof=1)
    out = dict(m=len(g), share=sG ** 2 / (sG ** 2 + sE ** 2) if sG + sE > 0 else np.nan)
    for m in meas:
        if m in g and g[m].notna().mean() >= 0.9 and g[m].std() > 0 and np.std(T) > 0:
            out[f"rho:{m}"] = spearmanr(g[m], T, nan_policy="omit").correlation
            out[f"reg:{m}"] = regret(g[m].values, T)
    return out


def load():
    D = pd.concat([pd.read_csv(f) for f in sorted(glob.glob("results_dd/*.csv"))], ignore_index=True)
    D["over"] = D.params_per_nC >= 1
    return D


def main():
    D = load()
    rows = []
    for (mdl, ds, nz, sd), g in D.groupby(["model", "dataset", "noise", "seed"]):
        g = g.sort_values("params_per_nC")
        meas = COMMON + (RFM if mdl == "rf" else MLPM)
        T = g.test_err.values
        # double-descent diagnostics: test error at the threshold relative to the best on each side
        thr = g.iloc[(g.params_per_nC - 1).abs().argsort().values[:1]]
        base = dict(model=mdl, dataset=ds, noise=nz, seed=sd, peak=100 * (thr.test_err.values[0] - T.min()),
                    best_side="over" if g.over.values[T.argmin()] else "under",
                    best_over=100 * g[g.over].test_err.min(), best_under=100 * g[~g.over].test_err.min())
        rows.append({**base, "side": "all", **ev(g, meas)})
        for side, h in (("under", g[~g.over]), ("over", g[g.over])):
            if len(h) >= 4 and h.test_err.std() > 0:
                rows.append({**base, "side": side, **ev(h, meas)})
    R = pd.DataFrame(rows); R.to_csv(f"{A}/dd_tasks.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 300)
    allm = COMMON + RFM + MLPM
    out = []
    for mdl in ("rf", "mlp"):
        for nz in (0.0, 0.2):
            X = R[(R.model == mdl) & (R.noise == nz)]
            for side in ("all", "under", "over"):
                Y = X[X.side == side]
                r = dict(model=mdl, noise=nz, side=side, tasks=len(Y), share=Y.share.mean(), peak=Y.peak.mean(),
                         over_wins=(X[X.side == "all"].best_side == "over").mean())
                for m in allm:
                    if f"rho:{m}" in Y and Y[f"rho:{m}"].notna().any():
                        r[f"rho:{m}"] = Y[f"rho:{m}"].mean(); r[f"reg:{m}"] = Y[f"reg:{m}"].mean()
                out.append(r)
    S = pd.DataFrame(out); S.to_csv(f"{A}/dd_summary.csv", index=False)
    print(S.set_index(["model", "noise", "side"]).T.round(2).to_string())
    # paired over vs under (per task)
    tests = []
    for mdl in ("rf", "mlp"):
        X = R[R.model == mdl]
        o = X[X.side == "over"].set_index(["dataset", "noise", "seed"]); u = X[X.side == "under"].set_index(["dataset", "noise", "seed"])
        j = o.join(u, lsuffix="_o", rsuffix="_u", how="inner")
        for m in ["share"] + [f"rho:{m}" for m in allm]:
            if m + "_o" in j:
                x = j[[m + "_o", m + "_u"]].dropna()
                if len(x) >= 6:
                    d = x[m + "_o"] - x[m + "_u"]
                    tests.append(dict(model=mdl, measure=m, n=len(x), over=x[m + "_o"].mean(), under=x[m + "_u"].mean(), diff=d.mean(),
                                      p=float(wilcoxon(d).pvalue) if d.abs().sum() > 0 else np.nan))
    W = pd.DataFrame(tests); W.to_csv(f"{A}/dd_tests.csv", index=False); print(W.round(3).to_string())
    print(R[R.side == "all"].groupby(["model", "noise"])[["peak", "best_over", "best_under"]].mean().round(2))


if __name__ == "__main__":
    main()
