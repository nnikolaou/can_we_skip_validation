"""Supplement RQ1 tables with every measure (from analysis_5seed/allm/famstats_tasks.csv):
  tb/best_all.tex      best non-resampling measure per family vs 5-fold CV and training error (original collection)
  tb/pmlbbest_all.tex  the same on the PMLB collection
  tb/fullci_all.tex    every measure by family (original collection): mean rho, 95% dataset-bootstrap CI, frac rho>0, regret, rho_gap
  tb/boot_all.tex      every measure, within families (all families pooled) and across families, internal data, with CIs
  tables/rq1all_numbers.tex  macros"""
from gm._root import ROOT as _ROOT, TMP as _TMP
import sys
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from .combo_full import RESAMP, MULTI
from .fig_heatmap_all import NAME, DROP

R = _ROOT
T = pd.read_csv(f"{R}/analysis_5seed/allm/famstats_tasks.csv")
T = T[~T.measure.isin(DROP)]
REFIT = set(MULTI) | {"cons_task"}
FN = {"rf": "Random forest", "svm": "RBF SVM", "tree": "Decision tree", "krr": "Kernel ridge", "mlp": "MLP", "gbm": "Gradient boosting",
      "logreg": "Logistic regression", "knn": "$k$-NN", "cnn": "CNN", "pooled": "All families pooled"}
rng = np.random.default_rng(0)


def nm(m):
    return NAME[m].replace("%", "\\%") + ("$^{r}$" if m in REFIT else "")


def boot(x, B=1000):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if len(x) < 2:
        return np.nan, np.nan
    b = rng.choice(x, (B, len(x))).mean(1); return np.percentile(b, 2.5), np.percentile(b, 97.5)


def best_table(coll, path, with_tasks):
    t = T[T.coll == coll] if coll else T
    S = t.groupby(["family", "measure"]).agg(rho=("rho", "mean"), reg=("regret", "mean"), n=("rho", "size")).reset_index()
    out, info = [], {}
    order = []
    for f in ["rf", "svm", "tree", "krr", "mlp", "gbm", "logreg", "knn", "cnn", "pooled"]:
        h = S[S.family == f]
        if not len(h):
            continue
        nt = int(h[h.measure == "cv_err"].n.iloc[0]) if (h.measure == "cv_err").any() else int(h.n.max())
        nr = h[~h.measure.isin(RESAMP) & (h.n >= 0.8 * nt)].sort_values("rho", ascending=False)
        b = nr.iloc[0]; cv = h[h.measure == "cv_err"].iloc[0]; tr = h[h.measure == "train_err"]
        order.append((b.rho, f, b, cv, tr))
    order = sorted(order[:-1], key=lambda z: -z[0]) + [order[-1]] if order[-1][1] == "pooled" else sorted(order, key=lambda z: -z[0])
    for _, f, b, cv, tr in order:
        trr = f"{tr.rho.iloc[0]:.2f}" if len(tr) else "--"
        rb, cb = b.rho >= cv.rho, b.reg <= cv.reg
        cells = [FN[f], ("\\textbf{%s}" % nm(b.measure)) if (rb or cb) else nm(b.measure),
                 ("\\textbf{%.2f}" if rb else "%.2f") % b.rho, ("\\textbf{%.1f}" if cb else "%.1f") % b.reg,
                 ("%.2f" if rb else "\\textbf{%.2f}") % cv.rho, ("%.1f" if cb else "\\textbf{%.1f}") % cv.reg, trr]
        if with_tasks:
            cells.append(str(int(cv.n)))
        out.append(" & ".join(cells) + " \\\\")
        info[f] = (b.measure, b.rho, b.reg, cv.rho, cv.reg)
    open(f"{R}/mlj/tb/{path}", "w").write("\n".join(out) + "\n")
    return info, S


def fullci():
    t = T[T.coll == "original"]
    L = []
    for f in ["logreg", "svm", "knn", "krr", "tree", "rf", "gbm", "mlp", "cnn", "pooled"]:
        h = t[t.family == f]
        if not len(h):
            continue
        S = h.groupby("measure").agg(rho=("rho", "mean"), pos=("rho", lambda x: (x > 0).mean()), reg=("regret", "mean"),
                                    gap=("rho_gap", "mean"), n=("rho", "size")).reset_index().sort_values("rho", ascending=False)
        nt = int(S.n.max())
        L.append(f"\\multicolumn{{6}}{{l}}{{\\textbf{{{FN[f]}}} ({nt} tasks)}} \\\\")
        top = S[S.n == nt]
        br, bp, bg = top.rho.max(), top.pos.max(), top.reg.min()
        for _, r in S.iterrows():
            lo, hi = boot(h[h.measure == r.measure].rho)
            full = r.n == nt
            b = lambda v, best, fmt: ("\\textbf{" + fmt % v + "}") if full and np.isclose(v, best) else fmt % v
            star = "" if full else "$^{\\dagger}$"
            name = nm(r.measure) + star
            if full and (np.isclose(r.rho, br) or np.isclose(r.pos, bp) or np.isclose(r.reg, bg)):
                name = "\\textbf{" + name + "}"
            L.append(f"\\quad {name} & {b(r.rho, br, '%.2f')} & [{lo:.2f}, {hi:.2f}] & {b(r.pos, bp, '%.2f')} & {b(r.reg, bg, '%.1f')} & "
                     + ("--" if not np.isfinite(r.gap) else f"{r.gap:.2f}") + " \\\\")
    open(f"{R}/mlj/tb/fullci_all.tex", "w").write("\n".join(L) + "\n")


def boot_table():
    L = []
    W = T[T.setting == "within"]; X = T[T.setting == "pooled"]
    nW = W[W.measure == "cv_err"].shape[0]; nX = X[X.measure == "cv_err"].shape[0]
    rows = []
    def dboot(w, col):
        # bootstrap whole datasets: resample datasets, average all their tasks
        g = w.groupby("dataset")[col].agg(["sum", "count"]); g = g[g["count"] > 0]
        if len(g) < 2:
            return np.nan, np.nan
        idx = rng.integers(0, len(g), (1000, len(g))); s_ = g["sum"].values[idx].sum(1) / g["count"].values[idx].sum(1)
        return np.percentile(s_, 2.5), np.percentile(s_, 97.5)
    for m in sorted(set(W.measure) | set(X.measure)):
        w = W[W.measure == m]; x = X[X.measure == m]
        rows.append((m, w.rho.mean() if len(w) else np.nan, dboot(w, "rho"), w.regret.mean() if len(w) else np.nan, dboot(w, "regret"), len(w),
                     x.rho.mean() if len(x) else np.nan, boot(x.rho), x.regret.mean() if len(x) else np.nan, boot(x.regret), len(x)))
    rows.sort(key=lambda z: -np.nan_to_num(z[1], nan=-9))
    open(f"{R}/analysis_5seed/allm/boot_all.csv", "w").write("\n".join(f"{z[0]},{z[1]},{z[2][0]},{z[2][1]},{z[5]},{z[6]},{z[7][0]},{z[7][1]},{z[10]}" for z in rows))
    for m, wr, wci, wg, wgci, nw, xr, xci, xg, xgci, nx in rows:
        c = lambda v, ci, f: "--" if not np.isfinite(v) else f"{v:{f}} [{ci[0]:{f}}, {ci[1]:{f}}]"
        g1 = "--" if not np.isfinite(wg) else f"{wg:.1f}"; g2 = "--" if not np.isfinite(xg) else f"{xg:.1f}"
        L.append(f"{nm(m)} & {c(wr, wci, '.2f')} & {g1} & {nw} & {c(xr, xci, '.2f')} & {g2} & {nx if nx else '--'} \\\\")
    open(f"{R}/mlj/tb/boot_all.tex", "w").write("\n".join(L) + "\n")
    return nW, nX


def main():
    D = {}
    io, So = best_table("original", "best_all.tex", True)
    ip, Sp = best_table("pmlb", "pmlbbest_all.tex", False)
    fullci(); nW, nX = boot_table()
    a = So[So.family != "pooled"].set_index(["family", "measure"]).rho; b = Sp[Sp.family != "pooled"].set_index(["family", "measure"]).rho
    j = pd.concat([a, b], axis=1, join="inner").dropna()
    D["repRho"] = f"{spearmanr(j.iloc[:, 0], j.iloc[:, 1]).correlation:.2f}"; D["repPairs"] = f"{len(j)}"
    for coll, info in (("O", io), ("P", ip)):
        for f, (m, r, g, cr, cg) in info.items():
            k = {"rf": "Rf", "svm": "Svm", "tree": "Tree", "krr": "Krr", "mlp": "Mlp", "gbm": "Gbm", "logreg": "Lr", "knn": "Knn", "cnn": "Cnn", "pooled": "Pool"}[f]
            D[f"ra{coll}{k}Name"] = NAME[m]; D[f"ra{coll}{k}Rho"] = f"{r:.2f}"; D[f"ra{coll}{k}Reg"] = f"{g:.1f}"
            D[f"ra{coll}{k}Cv"] = f"{cr:.2f}"; D[f"ra{coll}{k}CvReg"] = f"{cg:.1f}"
    open(f"{R}/mlj/tables/rq1all_numbers.tex", "w").write("".join((f"\\renewcommand{{\\{k}}}{{{v}}}\n" if k.startswith("rep") else f"\\newcommand{{\\{k}}}{{{v}}}\n") for k, v in D.items()))
    print(D)
    print(open(f"{R}/mlj/tb/best_all.tex").read()); print(open(f"{R}/mlj/tb/pmlbbest_all.tex").read())


if __name__ == "__main__":
    main()
