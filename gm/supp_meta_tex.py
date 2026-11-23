"""Supplement tables for the meta-model section with every measure (gm.meta_extra_all, gm.combo_full outputs)."""
from gm._root import ROOT as _ROOT, TMP as _TMP
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sys
sys.path.insert(0, _ROOT + "/paper")
import make_figures as mf
from .fig_heatmap_all import NAME
from .coverage import GOF
from .combo_full import RESAMP, MULTI

R = _ROOT; A = f"{R}/analysis_5seed/allm"
NM = dict(NAME); NM["cons_ds"] = "consensus criterion"
nm = lambda m: NM.get(m, m).replace("%", "\\%") + ("$^{r}$" if m in MULTI or m in ("cons_task", "cons_ds") else "")


def simple():
    S = pd.read_csv(f"{A}/meta_extra_simple_raw.csv"); S["grp"] = np.where(S.setting == "cross", "cross", "within")
    T = S.groupby(["grp", "strategy", "task"])[["rho", "regret"]].mean().reset_index()
    order = ["best single (chosen on training datasets)", "rank average, all measures", "rank average, top 3", "greedy subset (<= 3)", "ridge on ranks", "pairwise logistic"]
    lab = {"best single (chosen on training datasets)": "best single measure (chosen on training datasets)", "greedy subset (<= 3)": "greedy subset ($\\le$3 measures)"}
    L = []
    for st in order:
        cells = []
        for g in ("cross", "within"):
            h = T[(T.grp == g) & (T.strategy == st)].set_index("task"); b = T[(T.grp == g) & (T.strategy == order[0])].set_index("task")
            j = h.join(b, rsuffix="_b", how="inner")
            mk = ""
            if st != order[0]:
                p = wilcoxon(j.rho - j.rho_b).pvalue
                if p < 0.05:
                    mk = "$^{\\uparrow}$" if j.rho.mean() > j.rho_b.mean() else "$^{\\downarrow}$"
            cells += [f"{h.rho.mean():.2f}{mk}", f"{h.regret.mean():.2f}"]
        L.append(lab.get(st, st) + " & " + " & ".join(cells) + " \\\\")
    open(f"{R}/mlj/tb/simple_all.tex", "w").write("\n".join(L) + "\n")


def metafam():
    F = pd.read_csv(f"{A}/famstats_tasks.csv"); W = F[F.setting == "within"]
    C = pd.read_csv(f"{R}/analysis_5seed/combo_full_tasks.csv"); C = C[(C.coll == "internal") & (C.setting == "within") & (C.learner == "lgbm")]
    C["dataset"] = C.task.str.split("/").str[0]; C["family"] = C.task.str.split("/").str[1]
    L = []
    for fam in ["logreg", "svm", "knn", "krr", "tree", "rf", "gbm", "mlp"]:
        w = W[W.family == fam]; nr = w[~w.measure.isin(RESAMP)]; cnt = nr.groupby("measure").size(); nt = (w.measure == "cv_err").sum()
        best = nr[nr.measure.isin(cnt[cnt >= 0.8 * nt].index)].groupby("measure").rho.mean().idxmax()
        bs = w[w.measure == best].set_index("dataset"); cv = w[w.measure == "cv_err"].set_index("dataset")
        cells = [nm(best), f"{bs.rho.mean():.2f}", f"{bs.regret.mean():.2f}"]
        for fs in ("free", "all"):
            h = C[(C.family == fam) & (C.fset == fs)].set_index("dataset")
            j = h[["rho"]].join(bs[["rho"]], rsuffix="_b", how="inner"); p = wilcoxon(j.rho - j.rho_b).pvalue if (j.rho - j.rho_b).abs().sum() > 0 else 1
            mk = ("$^{\\uparrow}$" if j.rho.mean() > j.rho_b.mean() else "$^{\\downarrow}$") if p < 0.05 else ""
            cells += [f"{h.rho.mean():.2f}{mk}", f"{h.regret.mean():.2f}"]
        cells += [f"{cv.rho.mean():.2f}", f"{cv.regret.mean():.2f}"]
        L.append(mf.FAMLAB[fam] + " & " + " & ".join(cells) + " \\\\")
    open(f"{R}/mlj/tb/metafam_all.tex", "w").write("\n".join(L) + "\n")


def tree3():
    T = pd.read_csv(f"{A}/meta_extra_tree3_raw.csv"); tree = T[T.coll == "tree"].task.iloc[0]; T = T[T.coll != "tree"]
    T["grp"] = np.where(T.setting == "cross", "X", "W")
    a = T.groupby(["coll", "grp", "fset", "task"])[["rho", "regret"]].mean().reset_index().groupby(["coll", "grp", "fset"])[["rho", "regret"]].mean()
    S = pd.read_csv(f"{R}/analysis_5seed/combo_full_summary.csv")
    def cs(coll, grp, fset, ln):
        x = S[(S.coll == coll) & (S.grp == grp) & (S.fset == fset) & (S.learner == ln)]; return x.rho.iloc[0], x.regret.iloc[0]
    rows = [("depth-3 tree, training-data-only measures", lambda c, g: tuple(a.loc[(c, "X" if g == "cross" else "W", "free")])),
            ("depth-3 tree, + refit-based measures", lambda c, g: tuple(a.loc[(c, "X" if g == "cross" else "W", "all")])),
            ("LightGBM, training-data-only measures", lambda c, g: cs(c, g, "free", "lgbm")),
            ("LightGBM, + refit-based measures", lambda c, g: cs(c, g, "all", "lgbm")),
            ("training error", lambda c, g: cs(c, g, "ref", "training error")), ("5-fold CV (reference)", lambda c, g: cs(c, g, "ref", "CV"))]
    L = []
    for lab, f in rows:
        cells = []
        for c, g in (("internal", "cross"), ("external", "cross"), ("internal", "within"), ("external", "within")):
            r, rg = f(c, g); cells += [f"{r:.2f}", f"{rg:.2f}"]
        L.append(lab + " & " + " & ".join(cells) + " \\\\")
    open(f"{R}/mlj/tb/tree3_all.tex", "w").write("\n".join(L) + "\n")
    open(f"{R}/mlj/tb/tree3_print.txt", "w").write(tree)


def shap_partial():
    SH = pd.read_csv(f"{A}/meta_extra_shap_raw.csv").groupby("measure").mean_abs_shap.mean()
    sh = SH / SH.sum()
    grp = sh.groupby(sh.index.map(lambda m: GOF.get(m, "Information criteria, evidence and consensus"))).sum().sort_values(ascending=False)
    L = [f"{nm(m)} & {100 * v:.1f} \\\\" for m, v in sh.sort_values(ascending=False).head(15).items()]
    open(f"{R}/mlj/tb/shap_top_all.tex", "w").write("\n".join(L) + "\n")
    G = [f"{g.replace('Excess complexity, reconstruction, change sets, memorisation, valuation', 'Training-data structure')} & {100 * v:.1f} \\\\" for g, v in grp.items()]
    open(f"{R}/mlj/tb/shap_groups_all.tex", "w").write("\n".join(G) + "\n")
    PC = pd.read_csv(f"{A}/meta_extra_partial_raw.csv").groupby("measure")[["marginal", "partial"]].mean().dropna()
    PC = PC[~PC.index.isin(["dof_ratio"])].sort_values("partial", ascending=False)
    L = [f"{nm(m)} & {r.marginal:.2f} & {r.partial:.2f} \\\\" for m, r in PC.iterrows()]
    open(f"{R}/mlj/tb/partial_all.tex", "w").write("\n".join(L) + "\n")
    print(grp.round(3))


def cascade():
    CA = pd.read_csv(f"{A}/meta_extra_cascade_raw.csv"); CA["grp"] = np.where(CA.setting == "cross", "across families", "within families")
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.8))
    for a, g in zip(ax, ("within families", "across families")):
        h = CA[CA.grp == g]
        bins = np.array([0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.75, 1.0])
        h = h.assign(b=pd.cut(h.frac, bins))
        for src, col in (("meta-model", mf.BLUE), ("training error", mf.MUTED)):
            x = h[h.src == src].groupby(["task", "b"], observed=True).regret.mean().reset_index().groupby("b", observed=True).regret.mean()
            mids = [iv.right for iv in x.index]
            a.plot(mids, x.values, marker="o", ms=3, color=col, label=f"shortlist by {src}")
        a.set_title(g, fontsize=8, loc="left"); a.set_xlabel("fraction of full-CV compute"); a.set_ylabel("regret (points)")
        a.grid(color=mf.GRID, lw=0.5)
    ax[0].legend(frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig(f"{R}/paper/figures/fig_cascade.pdf"); plt.close(fig)


if __name__ == "__main__":
    simple(); metafam(); tree3(); shap_partial(); cascade()
    for f in ("simple_all", "metafam_all", "tree3_all", "shap_top_all"):
        print(open(f"{R}/mlj/tb/{f}.tex").read())
