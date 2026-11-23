"""Supp table + macros for the full-measure-set meta-models (gm.combo_full).
  mlj/tb/combo_full.tex          rows: feature set x learner (+ CV, training error); columns: internal/external x cross/within, rho and regret
  mlj/tables/combo_numbers.tex   macros \\cf*  (cost of the refit-based measures relative to CV is passed in by hand from the timing check)"""
from gm._root import ROOT as _ROOT, TMP as _TMP
import numpy as np, pandas as pd
R = _ROOT
S = pd.read_csv(f"{R}/analysis_5seed/combo_full_summary.csv")
T = pd.read_csv(f"{R}/analysis_5seed/combo_full_tests.csv")
COLS = [("internal", "cross"), ("internal", "within"), ("external", "cross"), ("external", "within")]
ROWS = [("free", "lgbm", "training-data-only measures, LightGBM"), ("free", "cart", "training-data-only measures, CART"),
        ("all", "lgbm", "+ refit-based measures, LightGBM"), ("all", "cart", "+ refit-based measures, CART"),
        ("ref", "training error", "training error"), ("ref", "CV", "5-fold CV (reference)")]


def v(coll, grp, fset, ln, c):
    x = S[(S.coll == coll) & (S.grp == grp) & (S.fset == fset) & (S.learner == ln)]
    return float(x[c].iloc[0]) if len(x) else np.nan


def mark(coll, grp, fset, ln):
    """dagger: significantly better rho than the same learner on the previous (smaller) feature set (Wilcoxon p < 0.05)."""
    if fset in ("ref", "first", "free"):
        return ""
    b = "free"
    t = T[(T.coll == coll) & (T.grp == grp) & (T.learner == ln) & (T.a == fset) & (T.b == b)]
    if not len(t) or not np.isfinite(t.p_rho.iloc[0]) or t.p_rho.iloc[0] >= 0.05:
        return ""
    return "$^{\\uparrow}$" if t.rho_a.iloc[0] > t.rho_b.iloc[0] else "$^{\\downarrow}$"


def main():
    L = []
    for fset, ln, name in ROWS:
        if fset == "ref" and ln == "training error":
            L.append("\\midrule")
        cells = []
        for coll, grp in COLS:
            r, g = v(coll, grp, fset, ln, "rho"), v(coll, grp, fset, ln, "regret")
            cells += ["--" if not np.isfinite(r) else f"{r:.2f}" + mark(coll, grp, fset, ln), "--" if not np.isfinite(g) else f"{g:.2f}"]
        L.append(f"{name} & " + " & ".join(cells) + " \\\\")
    open(f"{R}/mlj/tb/combo_full.tex", "w").write("\n".join(L) + "\n")
    D = {}
    for coll, C in (("internal", "I"), ("external", "E")):
        for grp, G in (("cross", "X"), ("within", "W")):
            for fset, F in (("free", "Free"), ("all", "All"), ("ref", "Cv")):
                ln = "lgbm" if fset != "ref" else "CV"
                D[f"cf{F}{C}{G}"] = f"{v(coll, grp, fset, ln, 'rho'):.2f}"; D[f"cf{F}Reg{C}{G}"] = f"{v(coll, grp, fset, ln, 'regret'):.2f}"
            D[f"cfTr{C}{G}"] = f"{v(coll, grp, 'ref', 'training error', 'rho'):.2f}"; D[f"cfTrReg{C}{G}"] = f"{v(coll, grp, 'ref', 'training error', 'regret'):.2f}"
    nf = S[(S.fset != "ref") & (S.fset != "first") & (S.coll == "internal")].groupby(["grp", "fset"]).nfeat.mean()
    for (grp, fset), x in nf.items():
        D[f"cfN{fset.capitalize()}{'X' if grp == 'cross' else 'W'}"] = f"{x:.0f}"
    D["cfCostAll"] = "9"           # median cost of the refit-based measures relative to 5-fold CV (timing check, internal data)
    D["cfCostFree"] = "0.6"        # median cost of the training-data-only additions relative to 5-fold CV
    open(f"{R}/mlj/tables/combo_numbers.tex", "w").write("".join(f"\\newcommand{{\\{k}}}{{{x}}}\n" for k, x in D.items()))
    print(open(f"{R}/mlj/tb/combo_full.tex").read()); print(D)


if __name__ == "__main__":
    main()
