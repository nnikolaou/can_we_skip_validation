"""Friedman / Nemenyi analysis with every measure (internal data, five seeds; famstats_tasks.csv). Complete blocks:
measures defined on >= 95% of the tasks of a setting, tasks on which all of them are defined.
Output tb/cd_all.tex (longtable rows) and tables/cd_numbers.tex"""
from gm._root import ROOT as _ROOT, TMP as _TMP
import numpy as np, pandas as pd
from scipy.stats import friedmanchisquare, studentized_range
from .fig_heatmap_all import NAME, DROP
from .combo_full import RESAMP, MULTI

R = _ROOT


def cd_block(T):
    P = T.pivot_table(index="task", columns="measure", values="rho")
    keep = [m for m in P.columns if P[m].notna().mean() >= 0.95 and m not in DROP]
    P = P[keep].dropna()
    Rk = P.rank(axis=1, ascending=False); k, N = P.shape[1], P.shape[0]
    p = friedmanchisquare(*[P[m].values for m in keep]).pvalue
    cd = studentized_range.ppf(0.95, k, np.inf) / np.sqrt(2) * np.sqrt(k * (k + 1) / (6 * N))
    return Rk.mean().sort_values(), cd, N, k, p


def main():
    T = pd.read_csv(f"{R}/analysis_5seed/allm/famstats_tasks.csv")
    T["task"] = T.dataset + "/" + T.family
    W, X = T[T.setting == "within"], T[T.setting == "pooled"]
    out, D = [], {}
    res = {}
    for nm, d in (("W", W), ("X", X)):
        avg, cd, N, k, p = cd_block(d)
        res[nm] = (avg, cd)
        D[f"cd{nm}N"] = str(N); D[f"cd{nm}K"] = str(k); D[f"cd{nm}Val"] = f"{cd:.2f}"
        cv = avg["cv_err"]
        nonres = [m for m in avg.index if m not in RESAMP]
        D[f"cd{nm}BestNr"] = NAME[nonres[0]]
        D[f"cd{nm}NrTied"] = str(sum(1 for m in nonres if avg[m] - cv <= cd))
        top = avg.index[0]; D[f"cd{nm}Top"] = NAME[top]
        D[f"cd{nm}TopGroup"] = ", ".join(NAME[m].replace(" (reference)", "") for m in avg.index if avg[m] - avg.iloc[0] <= cd)
    ms = sorted(set(res["W"][0].index) | set(res["X"][0].index), key=lambda m: res["W"][0].get(m, 99))
    for m in ms:
        cells = []
        for nm in ("W", "X"):
            avg, cd = res[nm]
            if m in avg:
                tied = avg[m] - avg["cv_err"] <= cd
                cells += [f"{avg[m]:.1f}", "\\checkmark" if tied else ""]
            else:
                cells += ["--", ""]
        out.append(NAME[m].replace("%", "\\%") + ("$^{r}$" if m in MULTI or m == "cons_task" else "") + " & " + " & ".join(cells) + " \\\\")
    open(f"{R}/mlj/tb/cd_all.tex", "w").write("\n".join(out) + "\n")
    open(f"{R}/mlj/tables/cd_numbers.tex", "w").write("".join(f"\\def\\{k}{{{v.replace(chr(37), chr(92) + chr(37))}}}\n" for k, v in D.items()))
    print(D)


if __name__ == "__main__":
    main()
