"""'Every measure in every setting': one longtable of mean within-family rho with test error for every measure in every
setting of the study (five seeds). Also builds the every-measure tables for the robustness collections:
  tb/master_all.tex, tb/noise_all.tex, tb/large_all.tex, tb/shift_all.tex"""
from gm._root import ROOT as _ROOT, TMP as _TMP
import numpy as np, pandas as pd
from .fig_heatmap_all import NAME, DROP
from .supp_regimes_all import order
from .combo_full import MULTI, RESAMP

R = _ROOT; A = f"{R}/analysis_5seed/allm"


def mean_by(D, col="rho", **flt):
    for k, v in flt.items():
        D = D[D[k] == v]
    return D.groupby("measure")[col].mean(), D.groupby("measure")[col].size()


def nm(m):
    return NAME.get(m, m).replace("%", "\\%") + ("$^{r}$" if m in MULTI or m == "cons_task" else "")


def main():
    F = pd.read_csv(f"{A}/famstats_tasks.csv")
    E = pd.read_csv(f"{A}/robust_external.csv"); C = pd.read_csv(f"{A}/coll_cnn_tasks.csv")
    N = pd.read_csv(f"{A}/robust_noise.csv"); FL = pd.read_csv(f"{A}/robust_fixedloss.csv")
    L = pd.read_csv(f"{A}/robust_large.csv"); RS = pd.read_csv(f"{A}/robust_resplit.csv")
    SH = pd.read_csv(f"{A}/robust_shift.csv"); P = pd.read_csv(f"{A}/robust_poison.csv")
    RG = pd.read_csv(f"{A}/regime_tasks.csv")
    cols = [("int.", mean_by(F, setting="within")), ("ext.", mean_by(E, coll="external")), ("across", mean_by(F, setting="pooled")),
            ("CNN", mean_by(C)), ("noise 30\\%", mean_by(N, level=30)), ("fixed loss", mean_by(FL, coll="fixedloss_mlp")),
            ("40 cand.", mean_by(L)), ("re-split", mean_by(RS)), ("extrap.", mean_by(SH, col="rho_shift")),
            ("class flips", mean_by(P, attack="flipC30")), ("interp.", mean_by(RG, split="interp", side="yes"))]
    ms = [m for m in order() if any(m in c[1][0].index for c in cols) and m not in DROP and m in NAME]
    rows = []
    for m in ms:
        cells = []
        for _, (v, n) in cols:
            cells.append("--" if m not in v.index or n.get(m, 0) < 3 or not np.isfinite(v[m]) else f"{v[m]:.2f}".replace("0.", ".", 1) if v[m] >= 0 else f"$-${abs(v[m]):.2f}".replace("0.", ".", 1))
        rows.append(nm(m) + " & " + " & ".join(cells) + " \\\\")
    open(f"{R}/mlj/tb/master_all.tex", "w").write("\n".join(rows) + "\n")
    # robustness tables
    def table(path, parts):
        out = []
        for m in ms:
            cells = []
            for D, flt, cr, cg in parts:
                h = D
                for k, v in flt.items():
                    h = h[h[k] == v]
                h = h[h.measure == m]
                cells += ["--", "--"] if len(h) < 3 else [f"{h[cr].mean():.2f}", f"{h[cg].mean():.1f}"]
            if all(c == "--" for c in cells):
                continue
            out.append(nm(m) + " & " + " & ".join(cells) + " \\\\")
        open(f"{R}/mlj/tb/{path}", "w").write("\n".join(out) + "\n")
    table("noise_all.tex", [(N, dict(level=0), "rho", "regret"), (N, dict(level=15), "rho", "regret"), (N, dict(level=30), "rho", "regret")])
    MS = pd.read_csv(f"{A}/robust_modshift.csv")
    table("shift_all.tex", [(MS, {}, "rho", "regret"), (MS, {}, "rho_shift", "regret_shift"), (SH, {}, "rho", "regret"), (SH, {}, "rho_shift", "regret_shift")])
    # 40-candidate: rho, regret, sd with 12, env accuracy mean / worst decile, re-split rho
    pr = pd.read_csv(f"{A}/robust_large_precision.csv").groupby("measure").rho12_sd.mean()
    en = pd.read_csv(f"{A}/robust_large_env.csv")
    ea = en.groupby("measure").agg(mean=("accuracy", "mean"), worst=("accuracy", lambda x: np.percentile(x, 10)), envs=("accuracy", "size"))
    out = []
    for m in ms:
        h = L[L.measure == m]; r = RS[RS.measure == m]
        if len(h) < 3 and len(r) < 3:
            continue
        c = [f"{h.rho.mean():.2f}" if len(h) >= 3 else "--", f"{h.regret.mean():.1f}" if len(h) >= 3 else "--",
             f"{pr[m]:.2f}" if m in pr.index else "--",
             f"{ea.loc[m, 'mean']:.2f}" if m in ea.index else "--", f"{ea.loc[m, 'worst']:.2f}" if m in ea.index else "--",
             str(int(ea.loc[m, 'envs'])) if m in ea.index else "--",
             f"{r.rho.mean():.2f}" if len(r) >= 3 else "--", f"{r.regret.mean():.1f}" if len(r) >= 3 else "--"]
        out.append(nm(m) + " & " + " & ".join(c) + " \\\\")
    open(f"{R}/mlj/tb/large_all.tex", "w").write("\n".join(out) + "\n")
    # summary numbers
    def g(D, m, col="rho", **f):
        v, _ = mean_by(D, col, **f); return v.get(m, np.nan)
    print("noise CV", [round(g(N, "cv_err", level=l), 2) for l in (0, 15, 30)], "tr", [round(g(N, "train_err", level=l), 2) for l in (0, 15, 30)])
    print("large CV", round(g(L, "cv_err"), 2), "resplit CV", round(g(RS, "cv_err"), 2))
    print("shift iid CV", round(g(SH, "cv_err"), 2), "shift", round(g(SH, "cv_err", "rho_shift"), 2), "tr", round(g(SH, "train_err"), 2), round(g(SH, "train_err", "rho_shift"), 2))
    print("modshift CV", round(g(MS, "cv_err"), 2), round(g(MS, "cv_err", "rho_shift"), 2))
    nr = [m for m in ms if m not in RESAMP]
    for nmx, D, col, f in (("noise30", N, "rho", dict(level=30)), ("shift", SH, "rho_shift", {}), ("large", L, "rho", {}), ("resplit", RS, "rho", {})):
        v, n = mean_by(D, col, **f); v = v[[m for m in nr if m in v.index]].dropna().sort_values(ascending=False)
        print(nmx, "best nonres", v.head(3).round(2).to_dict())
    print(len(ms), "measures")


if __name__ == "__main__":
    main()
