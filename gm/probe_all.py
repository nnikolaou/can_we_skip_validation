"""Every non-resampling measure against probabilistic and ranking targets (probe re-run of the original and PMLB
collections): per family and target loss (0-1 error, AUROC, Brier, log-loss) the best non-resampling measure in hindsight
(available on >= 80% of the family's tasks) and CV with the matching loss. Measures from the seed-0 runs.
Output tb/probe_all.tex"""
from gm._root import ROOT as _ROOT, TMP as _TMP
import glob
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from .combo_full import frames, RESAMP, NONMEAS
from .coverage import META, GOF
from .fig_heatmap_all import NAME, DROP

R = _ROOT
TG = [("test_err", "cv_err", 1), ("test_auc", "cv_auc", -1), ("test_brier", "cv_brier", 1), ("test_nll", "cv_nll", 1)]


def main():
    P = pd.concat([pd.read_csv(f) for f in glob.glob(f"{R}/results_probe/*.csv")], ignore_index=True)
    fr, M = frames(0); I = fr["internal"]
    ms = [m for m in M if m in GOF and m not in NONMEAS and m not in META and m not in RESAMP and m not in DROP
          and GOF[m] != "Transferability (pretrained models)"] + ["cons_task"]
    K = ["dataset", "family", "config_id"]
    P["config_id"] = P.config_id.astype(str); I = I.copy(); I["config_id"] = I.config_id.astype(str)
    D = P[K + [t for t, _, _ in TG] + [c for _, c, _ in TG]].merge(I[K + [m for m in ms if m in I]], on=K, how="inner")
    rows = []
    for (ds, fam), g in D.groupby(["dataset", "family"]):
        if len(g) < 6:
            continue
        for t, c, sgn in TG:
            T = sgn * g[t].values.astype(float)
            if np.isnan(T).mean() > 0.1 or np.nanstd(T) == 0:
                continue
            ok = np.isfinite(T)
            for m in [c] + [m for m in ms if m in g]:
                x = pd.to_numeric(g[m], errors="coerce").values.astype(float)
                if m == c:
                    x = sgn * x
                if np.isnan(x[ok]).mean() > 0.1 or np.nanstd(x[ok]) == 0:
                    continue
                x = np.where(np.isnan(x), np.nanmedian(x), x)
                rows.append(dict(dataset=ds, family=fam, target=t, measure="CV" if m == c else m, rho=spearmanr(x[ok], T[ok]).correlation))
    Rr = pd.DataFrame(rows)
    S = Rr.groupby(["family", "target", "measure"]).agg(rho=("rho", "mean"), n=("rho", "size")).reset_index()
    L = []
    for fam in ["logreg", "knn", "krr", "tree", "rf", "gbm", "mlp", "svm"]:
        cells = []
        for t, _, _ in TG:
            h = S[(S.family == fam) & (S.target == t)]
            if not len(h) or not (h.measure == "CV").any():
                cells += ["--", "--", "--"]; continue
            cv = h[h.measure == "CV"].iloc[0]; nr = h[(h.measure != "CV") & (h.n >= 0.8 * cv.n)].sort_values("rho", ascending=False)
            b = nr.iloc[0]
            cells += [("\\textbf{%.2f}" if cv.rho >= b.rho else "%.2f") % cv.rho, ("\\textbf{%.2f}" if b.rho > cv.rho else "%.2f") % b.rho,
                      NAME[b.measure].replace("%", "\\%")]
        L.append({"logreg": "LogReg", "knn": "$k$-NN", "krr": "KRR", "tree": "Tree", "rf": "RF", "gbm": "GBM", "mlp": "MLP", "svm": "SVM"}[fam]
                 + " & " + " & ".join(cells) + " \\\\")
    open(f"{R}/mlj/tb/probe_all.tex", "w").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()
