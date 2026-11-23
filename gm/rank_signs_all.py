"""Rank-sign checks of the threshold (Proposition on Spearman/Kendall signs) with every complexity measure, five seeds.
Per (task, measure) pair with a = corr(M,G) > 0 and b = -corr(M,E) > 0: sign of the Pearson identity vs Spearman and
Kendall signs; normality screen (Shapiro p > 0.05 for M, E, G); threshold IQR. Output analysis_5seed/allm/rank_signs.csv"""
from gm._root import ROOT as _ROOT, TMP as _TMP
import numpy as np, pandas as pd
from scipy.stats import spearmanr, kendalltau, shapiro, pearsonr
from .combo_full import frames
from .allm_reanalysis import complexity_measures

R = _ROOT


def main():
    rows = []
    for S in range(5):
        fr, M = frames(S); cp = complexity_measures(M); I = fr["internal"]
        for (ds, fam), g in I.groupby(["dataset", "family"]):
            if len(g) < 8 or g.test_err.std() == 0:
                continue
            E = g.train_err.values.astype(float); T = g.test_err.values.astype(float); G = T - E
            if np.std(E) == 0 or np.std(G) == 0:
                continue
            for m in cp:
                if m not in g:
                    continue
                x = pd.to_numeric(g[m], errors="coerce").values.astype(float); ok = np.isfinite(x)
                if ok.sum() < 8 or np.std(x[ok]) == 0:
                    continue
                a = pearsonr(x[ok], G[ok])[0]; b = -pearsonr(x[ok], E[ok])[0]
                if not (a > 0 and b > 0):
                    continue
                sE, sG = np.std(E[ok]), np.std(G[ok]); pear = np.sign(a * sG - b * sE)
                try:
                    norm = all(shapiro(v)[1] > 0.05 for v in (x[ok], E[ok], G[ok]))
                except Exception:
                    norm = False
                rows.append(dict(seed=S, dataset=ds, family=fam, measure=m, tau=b * b / (a * a + b * b), share=sG ** 2 / (sG ** 2 + sE ** 2),
                                 pear=pear, sp=np.sign(spearmanr(x[ok], T[ok]).correlation), kt=np.sign(kendalltau(x[ok], T[ok])[0]), normal=norm))
        print("seed", S, len(rows), flush=True)
    D = pd.DataFrame(rows); D.to_csv(f"{R}/analysis_5seed/allm/rank_signs.csv", index=False)
    out = dict(pairs=len(D), tau_med=D.tau.median(), tau_q1=D.tau.quantile(0.25), tau_q3=D.tau.quantile(0.75),
               agree_sp=(D.pear == D.sp).mean(), agree_kt=(D.pear == D.kt).mean(), n_norm=int(D.normal.sum()),
               agree_sp_norm=(D[D.normal].pear == D[D.normal].sp).mean(), agree_kt_norm=(D[D.normal].pear == D[D.normal].kt).mean())
    pd.Series(out).to_csv(f"{R}/analysis_5seed/allm/rank_signs_summary.csv"); print(out)


if __name__ == "__main__":
    main()
