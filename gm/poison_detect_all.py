"""Poisoning detection with every measure: AUROC of each measure (and of its within-task rank) for telling the attacked
version of a model from the clean version of the same (base, family, configuration), per attack; five seeds averaged.
Output analysis_5seed/allm/poison_detect_all.csv"""
from gm._root import ROOT as _ROOT, TMP as _TMP
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from .coverage import load, META, GOF
from .combo_full import NONMEAS

R = _ROOT


def main():
    rows = []
    for S in range(5):
        from .combo_full import STO
        if S == 0:
            P0 = load(0)["poison"]
        P = P0.copy() if S == 0 else pd.concat([P0[~P0.family.isin(STO)], load(S)["poison"].pipe(lambda x: x[x.family.isin(STO)])], ignore_index=True)
        P["base"] = P.dataset.str.replace("pmlb_", "", regex=False).str.split("__").str[0]; P["attack"] = P.dataset.str.split("__").str[1]
        ms = [m for m in P.columns if m in GOF and m not in NONMEAS and m not in META] + ["cv_err", "holdout20"]
        C = P[P.attack == "clean"].set_index(["base", "family", "config_id"])
        for att in ("flipB10", "flipC30", "bd05"):
            A = P[P.attack == att].set_index(["base", "family", "config_id"])
            J = A.join(C, lsuffix="_a", rsuffix="_c", how="inner")
            for m in set(ms):
                if m + "_a" not in J:
                    continue
                a = pd.to_numeric(J[m + "_a"], errors="coerce"); c = pd.to_numeric(J[m + "_c"], errors="coerce")
                ok = np.isfinite(a) & np.isfinite(c)
                if ok.sum() < 30 or np.std(np.r_[a[ok], c[ok]]) == 0:
                    continue
                y = np.r_[np.ones(ok.sum()), np.zeros(ok.sum())]; v = np.r_[a[ok], c[ok]]
                auc = roc_auc_score(y, v)
                rows.append(dict(seed=S, attack=att, measure=m, auc=max(auc, 1 - auc), auc_raw=auc, n=int(ok.sum())))
        print(S, len(rows), flush=True)
    D = pd.DataFrame(rows).groupby(["attack", "measure"])[["auc", "auc_raw", "n"]].mean().reset_index()
    D.to_csv(f"{R}/analysis_5seed/allm/poison_detect_all.csv", index=False)
    print(D.groupby("attack").auc.describe().round(3)); print(D.sort_values("auc", ascending=False).head(15).round(3).to_string())


if __name__ == "__main__":
    main()
