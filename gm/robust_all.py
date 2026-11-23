"""Robustness collections with every measure, five seeds (per-task seed means):
  noise      label-noise intervention: rho and regret per injected noise level (0/15/30%)
  large      40-candidate tasks: rho, regret, s.d. of rho from 12 random candidates, environment-wise accuracy
  resplit    two further train/test splits: rho, regret
  shift      extrapolation shift: rho and regret against i.i.d. and shifted test error
  modshift   internal data: rho against i.i.d. and moderately shifted test error
Output analysis_5seed/allm/robust_<part>.csv"""
from gm._root import ROOT as _ROOT, TMP as _TMP
import sys
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from .coverage import load, META, GOF
from .combo_full import NONMEAS, regret_pts
from .large_analysis import subsample_precision, environments

R = _ROOT; O = f"{R}/analysis_5seed/allm"


def meas(F):
    return [m for m in F.columns if m in GOF and m not in NONMEAS and m not in META and GOF[m] != "Transferability (pretrained models)"]


def sc(g, m, target="test_err"):
    T = g[target].values.astype(float)
    x = pd.to_numeric(g[m], errors="coerce")
    if x.notna().mean() < 0.9 or not (x.std() > 0) or np.std(T) == 0:
        return None
    xv = x.fillna(x.median()).values
    return spearmanr(xv, T).correlation, regret_pts(xv, T)


def tasks(F, key):
    return [(k, g) for k, g in F.groupby(key) if len(g) >= 6 and g.test_err.std() > 0]


def main():
    N, L, RS, SH, MS, PR, EN, EX, FL, PO = [], [], [], [], [], [], [], [], [], []
    for S in range(5):
        C = load(S)
        F = C["label_noise"].copy(); F["level"] = F.dataset.str.extract(r"trnoise(\d+)")[0].astype(int); F["base"] = F.dataset.str.split("__").str[0]
        for (b, lv, fam), g in tasks(F, ["base", "level", "family"]):
            for m in meas(F):
                r = sc(g, m)
                if r: N.append(dict(seed=S, base=b, level=lv, family=fam, measure=m, rho=r[0], regret=r[1]))
        F = C["large_40cand"].copy(); F["task"] = F.dataset + "/" + F.family; ms = meas(F)
        for (ds, fam), g in tasks(F, ["dataset", "family"]):
            for m in ms:
                r = sc(g, m)
                if r: L.append(dict(seed=S, dataset=ds, family=fam, measure=m, rho=r[0], regret=r[1]))
        if S == 0:
            PR.append(subsample_precision(F, ms)); EN.append(environments(F, ms))
        F = C["resplit"]
        for (ds, fam), g in tasks(F, ["dataset", "family"]):
            for m in meas(F):
                r = sc(g, m)
                if r: RS.append(dict(seed=S, dataset=ds, family=fam, measure=m, rho=r[0], regret=r[1]))
        for coll, out in (("shift", SH), ("internal", MS)):
            F = C[coll]
            for (ds, fam), g in tasks(F, ["dataset", "family"]):
                if "test_err_shift" not in g or g.test_err_shift.isna().any() or g.test_err_shift.std() == 0:
                    continue
                for m in meas(F):
                    a = sc(g, m); b = sc(g, m, "test_err_shift")
                    if a and b: out.append(dict(seed=S, dataset=ds, family=fam, measure=m, rho=a[0], regret=a[1], rho_shift=b[0], regret_shift=b[1]))
        for coll, out in (("external", EX), ("fixedloss_mlp", FL), ("fixedloss_cnn", FL), ("double_descent", EX), ("zoo", EX)):
            F = C[coll]
            if not len(F) or "test_err" not in F:
                continue
            if coll == "double_descent":
                F = F.assign(dataset=F.dataset.astype(str) + "_n" + F.noise.astype(str))
            for (ds, fam), g in tasks(F, ["dataset", "family"]):
                for m in meas(F):
                    r = sc(g, m)
                    if r: out.append(dict(seed=S, coll=coll, dataset=ds, family=fam, measure=m, rho=r[0], regret=r[1]))
        F = C["poison"].copy(); F["attack"] = F.dataset.str.split("__").str[1]
        for (ds, fam), g in tasks(F, ["dataset", "family"]):
            for m in meas(F):
                r = sc(g, m)
                if r: PO.append(dict(seed=S, dataset=ds, attack=g.attack.iloc[0], family=fam, measure=m, rho=r[0], regret=r[1]))
        print("seed", S, len(N), len(L), len(RS), len(SH), len(MS), len(EX), len(FL), len(PO), flush=True)
    keys = {"noise": ["base", "level", "family", "measure"], "large": ["dataset", "family", "measure"], "resplit": ["dataset", "family", "measure"],
            "shift": ["dataset", "family", "measure"], "modshift": ["dataset", "family", "measure"],
            "external": ["coll", "dataset", "family", "measure"], "fixedloss": ["coll", "dataset", "family", "measure"],
            "poison": ["dataset", "attack", "family", "measure"]}
    for nm, D in (("noise", N), ("large", L), ("resplit", RS), ("shift", SH), ("modshift", MS), ("external", EX), ("fixedloss", FL), ("poison", PO)):
        pd.DataFrame(D).groupby(keys[nm]).mean(numeric_only=True).reset_index().drop(columns="seed").to_csv(f"{O}/robust_{nm}.csv", index=False)
    pd.concat(PR).to_csv(f"{O}/robust_large_precision.csv", index=False); pd.concat(EN).to_csv(f"{O}/robust_large_env.csv", index=False)


if __name__ == "__main__":
    main()
