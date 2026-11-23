"""Poisoning: the clean-trained meta-model with every measure (five seeds). For each poison base dataset the meta-model is
trained on the clean internal collections without that base (LightGBM, settings and feature sets of gm.combo_full:
'free' = every training-data-only measure, 'all' = + refit-based), applied to the poisoned training sets of every
attack, and scored against clean test error. Output analysis_5seed/allm/poison_meta_all.csv"""
from gm._root import ROOT as _ROOT, TMP as _TMP
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from .combo_full import frames, learners, X_, rk, regret_pts
from .coverage import load
from .meta_extra_all import pools_for

R = _ROOT


def main():
    rows = []
    for S in range(5):
        fr, M = frames(S)
        P = load(S)["poison"].copy()
        P["base"] = P.dataset.str.replace("pmlb_", "", regex=False).str.split("__").str[0]
        P["attack"] = P.dataset.str.split("__").str[1]
        for setting in ("cross", "within"):
            pools = pools_for(fr, M, setting)
            for pool, (ti, _, free, allf) in pools.items():
                Pp = P if pool == "ALL" else P[P.family == pool]
                for base in sorted(Pp.base.unique()):
                    tr = [x for x in ti if x[1].dataset.iloc[0] != f"pmlb_{base}"]
                    for fset, fs in (("free", free), ("all", allf)):
                        X = np.vstack([X_(g, fs) for _, g in tr]); y = np.concatenate([rk(g.test_err) for _, g in tr])
                        m = learners(setting)["lgbm"]().fit(X, y)
                        for att, g in Pp[Pp.base == base].groupby("attack"):
                            if len(g) < 6 or g.test_err.std() == 0:
                                continue
                            p = m.predict(X_(g, fs)); T = g.test_err.values.astype(float)
                            sel = np.isclose(p, p.min(), rtol=0, atol=1e-12)
                            asr = float(g.asr.values[sel].mean()) if "asr" in g and g.asr.notna().all() else np.nan
                            rows.append(dict(seed=S, setting=setting, pool=pool, base=base, attack=att, fset=fset,
                                             rho=spearmanr(p, T).correlation if np.std(p) > 0 else 0.0, regret=regret_pts(p, T), asr=asr))
                print(S, setting, pool, flush=True)
        pd.DataFrame(rows).to_csv(f"{R}/analysis_5seed/allm/poison_meta_all_raw2.csv", index=False)
    D = pd.DataFrame(rows)
    D = D.groupby(["setting", "pool", "base", "attack", "fset"])[["rho", "regret", "asr"]].mean().reset_index()
    out = D.groupby(["setting", "fset", "attack"])[["rho", "regret", "asr"]].mean().reset_index()
    out.to_csv(f"{R}/analysis_5seed/allm/poison_meta_all2.csv", index=False)
    print(out.round(3).to_string())


if __name__ == "__main__":
    main()
