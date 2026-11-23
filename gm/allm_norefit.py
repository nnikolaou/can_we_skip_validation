"""No-refit regime with every measure (run inside sandbox/f{S}_all with GM_FULLFEAT): per within-family task the regret
of the full-data model chosen by each non-resampling measure against the no-refit 20% hold-out (deployed 80% model) and
the single CV fold model. -> analysis/allm_norefit_tasks.csv"""
import numpy as np, pandas as pd
from .v8_analysis import data
from .combo_full import RESAMP, NONMEAS
SKIP = {"test_err", "test_err_shift", "test_nll", "gen_gap", "config_id", "seed", "n_train", "fit_seconds", "t_train", "cv_err",
        "test_err_ho80", "test_err_cvfold", "test_err_cvens", "holdout20", "holdout10", "cv2", "cv_sub30", "preq_err", "lc_extrap",
        "boot632", "boot632p", "boot_loo_err", "fcmi_heldout_err", "cv2_v16", "sub_out_err", "loo_err", "oob_err", "gcv", "cp", "loo_sq"}
df = data()
cols = [c for c in df.select_dtypes("number").columns if c not in SKIP and not c.startswith(("t_", "h_", "test_", "n_"))]
rows = []
for (ds, fam), g in df.groupby(["dataset", "family"]):
    if len(g) < 6 or g.test_err.std() == 0 or g.cv_err.isna().any() or g.holdout20.isna().any() or g.test_err_ho80.isna().any():
        continue
    T = g.test_err.values; best = T.min()
    def pick(v):
        v = np.where(np.isnan(v), np.inf, v.astype(float)); return np.where(np.isclose(v, v.min(), rtol=0, atol=1e-12))[0]
    i = pick(g.holdout20.values); ho = 100 * (g.test_err_ho80.values[i].mean() - best)
    i = pick(g.cv_err.values); cvf = 100 * (g.test_err_cvfold.values[i].mean() - best); cve = 100 * (g.test_err_cvens.values[i].mean() - best)
    for c in cols:
        x = g[c].values.astype(float)
        if np.isnan(x).mean() > 0.1 or np.nanstd(x) == 0:
            continue
        rows.append(dict(dataset=ds, family=fam, coll=g.coll.iloc[0], measure=c, reg=100 * (T[pick(x)].mean() - best), ho_norefit=ho, cv_fold=cvf, cv_ens=cve))
pd.DataFrame(rows).to_csv("analysis/allm_norefit_tasks.csv", index=False)
print(len(rows))
