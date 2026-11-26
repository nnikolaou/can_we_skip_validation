"""Cost and ranking quality of the measures not in v2_cost (later measure groups), PMLB within-family tasks, five seeds;
appended to v2_cost -> analysis_5seed/allm/cost_all.csv (Figure 'Ranking quality against compute cost')."""
from gm._root import ROOT as _ROOT, TMP as _TMP
import glob, os
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from .combo_full import frames
from .tier1_analysis import regret
R = _ROOT
NEW = {"boot632p": "t_boot632", "fcmi": "t_fcmi", "fcmi_bound_err": "t_fcmi", "fcmi_heldout_err": "t_fcmi", "mix_err": "t_mixaug",
       "aug_flip": "t_mixaug", "waic": "t_waic", "neg_snip": "t_nn_nas", "v2": "t_v2", "cons_task": "t_v2", "mem_mean": "t_memval",
       "recon_auc": "t_recon", "proto_frac": "t_proto", "flipchg_auc": "t_flipchg", "glmc_dperp_ref": "t_glmc",
       # every further measure, costed by the timer of the computation that produces it
       "aug_err": "t_mixaug", "boot632": "t_boot632", "boot_loo_err": "t_boot632", "cv2_v16": "t_v2", "fcmi_bound": "t_fcmi",
       "flipchg_neg_f": "t_flipchg", "glmc_dim": "t_glmc", "glmc_dperp_self": "t_glmc", "lgg_var": "t_nn_lgg",
       "lgg_var_mean": "t_nn_lgg", "log_ntk_cond": "t_nn_ntk", "mem_frac50": "t_memval", "sub_out_err": "t_memval",
       "value_gini": "t_memval", "value_negfrac": "t_memval", "neg_gi": "t_nn_v15", "neg_pal": "t_nn_v15",
       "neg_hmargin_q25": "t_nn_hmargin", "neg_hmargin_q50": "t_nn_hmargin", "neg_gradnorm": "t_nn_nas", "neg_grasp": "t_nn_nas",
       "neg_log_synflow": "t_nn_nas", "neg_naswot": "t_nn_nas", "pacbayes_flat": "t_nn_flatness_sharpness",
       "pacbayes_mag_flat": "t_nn_flatness_sharpness", "psis_loo": "t_waic", "psis_khat_frac": "t_waic", "recon_f95": "t_recon",
       "recon_f99": "t_recon", "remchg_auc": "t_remchg", "remchg_neg_f": "t_remchg", "v2r2": "t_v2r2", "v2tr": "t_v2tr"}
# measures that are by-products of a measure already costed in v2_cost: same cost as their parent
PARENT = {"dof_ratio": "dof", "eff_dim_diagF": "neg_laplace_logml", "sotl_mean": "sotl"}
def rd(d):
    return pd.concat([pd.read_csv(f, low_memory=False) for f in glob.glob(f"{R}/{d}/*.csv")], ignore_index=True)
K = ["dataset", "family", "config_id"]
base = rd("results_pmlb")[K + ["t_cv_err"]]
pm = set(base.dataset)
T = base.copy()
for d in ("results_v7", "results_v15", "results_v16", "results_addon"):
    x = rd(d); x = x[x.dataset.isin(pm)]
    c = [v for v in set(NEW.values()) if v in x and v not in T]
    if c:
        T = T.merge(x[K + c].drop_duplicates(K), on=K, how="left")
cost = []
for m, tc in NEW.items():
    if tc in T:
        r = (T[tc] / T.t_cv_err).groupby(T.family).median()
        for f, v in r.items():
            if np.isfinite(v):
                cost.append(dict(family=f, measure=m, rel_cost=v))
old0 = pd.read_csv(f"{R}/analysis_5seed/v2_cost.csv")
for m, par in PARENT.items():
    for _, r in old0[old0.measure == par].iterrows():
        cost.append(dict(family=r.family, measure=m, rel_cost=r.rel_cost))
C = pd.DataFrame(cost)
rows = []
for S in range(5):
    fr, _ = frames(S); I = fr["internal"]; I = I[I.dataset.isin(pm)]
    for (ds, fam), g in I.groupby(["dataset", "family"]):
        Tt = g.test_err.values.astype(float)
        if len(g) < 6 or np.std(Tt) == 0:
            continue
        for m in list(NEW) + list(PARENT):
            if m not in g:
                continue
            x = pd.to_numeric(g[m], errors="coerce")
            if x.notna().mean() < 0.9 or x.std() == 0:
                continue
            x = x.fillna(x.median()).values
            rows.append(dict(seed=S, family=fam, task=ds, measure=m, rho=spearmanr(x, Tt).correlation, reg=regret(x, Tt)))
Q = pd.DataFrame(rows).groupby(["family", "task", "measure"]).mean(numeric_only=True).reset_index()
Q = Q.groupby(["family", "measure"]).agg(mean_rho=("rho", "mean"), mean_regret=("reg", "mean"), n_tasks=("rho", "size")).reset_index()
N = Q.merge(C, on=["family", "measure"], how="inner")
old = pd.read_csv(f"{R}/analysis_5seed/v2_cost.csv")
out = pd.concat([old, N[old.columns]], ignore_index=True)
os.makedirs(f"{R}/analysis_5seed/allm", exist_ok=True)
out.to_csv(f"{R}/analysis_5seed/allm/cost_all.csv", index=False)
print(N.groupby("measure").agg(rel_cost=("rel_cost", "median"), rho=("mean_rho", "mean"), nf=("family", "size")).round(3).to_string())
