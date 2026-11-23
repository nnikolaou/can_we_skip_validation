"""Model zoo: leave-one-target-out LightGBM rankers over (a) the original training-only scores, (b) every training-data-only
score (original + the probe measures of gm.tier3_zoo that need at most one extra fit), (c) (b) + refit-based scores
(prequential code length, reconstruction, change sets, memorisation and data values, f-CMI and its bound, V2, consensus);
five zoo seeds. -> analysis_5seed/allm/zoo_meta_all.csv"""
from gm._root import ROOT as _ROOT, TMP as _TMP
import numpy as np, pandas as pd
from scipy.stats import spearmanr
import lightgbm as lgb
from .tier3_analysis import consensus_dd_zoo
R = _ROOT
ORIG = ["neg_logme", "neg_leep", "neg_nce", "neg_hscore", "train_err", "train_nll", "neg_margin_mean", "flip_rate_s03", "rand_label_fit", "eff_rank"]
FREE_ADD = ["tic", "neg_laplace_logml", "hess_trace", "hess_top_eig", "eff_dim_z1", "sum_fro", "radius_margin", "neg_margin10", "dof", "aicc",
            "flip_rate_s01", "input_sens", "proto_frac", "mix_err", "aug_err", "aug_flip", "waic", "psis_loo", "gdf"]
REFIT_ADD = ["preq_codelen", "recon_auc", "recon_f95", "flipchg_auc", "remchg_auc", "mem_mean", "mem_frac50", "value_negfrac", "value_gini",
             "fcmi", "fcmi_bound_err", "v2", "v2r2", "v2tr", "consensus_v2"]
rk = lambda v: (pd.Series(v).rank().values - 1) / max(len(v) - 1, 1)
out = []
for S in range(5):
    z = pd.read_csv(f"{R}/results_zoo/zoo.csv" if S == 0 else f"{R}/results_zoo/zoo_s{S}.csv")
    t3 = pd.read_csv(f"{R}/results_zoo_t3/zoo_t3.csv" if S == 0 else f"{R}/results_zoo_t3/zoo_t3_s{S}.csv")
    t3 = t3[[c for c in t3.columns if c not in z.columns or c in ("target", "extractor")]]
    df = z.merge(t3, on=["target", "extractor"], how="left")
    cons = consensus_dd_zoo(S)
    cons = cons[cons.family == "probe"].rename(columns={"dataset": "target", "config_id": "extractor"})[["target", "extractor", "consensus_v2"]]
    df = df.merge(cons, on=["target", "extractor"], how="left")
    sets = {"original training-only scores": ORIG, "all training-data-only scores": ORIG + FREE_ADD,
            "+ refit-based scores": ORIG + FREE_ADD + REFIT_ADD}
    for lab, fs in sets.items():
        fs = [f for f in fs if f in df and df[f].notna().mean() > 0.8]
        for t in df.target.unique():
            tr, te = df[df.target != t], df[df.target == t]
            X = np.vstack([np.column_stack([np.nan_to_num(rk(g[f]), nan=0.5) for f in fs]) for _, g in tr.groupby("target")])
            y = np.concatenate([rk(g.test_err) for _, g in tr.groupby("target")])
            mdl = lgb.LGBMRegressor(n_estimators=150, learning_rate=0.05, num_leaves=4, min_child_samples=10, verbose=-1, n_jobs=1).fit(X, y)
            p = mdl.predict(np.column_stack([np.nan_to_num(rk(te[f]), nan=0.5) for f in fs]))
            T = te.test_err.values
            out.append(dict(seed=S, features=lab, nfeat=len(fs), task=t, rho=spearmanr(p, T).correlation,
                            regret=100 * (T[np.argmin(p)] - T.min()), cv_rho=spearmanr(te.cv_err, T).correlation,
                            cv_regret=100 * (T[np.isclose(te.cv_err, te.cv_err.min())].mean() - T.min())))
O = pd.DataFrame(out); O.to_csv(f"{R}/analysis_5seed/allm/zoo_meta_all.csv", index=False)
print(O.groupby("features")[["nfeat", "rho", "regret", "cv_rho", "cv_regret"]].mean().round(3))
