"""Coverage audit: which measure was computed on which collection, for which families, with how many training seeds.

For every (measure, collection): rows of the collection whose family the measure is DEFINED for (defined = the measure has a
value for that family somewhere in the benchmark; regression and classification-only measures handled explicitly), the
fraction of those rows with a value at seed 0, and the mean such fraction over training seeds 1-4.
Status: full (>=90% of defined rows; seeds 1-4 present for the stochastic families rf/gbm/mlp/cnn; deterministic families need no seeds), full-seed0 (>=90% at seed 0, seeds 1-4 missing or
only for some families), partial (some rows), GAP (none, although defined), n/a (not defined for this collection).
Output: analysis/coverage_long.csv, analysis/coverage_matrix.csv
"""
from gm._root import ROOT as _ROOT, TMP as _TMP
import glob, os, re
import numpy as np
import pandas as pd

R = _ROOT
KEY = ["dataset", "family", "config_id"]
COLL = {"internal": ["results", "results_pmlb"], "external": ["results_external"], "cnn_tasks": ["results_cnn"],
        "fixedloss_mlp": ["results_fixedloss"], "fixedloss_cnn": ["results_cnn_fixedloss"], "label_noise": ["results_noise"],
        "poison": ["results_poison"], "regression": ["results_reg"], "large_40cand": ["results_large"], "shift": ["results_hardshift"],
        "resplit": ["results_resplit"], "double_descent": ["results_dd"], "zoo": ["results_zoo"]}
ADDON = {"results_addon": None, "results_v7": None, "results_v15": None, "results_v16": None,
         "results_v7_cnn": "cnn_tasks", "results_v15_cnn": "cnn_tasks", "results_v16_cnn": "cnn_tasks",
         "results_v16_fixedloss": "fixedloss_mlp", "results_v16_cnn_fixedloss": "fixedloss_cnn", "results_v16_noise": "label_noise",
         "results_v16_poison": "poison", "results_dd_v16": "double_descent",
         # Tier 1 coverage runs (2026-11)
         "results_addon_noise": "label_noise", "results_addon_fixedloss": "fixedloss_mlp", "results_addon_cnn_fixedloss": "fixedloss_cnn",
         "results_addon_cnn": "cnn_tasks", "results_addon_poison": "poison", "results_v15_noise": "label_noise",
         "results_v15_fixedloss": "fixedloss_mlp", "results_v15_cnn_fixedloss": "fixedloss_cnn", "results_v15_poison": "poison",
         "results_v7_noise": "label_noise", "results_v7_fixedloss": "fixedloss_mlp", "results_v7_cnn_fixedloss": "fixedloss_cnn",
         "results_v7_cnn_full": "cnn_tasks", "results_v7_poison": "poison", "results_poison_full": "poison",
         # Tier 2 coverage runs
         **{f"results_{m}_{c}": t for m in ("addon", "v16", "v15", "v7") for c, t in (("large", "large_40cand"), ("hardshift", "shift"), ("resplit", "resplit"))},
         # Tier 3 coverage runs (gm.tier3_dd, gm.tier3_zoo, gm.tier3_reg)
         "results_dd_t3": "double_descent", "results_zoo_t3": "zoo", "results_reg_t3": "regression"}
META = {"dataset", "family", "config", "config_id", "seed", "fit_seconds", "attack", "asr", "fit_poison", "model", "n", "noise", "width",
        "ratio", "params_per_nC", "source", "target", "arch", "extractor", "epochs", "n_train", "n_val", "gen_gap", "depth", "mean_leaves",
        "mem_poison", "mem_clean_pts", "mem_auc_poison", "value_auc_poison", "neg_margin_frac", "train_mse", "norm", "sharpness", "src_train_acc",
        "p2b", "p2f", "p3a", "p3b", "p3f", "clean_val_err"}
CLS_ONLY = {"train_nll", "neg_margin_mean", "neg_margin10", "flip_rate_s01", "flip_rate_s03", "log_prod_spec_over_margin",
            "log_spec_complexity_over_margin", "log_path_over_margin", "log_fro_over_margin", "neg_hmargin_q25", "neg_hmargin_q50",
            "steps_to_ce01", "fcmi", "fcmi_bound", "fcmi_bound_err", "fcmi_heldout_err", "v2", "v2r2", "v2tr", "consensus_v2", "aug_flip",
            "waic", "psis_loo", "psis_khat_frac", "neg_laplace_logml", "sv_frac", "n_free_sv", "radius_margin", "proto_frac", "recon_auc",
            "recon_f95", "recon_f99", "remchg_auc", "remchg_neg_f", "flipchg_auc", "flipchg_neg_f", "boot632", "boot632p", "boot_loo_err", "cv2_v16"}
# not defined for regression: need class labels (representation measures, hidden-layer margins) or duplicate the
# closed-form LOO (loo_sq is the squared-loss LOO on one-hot targets, identical to loo_err for a scalar target)
REG_NA = {"rep_dbi", "lgg_var", "lgg_var_mean", "neg_gi", "neg_pal", "neg_hmargin_q25", "neg_hmargin_q50", "loo_sq",
          "log_spec_complexity_over_margin", "log_prod_spec_over_margin", "log_fro_over_margin", "neg_margin10", "flip_rate_s03",
          "steps_to_ce01", "neg_laplace_logml", "psis_loo", "psis_khat_frac", "waic", "radius_margin"}
# kernel-ridge closed forms (need a ridge penalty > 0): not defined for minimum-norm random-features read-outs
KRR_CLOSED = {"loo_err", "loo_sq", "gcv", "cp", "neg_logml"}
FAMN = {"mlp_fixedloss": "mlp", "cnn_fixedloss": "cnn"}
GROUP = [
    ("Validation and resampling", "cv_err cv2 holdout10 holdout20 cv_sub30 loo_err loo_sq oob_err gcv cp preq_err preq_codelen lc_extrap boot632 boot632p boot_loo_err fcmi_heldout_err cv2_v16"),
    ("Fit statistics", "train_err train_nll neg_margin_mean neg_margin10 sotl sotl_mean steps_to_ce01"),
    ("Information criteria, evidence and consensus", "aic aicc bic tic aic_gdf bic_gdf neg_laplace_logml neg_logml waic psis_loo psis_khat_frac consensus_v2"),
    ("Capacity, degrees of freedom and expressed information", "dof dof_ratio gdf self_influence param_count n_leaves sv_frac n_free_sv radius_margin eff_dim_diagF eff_dim_hutch eff_dim_z1 llc v2 v2r2 v2tr"),
    ("Stability and sensitivity", "flip_rate_s01 flip_rate_s03 input_sens rand_label_fit mix_err aug_err aug_flip"),
    ("Norms and margins (networks)", "log_prod_spec log_prod_fro sum_fro log_spec_complexity log_path_norm log_prod_spec_over_margin log_spec_complexity_over_margin log_path_over_margin log_fro_over_margin fisher_rao dist_init stable_rank_sum jacobian_norm neg_hmargin_q25 neg_hmargin_q50"),
    ("Flatness and curvature (networks)", "log_sharpness pacbayes_flat log_pacbayes_flat pacbayes_mag_flat log_pacbayes_mag_flat hess_trace hess_top_eig grad_var neg_gsnr ww_alpha ww_alpha_hat log_ntk_cond"),
    ("Representation (PGDL)", "rep_dbi lgg_var lgg_var_mean neg_pal neg_gi"),
    ("Zero-cost NAS proxies", "neg_gradnorm neg_grasp neg_snip neg_log_synflow neg_naswot"),
    ("Information-theoretic", "fcmi fcmi_bound fcmi_bound_err"),
    ("Excess complexity, reconstruction, change sets, memorisation, valuation", "glmc_dim glmc_dperp_ref glmc_dperp_self recon_auc recon_f95 recon_f99 remchg_auc remchg_neg_f flipchg_auc flipchg_neg_f mem_frac50 mem_mean value_gini value_negfrac proto_frac sub_out_err"),
    ("Transferability (pretrained models)", "neg_leep neg_logme neg_nce neg_hscore nn1_loo ridge_loo eff_rank"),
]
GOF = {m: g for g, ms in GROUP for m in ms.split()}


def read_dir(d):
    fs = sorted(glob.glob(f"{d}/*.csv"))
    if not fs:
        return pd.DataFrame()
    return pd.concat([pd.read_csv(f, low_memory=False) for f in fs], ignore_index=True)


def seed_dir(src, s):
    short = {"results": "orig", "results_pmlb": "pmlb", "results_external": "ext"}.get(src, src.replace("results_", ""))
    for base in ("results_seeds", "results_seeds2"):
        p = f"{R}/{base}/{short}_s{s}"
        if os.path.isdir(p):
            return p
    return None


def load(seed):
    """Return {collection: frame} with all measure columns merged on the candidate key."""
    def rd(src):
        if src in ("results_zoo", "results_zoo_t3"):
            b = src.replace("results_", "")
            f = f"{R}/{src}/{b}.csv" if seed == 0 else f"{R}/{src}/{b}_s{seed}.csv"
            return pd.read_csv(f).assign(family="probe", dataset=lambda x: x.target.astype(str), config_id=lambda x: x.extractor.astype(str)) if os.path.exists(f) else pd.DataFrame()
        if src in ("results_dd", "results_dd_v16", "results_dd_t3"):
            x = read_dir(f"{R}/{src}")
            if not len(x):
                return x
            x = x[x.seed == seed] if "seed" in x else x
            return x.assign(family=x.model.map({"rf": "randfeat", "mlp": "mlp"}), config_id=x.noise.astype(str) + "_" + x.width.astype(str),
                            dataset=x.dataset.astype(str) + "_s" + str(seed))
        p = f"{R}/{src}" if seed == 0 else seed_dir(src, seed)
        return read_dir(p) if p else pd.DataFrame()
    out = {}
    for c, srcs in COLL.items():
        b = pd.concat([rd(s) for s in srcs], ignore_index=True)
        out[c] = b
    lookup = {}
    for c in ("internal", "external"):
        for k in out[c][KEY].astype(str).itertuples(index=False):
            lookup[tuple(k)] = c
    for src, tgt in ADDON.items():
        a = rd(src)
        if not len(a):
            continue
        if "p2a" in a:
            a["consensus_v2"] = a.p2a.notna().astype(float).where(a.p2a.notna())
        cols = [c for c in a.columns if c not in META and not c.startswith("t_") and not c.startswith("test_") and c not in ("p2a", "train_err")]
        a = a[KEY + cols].copy()
        for k in KEY:
            a[k] = a[k].astype(str)
        if tgt is None:
            a["_c"] = [lookup.get(tuple(r), None) for r in a[KEY].itertuples(index=False)]
        else:
            a["_c"] = tgt
        for c, g in a.groupby("_c"):
            b = out[c]
            for k in KEY:
                b[k] = b[k].astype(str)
            gg = g[KEY + cols].drop_duplicates(KEY).rename(columns={x: x + "__add" for x in cols})
            b = b.merge(gg, on=KEY, how="left")
            for x in cols:
                b[x] = b[x].where(b[x].notna(), b[x + "__add"]) if x in b.columns else b[x + "__add"]
            out[c] = b.drop(columns=[x + "__add" for x in cols])
    return out


def measures(frames):
    ms = set()
    for f in frames.values():
        ms |= {c for c in f.columns if c not in META and not c.startswith("t_") and not c.startswith("test_") and c not in KEY and c not in ("p2a", "_c")}
    return sorted(m for m in ms if m in GOF or not any(m.startswith(p) for p in ("glmc_l", "flip_s", "insens_", "negmargin_q", "randfit_", "selfinf_")))


def main():
    F = {s: load(s) for s in range(5)}
    M = measures(F[0])
    # defined families (over the classification collections at seed 0)
    defined = {}
    for m in M:
        fams = set()
        for c, f in F[0].items():
            if c in ("zoo", "double_descent", "regression") or m not in f:
                continue
            fams |= set(f.loc[f[m].notna(), "family"].map(lambda x: FAMN.get(x, x)))
        defined[m] = fams
    rows = []
    for m in M:
        for c in COLL:
            f0 = F[0][c]
            fam = f0.family.map(lambda x: FAMN.get(x, x)) if len(f0) else pd.Series(dtype=str)
            if c == "regression":
                ok = (m not in CLS_ONLY | REG_NA) & fam.isin(defined[m] | ({"ridge"} if defined[m] & {"logreg", "krr"} else set()))
            elif c == "zoo":
                ok = pd.Series("logreg" in defined[m] or m in GOF and GOF[m].startswith("Transfer"), index=f0.index)
            elif c == "double_descent":    # random features: scores and a least-squares read-out, like kernel ridge, but
                ok = fam.map(lambda x: (x == "mlp" and "mlp" in defined[m]) or     # no ridge penalty (closed forms n/a)
                             (x == "randfeat" and "krr" in defined[m] and m not in KRR_CLOSED))
            else:
                ok = fam.isin(defined[m])
            ok = ok.astype(bool)
            n_def = int(ok.sum())
            if n_def == 0:
                rows.append(dict(measure=m, collection=c, n_rows=len(f0), n_defined=0, cov0=np.nan, cov_seeds=np.nan, fams_run="", status="n/a"))
                continue
            cov0 = float(f0.loc[ok, m].notna().mean()) if m in f0 else 0.0
            fr = sorted(set(f0.loc[ok & f0[m].notna(), "family"])) if m in f0 else []
            STO = {"rf", "gbm", "mlp", "cnn", "randfeat", "probe"}
            okS = ok & fam.isin(STO)
            n_sto = int(okS.sum()); n_sto_run = int(f0.loc[okS, m].notna().sum()) if m in f0 else 0
            cs = []
            for s in range(1, 5):
                if n_sto_run == 0:
                    cs.append(1.0); continue
                fs = F[s][c]
                if not len(fs) or m not in fs:
                    cs.append(0.0); continue
                famS = fs.family.map(lambda x: FAMN.get(x, x))
                # coverage of seed s relative to the rows defined at seed 0 (same candidates)
                cs.append(min(1.0, float(fs.loc[famS.isin(set(fam[okS])), m].notna().sum() / n_sto_run)))
            cseed = float(np.mean(cs))
            if cov0 == 0:
                st = "GAP"
            elif cov0 < 0.9:
                st = "partial"
            elif cseed >= 0.85:
                st = "full"
            elif cseed > 0:
                st = "full-seed0 (seeds 1-4 for some families)"
            else:
                st = "full-seed0"
            rows.append(dict(measure=m, collection=c, n_rows=len(f0), n_defined=n_def, cov0=cov0, cov_seeds=cseed, fams_run=",".join(fr), status=st))
    L = pd.DataFrame(rows)
    L["group"] = L.measure.map(lambda m: GOF.get(m, "Other"))
    L["defined_families"] = L.measure.map(lambda m: ",".join(sorted(defined[m])))
    os.makedirs(f"{R}/analysis", exist_ok=True)
    L.to_csv(f"{R}/analysis/coverage_long.csv", index=False)
    short = {"full": "F", "full-seed0": "1", "full-seed0 (seeds 1-4 for some families)": "1+", "partial": "p", "GAP": "GAP", "n/a": "-"}
    W = L.assign(s=L.status.map(short)).pivot_table(index=["group", "measure"], columns="collection", values="s", aggfunc="first")[list(COLL)]
    W.to_csv(f"{R}/analysis/coverage_matrix.csv")
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 300)
    print(W.to_string())
    print(L.status.value_counts())


if __name__ == "__main__":
    main()
