"""Regenerate every data-driven table of the paper from analysis/*.csv (run from repo root):
    python paper/make_tables.py
Writes LaTeX fragments to paper/tables/ which main.tex \\input{}s, so numbers in the paper
cannot drift from the analysis outputs.
"""
import os
import numpy as np
import pandas as pd

A, OUT = "analysis", "paper/tables"
os.makedirs(OUT, exist_ok=True)
RES = {"cv_err", "loo_err", "oob_err", "loo_sq", "gcv", "cp"}
FAM = {"logreg": "Logistic regression", "svm": "RBF SVM", "knn": "$k$-NN", "krr": "Kernel ridge", "tree": "Decision tree",
       "rf": "Random forest", "gbm": "Gradient boosting", "mlp": "MLP", "cnn": "CNN", "pooled": "All families pooled"}
NAME = {"cv_err": "5-fold CV", "loo_err": "closed-form LOO", "oob_err": "OOB error", "gcv": "GCV", "cp": "$C_p$",
        "loo_sq": "LOO squared error", "train_err": "training error", "train_nll": "training NLL",
        "neg_margin_mean": "mean margin", "neg_margin10": "10th-pct.\\ margin", "aic": "AIC", "aicc": "AICc",
        "bic": "BIC", "tic": "TIC", "neg_laplace_logml": "Laplace evidence", "neg_logml": "GP evidence",
        "sv_frac": "SV fraction", "dof": "effective dof", "flip_rate_s01": "flip rate ($\\sigma{=}0.1$)",
        "flip_rate_s03": "flip rate ($\\sigma{=}0.3$)", "input_sens": "input sensitivity",
        "rand_label_fit": "random-label fit", "log_prod_spec_over_margin": "spectral product$/\\gamma^2$",
        "log_spec_complexity_over_margin": "spectral complexity$/\\gamma^2$", "log_path_over_margin": "path norm$/\\gamma^2$",
        "log_fro_over_margin": "Frobenius$/\\gamma^2$", "log_sharpness": "worst-case sharpness",
        "log_pacbayes_flat": "PAC-Bayes flatness", "log_pacbayes_mag_flat": "mag.-aware PAC-Bayes flatness",
        "jacobian_norm": "input Jacobian norm", "hess_trace": "Hessian trace", "hess_top_eig": "Hessian top eigenvalue",
        "intrinsic_dim": "intrinsic dimension", "frac_interpolating": "frac.\\ interpolating",
        "median_train_err": "median training error", "true_label_noise": "label noise", "log_n": "$\\log n$",
        "fisher_f1": "Fisher ratio F1", "test_err_spread": "test-error spread", "log_median_params_per_n": "params per sample",
        "n1_boundary": "N1 boundary fraction", "log_n_over_d": "$\\log(n/d)$", "sotl": "sum of training losses",
        "steps_to_ce01": "steps to CE 0.1", "fisher_rao": "Fisher--Rao norm", "rep_dbi": "representation DBI",
        "grad_var": "gradient variance", "neg_gsnr": "GSNR (neg.)", "ww_alpha": "heavy-tail $\\alpha$",
        "ww_alpha_hat": "weighted $\\hat\\alpha$", "dist_init": "distance from init.", "sum_fro": "sum of Frobenius norms",
        "log_prod_fro": "product of Frobenius norms", "log_prod_spec": "product of spectral norms",
        "log_spec_complexity": "spectral complexity", "log_path_norm": "path norm", "stable_rank_sum": "stable rank (sum)",
        "eff_dim_hutch": "eff.\\ dim.\\ (Hessian diag.)", "eff_dim_z1": "eff.\\ dim.\\ ($z{=}1$)", "param_count": "parameter count",
        "n_leaves": "number of leaves", "mean_leaves": "mean leaves per tree", "depth": "tree depth",
        "n_free_sv": "free SVs", "aic_gdf": "AIC with GDF", "bic_gdf": "BIC with GDF", "cv2": "2-fold CV", "holdout20": "20\\% hold-out", "holdout10": "10\\% hold-out", "preq_err": "prequential error", "preq_codelen": "prequential code length", "llc": "local learning coeff.", "self_influence": "GDF self-influence", "gdf": "GDF", "lc_extrap": "learning-curve extrap.", "cv_sub30": "CV on 30\\% subsample", "radius_margin": "radius--margin", "loo_sq ": "LOO sq.", "n_classes": "classes"}
nm = lambda m: NAME.get(m, m.replace("_", "\\_"))
f2 = lambda v: "--" if pd.isna(v) else f"{v:.2f}"


def n_seed_models():
    """Models trained for the four additional training seeds (main and add-on collections, model zoo, double-descent sweep)."""
    import glob as _g
    n = 0
    for f in _g.glob("results_seeds/*/*.csv") + _g.glob("results_seeds2/*/*.csv") + _g.glob("results_zoo/zoo_s[1-4].csv"):
        if os.path.getsize(f) > 5 and "/v15" not in f:      # v15 re-scores the same candidates
            n += len(pd.read_csv(f, usecols=[0]))
    for f in _g.glob("results_dd/*.csv"):
        d = pd.read_csv(f, usecols=["model", "seed"])
        n += int(((d.model == "rf") & (d.seed >= 3)).sum() + ((d.model == "mlp") & (d.seed >= 1)).sum())
    return n

def write(name, s):
    open(f"{OUT}/{name}.tex", "w").write(s)


def t_datasets():
    d = pd.read_csv("data_meta.csv")
    rows = []
    for _, r in d.iterrows():
        rows.append(f"{r.dataset.replace('_', '\\_')} & {r.source} & {int(r.n)} & {int(r.d)} & {int(r.n_classes)} & "
                    f"{'--' if pd.isna(r.true_label_noise) else f'{r.true_label_noise:.2f}'} & {r.intrinsic_dim:.1f} & "
                    f"{r.fisher_f1:.2f} & {r.n1_boundary:.2f} & {r.linear_train_err:.2f} \\\\")
    write("datasets", "\n".join(rows))


def t_best_single():
    s = pd.read_csv(f"{A}/summary_by_family.csv"); x = pd.read_csv(f"{A}/summary_crossfamily.csv"); x["family"] = "pooled"
    s = pd.concat([s, x])
    order = ["rf", "svm", "tree", "krr", "mlp", "gbm", "logreg", "knn", "cnn", "pooled"]
    rows = []
    for f in order:
        g = s[s.family == f]
        nr = g[~g.measure.isin(RES)].sort_values("mean_rho", ascending=False).iloc[0]
        cv = g[g.measure == "cv_err"].iloc[0]; te = g[g.measure == "train_err"].iloc[0]
        mlab = "number of SVs (= dof)" if (f == "svm" and nr.measure == "dof") else nm(nr.measure)
        rows.append(f"{FAM[f]} & {mlab} & {nr.mean_rho:.2f} & {100 * nr.mean_regret:.1f} & "
                    f"{cv.mean_rho:.2f} & {100 * cv.mean_regret:.1f} & {te.mean_rho:.2f} & {int(cv.n_tasks)} \\\\")
    write("best_single", "\n".join(rows))


def t_full_ci():
    b = pd.read_csv(f"{A}/bootstrap_ci.csv"); s = pd.read_csv(f"{A}/summary_by_family.csv")
    b = b.merge(s[["family", "measure", "mean_rho_gap", "mean_norm_regret", "frac_pos"]], on=["family", "measure"])
    rows = []
    for f in ["logreg", "svm", "knn", "krr", "tree", "rf", "gbm", "mlp", "cnn"]:
        g = b[b.family == f].sort_values("mean_rho", ascending=False)
        rows.append(f"\\multicolumn{{6}}{{l}}{{\\textbf{{{FAM[f]}}} ({int(g.n.max())} tasks)}} \\\\")
        for _, r in g.iterrows():
            if r.measure in {"pacbayes_flat", "pacbayes_mag_flat", "dof_ratio", "sotl_mean", "eff_dim_diagF"}:
                continue
            rows.append(f"\\quad {nm(r.measure)} & {r.mean_rho:.2f} & [{r.lo:.2f}, {r.hi:.2f}] & {r.frac_pos:.2f} & "
                        f"{r.mean_norm_regret:.2f} & {r.mean_rho_gap:.2f} \\\\")
    write("full_ci", "\n".join(rows))


def t_conditional():
    c = pd.read_csv(f"{A}/conditional_partial.csv")
    sel = [("log_fro_over_margin", "true_label_noise"), ("log_path_over_margin", "true_label_noise"),
           ("log_spec_complexity_over_margin", "true_label_noise"), ("log_sharpness", "frac_interpolating"),
           ("log_spec_complexity_over_margin", "frac_interpolating"), ("log_pacbayes_flat", "frac_interpolating"),
           ("jacobian_norm", "median_train_err"), ("neg_margin10", "true_label_noise"), ("train_err", "true_label_noise"),
           ("train_nll", "true_label_noise"), ("flip_rate_s03", "median_train_err"), ("flip_rate_s03", "log_median_params_per_n"),
           ("neg_laplace_logml", "median_train_err"), ("neg_logml", "fisher_f1"), ("gcv", "fisher_f1"),
           ("loo_err", "log_n"), ("sv_frac", "log_n"), ("oob_err", "log_n"), ("cv_err", "log_n"),
           ("cv_err", "test_err_spread"), ("aicc", "frac_interpolating")]
    c = c.set_index(["measure", "meta_feature"])
    rows = []
    for k in sel:
        r = c.loc[k]
        rows.append(f"{nm(k[0])} & {nm(k[1])} & {r.partial_rho:+.2f} & {int(r.n_tasks)} & {r.p_perm:.3f} & {r.q_bh:.3f} \\\\")
    write("conditional", "\n".join(rows))
    write("n_cond_tests", str(len(c)))


def t_regimes():
    r = pd.read_csv(f"{A}/regimes.csv"); r = r[r.family == "ALL"]
    regs = ["all tasks", "low label noise (<=5%)", "high label noise (>=20%)", "few interpolators (<25%)",
            "many interpolators (>=50%)", "small n (<=500)", "large n (>=1500)", "real data", "synthetic data"]
    lab = {"all tasks": "All tasks", "low label noise (<=5%)": "Label noise $\\le$5\\%", "high label noise (>=20%)": "Label noise $\\ge$20\\%",
           "few interpolators (<25%)": "Interpolating $<$25\\%", "many interpolators (>=50%)": "Interpolating $\\ge$50\\%",
           "small n (<=500)": "$n\\le500$", "large n (>=1500)": "$n\\ge1500$", "real data": "Real data", "synthetic data": "Synthetic data"}
    ms = ["cv_err", "train_err", "neg_margin10", "aicc", "flip_rate_s03", "rand_label_fit"]
    p = r.pivot(index="regime", columns="measure", values="mean_rho"); n = r[r.measure == "cv_err"].set_index("regime").n_tasks
    rows = [f"{lab[g]} & {int(n[g])} & " + " & ".join(f2(p.loc[g, m]) for m in ms) + " \\\\" for g in regs]
    write("regimes", "\n".join(rows))


def t_combos():
    c = pd.read_csv(f"{A}/combinations_summary.csv")
    c = c[c.pool.str.endswith("no_resampling")].copy(); c["fam"] = c.pool.str.split("|").str[0]
    strat = ["train_err", "best_single(train-chosen)", "rank_avg_all", "rank_avg_top3", "greedy_subset(<=3)",
             "ridge_on_ranks", "pairwise_logistic"]
    order = ["ALL", "logreg", "svm", "knn", "krr", "tree", "rf", "gbm", "mlp"]
    p = c.pivot(index="fam", columns="strategy", values="mean_rho"); q = c.pivot(index="fam", columns="strategy", values="p_vs_best_single")
    rows = []
    for f in order:
        cells = []
        for s in strat:
            v = p.loc[f, s]; star = "$^{*}$" if (q.loc[f, s] < 0.05 and s not in ("best_single(train-chosen)",) and v > p.loc[f, "best_single(train-chosen)"]) else ""
            cells.append(f"{v:.2f}{star}")
        rows.append(f"{'All (cross-family)' if f == 'ALL' else FAM[f]} & " + " & ".join(cells) + " \\\\")
    write("combos", "\n".join(rows))


POOLS = [("ALL(cross-family selection)", "Across families"), ("ALL(within-family, shared model)", "Shared, within family"),
         ("svm", "RBF SVM"), ("krr", "Kernel ridge"), ("knn", "$k$-NN"), ("gbm", "Gradient boosting"), ("mlp", "MLP"),
         ("logreg", "Logistic regression"), ("tree", "Decision tree"), ("rf", "Random forest")]


def t_meta():
    S = pd.read_csv(f"{A}/metamodel_summary.csv").set_index(["pool", "strategy"])
    cols = ["best_single(hindsight)", "ridge|rank", "ridge|ztask", "ridge|raw", "tree|rank", "tree|ztask", "tree|raw",
            "tree|rank+meta", "gbm|rank", "cv_err (reference)"]
    rows = []
    for p, lab in POOLS:
        cells = []
        for s in cols:
            v = S.loc[(p, s), "rho"]; pv = S.loc[(p, s), "p_vs_hindsight"]; hb = S.loc[(p, "best_single(hindsight)"), "rho"]
            mark = ""
            if s not in ("best_single(hindsight)",) and pd.notna(pv) and pv < 0.05:
                mark = "$^{\\uparrow}$" if v > hb else "$^{\\downarrow}$"
            cells.append(f"{v:.2f}{mark}")
        rows.append(f"{lab} & " + " & ".join(cells) + " \\\\")
    write("meta_rho", "\n".join(rows))
    rows = []
    for p, lab in POOLS:
        r = [S.loc[(p, s), "regret"] * 100 for s in ["best_single(hindsight)", "ridge|ztask", "tree|rank", "gbm|rank", "cv_err (reference)"]]
        g = [S.loc[(p, s), "gap_closed"] for s in ["ridge|ztask", "tree|rank", "gbm|rank"]]
        cvgap = S.loc[(p, "cv_err (reference)"), "rho"] - S.loc[(p, "best_single(hindsight)"), "rho"]
        gs = " & ".join(f"{100 * v:.0f}\\%" if cvgap >= 0.1 else "--" for v in g)
        rows.append(f"{lab} & {nm(S.loc[(p, "best_single(hindsight)"), "hindsight_measure"])} & "
                    + " & ".join(f"{v:.1f}" for v in r) + f" & {gs} \\\\")
    write("meta_regret", "\n".join(rows))
    # averages over the 10 settings
    avg = {s: np.mean([S.loc[(p, s), "rho"] for p, _ in POOLS]) for s in
           ["best_single(hindsight)", "ridge|ztask", "tree|rank", "gbm|rank", "cv_err (reference)", "ridge|rank", "ridge|raw",
            "tree|ztask", "tree|raw", "tree|rank+meta"]}
    write("meta_avg", "\n".join(f"% {k}: {v:.3f}" for k, v in avg.items()))
    return avg


def t_meta_regimes():
    r = pd.read_csv(f"{A}/metamodel_regimes.csv")
    regs = ["all", "noise<=5%", "noise>=20%", "interp<25%", "interp>=50%", "n<=500", "n>=1500", "real", "synthetic"]
    lab = {"all": "All within-family tasks", "noise<=5%": "Label noise $\\le$5\\%", "noise>=20%": "Label noise $\\ge$20\\%",
           "interp<25%": "Interpolating $<$25\\%", "interp>=50%": "Interpolating $\\ge$50\\%", "n<=500": "$n\\le500$",
           "n>=1500": "$n\\ge1500$", "real": "Real data", "synthetic": "Synthetic data"}
    rows = []
    for g in regs:
        cells = []
        for s in ["ridge|ztask", "tree|rank", "gbm|rank"]:
            x = r[(r.regime == g) & (r.strategy == s)].iloc[0]
            cells += [f"{x.gain:+.2f}", f"{x.shortfall:.2f}"]
        n = int(r[(r.regime == g)].n.iloc[0])
        rows.append(f"{lab[g]} & {n} & " + " & ".join(cells) + " \\\\")
    write("meta_regimes", "\n".join(rows))


if __name__ == "__main__":
    t_datasets(); t_best_single(); t_full_ci(); t_conditional(); t_regimes(); t_combos()
    print(t_meta()); t_meta_regimes()
    print("tables written to", OUT)


# =========================================================================== v2 tables
def t_v2():
    out = []
    # cheap baselines and new measures, pooled over all original+PMLB tasks
    b = pd.read_csv(f"{A}/v2_baselines.csv").set_index("measure")
    cost = pd.read_csv(f"{A}/v2_cost_pooled.csv").set_index("measure").rel_cost
    order = ["cv_err", "cv2", "holdout20", "preq_err", "lc_extrap", "holdout10", "cv_sub30", "train_err",
             "preq_codelen", "aic_gdf", "bic_gdf", "llc", "self_influence"]
    lab = {"cv_err": "5-fold CV (reference)", "cv2": "2-fold CV", "holdout20": "single 20\\% hold-out",
           "holdout10": "single 10\\% hold-out", "cv_sub30": "3-fold CV on 30\\% subsample",
           "preq_err": "prequential error", "lc_extrap": "learning-curve extrapolation", "train_err": "training error",
           "preq_codelen": "prequential code length", "aic_gdf": "AIC with GDF", "bic_gdf": "BIC with GDF",
           "llc": "local learning coefficient (NN)", "self_influence": "GDF / self-influence"}
    rows = []
    for m in order:
        r = b.loc[m]
        p = "--" if pd.isna(r.p_vs_cv) else ("$<$0.001" if r.p_vs_cv < 0.001 else f"{r.p_vs_cv:.3f}")
        c = cost.get(m, np.nan)
        rows.append(f"{lab[m]} & {r.mean_rho:.2f} & {r.median_rho:.2f} & {100 * r.mean_regret:.1f} & {r.frac_pos:.2f} & "
                    f"{'--' if pd.isna(c) else f'{c:.2f}'} & {int(r.n)} & {p} \\\\")
    write("v2_baselines", "\n".join(rows))
    # PMLB replication: best non-resampling measure per family vs CV
    s = pd.read_csv(f"{A}/v2_pmlb_summary_by_family.csv"); x = pd.read_csv(f"{A}/v2_pmlb_crossfamily.csv"); x["family"] = "pooled"
    s = pd.concat([s, x]); R2 = RES | {"holdout10", "holdout20", "cv2", "cv_sub30", "lc_extrap", "preq_err", "preq_codelen"}
    rows = []
    for f in ["rf", "svm", "krr", "tree", "mlp", "gbm", "logreg", "knn", "pooled"]:
        g = s[s.family == f]
        nr = g[~g.measure.isin(R2)].sort_values("mean_rho", ascending=False).iloc[0]
        cv = g[g.measure == "cv_err"].iloc[0]; te = g[g.measure == "train_err"].iloc[0]
        mlab = "number of SVs (= dof)" if (f == "svm" and nr.measure == "dof") else nm(nr.measure)
        rows.append(f"{FAM[f]} & {mlab} & {nr.mean_rho:.2f} & {100 * nr.mean_regret:.1f} & {cv.mean_rho:.2f} & "
                    f"{100 * cv.mean_regret:.1f} & {te.mean_rho:.2f} \\\\")
    write("v2_pmlb_best", "\n".join(rows))
    # enlarged LODO + transfer
    L = pd.read_csv(f"{A}/v2_lodo.csv"); H = pd.read_csv(f"{A}/v2_lodo_hindsight.csv").set_index("label")
    T = pd.read_csv(f"{A}/v2_transfer.csv")
    rows = []
    for lab_, name in [("cross-family", "Across families")] + [(f, FAM[f]) for f in ["svm", "krr", "knn", "gbm", "mlp", "logreg", "tree", "rf"]]:
        g = L[L.label == lab_].set_index("strategy")
        tt = T[T.label == (f"{lab_}: synthetic->real" if lab_ != "cross-family" else "cross-family: synthetic->real")].set_index("strategy")
        h = H.loc[lab_]
        bm = "number of SVs (= dof)" if (lab_ == "svm" and h.best_measure == "dof") else nm(h.best_measure)
        rows.append(f"{name} & {bm} & {h.rho:.2f} & {g.loc['ridge|ztask', 'rho']:.2f} & {g.loc['tree|rank', 'rho']:.2f} & "
                    f"{g.loc['gbm|rank', 'rho']:.2f} & {g.loc['gbm|rank', 'rho_cv']:.2f} & {tt.loc['ridge|ztask', 'rho']:.2f} & "
                    f"{tt.loc['tree|rank', 'rho']:.2f} & {tt.loc['gbm|rank', 'rho']:.2f} \\\\")
    write("v2_lodo", "\n".join(rows))
    # fixed-loss vs fixed-epochs MLPs
    F = pd.read_csv(f"{A}/v2_fixedloss.csv").set_index("measure")
    sel = ["cv_err", "train_err", "train_nll", "neg_margin_mean", "log_pacbayes_mag_flat", "log_spec_complexity", "log_prod_spec",
           "dist_init", "log_path_norm", "hess_trace", "llc", "log_spec_complexity_over_margin", "log_path_over_margin", "flip_rate_s03"]
    rows = [f"{nm(m)} & {F.loc[m, 'rho_fixedepochs']:.2f} & {F.loc[m, 'rho_fixedloss']:.2f} \\\\" if pd.notna(F.loc[m, 'rho_fixedepochs'])
            else f"{nm(m)} & -- & {F.loc[m, 'rho_fixedloss']:.2f} \\\\" for m in sel if m in F.index]
    write("v2_fixedloss", "\n".join(rows))
    # label-noise intervention
    N = pd.read_csv(f"{A}/v2_noise.csv").pivot(index="measure", columns="noise", values="mean_rho")
    sel = ["cv_err", "oob_err", "loo_err", "train_err", "train_nll", "neg_margin_mean", "neg_margin10", "aicc", "dof",
           "rand_label_fit", "flip_rate_s03", "log_spec_complexity_over_margin", "log_sharpness"]
    rows = [f"{nm(m)} & " + " & ".join(f2(N.loc[m, c]) for c in N.columns) + " \\\\" for m in sel if m in N.index]
    write("v2_noise", "\n".join(rows))
    # seeds
    C = pd.read_csv(f"{A}/v2_seed_ceiling.csv").groupby("family")[["test_rank_agreement", "seed_sd", "between_config_sd"]].mean()
    S = pd.read_csv(f"{A}/v2_seed_stability.csv")
    rows = []
    for f in ["tree", "rf", "gbm", "mlp"]:
        g = S[S.family == f]
        rows.append(f"{FAM[f]} & {C.loc[f, 'test_rank_agreement']:.2f} & {100 * C.loc[f, 'seed_sd']:.1f} & "
                    f"{100 * C.loc[f, 'between_config_sd']:.1f} & {g.sd_across_seeds.median():.3f} & {g.sd_across_seeds.max():.3f} \\\\")
    write("v2_seeds", "\n".join(rows))
    # shift
    Sh = pd.read_csv(f"{A}/v2_shift.csv").set_index("measure")
    sel = ["cv_err", "cv2", "holdout20", "preq_err", "train_err", "neg_margin_mean", "aicc", "log_spec_complexity_over_margin",
           "hess_trace", "rand_label_fit"]
    rows = [f"{nm(m)} & {Sh.loc[m, 'rho_iid']:.2f} & {Sh.loc[m, 'rho_shift']:.2f} & {Sh.loc[m, 'delta']:+.2f} & {int(Sh.loc[m, 'n'])} \\\\"
            for m in sel if m in Sh.index]
    write("v2_shift", "\n".join(rows))
    # PMLB dataset list
    import sys; sys.path.insert(0, ".")
    from gm.data import PMLB_NAMES, pmlb_dataset
    rows = []
    for n_ in PMLB_NAMES:
        d = pmlb_dataset(n_)
        rows.append(f"{n_.replace('_', chr(92) + '_')} & {len(d['ytr'])} & {len(d['yte'])} & {d['Xtr'].shape[1]} & {len(np.unique(d['ytr']))} \\\\")
    write("v2_pmlb_datasets", "\n".join(rows))


def v2_numbers():
    """LaTeX macros for every number quoted in the v2 text."""
    M = {}
    dec = pd.read_csv(f"{A}/decomposition_summary.csv", index_col=0).iloc[:, 0]
    det = pd.read_csv(f"{A}/decomposition_detector.csv", index_col=0).iloc[:, 0]
    bins = pd.read_csv(f"{A}/decomposition_bins.csv")
    d1 = pd.read_csv(f"{A}/decomposition_all.csv")
    M["decPairs"] = f"{int(dec['pairs']):,}".replace(",", "{,}")
    M["decRENeg"] = f"{100 * dec['frac_rE_negative']:.0f}"; M["decRGPos"] = f"{100 * dec['frac_rG_positive']:.0f}"
    M["decShareRho"] = f"{dec['spearman(gap_share, spearman_T)']:.2f}"
    lo = bins[bins.gap_share.str.startswith(("(-0.001", "(0.1", "(0.25"))]; hi = bins[~bins.index.isin(lo.index)]
    M["decPosLow"] = f"{100 * (lo.frac_positive * lo.n).sum() / lo.n.sum():.0f}"
    M["decPosHigh"] = f"{100 * (hi.frac_positive * hi.n).sum() / hi.n.sum():.0f}"
    M["decRhoLow"] = f"{(lo.mean_spearman_T * lo.n).sum() / lo.n.sum():.2f}"; M["decRhoHigh"] = f"{(hi.mean_spearman_T * hi.n).sum() / hi.n.sum():.2f}"
    M["decMeanRE"] = f"{d1.rE.mean():.2f}"; M["decMeanRG"] = f"{d1.rG.mean():.2f}"
    M["detCorr"] = f"{det['spearman(share_true, share_est)']:.2f}"
    M["detPosHigh"] = f"{100 * det['P(rT>0 | share_est>0.5)']:.0f}"; M["detPosLow"] = f"{100 * det['P(rT>0 | share_est<=0.5)']:.0f}"
    j = pd.read_csv(f"{A}/v2_replication.csv")
    from scipy.stats import spearmanr
    M["repRho"] = f"{spearmanr(j.mean_rho_pmlb, j.mean_rho_v1).correlation:.2f}"; M["repPairs"] = str(len(j))
    b = pd.read_csv(f"{A}/v2_baselines.csv").set_index("measure")
    for m, k in [("cv_err", "Cv"), ("cv2", "Cvtwo"), ("holdout20", "Hotwenty"), ("holdout10", "Hoten"), ("preq_err", "Preq"),
                 ("cv_sub30", "Cvsub"), ("lc_extrap", "Lc"), ("train_err", "Train"), ("aic_gdf", "Aicgdf"), ("llc", "Llc"),
                 ("self_influence", "Gdf"), ("preq_codelen", "Codelen")]:
        M[f"bl{k}"] = f"{b.loc[m, 'mean_rho']:.2f}"; M[f"blReg{k}"] = f"{100 * b.loc[m, 'mean_regret']:.1f}"
    M["blTasks"] = str(int(b.loc["cv_err", "n"]))
    c = pd.read_csv(f"{A}/v2_cost_pooled.csv").set_index("measure").rel_cost
    for m, k in [("cv2", "Cvtwo"), ("holdout20", "Hotwenty"), ("holdout10", "Hoten"), ("preq_err", "Preq"), ("cv_sub30", "Cvsub"),
                 ("train_err", "Train"), ("rand_label_fit", "Rand"), ("log_sharpness", "Sharp"), ("llc", "Llc"),
                 ("self_influence", "Gdf"), ("oob_err", "Oob"), ("flip_rate_s01", "Flip")]:
        M[f"cost{k}"] = f"{100 * c.get(m, np.nan):.0f}" if c.get(m, np.nan) >= 0.01 else f"{100 * c.get(m, np.nan):.1f}"
    cas = pd.read_csv(f"{A}/v2_cascades.csv")
    def cg(lab, sc, k, col):
        g = cas[(cas.label == lab) & (cas.scorer == sc) & (cas.k.astype(str) == str(k))]
        return g[col].iloc[0]
    M["casXtreeOne"] = f"{100 * cg('cross-family', 'tree|rank', 1, 'regret'):.1f}"
    M["casXtreeThree"] = f"{100 * cg('cross-family', 'tree|rank', 3, 'regret'):.1f}"
    M["casXtreeEight"] = f"{100 * cg('cross-family', 'tree|rank', 8, 'regret'):.1f}"
    M["casXcostThree"] = f"{100 * cg('cross-family', 'tree|rank', 3, 'cost_frac'):.0f}"
    M["casXcostEight"] = f"{100 * cg('cross-family', 'tree|rank', 8, 'cost_frac'):.0f}"
    M["casXall"] = f"{100 * cg('cross-family', 'tree|rank', 'all', 'regret'):.1f}"
    M["casXtrainEight"] = f"{100 * cg('cross-family', 'train_err', 8, 'regret'):.1f}"
    w = cas[cas.label != "cross-family"].groupby(["scorer", "k"]).agg(cost=("cost_frac", "mean"), reg=("regret", "mean"))
    M["casWtreeThree"] = f"{100 * w.loc[('tree|rank', '3'), 'reg']:.1f}"; M["casWcostThree"] = f"{100 * w.loc[('tree|rank', '3'), 'cost']:.0f}"
    M["casWall"] = f"{100 * w.loc[('tree|rank', 'all'), 'reg']:.1f}"; M["casWtreeOne"] = f"{100 * w.loc[('tree|rank', '1'), 'reg']:.1f}"
    M["casWtrainThree"] = f"{100 * w.loc[('train_err', '3'), 'reg']:.1f}"
    L = pd.read_csv(f"{A}/v2_lodo.csv").set_index(["label", "strategy"]); H = pd.read_csv(f"{A}/v2_lodo_hindsight.csv").set_index("label")
    M["loXbest"] = f"{H.loc['cross-family', 'rho']:.2f}"; M["loXtree"] = f"{L.loc[('cross-family', 'tree|rank'), 'rho']:.2f}"
    M["loXgbm"] = f"{L.loc[('cross-family', 'gbm|rank'), 'rho']:.2f}"; M["loXcv"] = f"{L.loc[('cross-family', 'gbm|rank'), 'rho_cv']:.2f}"
    M["loXridge"] = f"{L.loc[('cross-family', 'ridge|ztask'), 'rho']:.2f}"
    M["loXregTree"] = f"{100 * L.loc[('cross-family', 'tree|rank'), 'regret']:.1f}"; M["loXregBest"] = f"{100 * H.loc['cross-family', 'regret']:.1f}"
    T = pd.read_csv(f"{A}/v2_transfer.csv").set_index(["label", "strategy"])
    M["trXtree"] = f"{T.loc[('cross-family: synthetic->real', 'tree|rank'), 'rho']:.2f}"
    M["trXgbm"] = f"{T.loc[('cross-family: synthetic->real', 'gbm|rank'), 'rho']:.2f}"
    M["trXtrain"] = f"{T.loc[('cross-family: synthetic->real', 'tree|rank'), 'rho_train']:.2f}"
    M["trXcv"] = f"{T.loc[('cross-family: synthetic->real', 'tree|rank'), 'rho_cv']:.2f}"
    M["trLofoTree"] = f"{T.loc[('within-family: leave-one-family-out', 'tree|rank'), 'rho']:.2f}"
    M["trLofoGbm"] = f"{T.loc[('within-family: leave-one-family-out', 'gbm|rank'), 'rho']:.2f}"
    M["trLofoTrain"] = f"{T.loc[('within-family: leave-one-family-out', 'tree|rank'), 'rho_train']:.2f}"
    Sv = pd.read_csv(f"{A}/v2_shift_severity.csv").iloc[:, 1]
    M["shiftAgree"] = f"{Sv.median():.2f}"
    Sh = pd.read_csv(f"{A}/v2_shift.csv").set_index("measure")
    M["shiftCvIid"] = f"{Sh.loc['cv_err', 'rho_iid']:.2f}"; M["shiftCv"] = f"{Sh.loc['cv_err', 'rho_shift']:.2f}"
    Cc = pd.read_csv(f"{A}/v2_seed_ceiling.csv")
    M["seedAgree"] = f"{Cc.test_rank_agreement.mean():.2f}"
    St = pd.read_csv(f"{A}/v2_seed_stability.csv"); M["seedSdMax"] = f"{St.sd_across_seeds.max():.2f}"
    M["seedSdMed"] = f"{St.sd_across_seeds.median():.2f}"
    Av = pd.read_csv(f"{A}/v2_seed_average.csv").set_index(["family", "measure"])
    M["seedAvgRfCv"] = f"{Av.loc[('rf', 'cv_err'), 'rho_seed_avg']:.2f}"; M["seedOneRfCv"] = f"{Av.loc[('rf', 'cv_err'), 'rho_seed0']:.2f}"
    F = pd.read_csv(f"{A}/v2_fixedloss.csv").set_index("measure")
    M["flCvFl"] = f"{F.loc['cv_err', 'rho_fixedloss']:.2f}"; M["flCvFe"] = f"{F.loc['cv_err', 'rho_fixedepochs']:.2f}"
    M["flSpreadFl"] = f"{100 * F.train_err_spread_fixedloss.iloc[0]:.1f}"; M["flSpreadFe"] = f"{100 * F.train_err_spread_fixedepochs.iloc[0]:.1f}"
    nb = pd.read_csv("benchmark/genmeasures_bench.csv.gz", usecols=["collection"]) if os.path.exists("benchmark/genmeasures_bench.csv.gz") else None
    M["benchRows"] = f"{len(nb):,}".replace(",", "{,}") if nb is not None else "--"
    p = pd.read_csv("benchmark/genmeasures_bench.csv.gz", usecols=["collection", "dataset", "family"])
    M["pmlbModels"] = f"{(p.collection == 'pmlb').sum():,}".replace(",", "{,}")
    M["pmlbTasks"] = str(p[p.collection == "pmlb"].groupby(["dataset", "family"]).ngroups)
    M["noiseModels"] = f"{(p.collection == 'intervention_label_noise').sum():,}".replace(",", "{,}")
    M["seedModels"] = f"{p.collection.str.startswith('original_seed').sum():,}".replace(",", "{,}")
    write("v2_numbers", "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in M.items()))
    return M


if __name__ == "__main__":
    t_v2(); print(v2_numbers())


# =========================================================================== v3 tables
def t_v3():
    M = {}
    # theory
    ts = pd.read_csv(f"{A}/theory_summary.csv", index_col=0).iloc[:, 0]
    M["thCfCorr"] = f"{ts['OLS: corr(closed-form share, simulated share)']:.3f}"
    M["thSignOls"] = f"{100 * ts['OLS: sign accuracy of share>1/2 rule']:.0f}"
    M["thSignKnn"] = f"{100 * ts['kNN: sign accuracy of share>1/2 rule']:.0f}"
    M["thShareNoise"] = f"{ts['spearman(share, label noise) [synthetic]']:.2f}"
    M["thShareN"] = f"{ts['spearman(share, n) [original datasets]']:.2f}"
    dd = pd.read_csv(f"{A}/theory_debiased_detector.csv", index_col=0)
    M["detRawPrec"] = f"{100 * dd.loc['share_raw', 'P_pos_hi']:.0f}"; M["detDebPrec"] = f"{100 * dd.loc['share_deb', 'P_pos_hi']:.0f}"
    M["detRawAcc"] = f"{100 * dd.loc['share_raw', 'sign_accuracy']:.0f}"; M["detDebAcc"] = f"{100 * dd.loc['share_deb', 'sign_accuracy']:.0f}"
    M["detRawN"] = str(int(dd.loc['share_raw', 'n_hi'])); M["detDebN"] = str(int(dd.loc['share_deb', 'n_hi']))
    # simple rule
    sr = pd.read_csv(f"{A}/simple_rule.csv").pivot(index="method", columns="pool", values="rho")
    st = pd.read_csv(f"{A}/simple_rule_small_tree.csv").set_index("pool").rho
    pools = ["cross-family", "logreg", "svm", "knn", "krr", "tree", "rf", "gbm", "mlp"]
    rowsdef = [("training error", "train_err"), ("additive: rank $E$ + rank flip (LODO $\\lambda$)", "rule: E + flip(0.3), lambda LODO"),
               ("veto 10\\% least stable", "veto: E, drop 10% least stable (flip 0.3)"),
               ("lexicographic: $E$ in 2-pt bands, ties by flip", "lex: E (2-pt bands), ties by flip(0.3)"),
               ("3-feature depth-3 tree (printable)", None), ("full tree meta-model", "meta-model tree|rank"),
               ("boosted meta-model", "meta-model gbm|rank"), ("5-fold CV", "5-fold CV")]
    rows = []
    for lab, key in rowsdef:
        vals = [st.get(p, np.nan) if key is None else sr.loc[key, p] for p in pools]
        rows.append(f"{lab} & " + " & ".join(f2(v) for v in vals) + " \\\\")
    write("v3_rule", "\n".join(rows))
    M["ruleX"] = f"{st['cross-family']:.2f}"; M["ruleMlp"] = f"{st['mlp']:.2f}"
    M["ruleXadd"] = f"{sr.loc['rule: E + flip(0.3), lambda LODO', 'cross-family']:.2f}"
    # fidelity
    fs = pd.read_csv(f"{A}/fidelity_summary.csv").set_index(["setting", "method"])
    order = ["CV5", "HO20", "SH eta=3", "SH eta=2", "SH eta=2 from 1/4", "LC extrapolation", "train_err", "rule",
             "rule -> HO20 (k=3)", "rule -> HO20 (k=8)", "rule -> CV5 (k=3)", "rule -> CV5 (k=8)"]
    lab = {"CV5": "5-fold CV", "HO20": "single 20\\% hold-out", "SH eta=3": "successive halving, $\\eta=3$",
           "SH eta=2": "successive halving, $\\eta=2$", "SH eta=2 from 1/4": "successive halving from 1/4 data",
           "LC extrapolation": "learning-curve extrapolation", "train_err": "training error", "rule": "3-feature rule",
           "rule -> HO20 (k=3)": "rule $\\to$ hold-out, $k=3$", "rule -> HO20 (k=8)": "rule $\\to$ hold-out, $k=8$",
           "rule -> CV5 (k=3)": "rule $\\to$ CV, $k=3$", "rule -> CV5 (k=8)": "rule $\\to$ CV, $k=8$"}
    rows = []
    for m in order:
        c = []
        for st_ in ("within-family", "cross-family"):
            r = fs.loc[(st_, m)]
            pre = f"{100 * r.cost_rel_pretrained:.0f}" if m in ("train_err", "rule") or m.startswith("rule") else "--"
            c += [f"{r.regret:.2f}", f"{100 * r.cost_rel:.0f}", pre]
        rows.append(f"{lab[m]} & " + " & ".join(c) + " \\\\")
    write("v3_fidelity", "\n".join(rows))
    for st_, k in (("within-family", "W"), ("cross-family", "X")):
        for m, kk in (("CV5", "Cv"), ("HO20", "Ho"), ("SH eta=3", "Sh"), ("rule -> CV5 (k=8)", "RuleCv"), ("rule -> HO20 (k=8)", "RuleHo"), ("rule", "Rule"), ("train_err", "Train")):
            M[f"fid{k}Reg{kk}"] = f"{fs.loc[(st_, m), 'regret']:.1f}"; M[f"fid{k}Cost{kk}"] = f"{100 * fs.loc[(st_, m), 'cost_rel']:.0f}"
            M[f"fid{k}Pre{kk}"] = f"{100 * fs.loc[(st_, m), 'cost_rel_pretrained']:.0f}"
    # regression
    rb = pd.read_csv(f"{A}/reg_best.csv").set_index("family")
    FAMR = {"ridge": "Ridge", "knn": "$k$-NN", "krr": "Kernel ridge", "tree": "Regression tree", "rf": "Random forest",
            "gbm": "Gradient boosting", "mlp": "MLP"}
    rows = []
    for f in ["ridge", "knn", "krr", "tree", "rf", "gbm", "mlp"]:
        r = rb.loc[f]
        rows.append(f"{FAMR[f]} & {nm(r.best_measure)} & {r.best_rho:.2f} & {r.cv_rho:.2f} & {r.ho_rho:.2f} & {r.train_rho:.2f} & "
                    f"{f2(r.get('aic'))} & {f2(r.get('aic_gdf'))} & {f2(r.get('gdf'))} \\\\")
    write("v3_reg", "\n".join(rows))
    rx = pd.read_csv(f"{A}/reg_crossfamily.csv").set_index("measure").mean_rho
    M["regXcv"] = f"{rx['cv_err']:.2f}"; M["regXho"] = f"{rx['holdout20']:.2f}"; M["regXaicgdf"] = f"{rx['aic_gdf']:.2f}"
    M["regXtrain"] = f"{rx['train_err']:.2f}"; M["regXaic"] = f"{rx['aic']:.2f}"
    rbins = pd.read_csv(f"{A}/reg_decomposition_bins.csv")
    lo = rbins[rbins.gap_share.str.startswith(("(-0.001", "(0.1", "(0.25"))]; hi = rbins[~rbins.index.isin(lo.index)]
    M["regDecLow"] = f"{100 * (lo.frac_positive * lo.n).sum() / lo.n.sum():.0f}"; M["regDecHigh"] = f"{100 * (hi.frac_positive * hi.n).sum() / hi.n.sum():.0f}"
    M["regDecPairs"] = str(int(rbins.n.sum()))
    # hard shift
    hs = pd.read_csv(f"{A}/hardshift.csv").set_index("measure")
    sel = ["cv_err", "train_err", "train_nll", "neg_margin_mean", "aicc", "flip_rate_s03", "input_sens", "rand_label_fit",
           "log_spec_complexity_over_margin", "oob_err", "loo_err", "neg_logml"]
    rows = [f"{nm(m)} & {hs.loc[m, 'rho_iid']:.2f} & {hs.loc[m, 'rho_shift']:.2f} & {hs.loc[m, 'delta']:+.2f} & "
            f"{100 * hs.loc[m, 'regret_iid']:.1f} & {100 * hs.loc[m, 'regret_shift']:.1f} & {int(hs.loc[m, 'n'])} \\\\" for m in sel if m in hs.index]
    write("v3_hardshift", "\n".join(rows))
    sv = pd.read_csv(f"{A}/hardshift_severity.csv")
    M["hsAgree"] = f"{sv.agreement.median():.2f}"; M["hsCvIid"] = f"{hs.loc['cv_err', 'rho_iid']:.2f}"; M["hsCvSh"] = f"{hs.loc['cv_err', 'rho_shift']:.2f}"
    M["hsTrIid"] = f"{hs.loc['train_err', 'rho_iid']:.2f}"; M["hsTrSh"] = f"{hs.loc['train_err', 'rho_shift']:.2f}"
    M["hsCvReg"] = f"{sv.cv_pick_regret_shift.mean():.1f}"; M["hsOracleReg"] = f"{sv.oracle_iid_pick_regret_shift.mean():.1f}"
    M["hsErrIid"] = f"{100 * sv.err_iid.mean():.1f}"; M["hsErrSh"] = f"{100 * sv.err_shift.mean():.1f}"
    # large candidate sets
    if os.path.exists(f"{A}/large_robust.csv"):
        lr = pd.read_csv(f"{A}/large_robust.csv").set_index("measure"); ls = pd.read_csv(f"{A}/large_summary.csv")
        lp = pd.read_csv(f"{A}/large_precision.csv").groupby("measure")[["rho40", "rho12_mean", "rho12_sd"]].mean()
        sel = ["cv_err", "loo_err", "oob_err", "train_err", "neg_margin_mean", "aic", "aicc", "flip_rate_s03", "dof",
               "rand_label_fit", "log_spec_complexity_over_margin", "log_sharpness"]
        rows = []
        for m in sel:
            if m not in lr.index or lr.loc[m, "envs"] < 10:
                continue
            rho40 = ls[ls.measure == m].mean_rho.mean()
            sd12 = lp.loc[m, "rho12_sd"] if m in lp.index else np.nan
            rows.append(f"{nm(m)} & {rho40:.2f} & {f2(sd12)} & {lr.loc[m, 'mean_acc']:.2f} & {lr.loc[m, 'worst_decile']:.2f} & {int(lr.loc[m, 'envs'])} \\\\")
        write("v3_large", "\n".join(rows))
        j = pd.read_csv(f"{A}/large_vs_v1.csv")
        from scipy.stats import spearmanr
        M["lgAgree"] = f"{spearmanr(j.mean_rho_40, j.mean_rho_12).correlation:.2f}"; M["lgPairs"] = str(len(j))
        M["lgSdTwelve"] = f"{lp.rho12_sd.mean():.2f}"
        M["lgTasks"] = str(int(ls.n_tasks.max())) if "n_tasks" in ls else "--"
    write("v3_numbers", "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in M.items()))
    return M


if __name__ == "__main__":
    print(t_v3())


# =========================================================================== v4 tables
def t_v4():
    M = {}
    # (1) SHAP attribution of the meta-models
    imp = pd.read_csv(f"{A}/shap_importance.csv"); g = imp[imp.learner == "gbm"]
    gx = g[g.pool == "cross-family"].set_index("measure")
    grp = g.groupby(["pool", "group"]).share.sum()
    M["shXtrain"] = f"{gx.loc['train_err', 'share']:.2f}"; M["shXflip"] = f"{gx.loc['flip_rate_s03', 'share']:.2f}"
    M["shXfitgrp"] = f"{grp.loc[('cross-family', 'fit / margin')]:.2f}"
    M["shXrand"] = f"{gx.loc['rand_label_fit', 'share']:.2f}"; M["shXrandDir"] = f"{gx.loc['rand_label_fit', 'direction']:+.2f}"
    M["shKrrEv"] = f"{g[(g.pool == 'krr') & (g.measure == 'neg_logml')].share.iloc[0]:.2f}"
    M["shSvmCap"] = f"{grp.loc[('svm', 'capacity')]:.2f}"
    M["shFitMin"] = f"{min(grp.loc[(p, 'fit / margin')] for p in ['logreg', 'krr', 'svm']):.2f}"
    ab = pd.read_csv(f"{A}/shap_ablation.csv").set_index(["pool", "group"])
    M["abXfull"] = f"{ab.loc[('cross-family', 'fit / margin'), 'rho_full']:.2f}"
    M["abXnofit"] = f"{ab.loc[('cross-family', 'fit / margin'), 'rho_without']:.2f}"
    M["abXonlyfit"] = f"{ab.loc[('cross-family', 'fit / margin'), 'rho_only']:.2f}"
    M["abXothersMax"] = f"{-ab.xs('cross-family').drop('fit / margin').delta_without.min():.3f}"
    M["abKnnNofit"] = f"{ab.loc[('knn', 'fit / margin'), 'delta_without']:.2f}"
    M["abSvmNocap"] = f"{ab.loc[('svm', 'capacity'), 'delta_without']:.2f}"
    M["abKrrNoev"] = f"{ab.loc[('krr', 'evidence'), 'delta_without']:.2f}"
    pc = pd.read_csv(f"{A}/partial_given_train_summary.csv").set_index(["pool", "measure"])
    M["pcRandMarg"] = f"{pc.loc[('cross-family', 'rand_label_fit'), 'marginal']:.2f}"
    M["pcRandPart"] = f"{pc.loc[('cross-family', 'rand_label_fit'), 'partial']:.2f}"
    M["pcDofMarg"] = f"{pc.loc[('cross-family', 'dof'), 'marginal']:.2f}"; M["pcDofPart"] = f"{pc.loc[('cross-family', 'dof'), 'partial']:.2f}"
    it = pd.read_csv(f"{A}/shap_interactions.csv")
    M["itTop"] = f"{nm(it.a.iloc[0])} $\\times$ {nm(it.b.iloc[0])}"
    # reversed-use measures (used with the opposite orientation; share >= 0.04, direction <= -0.5)
    rev = g[(g.pool != "cross-family") & (g.share >= 0.04) & (g.direction <= -0.5)].sort_values("share", ascending=False)
    import glob as _g
    from scipy.stats import spearmanr as _sp
    _df = pd.concat([pd.read_csv(f) for d in ("results", "results_pmlb") for f in _g.glob(f"{d}/*.csv")], ignore_index=True)
    def own(f, m):
        v = [_sp(g[m], g.test_err, nan_policy="omit").correlation for _, g in _df[_df.family == f].groupby("dataset")
             if len(g) >= 6 and g.test_err.std() > 0 and g[m].notna().sum() >= 6 and g[m].std() > 0]
        return np.nanmean(v) if v else np.nan
    rows = [f"{FAM[r.pool]} & {nm(r.measure)} & {r.share:.2f} & {r.direction:+.2f} & {f2(own(r.pool, r.measure))} \\\\"
            for r in rev.itertuples()]
    write("v4_reversed", "\n".join(rows))
    M["revN"] = str(len(rev))
    # group ablation table
    rows = []
    groups = ["fit / margin", "information criteria", "evidence", "capacity", "input stability", "flatness / sharpness", "norms / spectra"]
    for p in ["cross-family", "logreg", "svm", "knn", "krr", "tree", "rf", "gbm", "mlp"]:
        cells = []
        for gname in groups:
            if (p, gname) in grp.index:
                d = ab.loc[(p, gname), "delta_without"]
                cells.append(f"{grp.loc[(p, gname)]:.2f} ({d:+.2f})")
            else:
                cells.append("--")
        full = ab.xs(p).rho_full.iloc[0]
        rows.append(f"{'Cross-family' if p == 'cross-family' else FAM[p]} & {full:.2f} & " + " & ".join(cells) + " \\\\")
    write("v4_shapgroups", "\n".join(rows))
    # (2) probabilistic / ranking targets
    c = pd.read_csv(f"{A}/probe_vs_regression.csv")
    tg = ["squared error (regression)", "0-1 error", "AUROC", "Brier", "log-loss"]
    FAMC = {"logreg": "LogReg / ridge", "knn": "$k$-NN", "krr": "KRR", "tree": "Tree", "rf": "RF", "gbm": "GBM", "mlp": "MLP"}
    rows = []
    for f in ["logreg", "knn", "krr", "tree", "rf", "gbm", "mlp"]:
        cells = []
        for t in tg:
            r = c[(c.family == f) & (c.target == t)]
            cells += [f2(r.cv.iloc[0]), f2(r.best_classical.iloc[0])] if len(r) else ["--", "--"]
        rows.append(f"{FAMC[f]} & " + " & ".join(cells) + " \\\\")
    mean = c[c.family != "krr"].groupby("target")[["cv", "best_classical", "gap_cv_minus_best_classical"]].mean()
    rows.append("\\midrule\nMean (excl.\\ KRR) & " + " & ".join(f"{mean.loc[t, 'cv']:.2f} & {mean.loc[t, 'best_classical']:.2f}" for t in tg) + " \\\\")
    rows.append("Gap (CV $-$ classical) & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{mean.loc[t, 'gap_cv_minus_best_classical']:.2f}}}" for t in tg) + " \\\\")
    write("v4_probe", "\n".join(rows))
    key = {"squared error (regression)": "Reg", "0-1 error": "Err", "AUROC": "Auc", "Brier": "Brier", "log-loss": "Nll"}
    for t, k in key.items():
        M[f"pbGap{k}"] = f"{mean.loc[t, 'gap_cv_minus_best_classical']:.2f}"; M[f"pbCv{k}"] = f"{mean.loc[t, 'cv']:.2f}"
        M[f"pbCl{k}"] = f"{mean.loc[t, 'best_classical']:.2f}"
    o = c.set_index(["family", "target"])
    M["pbKnnErr"] = f"{o.loc[('knn', '0-1 error'), 'best_classical']:.2f}"; M["pbKnnNll"] = f"{o.loc[('knn', 'log-loss'), 'best_classical']:.2f}"
    M["pbKnnAuc"] = f"{o.loc[('knn', 'AUROC'), 'best_classical']:.2f}"
    M["pbLrErrEv"] = f"{o.loc[('logreg', '0-1 error'), 'evidence']:.2f}"; M["pbLrNllEv"] = f"{o.loc[('logreg', 'log-loss'), 'evidence']:.2f}"
    M["pbLrRegAic"] = f"{o.loc[('logreg', 'squared error (regression)'), 'aic']:.2f}"
    M["pbLrErrAic"] = f"{o.loc[('logreg', '0-1 error'), 'aic']:.2f}"; M["pbLrBrierAic"] = f"{o.loc[('logreg', 'Brier'), 'aic']:.2f}"
    M["pbMlpErr"] = f"{o.loc[('mlp', '0-1 error'), 'best_classical']:.2f}"; M["pbMlpNll"] = f"{o.loc[('mlp', 'log-loss'), 'best_classical']:.2f}"
    M["pbGbmNll"] = f"{o.loc[('gbm', 'log-loss'), 'best_classical']:.2f}"; M["pbGbmReg"] = f"{o.loc[('gbm', 'squared error (regression)'), 'best_classical']:.2f}"
    M["pbLrNllCl"] = f"{o.loc[('logreg', 'log-loss'), 'best_classical']:.2f}"; M["pbRfNllCl"] = f"{o.loc[('rf', 'log-loss'), 'best_classical']:.2f}"
    M["pbTreeNllAic"] = f"{o.loc[('tree', 'log-loss'), 'aic']:.2f}"; M["pbTreeNllBic"] = f"{o.loc[('tree', 'log-loss'), 'bic']:.2f}"
    ps = pd.read_csv(f"{A}/probe_summary.csv").set_index(["family", "target"])
    M["pbXtrainNll"] = f"{ps.loc[('ALL', 'log-loss'), 'train_nll']:.2f}"; M["pbXtrainErr"] = f"{ps.loc[('ALL', '0-1 error'), 'train_nll']:.2f}"
    M["pbXcvErrOnNll"] = f"{ps.loc[('ALL', 'log-loss'), 'cv_err']:.2f}"; M["pbXcvNll"] = f"{ps.loc[('ALL', 'log-loss'), 'cv_matched']:.2f}"
    tests = pd.read_csv(f"{A}/probe_tests.csv")
    tr = tests[tests.measure == "train_nll"].set_index("target")
    M["pbTrainNllOnNll"] = f"{tr.loc['log-loss', 'mean_rho']:.2f}"; M["pbTrainNllOnErr"] = f"{tr.loc['0-1 error', 'mean_rho']:.2f}"
    ag = pd.read_csv(f"{A}/probe_target_agreement.csv").groupby("target").rho_with_err.median()
    M["agNll"] = f"{ag['test_nll']:.2f}"; M["agBrier"] = f"{ag['test_brier']:.2f}"; M["agAuc"] = f"{ag['test_auc_neg']:.2f}"
    dc = pd.read_csv(f"{A}/probe_decomposition_summary.csv", index_col=0)
    for t, k in (("0-1 error", "Err"), ("Brier", "Brier"), ("log-loss", "Nll")):
        M[f"dcShare{k}"] = f"{100 * dc.loc[t, 'frac_tasks_gap_dominates']:.0f}"
        M[f"dcRight{k}"] = f"{100 * dc.loc[t, 'complexity_right_all']:.0f}"
    M["dcHiNll"] = f"{100 * dc.loc['log-loss', 'complexity_right_gapdom']:.0f}"; M["dcLoNll"] = f"{100 * dc.loc['log-loss', 'complexity_right_other']:.0f}"
    M["pbTasks"] = str(int(pd.read_csv(f"{A}/probe_task_scores.csv").query("target == '0-1 error' and family != 'ALL'").task.nunique()))
    write("v4_numbers", "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in M.items()))
    return M


if __name__ == "__main__":
    print(t_v4())


# =========================================================================== v5 tables
LAB5 = {"cv_err": "5-fold CV", "cv2": "2-fold CV", "holdout20": "single 20\\% hold-out", "preq_err": "prequential error",
        "train_err": "training error", "train_nll": "training NLL", "neg_margin10": "10th-pct margin", "neg_margin_mean": "mean margin",
        "aic": "AIC", "aicc": "AICc", "bic": "BIC", "dof": "effective dof", "flip_rate_s01": "flip rate ($\\sigma{=}0.1$)",
        "flip_rate_s03": "flip rate ($\\sigma{=}0.3$)", "input_sens": "input sensitivity", "rand_label_fit": "random-label fit",
        "param_count": "parameter count", "nn1_loo": "1-NN LOO (features)", "ridge_loo": "ridge LOO, closed form (features)",
        "neg_logme": "LogME", "neg_leep": "LEEP", "neg_nce": "NCE", "neg_hscore": "H-score", "eff_rank": "effective rank of features"}


def t_v5():
    M = {}
    # model zoo
    s = pd.read_csv(f"{A}/zoo_summary.csv"); a = s[s.setting == "all extractors"].set_index("measure"); c = s[s.setting == "checkpoint selection"].set_index("measure")
    mt = pd.read_csv(f"{A}/zoo_meta.csv").groupby("features")[["rho", "regret"]].mean()
    rows = []
    for m in a.sort_values("rho", ascending=False).index:
        pv = a.loc[m, "p_vs_cv"]; ptxt = "--" if pd.isna(pv) else ("$<$0.05" if pv < 0.05 else f"{pv:.2f}")
        rows.append(f"{LAB5.get(m, m)} & {a.loc[m, 'rho']:.2f} & {a.loc[m, 'regret']:.1f} & {ptxt} & "
                    f"{'--' if pd.isna(a.loc[m, 'rel_cost_net']) else f'{100 * a.loc[m, 'rel_cost_net']:.0f}'} & "
                    f"{c.loc[m, 'rho']:.2f} & {100 * c.loc[m, 'top1']:.0f} \\\\")
    rows.append("\\midrule")
    for lab_, key in (("learned: transferability estimators", "transferability estimators only"), ("learned: this paper's measures", "this paper's measures only"),
                      ("learned: all training-only scores", "all training-only scores")):
        rows.append(f"{lab_} & {mt.loc[key, 'rho']:.2f} & {mt.loc[key, 'regret']:.1f} & -- & -- & -- & -- \\\\")
    write("v5_zoo", "\n".join(rows))
    M["zCv"] = f"{a.loc['cv_err', 'rho']:.2f}"; M["zCvReg"] = f"{a.loc['cv_err', 'regret']:.1f}"
    for m, k in (("neg_logme", "Logme"), ("neg_leep", "Leep"), ("neg_nce", "Nce"), ("neg_hscore", "Hs"), ("ridge_loo", "Rloo"),
                 ("nn1_loo", "Nnloo"), ("holdout20", "Ho"), ("train_err", "Tr"), ("train_nll", "Nll"), ("neg_margin_mean", "Mar"),
                 ("aic", "Aic"), ("rand_label_fit", "Rand"), ("eff_rank", "Erank"), ("flip_rate_s03", "Flip")):
        M[f"z{k}"] = f"{a.loc[m, 'rho']:.2f}"; M[f"z{k}Reg"] = f"{a.loc[m, 'regret']:.1f}"
        M[f"zc{k}"] = f"{100 * c.loc[m, 'top1']:.0f}"
    M["zcCv"] = f"{100 * c.loc['cv_err', 'top1']:.0f}"; M["zcCvRho"] = f"{c.loc['cv_err', 'rho']:.2f}"; M["zcNllRho"] = f"{c.loc['train_nll', 'rho']:.2f}"
    M["zRlooCost"] = f"{100 * a.loc['ridge_loo', 'rel_cost_net']:.0f}"; M["zLogmeCost"] = f"{100 * a.loc['neg_logme', 'rel_cost_net']:.0f}"
    M["zMetaAll"] = f"{mt.loc['all training-only scores', 'rho']:.2f}"; M["zMetaAllReg"] = f"{mt.loc['all training-only scores', 'regret']:.1f}"
    M["zMetaOurs"] = f"{mt.loc[chr(116) + 'his paper' + chr(39) + 's measures only', 'rho']:.2f}"
    M["zMetaOursReg"] = f"{mt.loc[chr(116) + 'his paper' + chr(39) + 's measures only', 'regret']:.1f}"
    M["zMetaTr"] = f"{mt.loc['transferability estimators only', 'rho']:.2f}"; M["zMetaTrReg"] = f"{mt.loc['transferability estimators only', 'regret']:.1f}"
    z = pd.read_csv("results_zoo/zoo.csv"); M["zExt"] = str(z.extractor.nunique()); M["zTargets"] = str(z.target.nunique())
    M["zCkTasks"] = str(int(c.loc["cv_err", "n"]))
    # validation-free detector
    d = pd.read_csv(f"{A}/detfree_summary.csv").set_index("detector")
    order = ["hold-out (raw)", "hold-out (debiased)", "hold-out (LCB, 5%)", "plug-in GDF (kappa=1)",
             "learned, logistic (no validation)", "learned, LightGBM (no validation)", "base rate (always 'training error dominates')"]
    lab = {"hold-out (raw)": "hold-out share (raw)", "hold-out (debiased)": "hold-out share (debiased)", "hold-out (LCB, 5%)": "hold-out share, 5\\% LCB",
           "plug-in GDF (kappa=1)": "plug-in GDF share (no validation)", "learned, logistic (no validation)": "learned, logistic (no validation)",
           "learned, LightGBM (no validation)": "learned, LightGBM (no validation)", "base rate (always 'training error dominates')": "never flag (base rate)"}
    rows = []
    for o in order:
        r = d.loc[o]
        rows.append(f"{lab[o]} & {r.auroc:.2f} & {r.accuracy:.2f} & {int(r.flagged)} & {f2(r.precision_regime)} & "
                    f"{f2(r.P_right_flagged)} & {f2(r.P_right_unflagged)} \\\\")
    write("v5_detector", "\n".join(rows))
    M["dfTasks"] = str(int(d.loc["hold-out (raw)", "tasks"])); M["dfBase"] = f"{100 * (1 - d.loc[order[-1], 'accuracy']):.0f}"
    for o, k in (("hold-out (raw)", "Raw"), ("hold-out (debiased)", "Deb"), ("hold-out (LCB, 5%)", "Lcb"), ("learned, logistic (no validation)", "Lr"),
                 ("plug-in GDF (kappa=1)", "Gdf")):
        M[f"df{k}Auc"] = f"{d.loc[o, 'auroc']:.2f}"; M[f"df{k}Prec"] = f"{100 * d.loc[o, 'precision_regime']:.0f}"
        M[f"df{k}Right"] = f"{100 * d.loc[o, 'P_right_flagged']:.0f}"; M[f"df{k}N"] = str(int(d.loc[o, "flagged"]))
    M["dfRightBase"] = f"{100 * d.loc[order[-1], 'P_right_unflagged']:.0f}"
    coef = pd.read_csv(f"{A}/detfree_coef.csv", index_col=0).iloc[:, 0]
    M["dfTopFeat"] = {"n1": "the nearest-neighbour boundary fraction N1", "flip_sd": "the spread of flip rates"}.get(coef.index[0], coef.index[0])
    g = pd.read_csv(f"{A}/theory_generalised_threshold.csv", index_col=0).iloc[:, 0]
    M["gtPairs"] = f"{int(g['pairs']):,}".replace(",", "{,}"); M["gtFrac"] = f"{100 * g['frac_all_pairs']:.0f}"
    M["gtAccHalf"] = f"{100 * g['acc_half_spearman']:.1f}"; M["gtAccGen"] = f"{100 * g['acc_gen_spearman']:.1f}"
    M["gtMed"] = f"{g['median_threshold']:.2f}"; M["gtLo"] = f"{g['iqr_threshold_lo']:.2f}"; M["gtHi"] = f"{g['iqr_threshold_hi']:.2f}"
    M["gtSignAgree"] = f"{100 * g['sign_agree_pearson_spearman']:.1f}"
    # statistics
    cd = pd.read_csv(f"{A}/stats_cd.csv")
    for st, k in (("within-family (with cheap resampling)", "W"), ("cross-family", "X")):
        x = cd[cd.setting == st].set_index("measure")
        M[f"cd{k}N"] = str(int(x.N.iloc[0])); M[f"cd{k}"] = f"{x.cd.iloc[0]:.2f}"
        for m, kk in (("cv_err", "Cv"), ("cv2", "Cvtwo"), ("holdout20", "Ho"), ("train_err", "Tr"), ("train_nll", "Nll"), ("preq_err", "Preq")):
            if m in x.index:
                M[f"cd{k}{kk}"] = f"{x.loc[m, 'avg_rank']:.1f}"
    bs = pd.read_csv(f"{A}/stats_bootstrap.csv")
    rows = []
    for m in ["cv_err", "cv2", "holdout20", "preq_err", "train_err", "train_nll", "neg_margin_mean", "aicc", "bic", "flip_rate_s03", "dof", "rand_label_fit"]:
        cells = []
        for st in ("within-family", "cross-family"):
            r = bs[(bs.setting == st) & (bs.measure == m)]
            if len(r):
                r = r.iloc[0]
                cells += [f"{r.rho:.2f} [{r.rho_lo:.2f}, {r.rho_hi:.2f}]", f"{r.regret:.1f} [{r.regret_lo:.1f}, {r.regret_hi:.1f}]"]
            else:
                cells += ["--", "--"]
        rows.append(f"{LAB5[m]} & " + " & ".join(cells) + " \\\\")
    write("v5_boot", "\n".join(rows))
    nc = pd.read_csv(f"{A}/stats_noise_ceiling.csv")
    M["ncMean"] = f"{nc.ceiling.mean():.2f}"; M["ncMed"] = f"{nc.ceiling.median():.2f}"
    M["ncLr"] = f"{nc[nc.family == 'logreg'].ceiling.mean():.2f}"; M["ncLow"] = f"{100 * (nc.ceiling < 0.7).mean():.0f}"
    cvw = bs[(bs.setting == "within-family") & (bs.measure == "cv_err")].rho.iloc[0]
    M["ncCvFrac"] = f"{100 * cvw / nc.ceiling.mean():.0f}"
    if os.path.exists(f"{A}/resplit_summary.csv"):
        rs = pd.read_csv(f"{A}/resplit_summary.csv", index_col=0).iloc[:, 0]
        M["rsTask"] = f"{rs['task_level_agreement']:.2f}"; M["rsFam"] = f"{rs['family_level_agreement']:.2f}"
        M["rsTaskSd"] = f"{rs['task_rho_sd_across_splits']:.2f}"; M["rsFamSd"] = f"{rs['family_rho_sd_across_splits']:.3f}"
        M["rsFamSdMax"] = f"{rs['family_rho_sd_max']:.2f}"; M["rsTestAgree"] = f"{rs['test_ranking_agreement_across_splits']:.2f}"
        M["rsPairs"] = str(int(rs["n_family_measure"]))
    # CNN tasks
    if os.path.exists(f"{A}/cnn_summary.csv"):
        cs = pd.read_csv(f"{A}/cnn_summary.csv").set_index("measure"); ci = pd.read_csv(f"{A}/cnn_interp.csv").set_index("measure")
        sel = ["cv_err", "train_err", "neg_margin_mean", "log_fro_over_margin", "log_spec_complexity_over_margin", "log_path_over_margin",
               "fisher_rao", "hess_trace", "log_pacbayes_mag_flat", "log_sharpness", "flip_rate_s03", "input_sens", "llc",
               "log_prod_spec", "dist_init", "rand_label_fit"]
        rows = [f"{nm(m)} & {cs.loc[m, 'mean_rho']:.2f} & {100 * cs.loc[m, 'mean_regret']:.1f} & {cs.loc[m, 'frac_pos']:.2f} & "
                f"{f2(ci.loc[m, 'mean_rho']) if m in ci.index else '--'} \\\\" for m in sel if m in cs.index]
        write("v5_cnn", "\n".join(rows))
        dcn = pd.read_csv(f"{A}/cnn_decomp.csv")
        M["cnnModels"] = str(int(dcn.n.sum())); M["cnnTasks"] = str(len(dcn)); M["cnnCv"] = f"{cs.loc['cv_err', 'mean_rho']:.2f}"
        M["cnnTr"] = f"{cs.loc['train_err', 'mean_rho']:.2f}"; M["cnnFroM"] = f"{cs.loc['log_fro_over_margin', 'mean_rho']:.2f}"
        M["cnnSpecM"] = f"{cs.loc['log_spec_complexity_over_margin', 'mean_rho']:.2f}"; M["cnnProdSpec"] = f"{cs.loc['log_prod_spec', 'mean_rho']:.2f}"
        M["cnnDist"] = f"{cs.loc['dist_init', 'mean_rho']:.2f}"; M["cnnSharp"] = f"{cs.loc['log_sharpness', 'mean_rho']:.2f}"
        M["cnnIntN"] = str(int(len(pd.read_csv("results_cnn/" + "fmnist1000__cnn.csv")) * 0) + int(round((dcn.frac_interp * dcn.n).sum())))
        M["cnnIntFlip"] = f"{ci.loc['flip_rate_s03', 'mean_rho']:.2f}"; M["cnnIntPb"] = f"{ci.loc['log_pacbayes_mag_flat', 'mean_rho']:.2f}"
        M["cnnIntTasks"] = str(int(ci.n_tasks.max())); M["cnnIntCv"] = f"{ci.loc['cv_err', 'mean_rho']:.2f}"; M["cnnShareMed"] = f"{dcn.share.median():.2f}"
    if os.path.exists(f"{A}/hpo_curves.csv"):
        h = pd.read_csv(f"{A}/hpo_curves.csv").set_index(["strategy", "k"])
        def H(st, k, col="regret", pct=False):
            v = h.loc[(st, k), col]; return f"{100 * v:.0f}" if pct else f"{v:.2f}"
        M["hpTasks"] = str(int(h.loc[("3-feature rule", "1"), "n"]))
        M["hpCv"] = H("5-fold CV (all)", "all"); M["hpHoAll"] = H("random search + hold-out", "all"); M["hpHoAllC"] = H("random search + hold-out", "all", "cost", True)
        M["hpHoTw"] = H("random search + hold-out", "20"); M["hpHoTwC"] = H("random search + hold-out", "20", "cost", True)
        M["hpShTwo"] = H("successive halving (eta=2)", "all"); M["hpShTwoC"] = H("successive halving (eta=2)", "all", "cost", True)
        M["hpShThree"] = H("successive halving (eta=3)", "all"); M["hpShThreeC"] = H("successive halving (eta=3)", "all", "cost", True)
        M["hpHb"] = H("Hyperband (eta=3)", "all"); M["hpHbC"] = H("Hyperband (eta=3)", "all", "cost", True)
        M["hpRule"] = H("3-feature rule", "1"); M["hpRuleC"] = H("3-feature rule", "1", "cost", True); M["hpRuleP"] = H("3-feature rule", "1", "cost_pretrained", True)
        M["hpRsl"] = H("rule shortlist + hold-out", "8"); M["hpRslC"] = H("rule shortlist + hold-out", "8", "cost", True)
        M["hpRslP"] = H("rule shortlist + hold-out", "8", "cost_pretrained", True)
        M["hpTr"] = H("training error", "1"); M["hpCvTw"] = H("random search + 5-fold CV", "20"); M["hpCvTwC"] = H("random search + 5-fold CV", "20", "cost", True)
    nb = len(pd.read_csv("benchmark/genmeasures_bench.csv.gz", usecols=["collection"]))
    nr = len(pd.read_csv("benchmark/genmeasures_bench_regression.csv.gz", usecols=["dataset"]))
    nz = len(pd.read_csv("results_zoo/zoo.csv", usecols=["target"])) + 66
    tot = nb + nr + nz + n_seed_models()
    M["totalModels"] = f"over {tot // 1000}{{,}}000"; M["benchRowsFive"] = f"{nb:,}".replace(",", "{,}")
    write("v5_numbers", "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in M.items()))
    return M



def t_v6():
    M = {}
    r = pd.read_csv(f"{A}/theory_rank_summary.csv", index_col=0)
    M["rkPairs"] = f"{int(r.loc['all', 'pairs']):,}".replace(",", "{,}"); M["rkSp"] = f"{100 * r.loc['all', 'spearman_agree']:.0f}"
    M["rkKt"] = f"{100 * r.loc['all', 'kendall_agree']:.0f}"; M["rkGN"] = str(int(r.loc["passes normality screen", "pairs"]))
    M["rkGSp"] = f"{100 * r.loc['passes normality screen', 'spearman_agree']:.0f}"; M["rkGKt"] = f"{100 * r.loc['passes normality screen', 'kendall_agree']:.0f}"
    M["rkNGSp"] = f"{100 * r.loc['fails screen', 'spearman_agree']:.0f}"
    f = pd.read_csv(f"{A}/theory_finite_sample_summary.csv", index_col=0).iloc[:, 0]
    M["fsTasks"] = str(int(f["tasks"])); M["fsFlag"] = str(int(f["flagged"])); M["fsFalse"] = str(int(f["false_flags"]))
    M["fsGd"] = str(int(f["gap_dominated"])); M["fsNval"] = str(int(f["median_n_val"])); M["fsNeed"] = f"{int(round(f['median_n_val_needed'], -2)):,}".replace(",", "{,}")
    M["fsNeedQ"] = f"{int(round(f['q25_n_val_needed'], -2)):,}".replace(",", "{,}"); M["fsCert"] = str(int(f["certifiable_at_some_n"]))
    z = pd.read_csv(f"{A}/search_zoo_cascade.csv").set_index(["scorer", "k"])
    M["zcAll"] = f"{z.loc[('CV on all', 66), 'regret']:.2f}"
    M["zcLmFive"] = f"{z.loc[('LogME', 5), 'regret']:.2f}"; M["zcLmFiveC"] = f"{100 * z.loc[('LogME', 5), 'cost']:.0f}"
    M["zcRlOne"] = f"{z.loc[('ridge LOO', 1), 'regret']:.2f}"; M["zcRlOneC"] = f"{100 * z.loc[('ridge LOO', 1), 'cost']:.1f}"
    M["zcRlThree"] = f"{z.loc[('ridge LOO', 3), 'regret']:.2f}"; M["zcRlThreeC"] = f"{100 * z.loc[('ridge LOO', 3), 'cost']:.0f}"
    M["zcLeOne"] = f"{z.loc[('learned', 1), 'regret']:.2f}"; M["zcLeOneC"] = f"{100 * z.loc[('learned', 1), 'cost']:.0f}"
    if os.path.exists(f"{A}/search_aug_sh.csv"):
        a = pd.read_csv(f"{A}/search_aug_sh.csv").set_index(["eta", "promotion"])
        for eta in (2, 3):
            for pr, k in (("hold-out error", "Ho"), ("hold-out + rung statistics (learned)", "Aug"), ("rung training statistics only", "St")):
                M[f"sh{k}{'Two' if eta == 2 else 'Three'}"] = f"{a.loc[(eta, pr), 'regret']:.2f}"
                M[f"sh{k}{'Two' if eta == 2 else 'Three'}C"] = f"{100 * a.loc[(eta, pr), 'cost']:.1f}"
            p = a.loc[(eta, "hold-out + rung statistics (learned)"), "p_vs_holdout"]
            M[f"shP{'Two' if eta == 2 else 'Three'}"] = f"{p:.3f}" if p >= 0.001 else "<0.001"
    if os.path.exists(f"{A}/prereg_results.json"):
        import json
        R = json.load(open(f"{A}/prereg_results.json"))
        def g(*k):
            v = R
            for kk in k:
                v = v[kk]
            return v
        M["exDatasets"] = str(R["n_datasets"]); M["exTasks"] = str(R["n_tasks_within"])
        M["exRule"] = f"{g('H1', 'rule'):.2f}"; M["exTrain"] = f"{g('H1', 'train_err'):.2f}"; M["exPOne"] = _p(g("H1", "p"))
        M["exMeta"] = f"{g('H2', 'meta'):.2f}"; M["exNll"] = f"{g('H2', 'train_nll'):.2f}"; M["exPTwo"] = _p(g("H2", "p"))
        M["exCvW"] = f"{g('H3', 'cv_within'):.2f}"; M["exBestW"] = f"{g('H3', 'best_within')[0]:.2f}"; M["exBestWName"] = nm(g('H3', 'best_within')[1])
        M["exCvX"] = f"{g('H3', 'cv_cross'):.2f}"; M["exBestX"] = f"{g('H3', 'best_cross')[0]:.2f}"; M["exBestXName"] = nm(g('H3', 'best_cross')[1])
        M["exPThreeW"] = _p(g("H3", "p_within")); M["exPThreeX"] = _p(g("H3", "p_cross"))
        for m, k in (("dof", "Dof"), ("rand_label_fit", "Rand"), ("param_count", "Par")):
            if m in R["H4"]:
                M[f"ex{k}"] = f"{R['H4'][m]['mean']:.2f}"; M[f"exP{k}"] = _p(R["H4"][m]["p"])
        M["exDetAuc"] = f"{g('H5', 'auroc'):.2f}"; M["exDetFlag"] = str(g("H5", "flagged")); M["exDetBase"] = f"{100 * g('H5', 'base_rate'):.0f}"
        M["exDetRightF"] = f"{100 * g('H5', 'right_flagged'):.0f}"; M["exDetRightU"] = f"{100 * g('H5', 'right_unflagged'):.0f}"
        M["exHoAuc"] = f"{g('H6', 'auroc'):.2f}"
        M["exGdRight"] = f"{100 * g('H7', 'right_gapdom'):.0f}"; M["exOtRight"] = f"{100 * g('H7', 'right_other'):.0f}"
        h8 = R["H8"]
        M["exKnnLoo"] = f"{h8['knn']['shortcut']:.2f}"; M["exKnnCv"] = f"{h8['knn']['cv']:.2f}"
        M["exRfOob"] = f"{h8['rf']['shortcut']:.2f}"; M["exRfCv"] = f"{h8['rf']['cv']:.2f}"
        sw, sx = R["summary_within"], R["summary_cross"]
        M["exHoW"] = f"{sw['holdout20']:.2f}"; M["exTrW"] = f"{sw['train_err']:.2f}"; M["exRuleW"] = f"{sw['rule']:.2f}"; M["exMetaW"] = f"{sw['meta']:.2f}"
        M["exHoX"] = f"{sx['holdout20']:.2f}"
        PT = pd.read_csv(f"{A}/prereg_tasks.csv"); PX = PT[PT.pool == "cross-family"]
        from scipy.stats import wilcoxon as _w
        M["exRegMeta"] = f"{PX.reg_meta.mean():.1f}"; M["exRegTrain"] = f"{PX.reg_train_err.mean():.1f}"
        M["exRegRule"] = f"{PX.reg_rule.mean():.1f}"; M["exRegCv"] = f"{PX.reg_cv_err.mean():.1f}"
        M["exRegP"] = _p(_w(PX.reg_meta, PX.reg_train_err, alternative="less").pvalue)
        sup = lambda ok: "yes" if ok else "\\textbf{no}"
        H4 = R["H4"]
        rows = [f"H1 & cross-family: printable rule $>$ training error & 0.68 vs 0.53 & {g('H1','rule'):.2f} vs {g('H1','train_err'):.2f} & {_p(g('H1','p'))} & {sup(g('H1','p') < 0.05)} \\\\",
                f"H2 & cross-family: meta-model $>$ training NLL & 0.77 vs 0.60 & {g('H2','meta'):.2f} vs {g('H2','train_nll'):.2f} & {_p(g('H2','p'))} & {sup(g('H2','p') < 0.05)} \\\\",
                f"H3 & CV $>$ best generic measure (within / across) & 0.81 vs 0.48 & {g('H3','cv_within'):.2f} vs {g('H3','best_within')[0]:.2f} / {g('H3','cv_cross'):.2f} vs {g('H3','best_cross')[0]:.2f} & {_p(max(g('H3','p_within'), g('H3','p_cross')))} & {sup(max(g('H3','p_within'), g('H3','p_cross')) < 0.05)} \\\\",
                f"H4 & complexity measures $<0$ within families & $-0.25$ to $-0.51$ & ${min(v['mean'] for v in H4.values()):.2f}$ to ${max(v['mean'] for v in H4.values()):.2f}$ & {_p(max(v['p'] for v in H4.values()))} & {sup(max(v['p'] for v in H4.values()) < 0.05)} \\\\",
                f"H5 & validation-free detector: AUROC $>0.5$; right $\\mid$ flagged $>$ not & 0.78; 43\\% vs 20\\% & {g('H5','auroc'):.2f}; {100*g('H5','right_flagged'):.0f}\\% vs {100*g('H5','right_unflagged'):.0f}\\% & -- & {sup(g('H5','auroc') > 0.5 and g('H5','right_flagged') > g('H5','right_unflagged'))} \\\\",
                f"H6 & hold-out detector AUROC $>0.8$ & 0.92 & {g('H6','auroc'):.2f} & -- & {sup(g('H6','auroc') > 0.8)} \\\\",
                f"H7 & complexity right more often when gap dominates & 71\\% vs 10\\% & {100*g('H7','right_gapdom'):.0f}\\% vs {100*g('H7','right_other'):.0f}\\% & -- & {sup(g('H7','right_gapdom') > g('H7','right_other'))} \\\\",
                f"H8 & $k$-NN LOO, RF OOB within 0.1 of CV & within 0.05 & {h8['knn']['shortcut']:.2f} vs {h8['knn']['cv']:.2f}; {h8['rf']['shortcut']:.2f} vs {h8['rf']['cv']:.2f} & -- & {sup(h8['knn']['diff'] < 0.1 and h8['rf']['diff'] < 0.1)} \\\\"]
        write("v6_prereg", "\n".join(rows))
    if os.path.exists(f"{A}/cnn_fixedloss.csv"):
        c = pd.read_csv(f"{A}/cnn_fixedloss.csv", index_col=0); sp = pd.read_csv(f"{A}/cnn_fixedloss_spread.csv", index_col=0).iloc[:, 0]
        sel = ["cv_err", "train_err", "train_nll", "neg_margin_mean", "flip_rate_s03", "log_pacbayes_mag_flat", "log_sharpness", "hess_trace",
               "log_prod_spec", "log_path_norm", "dist_init", "log_prod_spec_over_margin", "log_spec_complexity_over_margin", "aic", "llc"]
        write("v6_cnnfl", "\n".join(f"{nm(m)} & {c.loc[m, 'fixed epochs']:.2f} & {c.loc[m, 'fixed loss']:.2f} \\\\" for m in sel if m in c.index))
        for m, k in (("cv_err", "Cv"), ("train_err", "Tr"), ("flip_rate_s03", "Flip"), ("log_pacbayes_mag_flat", "Pb"), ("log_prod_spec", "Ps"),
                     ("log_path_norm", "Path"), ("log_sharpness", "Sharp"), ("dist_init", "Dist")):
            M[f"cfl{k}E"] = f"{c.loc[m, 'fixed epochs']:.2f}"; M[f"cfl{k}L"] = f"{c.loc[m, 'fixed loss']:.2f}"
        M["cflSpE"] = f"{100 * sp['fixed epochs train-err spread']:.1f}"; M["cflSpL"] = f"{100 * sp['fixed loss train-err spread']:.1f}"
    write("v6_numbers", "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in M.items()))
    return M


def _p(p):
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


if __name__ == "__main__":
    print(t_v5()); print(t_v6())


def t_v7():
    M = {}
    s = pd.read_csv(f"{A}/v7_single.csv"); c = pd.read_csv(f"{A}/v7_combos.csv"); r = pd.read_csv(f"{A}/v7_regime.csv")
    cost = pd.read_csv(f"{A}/v7_costs.csv", index_col=0).iloc[:, 0]
    costmap = {"glmc_dperp_ref": "G-LMC", "proto_frac": "prototype size", "recon_auc": "reconstruction", "flipchg_auc": "label-flip change set",
               "remchg_auc": "removal change set", "mem_mean": "memorisation / value", "value_negfrac": "memorisation / value",
               "excess_recon_auc": "reconstruction", "excess_mem_mean": "memorisation / value", "sub_out_err": "memorisation / value"}
    lab = {"recon_auc": "reconstruction disagreement", "mem_mean": "mean memorisation", "proto_frac": "prototype (compression) size",
           "glmc_dperp_ref": "G-LMC nuisance score $D_{\\perp,1}$ (networks)", "flipchg_auc": "label-flip change", "remchg_auc": "boundary-removal change",
           "value_negfrac": "fraction of harmful points (data value)", "excess_recon_auc": "excess reconstruction (given fit)",
           "excess_mem_mean": "excess memorisation (given fit)", "train_err": "training error (reference)", "sub_out_err": "half-subset out-of-sample error",
           "cv_err": "5-fold CV (reference)"}
    def g(st, coll, m):
        x = s[(s.setting == st) & (s.coll == coll) & (s.measure == m)]
        return x.mean_rho.iloc[0] if len(x) else np.nan
    def cb(st, coll, m, col):
        x = c[(c.setting == st) & (c.coll == coll) & (c.measure == m)]
        return x[col].iloc[0] if len(x) else np.nan
    rows = []
    for m in ["train_err", "cv_err", "recon_auc", "excess_recon_auc", "mem_mean", "excess_mem_mean", "sub_out_err", "proto_frac", "glmc_dperp_ref",
              "flipchg_auc", "remchg_auc", "value_negfrac"]:
        rr = r[r.measure == m].set_index("gap_dominates")
        right = f"{100 * rr.loc[False, 'right']:.0f} / {100 * rr.loc[True, 'right']:.0f}" if len(rr) == 2 else "--"
        cst = cost.get(costmap.get(m, ""), np.nan)
        gain = "--" if m in ("train_err", "cv_err") else f"{f2(cb('cross', 'internal', m, 'gain'))} / {f2(cb('cross', 'external', m, 'gain'))}".replace("-0.00", "0.00")
        part = "--" if m in ("train_err", "cv_err") else f2(cb("within", "internal", m, "partial_given_train"))
        cs_ = "--" if pd.isna(cst) else ("$<$1" if cst < 0.01 else f"{100 * cst:.0f}")
        rows.append(f"{lab[m]} & {cs_} & {f2(g('within-pooled', 'internal', m))} / {f2(g('within-pooled', 'external', m))} & "
                    f"{f2(g('cross', 'internal', m))} / {f2(g('cross', 'external', m))} & {right} & {gain} & {part} \\\\")
    write("v7_main", "\n".join(rows))
    # macros
    for m, k in (("recon_auc", "Rec"), ("mem_mean", "Mem"), ("proto_frac", "Pro"), ("glmc_dperp_ref", "Gl"), ("flipchg_auc", "Fc"), ("remchg_auc", "Rc"),
                 ("train_err", "Tr"), ("sub_out_err", "Sub"), ("excess_recon_auc", "XRec"), ("value_negfrac", "Val"), ("glmc_gated", "Glg"),
                 ("excess_mem_mean", "XMem")):
        M[f"n{k}WI"] = f2(g("within-pooled", "internal", m)); M[f"n{k}WE"] = f2(g("within-pooled", "external", m))
        M[f"n{k}XI"] = f2(g("cross", "internal", m)); M[f"n{k}XE"] = f2(g("cross", "external", m))
    for m, k in (("mem_mean", "Mem"), ("recon_auc", "Rec")):
        for st, kk in (("cross", "X"), ("within", "W")):
            for coll, kc in (("internal", "I"), ("external", "E")):
                M[f"cb{k}{kk}{kc}"] = f2(cb(st, coll, m, "rho_combo")); M[f"cb{k}{kk}{kc}Tr"] = f2(cb(st, coll, m, "rho_train"))
                pv = cb(st, coll, m, "p"); M[f"cb{k}{kk}{kc}P"] = "$p<0.001$" if pv < 0.001 else f"$p={pv:.3f}$"; M[f"cb{k}{kk}{kc}Reg"] = f"{cb(st, coll, m, 'regret_combo'):.1f}"
                M[f"cb{k}{kk}{kc}RegTr"] = f"{cb(st, coll, m, 'regret_train'):.1f}"
        M[f"pt{k}"] = f2(cb("within", "internal", m, "partial_given_train")); M[f"pt{k}X"] = f2(cb("cross", "internal", m, "partial_given_train"))
    for m, k in (("recon_auc", "Rec"), ("mem_mean", "Mem"), ("proto_frac", "Pro"), ("glmc_dperp_ref", "Gl")):
        rr = r[r.measure == m].set_index("gap_dominates")
        M[f"rg{k}Lo"] = f"{100 * rr.loc[False, 'right']:.0f}"; M[f"rg{k}Hi"] = f"{100 * rr.loc[True, 'right']:.0f}"
    for k, v in (("Rec", "reconstruction"), ("Mem", "memorisation / value"), ("Pro", "prototype size"), ("Gl", "G-LMC"), ("Fc", "label-flip change set")):
        M[f"cost{k}V"] = f"{100 * cost[v]:.0f}" if cost[v] >= 0.01 else f"{100 * cost[v]:.1f}"
    me = pd.read_csv(f"{A}/v7_meta.csv").set_index(["setting", "features", "coll"])
    for st, kk in (("cross", "X"), ("within", "W")):
        for coll, kc in (("internal", "I"), ("external", "E")):
            for f, kf in (("generic", "G"), ("generic + new", "GN"), ("generic + reconstruction/change/G-LMC/prototypes", "GR"),
                          ("generic + memorisation/value", "GM"), ("generic + 2-fold CV", "GC"), ("generic + new + 2-fold CV", "GNC")):
                M[f"mt{kk}{kc}{kf}"] = f2(me.loc[(st, f, coll), "rho"]); M[f"mt{kk}{kc}{kf}Reg"] = f"{me.loc[(st, f, coll), 'regret']:.1f}"
    ga = pd.read_csv(f"{A}/v7_glmc_arch.csv").set_index(["lossless_only", "measure"])
    M["gaPairs"] = str(int(ga.loc[(True, "glmc_dperp_ref"), "pairs"])); M["gaTasks"] = str(int(ga.loc[(True, "glmc_dperp_ref"), "tasks"]))
    for m, k in (("glmc_dperp_ref", "Gl"), ("train_nll", "Nll"), ("flip_rate_s03", "Flip"), ("cv_err", "Cv"), ("train_err", "Tr")):
        M[f"ga{k}"] = f"{100 * ga.loc[(True, m), 'acc']:.0f}"
    z = pd.read_csv(f"{A}/v7_zoo.csv").set_index(["setting", "measure"])
    M["zProto"] = f2(z.loc[("all extractors", "proto_frac"), "rho"]); M["zProtoReg"] = f"{z.loc[('all extractors', 'proto_frac'), 'regret']:.2f}"
    M["zGl"] = f2(z.loc[("all extractors", "glmc_dperp_ref"), "rho"]); M["zGlArch"] = f2(z.loc[("same architecture", "glmc_dperp_ref"), "rho"])
    M["zCvRegV"] = f"{z.loc[('all extractors', 'cv_err'), 'regret']:.2f}"
    gt = c[(c.measure == "glmc_gated") & (c.setting == "within")].set_index("coll")
    M["glgTrI"] = f2(gt.loc["internal", "rho_train"]); M["glgTrE"] = f2(gt.loc["external", "rho_train"])
    import glob as _g
    nv = sum(len(pd.read_csv(f, usecols=["config_id"])) for d in ("results_v7", "results_v7_cnn") for f in _g.glob(f"{d}/*.csv"))
    M["totalNewModels"] = f"{nv:,}".replace(",", "{,}")
    write("v7_numbers", "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in M.items()))
    return M


if __name__ == "__main__":
    print(t_v7())


def t_v8():
    M = {}
    s = pd.read_csv(f"{A}/v8_norefit_summary.csv").set_index(["setting", "coll"])
    bn = pd.read_csv(f"{A}/v8_norefit_by_n.csv").set_index(["setting", "n_bin"])
    w = pd.read_csv(f"{A}/v8_norefit_wins.csv").set_index(["setting", "coll", "measure", "versus"])
    lab = [("cv_refit", "5-fold CV, refit on all $n$", "CvR"), ("cv_norefit_ens", "5-fold CV, deploy fold ensemble", "CvE"),
           ("cv_norefit_fold", "5-fold CV, deploy one fold model", "CvF"), ("ho_refit", "20\\% hold-out, refit on all $n$", "HoR"),
           ("ho_norefit", "20\\% hold-out, deploy the 80\\% model", "HoN"), ("shortcut", "exact shortcut (LOO / OOB / evidence)", "Sc"),
           ("meta", "learned meta-model (LODO / frozen)", "Me"), ("train_nll", "training NLL", "Nll"), ("train_err", "training error", "Tr")]
    def r(v):
        return "--" if pd.isna(v) else f"{v:.2f}"
    rows = []
    for k, l, kk in lab:
        rows.append(f"{l} & {r(s.loc[('within','internal'),k])} & {r(s.loc[('within','external'),k])} & {r(s.loc[('cross','internal'),k])} & "
                    f"{r(s.loc[('cross','external'),k])} & {r(bn.loc[('within','n<=400'),k])} & {r(bn.loc[('within','n>=1000'),k])} \\\\")
        for st, a in (("within", "W"), ("cross", "X")):
            for coll, c in (("internal", "I"), ("external", "E")):
                M[f"nr{kk}{a}{c}"] = r(s.loc[(st, coll), k])
        M[f"nr{kk}Small"] = r(bn.loc[("within", "n<=400"), k]); M[f"nr{kk}Large"] = r(bn.loc[("within", "n>=1000"), k])
    write("v8_norefit", "\n".join(rows))
    for m, km in (("meta", "Me"), ("shortcut", "Sc"), ("train_err", "Tr")):
        for v, kv in (("ho_norefit", "HoN"), ("cv_norefit_fold", "CvF"), ("ho_refit", "HoR"), ("cv_refit", "CvR")):
            for coll, c in (("internal", "I"), ("external", "E")):
                key = ("within", coll, m, v)
                if key in w.index:
                    x = w.loc[key]; M[f"w{km}{kv}{c}"] = f"{100 * x.win:.0f}"; M[f"w{km}{kv}{c}Adv"] = f"{x.mean_adv:+.2f}"; M[f"w{km}{kv}{c}P"] = "$p<0.001$" if x.p < 0.001 else f"$p={x.p:.3f}$"
    t = pd.read_csv(f"{A}/v8_tuning_vs_fit.csv").set_index(["grid", "coll"])
    tu = pd.read_csv(f"{A}/v8_tuning_summary.csv").set_index(["grid", "coll"])
    grids = [("information criterion (penalty c)", "IC: train NLL $+\\,c\\cdot\\mathrm{dof}/n$, $c$", "Ic"),
             ("AIC with GDF (penalty c)", "IC with GDF as dof, $c$", "Icg"),
             ("margin (percentile q)", "margin percentile $q$ (or mean)", "Mg"),
             ("flip rate (noise sigma)", "flip rate, noise $\\sigma$", "Fl"),
             ("input sensitivity (step eps)", "input sensitivity, step $\\epsilon$", "In"),
             ("GDF / self-influence (perturbed fraction)", "GDF, perturbed fraction", "Gd"),
             ("random-label fit (randomised fraction)", "random-label fit, randomised fraction", "Rl"),
             ("G-LMC (ridge lambda, scaling)", "G-LMC, ridge $\\lambda$ and scaling", "Gl")]
    rows = []
    for g, l, kk in grids:
        a, b = t.loc[(g, "internal")], t.loc[(g, "external")]
        rows.append(f"{l} & {r(a.default)} $\\to$ {r(a.tuned)} & {r(b.default)} $\\to$ {r(b.tuned)} & {r(tu.loc[(g,'internal'),'task_oracle'])} / {r(tu.loc[(g,'external'),'task_oracle'])} & "
                    f"{r(a.train_err)} / {r(b.train_err)} & {r(a.train_nll)} / {r(b.train_nll)} \\\\")
        for x, c in ((a, "I"), (b, "E")):
            M[f"tu{kk}Def{c}"] = r(x.default); M[f"tu{kk}Tun{c}"] = r(x.tuned); M[f"tu{kk}Tr{c}"] = r(x.train_err)
            M[f"tu{kk}Nll{c}"] = r(x.train_nll); M[f"tu{kk}Cv{c}"] = r(x.cv); M[f"tu{kk}PTr{c}"] = "$p<0.001$" if x.p_tuned_vs_train_err < 0.001 else f"$p={x.p_tuned_vs_train_err:.3f}$"
        M[f"tu{kk}OrI"] = r(tu.loc[(g, "internal"), "task_oracle"])
    write("v8_tuning", "\n".join(rows))
    pf = pd.read_csv(f"{A}/v8_tuning.csv").set_index(["grid", "family", "coll"])
    for g, fam, k in (("AIC with GDF (penalty c)", "rf", "IcgRf"), ("AIC with GDF (penalty c)", "gbm", "IcgGbm"), ("AIC with GDF (penalty c)", "mlp", "IcgMlp"),
                      ("margin (percentile q)", "tree", "MgTree"), ("margin (percentile q)", "logreg", "MgLr"), ("random-label fit (randomised fraction)", "logreg", "RlLr")):
        x = pf.loc[(g, fam, "internal")]; M[f"pf{k}Def"] = r(x.default); M[f"pf{k}Tun"] = r(x.tuned)
    write("v8_numbers", "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in M.items()))
    return M


if __name__ == "__main__":
    print(t_v8())


def t_v9():
    M = {}
    s = pd.read_csv(f"{A}/v9_regret_summary.csv", header=[0, 1], index_col=0)
    W = pd.read_csv(f"{A}/v9_tests.csv").set_index(["setting", "coll", "method", "versus"])
    gr = pd.read_csv(f"{A}/v9_gate_by_regime.csv").set_index(["coll", "gap"])
    def v(m, st="within", c="internal"):
        x = s.loc[m, (st, c)] if m in s.index else np.nan
        return "--" if pd.isna(x) else f"{x:.2f}"
    rows = [("\\multicolumn{5}{@{}l}{\\emph{Training-data-only (each candidate trained once on all $n$; same in both regimes)}} \\\\", None, None),
            ("training error", "train_err", "train_err"), ("meta-model, regression on ranks (per family)", "ltr_reg", "ltr_reg"),
            ("meta-model, LambdaRank (rank bins)", "ltr_lambdarank", "ltr_lambdarank"), ("meta-model, LambdaRank (regret-graded)", "ltr_lr_regret", "ltr_lr_regret"),
            ("meta-model, XE-NDCG", "ltr_xendcg", "ltr_xendcg"), ("pooled meta-model (all tasks)", "E_all", "E_all"),
            ("fit expert only", "E_fit", "E_fit"), ("gated experts, validation-free gate", "gate_free", "gate_free"),
            ("gated experts, oracle gate", "gate_oracle", "gate_oracle"),
            ("\\midrule\\multicolumn{5}{@{}l}{\\emph{Using a 20\\% hold-out (refit: deploy the refit full-data model; no refit: deploy the 80\\% model)}} \\\\", None, None),
            ("hold-out alone", "ho_refit", "ho_norefit"), ("$+$ empirical-Bayes shrinkage (training error, meta)", "eb_both_refit", "eb_both_norefit"),
            ("$+$ rank blend with meta-model ($\\lambda$ LODO)", "rb_meta_ho_refit", "rb_meta_ho_norefit"),
            ("$+$ rank blend with training error ($\\lambda$ LODO)", "rb_tr_ho_refit", "rb_tr_ho_norefit"),
            ("gated experts, hold-out gate", "gate_ho", "gate_ho_h"),
            ("\\midrule\\multicolumn{5}{@{}l}{\\emph{Using 5-fold CV (refit: deploy the refit model; no refit: deploy the fold ensemble)}} \\\\", None, None),
            ("CV alone", "cv_refit", "cv_ens"), ("$+$ rank blend with meta-model ($\\lambda$ LODO)", "rb_meta_cv_refit", "rb_meta_cv_ens")]
    out = []
    for lab, a, b in rows:
        if a is None:
            out.append(lab); continue
        out.append(f"{lab} & {v(a)} & {v(a, c='external')} & {v(b)} & {v(b, c='external')} \\\\")
    write("v9_main", "\n".join(out))
    out = []
    for lab, m in (("pooled meta-model", "E_all"), ("fit expert (trained on fit-dominated tasks)", "E_fit"), ("gap expert (trained on gap-dominated tasks)", "E_gap"),
                   ("gated, validation-free gate", "gate_free"), ("gated, hold-out gate", "gate_ho"), ("gated, oracle gate", "gate_oracle"),
                   ("training error", "train_err"), ("hold-out (refit)", "ho_refit")):
        out.append(lab + " & " + " & ".join(f"{gr.loc[(c, g), m]:.2f}" for c in ("internal", "external") for g in (False, True)) + " \\\\")
    out.append("tasks & " + " & ".join(str(int(gr.loc[(c, g), 'tasks'])) for c in ("internal", "external") for g in (False, True)) + " \\\\")
    write("v9_gate", "\n".join(out))
    for (st, c, a, b), k in ((("within", "internal", "gate_ho", "E_all"), "GhoI"), (("within", "external", "gate_ho", "E_all"), "GhoE"),
                             (("within", "internal", "gate_oracle", "E_all"), "GorI"), (("within", "external", "gate_oracle", "E_all"), "GorE"),
                             (("within", "external", "gate_free", "E_all"), "GfrE"), (("within", "internal", "gate_free", "E_all"), "GfrI"),
                             (("within", "internal", "gate_ho", "E_fit"), "GhoFitI"), (("within", "external", "gate_ho_h", "E_all_h"), "GhohE"),
                             (("within", "internal", "ltr_lambdarank", "ltr_reg"), "LtrI"), (("within", "internal", "ltr_lr_regret", "ltr_reg"), "LtrRI"),
                             (("within", "internal", "rb_meta_ho_refit", "ho_refit"), "RbRI"), (("within", "internal", "rb_meta_ho_norefit", "ho_norefit"), "RbNI"),
                             (("within", "external", "rb_meta_ho_norefit", "ho_norefit"), "RbNE"), (("within", "n<=400", "rb_meta_ho_norefit", "ho_norefit"), "RbNSmall"),
                             (("within", "internal", "eb_both_refit", "ho_refit"), "EbRI"), (("within", "internal", "eb_both_norefit", "ho_norefit"), "EbNI")):
        x = W.loc[(st, c, a, b)]
        M[f"vn{k}Adv"] = f"{x.mean_adv:+.2f}"; M[f"vn{k}P"] = "$p<0.001$" if x.p < 0.001 else f"$p={x.p:.3f}$"; M[f"vn{k}Win"] = f"{100 * x.win:.0f}"
    for c, kc in (("internal", "I"), ("external", "E")):
        for g, kg in ((True, "Gap"), (False, "Fit")):
            for m, km in (("E_all", "All"), ("E_fit", "Ef"), ("E_gap", "Eg"), ("train_err", "Tr"), ("gate_oracle", "Or"), ("ho_refit", "Ho")):
                M[f"vg{km}{kg}{c[0].upper()}"] = f"{gr.loc[(c, g), m]:.2f}"
        M[f"vgTasks{kc}"] = str(int(gr.loc[(c, True), "tasks"]))
    import pandas as _pd
    t = _pd.read_csv(f"{A}/v9_tasks.csv"); w = t[(t.setting == "within") & t.E_all.notna()]
    for c, kc in (("internal", "I"), ("external", "E")):
        x = w[w.coll == c]; g = x.share > 0.5
        M[f"vAccFree{kc}"] = f"{100 * ((x.p_free > 0.5) == g).mean():.0f}"; M[f"vAccHo{kc}"] = f"{100 * ((x.ho_deb > 0.5) == g).mean():.0f}"
    r = pd.read_csv(f"{A}/v9_rho_summary.csv", header=[0, 1], index_col=0)
    for m, k in (("top1_reg", "TopReg"), ("top1_lambdarank", "TopLr")):
        M[f"v{k}I"] = f"{100 * r.loc[m, ('within', 'internal')]:.0f}"; M[f"v{k}E"] = f"{100 * r.loc[m, ('within', 'external')]:.0f}"
    write("v9_numbers", "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in M.items()))
    return M


if __name__ == "__main__":
    print(t_v9())



def _holm(p):
    import numpy as _np
    p = _np.asarray(p, float); o = _np.argsort(_np.where(_np.isnan(p), 2, p)); m = _np.isfinite(p).sum()
    adj = _np.full(len(p), _np.nan); run = 0.0
    for r, i in enumerate(o):
        if not _np.isfinite(p[i]):
            continue
        run = max(run, min(1.0, (m - r) * p[i])); adj[i] = run
    return adj


def t_vscv():
    """When does a training-data measure rival 5-fold CV within a family? (PMLB + external, 65 datasets)"""
    M = {}
    O = pd.read_csv(f"{A}/v9_vs_cv_family.csv"); R = pd.read_csv(f"{A}/v9_vs_cv_tasks.csv")
    # Holm adjustment over all measures compared with CV within each family (the best measure is chosen in hindsight)
    O["p_rho"] = O.groupby("fam").p_rho.transform(lambda x: pd.Series(_holm(x.values), index=x.index))
    O["p_reg"] = O.groupby("fam").p_reg.transform(lambda x: pd.Series(_holm(x.values), index=x.index))
    SC = {"loo_err": "LOO", "oob_err": "OOB", "gcv": "GCV", "loo_sq": "LOO (sq.)", "cp": "$C_p$", "neg_logml": "evidence"}
    RES = {"holdout10", "holdout20", "cv2", "cv_sub30", "preq_err", "lc_extrap", "preq_codelen", "shortcut", "meta_lodo"}
    DUP = ("flip_s", "insens_e", "negmargin_q", "selfinf_p", "randfit_p", "glmc_l")
    NAME = {"train_err": "training error", "train_nll": "training NLL", "neg_margin_mean": "mean margin", "neg_margin10": "margin (10\\%)",
            "flip_rate_s01": "flip rate", "flip_rate_s03": "flip rate", "sv_frac": "SV fraction", "aic": "AIC", "aicc": "AICc", "bic": "BIC",
            "tic": "TIC", "neg_laplace_logml": "Laplace evidence", "log_path_over_margin": "path norm/margin", "radius_margin": "radius/margin", "dof": "effective dof", "aic_gdf": "AIC (GDF)"}
    FN = {"logreg": "Logistic regression", "svm": "RBF SVM", "knn": "$k$-NN", "krr": "Kernel ridge", "tree": "Decision tree",
          "rf": "Random forest", "gbm": "Gradient boosting", "mlp": "MLP"}
    def cell(x):
        star = "$^{\\uparrow}$" if (x.d_rho > 0 and x.p_rho < 0.05) else ("$^{\\downarrow}$" if x.p_rho < 0.05 else "")
        rstar = "$^{\\uparrow}$" if (x.reg < x.reg_cv and x.p_reg < 0.05) else ("$^{\\downarrow}$" if x.p_reg < 0.05 else "")
        return f"{x.rho:.2f}{star} & {x.reg:.2f}{rstar}"
    rows = []
    for fam in ["logreg", "svm", "knn", "krr", "tree", "rf", "gbm", "mlp"]:
        g = O[O.fam == fam]
        cv = g.iloc[0]
        sc = g[g.m.isin(SC)].sort_values("rho", ascending=False)
        nr = g[~g.m.isin(set(SC) | RES) & ~g.m.str.startswith(DUP)].sort_values("rho", ascending=False)
        me = g[g.m == "meta_lodo"]
        s = f"{FN[fam]} & {cv.rho_cv:.2f} & {cv.reg_cv:.2f} & "
        s += (f"{SC[sc.iloc[0].m]} & {cell(sc.iloc[0])}" if len(sc) else "-- & -- & --") + " & "
        b = nr.iloc[0]; s += f"{NAME.get(b.m, b.m.replace('_', ' '))} & {cell(b)} & {100 * b.win_rho:.0f}" + " & "
        s += cell(me.iloc[0]) if len(me) else "-- & --"
        rows.append(s + " \\\\")
    write("vscv", "\n".join(rows))
    def get(f, m):
        return O[(O.fam == f) & (O.m == m)].iloc[0]
    x = get("rf", "train_err"); M.update(vcRfTrRho=f"{x.rho:.2f}", vcRfCvRho=f"{x.rho_cv:.2f}", vcRfTrWin=f"{100 * x.win_rho:.0f}", vcRfTrP=_p(x.p_rho),
                                         vcRfTrReg=f"{x.reg:.2f}", vcRfCvReg=f"{x.reg_cv:.2f}", vcRfTrRegP=_p(x.p_reg))
    x = get("rf", "oob_err"); M.update(vcRfOobRho=f"{x.rho:.2f}", vcRfOobReg=f"{x.reg:.2f}")
    x = get("knn", "loo_err"); M.update(vcKnnLooRho=f"{x.rho:.2f}", vcKnnCvRho=f"{x.rho_cv:.2f}", vcKnnLooReg=f"{x.reg:.2f}", vcKnnCvReg=f"{x.reg_cv:.2f}")
    t = R.copy(); t["small"] = t.n <= 400
    for fam, k in (("rf", "Rf"), ("logreg", "Lr")):
        y = t[(t.m == "meta_lodo") & (t.fam == fam) & t.small]; M[f"vcMeta{k}Small"] = f"{(y.rho - y.rho_cv).mean():+.2f}"
    y = t[(t.m == "loo_err") & (t.fam == "krr") & t.small]; M["vcKrrLooSmallReg"] = f"{(y.reg - y.reg_cv).mean():+.1f}"
    # task-level: share of tasks in which the best non-resampling measure of the family (chosen in hindsight) beats CV in rho
    nr = t[~t.m.isin(set(SC) | RES) & ~t.m.str.startswith(DUP)]
    best = O[~O.m.isin(set(SC) | RES) & ~O.m.str.startswith(DUP)].sort_values("rho", ascending=False).groupby("fam").head(1)
    sh = [nr[(nr.fam == r.fam) & (nr.m == r.m)].pipe(lambda z: (z.rho > z.rho_cv).mean()) for r in best.itertuples()]
    M["vcWinLo"] = f"{100 * min(sh):.0f}"; M["vcWinHi"] = f"{100 * max(sh):.0f}"
    any_ = nr.groupby(["ds", "fam"]).apply(lambda z: (z.rho > z.rho_cv).any()).mean(); M["vcAnyBeats"] = f"{100 * any_:.0f}"
    M["vcDatasets"] = str(R.ds.nunique())
    write("vscv_numbers", "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in M.items()))
    return M


if __name__ == "__main__":
    print(t_vscv())




def t_seeds():
    """Five training seeds (rf, gbm, mlp; original, PMLB, external; v7, v8 runs)."""
    M = {}
    C = pd.read_csv(f"{A}/seeds_claims.csv"); C["seed"] = C.seed.astype(str)
    H = pd.read_csv(f"{A}/seeds_summary.csv", index_col=[0, 1, 2, 3])
    NC = pd.read_csv(f"{A}/seeds_noise.csv")
    T = pd.read_csv(f"{A}/seeds_tasks.csv")
    seeds = sorted([s for s in C.seed.unique() if s != "mean"], key=int); M["sdN"] = str(len(seeds))
    order = ["CV ranks better than training error", "CV ranks better than the within-family meta-model", "the meta-model ranks better than training error",
             "a 20% hold-out ranks better than training error", "RF: OOB ties CV", "RF: training error ranks better than CV (Table 17)",
             "RF: CV has lower regret than training error", "random-label fit ranks backwards", "effective dof ranks backwards",
             "reconstruction disagreement ranks in the right direction", "memorisation ranks backwards on its own",
             "training error + memorisation beats training error", "training error + reconstruction beats training error",
             "no refit: the 80% hold-out model is worse than refitting", "no refit: fold ensemble at least as good as refit CV",
             "across families CV ranks better than the meta-model", "across families the meta-model ranks better than training error",
             "across families the meta-model has lower regret than training error", "across families training error + memorisation beats training error"]
    lab = {"RF: training error ranks better than CV (Table 17)": "RF: training error ranks better than CV",
           "no refit: fold ensemble at least as good as refit CV": "no refit: fold ensemble $\\le$ refit CV (regret)",
           "no refit: the 80\\% hold-out model is worse than refitting": "no refit: 80\\% hold-out model worse than refit"}
    rows = []
    for cl in order:
        x = C[C.claim == cl]
        if x.empty:
            continue
        cells = []
        for coll in ("internal", "external"):
            y = x[x.coll == coll]
            if y.empty:
                cells += ["--", "--", "--"]; continue
            s0 = y[y.seed == "0"]; mm = y[y.seed == "mean"]; per = y[y.seed != "mean"]
            k = int(per.holds.sum()); n = len(per)
            a = mm.mean_a.iloc[0] if len(mm) else np.nan; b = mm.mean_b.iloc[0] if len(mm) else np.nan
            vals = f"{a:.2f}" + ("" if (pd.isna(b) or y.b.iloc[0] == "0") else f" / {b:.2f}")
            cells += ["\\checkmark" if (len(s0) and s0.holds.iloc[0]) else "$\\times$", f"{k}/{n}", vals]
        name = lab.get(cl, cl).replace("%", "\\%")
        rows.append(f"{name} & " + " & ".join(cells) + " \\\\")
    write("seeds_claims", "\n".join(rows))
    # noise ceiling
    g = NC.groupby("family")[["rho", "sd_pts"]].mean()
    M["sdNoiseRhoLo"] = f"{g.rho.min():.2f}"; M["sdNoiseRhoHi"] = f"{g.rho.max():.2f}"
    M["sdNoisePtsLo"] = f"{g.sd_pts.min():.1f}"; M["sdNoisePtsHi"] = f"{g.sd_pts.max():.1f}"
    for f in ("rf", "gbm", "mlp"):
        M[f"sdNoisePts{f.capitalize()}"] = f"{g.loc[f, 'sd_pts']:.1f}"
    # seed SDs of headline quantities
    def h(st, coll, q, col="mean", fam="all"):
        try:
            return H.loc[(st, coll, fam, q), col]
        except KeyError:
            return np.nan
    rq = [q for q in H.index.get_level_values(3).unique() if q.startswith("rho:")]
    sds = H[(H.index.get_level_values(2) == "all") & H.index.get_level_values(3).isin(rq)].sd
    M["sdRhoSdMax"] = f"{sds.max():.2f}"; M["sdRhoSdMed"] = f"{sds.median():.3f}"
    for q, k in (("reg:cv_err", "Cv"), ("reg:holdout20", "Ho"), ("reg:meta_w", "Me"), ("reg:train_err", "Tr")):
        M[f"sdReg{k}I"] = f"{h('within', 'internal', q):.2f}"; M[f"sdReg{k}ISd"] = f"{h('within', 'internal', q, 'sd'):.2f}"
        M[f"sdReg{k}E"] = f"{h('within', 'external', q):.2f}"; M[f"sdReg{k}ESd"] = f"{h('within', 'external', q, 'sd'):.2f}"
    M["sdRegMeMaxSd"] = f"{H[H.index.get_level_values(3) == 'reg:meta_w'].sd.max():.1f}"
    for q, k in (("rho:cv_err", "Cv"), ("rho:train_err", "Tr"), ("rho:meta_w", "Me"), ("rho:oob", "Oob")):
        M[f"sdRho{k}I"] = f"{h('within', 'internal', q):.2f}"; M[f"sdRho{k}E"] = f"{h('within', 'external', q):.2f}"
    M["sdRfTrI"] = f"{h('within', 'internal', 'rho:train_err', fam='rf'):.2f}"; M["sdRfCvI"] = f"{h('within', 'internal', 'rho:cv_err', fam='rf'):.2f}"
    M["sdRfTrE"] = f"{h('within', 'external', 'rho:train_err', fam='rf'):.2f}"; M["sdRfCvE"] = f"{h('within', 'external', 'rho:cv_err', fam='rf'):.2f}"
    x = C[(C.claim == "RF: training error ranks better than CV (Table 17)") & (C.seed != "mean")]
    M["sdRfTrHolds"] = str(int(x.holds.sum())); M["sdRfTrOf"] = str(len(x))
    # seed-averaged target
    try:
        cmp_ = pd.read_csv(f"{A}/seeds_target_compare.csv", index_col=[0, 1, 2])
        d = (cmp_.avg_target - cmp_.own_seed)
        M["sdAvgRhoGain"] = f"{d[d.index.get_level_values(2).str.startswith('rho:')].median():+.3f}"
        M["sdAvgRegGain"] = f"{d[d.index.get_level_values(2).str.startswith('reg:')].median():+.2f}"
    except FileNotFoundError:
        pass
    # no refit by family (5-seed means)
    w = T[T.setting == "within"]
    nr = w.groupby(["coll", "family"])[["nr:cv_refit", "nr:cv_ens", "nr:cv_fold", "nr:ho_refit", "nr:ho_norefit"]].mean()
    rows = []
    FN = {"rf": "Random forest", "gbm": "Gradient boosting", "mlp": "MLP"}
    for coll in ("internal", "external"):
        for f in ("rf", "gbm", "mlp"):
            r = nr.loc[(coll, f)]
            rows.append(f"{FN[f]} ({coll[:3]}.) & " + " & ".join(f"{v:.2f}" for v in r.values) + " \\\\")
            M[f"sdEns{f.capitalize()}{coll[0].upper()}"] = f"{r['nr:cv_ens']:.2f}"; M[f"sdRef{f.capitalize()}{coll[0].upper()}"] = f"{r['nr:cv_refit']:.2f}"
    write("seeds_norefit", "\n".join(rows))
    for coll in ("internal", "external"):
        z = w[w.coll == coll][["nr:cv_refit", "nr:cv_ens"]].mean()
        M[f"sdEnsAll{coll[0].upper()}"] = f"{z['nr:cv_ens']:.2f}"; M[f"sdRefAll{coll[0].upper()}"] = f"{z['nr:cv_refit']:.2f}"
    v = pd.read_csv(f"{A}/v8_norefit_tasks.csv"); v = v[(v.setting == "within") & (v.family == "tree")]
    M["sdTreeEns"] = f"{v.cv_norefit_ens.mean():.1f}"; M["sdTreeRef"] = f"{v.cv_refit.mean():.1f}"
    M["sdModels"] = f"{n_seed_models():,}".replace(",", "{,}")
    write("seeds_numbers", "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in M.items()))
    return M


if __name__ == "__main__":
    print(t_seeds())


def t_poison():
    """Poisoned training data (results_poison): rank correlation and regret against the CLEAN test error."""
    rho = pd.read_csv(f"{A}/poison_rho.csv", header=[0, 1], index_col=0)
    reg = pd.read_csv(f"{A}/poison_regret.csv", header=[0, 1], index_col=0)
    names = [("clean_val_err", "Clean validation set (0.2$n$, reference)"), ("cv_err", "5-fold CV (poisoned data)"),
             ("cv2", "2-fold CV (poisoned)"), ("holdout20", "20\\% hold-out (poisoned)"), ("oob_err", "OOB (random forest only)"),
             ("loo_err", "Exact LOO (where available)"), ("train_err", "Training error"), ("train_nll", "Training NLL"),
             ("meta_w", "Meta-model (clean-trained)"), ("meta_x", "Meta-model (clean-trained)"),
             ("train+mem_mean", "Training error + memorisation"), ("neg_margin_frac", "Wrong-side training fraction"),
             ("mem_mean", "Memorisation alone"), ("proto_frac", "Prototype fraction alone")]
    atk = ["clean", "flipB10", "flipC30", "bd05"]
    out = []
    for st in ("within", "cross"):
        out.append(f"\\multicolumn{{9}}{{l}}{{\\emph{{{'Within family (96 tasks per attack)' if st == 'within' else 'Across families (12 tasks per attack)'}}}}} \\\\")
        for k, lab in names:
            r1, r2 = f"rho:{k}", f"reg:{k}"
            if r1 not in rho.index or rho.loc[r1, [(st, a) for a in atk]].isna().all():
                continue
            cells = []
            for a in atk:
                cells += [f"{rho.loc[r1, (st, a)]:.2f}", f"{reg.loc[r2, (st, a)]:.2f}"]
            out.append(f"{lab} & " + " & ".join(cells) + " \\\\")
        out.append("\\midrule" if st == "within" else "")
    write("poison", "\n".join(out))


def t_v10():
    rho = pd.read_csv(f"{A}/v10_rho.csv", header=[0, 1], index_col=0)
    reg = pd.read_csv(f"{A}/v10_regret.csv", header=[0, 1], index_col=0)
    names = [("train_err", "Training error"), ("rankavg", "Rank average of the 13 measures"), ("sml", "Spectral meta-learner (SML)"),
             ("sml_iter", "Iterative SML"), ("knee", "Capacity-path knee distance"), ("knee_fit", "Training error + knee"),
             ("meta", "Meta-model (v9 baseline)"), ("meta_set", "Meta-model + knee/set features"), ("ens", "Bootstrap meta ensemble"),
             ("dro", "Group-DRO meta-model"), ("sim", "Similarity-weighted meta-model"), ("ho", "20\\% hold-out (refit)"), ("cv", "5-fold CV (refit)")]
    cols = [("within", "internal"), ("within", "external"), ("cross", "internal"), ("cross", "external")]
    out = []
    for k, lab in names:
        c = [f"{rho.loc[f'rho:{k}', cc]:.2f}" for cc in cols] + [f"{reg.loc[f'reg:{k}', cc]:.2f}" for cc in cols]
        out.append(f"{lab} & " + " & ".join(c) + " \\\\" + ("\\midrule" if k in ("sml_iter", "knee_fit", "sim") else ""))
    write("v10", "\n".join(out))
    # abstain-or-validate at selected validation fractions
    Ab = pd.read_csv(f"{A}/v10_abstain.csv")
    out = []
    for st in ("within", "cross"):
        for coll in ("internal", "external"):
            for vn, vl in (("ho", "hold-out"), ("cv", "5-fold CV")):
                for rg in ("refit", "norefit"):
                    x = Ab[(Ab.setting == st) & (Ab.coll == coll) & (Ab.validator == vn) & (Ab.regime == rg)].set_index("frac")
                    full = x.full_validator.iloc[0]
                    cells = [f"{x.loc[0.0, 'policy']:.2f}"] + [f"{x.loc[f, 'policy']:.2f} ({x.loc[f, 'random']:.2f})" for f in (0.25, 0.5)] + \
                            [f"{x.loc[1.0, 'policy']:.2f}", f"{full:.2f}", f"{100 * x.loc[1.0, 'cost'] / (0.2 if vn == 'ho' else 1.0) * (0.2 if vn == 'ho' else 1.0):.1f}"]
                    out.append(f"{st[0].upper()}{st[1:]} & {coll} & {vl} & {'refit' if rg == 'refit' else 'no refit'} & " + " & ".join(cells[:5]) + " \\\\")
        if st == "within":
            out.append("\\midrule")
    write("v10abst", "\n".join(out))


if __name__ == "__main__":
    t_poison(); t_v10()


def t_stack():
    S = pd.read_csv(f"{A}/stack_summary.csv")
    W = pd.read_csv(f"{A}/stack_tests.csv")
    cols = [("within", "internal"), ("within", "external"), ("cross", "internal"), ("cross", "external")]
    meth = [("val", "validator alone"), ("stack_noMeas", "stacker, validator features only"), ("stack", "stacker, validator + 13 measures"),
            ("tb_meta", "near-tie break by meta-model"), ("tb_train", "near-tie break by training error")]
    out = []
    for vn, vl in (("ho", "20\\% hold-out"), ("cv", "5-fold CV")):
        for rg, rl in (("refit", "refit"), ("norefit", "no refit")):
            out.append(f"\\multicolumn{{5}}{{l}}{{\\emph{{{vl}, {rl}}}}} \\\\")
            for m, lab in meth:
                cells = []
                for st, co in cols:
                    x = S[(S.setting == st) & (S.coll == co) & (S.validator == vn) & (S.regime == rg)]
                    v = x[m].iloc[0]; mark = ""
                    if m != "val":
                        t = W[(W.setting == st) & (W.coll == co) & (W.validator == vn) & (W.regime == rg) & (W.method == m) & (W.versus == "val")]
                        if len(t) and t.p.iloc[0] < 0.05:
                            mark = "$^{\\uparrow}$" if t.adv.iloc[0] > 0 else "$^{\\downarrow}$"
                    cells.append(f"{v:.2f}{mark}")
                out.append(f"\\quad {lab} & " + " & ".join(cells) + " \\\\")
            for st, co in [cols[0]]:
                pass
            r = []
            for st, co in cols:
                x = S[(S.setting == st) & (S.coll == co) & (S.validator == vn) & (S.regime == rg)]
                t = W[(W.setting == st) & (W.coll == co) & (W.validator == vn) & (W.regime == rg) & (W.method == "rho:stack") & (W.versus == "rho:val")]
                mk = ("$^{+}$" if t.adv.iloc[0] > 0 else "$^{-}$") if len(t) and t.p.iloc[0] < 0.05 else ""
                r.append(f"{x['rho:val'].iloc[0]:.2f} / {x['rho:stack'].iloc[0]:.2f}{mk}")
            out.append("\\quad $\\bar\\rho$: validator / stacker & " + " & ".join(r) + " \\\\")
    write("stack", "\n".join(out))
    P = pd.read_csv(f"{A}/stack_poison_summary.csv", header=[0, 1], index_col=0)
    T = pd.read_csv(f"{A}/stack_poison_tests.csv")
    rows = [("clean", "clean validation set (reference)"), ("cv", "5-fold CV (poisoned)"), ("rb_cv_meta", "CV + meta-model (rank blend)"),
            ("rb_cv_mem", "CV + training error \\& memorisation (blend)"), ("tb_cv_meta", "CV, near-tie break by meta-model"),
            ("stack_clean", "stacker trained on clean data"), ("stack_aware", "stacker trained on other poisoned datasets"),
            ("rb_clean_mem", "clean validation + memorisation (blend)")]
    atk = ["clean", "flipB10", "flipC30", "bd05"]; out = []
    for m, lab in rows:
        cells = []
        for st in ("within", "cross"):
            for a in atk:
                v = P.loc[m, (st, a)]; mark = ""
                vs = "clean" if m == "rb_clean_mem" else ("cv" if m not in ("clean", "cv") else None)
                if vs:
                    t = T[(T.setting == st) & (T.attack == a) & (T.method == m) & (T.versus == vs)]
                    if len(t) and t.p.iloc[0] < 0.05:
                        mark = "$^{\\uparrow}$" if t.adv.iloc[0] > 0 else "$^{\\downarrow}$"
                cells.append(f"{v:.2f}{mark}")
        out.append(f"{lab} & " + " & ".join(cells) + " \\\\")
    write("stack_poison", "\n".join(out))


if __name__ == "__main__":
    t_stack()
