"""Figure 1 (fig_heatmap) with every measure: two side-by-side panels, measure groups as in the coverage table."""
from gm._root import ROOT as _ROOT, TMP as _TMP
import sys
sys.path.insert(0, _ROOT + "/paper")
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import make_figures as mf
from .coverage import GROUP

R = _ROOT
FAMS = ["logreg", "svm", "knn", "krr", "tree", "rf", "gbm", "mlp", "cnn", "pooled"]
FL = {"logreg": "LR", "svm": "SVM", "knn": "k-NN", "krr": "KRR", "tree": "Tree", "rf": "RF", "gbm": "GBM", "mlp": "MLP",
      "cnn": "CNN", "pooled": "Across"}
DROP = {"dof_ratio", "pacbayes_flat", "pacbayes_mag_flat"}           # monotone transforms of measures shown
NAME = {
 "cv_err": "5-fold CV (reference)", "cv2": "2-fold CV", "holdout10": "10% hold-out", "holdout20": "20% hold-out",
 "cv_sub30": "3-fold CV, 30% subsample", "loo_err": "closed-form LOO", "loo_sq": "closed-form LOO (squared)", "oob_err": "out-of-bag error",
 "gcv": "GCV", "cp": r"Mallows' $C_p$", "preq_err": "prequential error", "preq_codelen": "prequential code length",
 "lc_extrap": "learning-curve extrapolation", "boot632": ".632 bootstrap", "boot632p": ".632+ bootstrap", "boot_loo_err": "LOO bootstrap",
 "fcmi_heldout_err": "f-CMI by-product (held-out)", "cv2_v16": "2-fold CV of half-sample copies", "sub_out_err": "memorisation by-product (held-out)",
 "train_err": "training error", "train_nll": "training NLL", "neg_margin_mean": "mean margin", "neg_margin10": "10th-pct. margin",
 "sotl": "sum of training losses", "sotl_mean": "mean training loss", "steps_to_ce01": "steps to CE 0.1",
 "aic": "AIC", "aicc": "AICc", "bic": "BIC", "tic": "TIC", "aic_gdf": "AIC with GDF", "bic_gdf": "BIC with GDF",
 "neg_laplace_logml": "Laplace evidence", "neg_logml": "GP evidence", "waic": "WAIC", "psis_loo": "PSIS-LOO",
 "psis_khat_frac": r"PSIS $\hat k>0.7$ fraction", "cons_task": "consensus criterion",
 "dof": "effective dof", "gdf": "GDF", "self_influence": "GDF (self-influence)", "param_count": "parameter count",
 "n_leaves": "number of leaves", "sv_frac": "SV fraction", "n_free_sv": "free SVs", "radius_margin": "radius--margin bound",
 "eff_dim_diagF": "effective dimension (diag. Fisher)", "eff_dim_hutch": "effective dimension (Hutchinson)", "eff_dim_z1": "effective dimension (logistic)",
 "llc": "local learning coefficient", "v2": r"expressed information $V_2$", "v2r2": r"$V_2$ (squared)", "v2tr": r"$V_2$ (on training inputs)",
 "flip_rate_s01": r"flip rate ($\sigma{=}0.1$)", "flip_rate_s03": r"flip rate ($\sigma{=}0.3$)", "input_sens": "input sensitivity",
 "rand_label_fit": "random-label fit", "mix_err": "mixup error", "aug_err": "augmentation error", "aug_flip": "augmentation flip rate",
 "log_prod_spec": "product of spectral norms", "log_prod_fro": "product of Frobenius norms", "sum_fro": "sum of Frobenius norms",
 "log_spec_complexity": "spectral complexity", "log_path_norm": "path norm", "log_prod_spec_over_margin": r"prod. spectral / $\gamma^2$",
 "log_spec_complexity_over_margin": r"spectral complexity / $\gamma^2$", "log_path_over_margin": r"path norm / $\gamma^2$",
 "log_fro_over_margin": r"Frobenius / $\gamma^2$", "fisher_rao": "Fisher--Rao norm", "dist_init": "distance from init.",
 "stable_rank_sum": "sum of stable ranks", "jacobian_norm": "input-Jacobian norm", "neg_hmargin_q25": "hidden margin, 25th pct.",
 "neg_hmargin_q50": "hidden margin, median",
 "log_sharpness": "worst-case sharpness", "log_pacbayes_flat": "PAC-Bayes flatness", "log_pacbayes_mag_flat": "PAC-Bayes flatness (mag.)",
 "hess_trace": "Hessian trace", "hess_top_eig": "Hessian top eigenvalue", "grad_var": "gradient variance", "neg_gsnr": "gradient SNR",
 "ww_alpha": r"heavy-tail $\alpha$", "ww_alpha_hat": r"weighted $\hat\alpha$", "log_ntk_cond": "NTK condition number",
 "rep_dbi": "representation Davies--Bouldin", "lgg_var": "latent-graph label variation", "lgg_var_mean": "latent-graph variation (mean)",
 "neg_pal": "Pal score", "neg_gi": "Gi score",
 "neg_gradnorm": "gradient norm (init.)", "neg_grasp": "GraSP", "neg_snip": "SNIP", "neg_log_synflow": "SynFlow", "neg_naswot": "NASWOT",
 "fcmi": "f-CMI", "fcmi_bound": "f-CMI gap bound", "fcmi_bound_err": "training error + f-CMI bound",
 "glmc_dim": "G-LMC dimension", "glmc_dperp_ref": "excess complexity (reference)", "glmc_dperp_self": "excess complexity (self)",
 "recon_auc": "reconstruction disagreement", "recon_f95": "reconstruction fraction (95%)", "recon_f99": "reconstruction fraction (99%)",
 "remchg_auc": "removal change set", "remchg_neg_f": "removal change set (size)", "flipchg_auc": "label-flip change set",
 "flipchg_neg_f": "label-flip change set (size)", "mem_frac50": "memorised fraction", "mem_mean": "mean memorisation",
 "value_gini": "data-value Gini", "value_negfrac": "harmful-point fraction", "proto_frac": "prototype fraction"}
SHORTG = {"Validation and resampling": "Resampling", "Fit statistics": "Fit statistics",
          "Information criteria, evidence and consensus": "Criteria, evidence, consensus",
          "Capacity, degrees of freedom and expressed information": "Capacity, dof, expr. information",
          "Stability and sensitivity": "Stability and sensitivity", "Norms and margins (networks)": "Norms and margins",
          "Flatness and curvature (networks)": "Flatness and curvature", "Representation (PGDL)": "Representation (PGDL)",
          "Zero-cost NAS proxies": "Zero-cost NAS proxies", "Information-theoretic": "Information-theoretic",
          "Excess complexity, reconstruction, change sets, memorisation, valuation": "Training-data structure"}


def main():
    S = pd.read_csv(f"{R}/analysis_5seed/allm/heatmap_summary.csv").set_index(["family", "measure"]).mean_rho
    have = set(S.index.get_level_values(1))
    rows = []
    for g, ms in GROUP:
        if g.startswith("Transferability"):
            continue
        ms = ms.split()
        if g == "Validation and resampling":
            ms = ms + ["sub_out_err"]
        if g == "Excess complexity, reconstruction, change sets, memorisation, valuation":
            ms = [m for m in ms if m != "sub_out_err"]
        ms = ["cons_task" if m == "consensus_v2" else m for m in ms]
        ms = [m for m in ms if m in have and m not in DROP]
        if ms:
            rows.append((None, SHORTG[g])); rows += [(m, NAME[m]) for m in ms]
    half = int(np.ceil(len(rows) / 2))
    # split at a group header near the middle
    hdr = [i for i, (m, _) in enumerate(rows) if m is None]
    cut = min(hdr, key=lambda i: abs(i - half))
    panels = [rows[:cut], rows[cut:]]
    n = max(len(p) for p in panels)
    cmap = LinearSegmentedColormap.from_list("div", [mf.RED, "#f0efec", mf.BLUE])
    for k, P in enumerate(panels):
        fig, ax = plt.subplots(figsize=(4.85, 7.9))
        M = np.full((len(P), len(FAMS)), np.nan)
        for i, (m, _) in enumerate(P):
            for j, f in enumerate(FAMS):
                if m is not None and (f, m) in S.index:
                    M[i, j] = S[(f, m)]
        ax.imshow(np.ma.masked_invalid(M), cmap=cmap, vmin=-1, vmax=1, aspect="auto")
        for i in range(len(P)):
            for j in range(len(FAMS)):
                if np.isfinite(M[i, j]):
                    ax.text(j, i, f"{M[i, j]:.2f}".replace("0.", ".").replace("-.", "\u2212."), ha="center", va="center",
                            fontsize=5.6, color="white" if abs(M[i, j]) > 0.65 else mf.INK)
        ax.set_xticks(range(len(FAMS))); ax.set_xticklabels([FL[f] for f in FAMS], fontsize=6.5)
        ax.xaxis.tick_top()
        ax.set_yticks(range(len(P))); ax.set_yticklabels([l for _, l in P], fontsize=6.2)
        for t, (m, _) in zip(ax.get_yticklabels(), P):
            if m is None:
                t.set_fontweight("bold"); t.set_color(mf.INK2)
        ax.axvline(len(FAMS) - 1.5, color=mf.INK2, lw=0.8)
        ax.tick_params(length=0); [sp.set_visible(False) for sp in ax.spines.values()]
        fig.subplots_adjust(left=0.36, right=0.995, top=0.965, bottom=0.005)
        fig.savefig(f"{R}/paper/figures/fig_heatmap{'' if k == 0 else '_b'}.pdf"); plt.close(fig)
    print(len(rows), [len(p) for p in panels])


if __name__ == "__main__":
    main()
