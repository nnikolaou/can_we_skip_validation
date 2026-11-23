"""Supp tables for the Tier 3 collections (gm.tier3_analysis) and macros.
  mlj/tb/reg_full.tex      regression: tasks, mean rho, mean regret (100 x MSE) for every measure group;
                           dagger = regression version first defined in this study (gm.tier3_reg.NEW_REG)
  mlj/tb/ddzoo_full.tex    double-descent sweep (random features, MLPs) and model zoo
  mlj/tables/tier3_numbers.tex  macros \\tR* (regression), \\tD* (DD), \\tZ* (zoo)
Marks: up/down arrows = significantly higher / lower rho than 5-fold CV on the same tasks (Wilcoxon, Holm over all
measures of the column). Bold: best value per column among measures computed on (nearly) all tasks of the column."""
from gm._root import ROOT as _ROOT, TMP as _TMP
import numpy as np, pandas as pd
import gm.tier1_tex as t1
from gm.tier3_reg import NEW_REG

R = _ROOT
S = pd.read_csv(f"{R}/analysis_5seed/tier3_summary.csv")
T = pd.read_csv(f"{R}/analysis_5seed/tier3_vs_cv.csv")
_L = pd.read_csv(f"{R}/analysis_5seed/tier3_long.csv")
_c = _L[(_L.group == "regression") & (_L.measure == "cv_err") & _L.task.str.endswith("/mlp")]
S = pd.concat([S, pd.DataFrame([dict(group="regression", measure="cv_mlp", rho=_c.rho.mean(), regret=_c.regret.mean(), n=len(_c))])],
              ignore_index=True)        # reference row: 5-fold CV on the MLP tasks only (MLP-only measures are compared on these)
NAME = dict(t1.NAME)
NAME.update({"holdout10": "10\\% hold-out", "cv_sub30": "3-fold CV on 30\\%", "loo_err": "closed-form LOO", "gcv": "GCV",
             "oob_err": "OOB error (forests)", "preq_err": "prequential error", "preq_codelen": "prequential code length",
             "lc_extrap": "learning-curve extrapolation", "aic": "AIC", "bic": "BIC", "cp": "Mallows' $C_p$", "aic_gdf": "AIC with GDF",
             "bic_gdf": "BIC with GDF", "tic": "TIC", "neg_logml": "GP evidence (KRR)", "neg_laplace_logml": "Laplace evidence",
             "waic": "WAIC", "sotl_mean": "mean training loss", "gdf": "GDF", "param_count": "parameter count",
             "eff_dim_diagF": "effective dim.\\ (Fisher)", "input_sens": "input sensitivity", "mix_err": "mixup error",
             "aug_err": "augmentation error", "log_path_norm": "path norm", "dist_init": "distance from init.",
             "fisher_rao": "Fisher--Rao norm", "jacobian_norm": "Jacobian norm", "log_sharpness": "sharpness",
             "grad_var": "gradient variance", "neg_naswot": "NASWOT (at init.)", "log_ntk_cond": "NTK condition (at init.)",
             "mem_frac50": "memorisation ($\\geq 0.5$)", "sub_out_err": "out-of-subset error", "value_negfrac": "data values (neg.\\ fraction)",
             "glmc_dperp_ref": "excess complexity (reference)", "glmc_dperp_self": "excess complexity (self)",
             "consensus_v2": "consensus criterion", "neg_logme": "LogME", "neg_leep": "LEEP", "nn1_loo": "1-NN LOO (features)",
             "ridge_loo": "ridge LOO (features)", "cv_mlp": "\\emph{3-fold CV, MLP tasks only (reference)}", "cv2": "2-fold CV", "train_nll": "training NLL", "neg_margin_mean": "mean margin",
             "fcmi": "f-CMI", "boot632p": ".632+ bootstrap", "recon_auc": "reconstruction size"})


def val(g, m, c):
    x = S[(S.group == g) & (S.measure == m)]
    return (np.nan, 0) if not len(x) else (float(x[c].iloc[0]), int(x.n.iloc[0]))


def mark(g, m):
    if m == "cv_err":
        return ""
    t = T[(T.group == g) & (T.measure == m)]
    if not len(t) or not np.isfinite(t.q_rho.iloc[0]) or t.q_rho.iloc[0] >= 0.05:
        return ""
    return "$^{\\uparrow}$" if t.rho.iloc[0] > t.rho_cv.iloc[0] else "$^{\\downarrow}$"


def table(groups, rows, out, show_n=False, dagger=frozenset()):
    ncv = {g: val(g, "cv_err", "rho")[1] for g in groups}
    full = lambda g, m: val(g, m, "rho")[1] >= 0.9 * ncv[g] and m != "cv_mlp"
    best = {(g, c): np.nanmax([(val(g, m, c)[0] if c == "rho" else -val(g, m, c)[0]) for _, ms in rows for m in ms if full(g, m)] or [np.nan])
            for g in groups for c in ("rho", "regret")}
    L = []
    width = 1 + len(groups) * (3 if show_n else 2)
    for head, ms in rows:
        L.append(f"\\multicolumn{{{width}}}{{@{{}}l}}{{\\emph{{{head}}}}} \\\\")
        for m in ms:
            cells = []
            for g in groups:
                (r, n), (q, _) = val(g, m, "rho"), val(g, m, "regret")
                if show_n:
                    cells.append(str(n) if n else "--")
                for v, c in ((r, "rho"), (q, "regret")):
                    if not np.isfinite(v):
                        cells.append("--"); continue
                    s = f"{v:.2f}"
                    if full(g, m) and np.isclose(v if c == "rho" else -v, best[(g, c)]):
                        s = f"\\textbf{{{s}}}"
                    cells.append(s + (mark(g, m) if c == "rho" else ""))
            nm = NAME.get(m, m.replace("_", "\\_")) + ("$^{\\dagger}$" if m in dagger else "")
            L.append(f"\\quad {nm} & " + " & ".join(cells) + " \\\\")
    open(out, "w").write("\n".join(L) + "\n")


REG_ROWS = [("Validation and resampling", ["cv_err", "holdout20", "holdout10", "cv2", "cv_sub30", "loo_err", "gcv", "oob_err", "preq_err", "lc_extrap"]),
            ("Fit statistics", ["train_err", "sotl_mean"]),
            ("Information criteria and evidence", ["aic", "aicc", "bic", "cp", "aic_gdf", "bic_gdf", "tic", "neg_logml", "preq_codelen"]),
            ("Capacity and degrees of freedom", ["dof", "gdf", "rand_label_fit", "param_count"]),
            ("Stability and sensitivity", ["input_sens", "mix_err", "aug_err"]),
            ("Norms (MLPs)", ["cv_mlp", "log_prod_spec", "log_spec_complexity", "log_path_norm", "dist_init", "fisher_rao", "jacobian_norm"]),
            ("Flatness and curvature (MLPs)", ["log_pacbayes_mag_flat", "log_sharpness", "hess_trace", "grad_var", "llc"]),
            ("Zero-cost NAS proxies (MLPs)", ["neg_snip", "neg_naswot", "log_ntk_cond"]),
            ("Refit-based complexity", ["mem_mean", "mem_frac50", "sub_out_err", "value_negfrac"]),
            ("Excess complexity (MLPs)", ["glmc_dperp_ref", "glmc_dperp_self"])]
DZ_ROWS = [("Validation and resampling", ["cv_err", "holdout20", "holdout10", "cv2", "boot632p", "preq_err"]),
           ("Fit statistics", ["train_err", "train_nll", "neg_margin_mean"]),
           ("Information criteria and evidence", ["aic", "aic_gdf", "tic", "neg_laplace_logml", "waic", "preq_codelen"]),
           ("Capacity and degrees of freedom", ["dof", "gdf", "rand_label_fit"]),
           ("Stability and sensitivity", ["flip_rate_s03", "input_sens", "mix_err", "aug_err"]),
           ("Norms, flatness, NAS proxies (MLPs)", ["log_path_norm", "log_pacbayes_mag_flat", "hess_trace", "neg_snip", "glmc_dperp_ref"]),
           ("Refit-based complexity", ["fcmi", "v2", "mem_mean", "recon_auc"]),
           ("Complexity + bias", ["consensus_v2"]),
           ("Fit + complexity", ["fcmi_bound_err"]),
           ("Transferability (zoo)", ["neg_logme", "neg_leep", "nn1_loo", "ridge_loo"])]


def main():
    table(["regression"], REG_ROWS, f"{R}/mlj/tb/reg_full.tex", show_n=True, dagger=NEW_REG)
    table(["dd_randfeat", "dd_mlp", "zoo"], DZ_ROWS, f"{R}/mlj/tb/ddzoo_full.tex")
    D = {}
    def put(k, g, m, c="rho"):
        v = val(g, m, c)[0]; D[k] = "--" if not np.isfinite(v) else f"{v:.2f}"
    for k, m in (("Cv", "cv_err"), ("Ho", "holdout20"), ("Cvt", "cv2"), ("Oob", "oob_err"), ("Loo", "loo_err"), ("Tr", "train_err"),
                 ("Aicc", "aicc"), ("Cp", "cp"), ("Gdf", "aic_gdf"), ("Pq", "preq_err"), ("Pc", "preq_codelen"), ("Mix", "mix_err"),
                 ("Aug", "aug_err"), ("Mem", "mem_mean"), ("Gr", "glmc_dperp_ref"), ("Tic", "tic"), ("Pac", "log_pacbayes_mag_flat")):
        put(f"tR{k}", "regression", m); put(f"tRReg{k}", "regression", m, "regret")
    for g, L in (("dd_randfeat", "F"), ("dd_mlp", "M"), ("zoo", "Z")):
        for k, m in (("Cv", "cv_err"), ("Ho", "holdout20"), ("Cvt", "cv2"), ("Boot", "boot632p"), ("Tr", "train_err"), ("Fcb", "fcmi_bound_err"),
                     ("Fcmi", "fcmi"), ("V", "v2"), ("Cons", "consensus_v2"), ("Mem", "mem_mean"), ("Gdf", "gdf"), ("Logme", "neg_logme"),
                     ("Leep", "neg_leep"), ("Nn", "nn1_loo"), ("Waic", "waic"), ("Flip", "flip_rate_s03"), ("Lap", "neg_laplace_logml")):
            put(f"tD{k}{L}", g, m); put(f"tDReg{k}{L}", g, m, "regret")
    Lr = _L[_L.group == "regression"].assign(fam=lambda d: d.task.str.split("/").str[-1])
    FN = {"tree": "Tree", "gbm": "Gbm", "mlp": "Mlp", "krr": "Krr", "knn": "Knn", "rf": "Rf", "ridge": "Ridge"}
    for f, F in FN.items():
        for k, m in (("Mix", "mix_err"), ("Aug", "aug_err"), ("Cv", "cv_err"), ("Aic", "aic"), ("Gdf", "aic_gdf"), ("Tr", "train_err")):
            x = Lr[(Lr.fam == f) & (Lr.measure == m)]
            D[f"tRf{F}{k}"] = f"{x.rho.mean():.2f}" if len(x) else "--"
            D[f"tRf{F}Reg{k}"] = f"{x.regret.mean():.2f}" if len(x) else "--"
    from scipy.stats import wilcoxon
    for f, F in (("tree", "Tree"),):
        W = Lr[Lr.fam == f].pivot(index="task", columns="measure", values="rho"); G = Lr[Lr.fam == f].pivot(index="task", columns="measure", values="regret")
        D[f"tRf{F}MixP"] = f"{wilcoxon(W.mix_err - W.cv_err).pvalue:.2f}"; D[f"tRf{F}MixPReg"] = f"{wilcoxon(G.mix_err - G.cv_err).pvalue:.2f}"
    open(f"{R}/mlj/tables/tier3_numbers.tex", "w").write("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in D.items()))
    print(open(f"{R}/mlj/tb/reg_full.tex").read()); print(open(f"{R}/mlj/tb/ddzoo_full.tex").read())


if __name__ == "__main__":
    main()
