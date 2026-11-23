"""LaTeX tables for the Tier 1 collections from analysis_5seed/tier1_*.csv (written by gm.tier1_analysis).
  mlj/tb/fixedloss_full.tex  fixed epochs vs fixed loss, MLPs and CNNs, every measure group (mean rho)
  mlj/tb/noise_full.tex      label-noise collection by level (mean rho / regret)
  mlj/tb/poison_full.tex     poisoning by attack (mean rho / regret), full measure set
Marks: ^{up}/^{down} significantly higher/lower rho than 5-fold CV on the same tasks (Wilcoxon, Holm over all measures of the
column). Bold: best value per column."""
from gm._root import ROOT as _ROOT, TMP as _TMP
import numpy as np, pandas as pd

R = _ROOT
S = pd.read_csv(f"{R}/analysis_5seed/tier1_summary.csv")
T = pd.read_csv(f"{R}/analysis_5seed/tier1_vs_cv.csv")
NAME = {"cv_err": "5-fold CV (3-fold for networks)", "holdout20": "20\\% hold-out", "cv2": "2-fold CV", "boot632p": ".632+ bootstrap",
        "train_err": "training error", "train_nll": "training NLL", "neg_margin_mean": "mean margin", "flip_rate_s03": "flip rate ($\\sigma{=}0.3$)",
        "aug_flip": "augmentation flip rate", "mix_err": "mixup error", "input_sens": "input sensitivity",
        "log_pacbayes_mag_flat": "mag.-aware PAC-Bayes flatness", "log_spec_complexity": "spectral complexity", "log_prod_spec": "product of spectral norms",
        "dist_init": "distance from init.", "log_path_norm": "path norm", "hess_trace": "Hessian trace", "llc": "local learning coeff.",
        "log_path_over_margin": "path norm$/\\gamma^2$", "neg_hmargin_q25": "hidden-layer margin (25th pct.)", "lgg_var": "latent-graph variation",
        "neg_snip": "SNIP (at init.)", "fcmi": "f-CMI", "fcmi_bound_err": "training error + f-CMI bound", "v2": "expressed information $V_2$",
        "mem_mean": "memorisation", "recon_auc": "reconstruction size", "rand_label_fit": "random-label fit", "dof": "effective dof",
        "oob_err": "OOB error (forests)", "loo_err": "closed-form LOO", "clean_val_err": "clean validation set (reference)",
        "aicc": "AICc", "gdf": "GDF", "value_negfrac": "data values (neg.\\ fraction)", "sotl_mean": "mean training loss"}
FL_ROWS = [("Resampling", ["cv_err", "holdout20", "boot632p"]),
           ("Fit statistics", ["train_err", "train_nll", "neg_margin_mean"]),
           ("Stability", ["flip_rate_s03", "aug_flip"]),
           ("Norms and flatness", ["log_pacbayes_mag_flat", "log_spec_complexity", "log_prod_spec", "log_path_norm", "log_path_over_margin", "hess_trace", "llc", "neg_hmargin_q25"]),
           ("Refit-based complexity", ["fcmi", "v2", "mem_mean", "recon_auc"]),
           ("Fit + complexity", ["fcmi_bound_err"])]


def val(g, m, col="rho"):
    x = S[(S.group == g) & (S.measure == m)]
    return np.nan if not len(x) else float(x[col].iloc[0])


def mark(g, m):
    if m == "cv_err":
        return ""
    t = T[(T.group == g) & (T.measure == m)]
    if not len(t) or not np.isfinite(t.q_rho.iloc[0]) or t.q_rho.iloc[0] >= 0.05:
        return ""
    return "$^{\\uparrow}$" if t.rho.iloc[0] > t.rho_cv.iloc[0] else "$^{\\downarrow}$"


def table(groups, row_spec, cols=("rho",), out=None):
    SUB = {"oob_err", "loo_err", "clean_val_err"}      # subset of tasks / reference rows: never highlighted
    best = {(g, c): np.nanmax([val(g, m, c) if c == "rho" else -val(g, m, c) for _, ms in row_spec for m in ms if m not in SUB] or [np.nan])
            for g in groups for c in cols}
    lines = []
    for head, ms in row_spec:
        lines.append(f"\\multicolumn{{{1 + len(groups) * len(cols)}}}{{@{{}}l}}{{\\emph{{{head}}}}} \\\\")
        for m in ms:
            cells = []
            for g in groups:
                for c in cols:
                    v = val(g, m, c)
                    if not np.isfinite(v):
                        cells.append("--"); continue
                    s = f"{v:.2f}" if c == "rho" else f"{v:.2f}"
                    if m not in SUB and np.isclose(v if c == "rho" else -v, best[(g, c)]):
                        s = f"\\textbf{{{s}}}"
                    cells.append(s + (mark(g, m) if c == "rho" else ""))
            lines.append(f"\\quad {NAME.get(m, m)} & " + " & ".join(cells) + " \\\\")
    open(out, "w").write("\n".join(lines) + "\n")
    return lines


def main():
    table(["fixedepochs_mlp", "fixedloss_mlp", "fixedepochs_cnn", "fixedloss_cnn"], FL_ROWS, out=f"{R}/mlj/tb/fixedloss_full.tex")
    NZ = [("Resampling", ["cv_err", "holdout20", "cv2", "boot632p"]), ("Fit statistics", ["train_err", "train_nll", "neg_margin_mean", "mix_err"]),
          ("Complexity and stability", ["dof", "rand_label_fit", "flip_rate_s03", "input_sens"]),
          ("Refit-based complexity", ["fcmi", "v2", "mem_mean", "gdf"]),
          ("Fit + complexity", ["fcmi_bound_err"])]
    table(["noise00", "noise15", "noise30"], NZ, cols=("rho", "regret"), out=f"{R}/mlj/tb/noise_full.tex")
    PZ = [("Reference", ["clean_val_err"]), ("Resampling", ["cv_err", "holdout20", "boot632p", "oob_err"]), ("Fit statistics", ["train_err", "train_nll", "mix_err"]),
          ("Complexity, stability and structure", ["flip_rate_s03", "log_pacbayes_mag_flat", "value_negfrac"]),
          ("Refit-based complexity", ["fcmi", "v2", "mem_mean"]),
          ("Fit + complexity", ["fcmi_bound_err"])]
    table(["poison_clean", "poison_flipB10", "poison_flipC30", "poison_bd05"], PZ, cols=("rho", "regret"), out=f"{R}/mlj/tb/poison_full.tex")
    PN = [("Measures added in this version", ["boot632p", "mix_err", "flip_rate_s03", "log_pacbayes_mag_flat", "fcmi", "fcmi_bound_err", "v2"])]
    lines = table(["poison_clean", "poison_flipB10", "poison_flipC30", "poison_bd05"], PN, cols=("rho", "regret"), out=f"{R}/mlj/tb/poison_new.tex")
    open(f"{R}/mlj/tb/poison_new.tex", "w").write("\\midrule\n" + "\n".join(l.replace("\\textbf", "") for l in lines[1:]).replace("\\quad ", "") + "\n")
    macros()
    print(open(f"{R}/mlj/tb/fixedloss_full.tex").read())


def macros():
    D = {}
    def put(name, g, m, c="rho"):
        v = val(g, m, c); D[name] = "--" if not np.isfinite(v) else f"{v:.2f}"
    for suf, g in (("M", "fixedloss_mlp"), ("C", "fixedloss_cnn")):
        for k, m in (("Cv", "cv_err"), ("Flip", "flip_rate_s03"), ("V", "v2"), ("Fcb", "fcmi_bound_err"), ("Mem", "mem_mean"), ("Rec", "recon_auc"),
                     ("Boot", "boot632p"), ("Tr", "train_err"), ("Pac", "log_pacbayes_mag_flat"), ("Ho", "holdout20"), ("Prod", "log_prod_spec")):
            put(f"tFl{k}{suf}", g, m)
    for suf, g in (("M", "fixedepochs_mlp"), ("C", "fixedepochs_cnn")):
        for k, m in (("Cv", "cv_err"), ("Tr", "train_err"), ("V", "v2"), ("Fcb", "fcmi_bound_err"), ("Mem", "mem_mean"), ("Prod", "log_prod_spec")):
            put(f"tFe{k}{suf}", g, m)
    for lv, L in (("00", "A"), ("15", "B"), ("30", "C")):
        for k, m in (("Cv", "cv_err"), ("Tr", "train_err"), ("Fcb", "fcmi_bound_err"), ("Fcmi", "fcmi"), ("V", "v2"), ("Ho", "holdout20"),
                     ("Boot", "boot632p"), ("Mix", "mix_err"), ("Dof", "dof")):
            put(f"tNz{k}{L}", "noise" + lv, m)
        put(f"tNzRegFcb{L}", "noise" + lv, "fcmi_bound_err", "regret"); put(f"tNzRegCv{L}", "noise" + lv, "cv_err", "regret")
    for at, L in (("clean", "A"), ("flipB10", "B"), ("flipC30", "C"), ("bd05", "D")):
        for k, m in (("Cv", "cv_err"), ("Fcb", "fcmi_bound_err"), ("V", "v2"), ("Boot", "boot632p"), ("Mix", "mix_err"), ("Tr", "train_err"), ("Pac", "log_pacbayes_mag_flat")):
            put(f"tPo{k}{L}", "poison_" + at, m)
            put(f"tPoReg{k}{L}", "poison_" + at, m, "regret")
    open(f"{R}/mlj/tables/tier1_numbers.tex", "w").write("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in D.items()))


if __name__ == "__main__":
    main()
