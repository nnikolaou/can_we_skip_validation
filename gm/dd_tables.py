"""LaTeX table bodies for the double-descent sweep (paper Table 6; Supp. tables) from analysis/dd_tasks.csv."""
import numpy as np, pandas as pd

R = pd.read_csv("analysis/dd_tasks.csv")
ROWS = [("share", "gap-variance share"), ("rho:cv_err", "5-fold CV"), ("rho:holdout20", "20\\% hold-out"), ("rho:train_err", "training error"),
        ("rho:neg_margin_mean", "mean margin"), ("rho:param_count", "parameter count"), ("rho:dof", "degrees of freedom"),
        ("rho:rand_label_fit", "random-label fit"), ("rho:gdf", "GDF"), ("rho:flip_rate_s03", "flip rate"), ("rho:input_sens", "input sensitivity"),
        ("rho:norm", "readout norm (RF)"), ("rho:sharpness", "readout sharpness (RF)"), ("rho:dist_init", "distance from init. (MLP)"),
        ("rho:log_path_over_margin", "path norm$/\\gamma^2$ (MLP)"), ("rho:log_pacbayes_mag_flat", "PAC-Bayes flatness (MLP)"),
        ("rho:log_sharpness", "worst-case sharpness (MLP)"), ("rho:hess_trace", "Hessian trace (MLP)")]


def cell(x, k, fmt):
    v = x[k].mean() if k in x and x[k].notna().sum() >= 2 else np.nan
    return "--" if pd.isna(v) else fmt.format(v)


out = []
for k, lab in ROWS:
    cells = [cell(R[(R.model == m) & (R.side == s)], k, "{:.2f}") for m in ("rf", "mlp") for s in ("all", "under", "over")]
    out.append(lab + " & " + " & ".join(cells) + " \\\\" + ("\\midrule" if k == "share" else ""))
open("paper/tables/dd_main.tex", "w").write("\n".join(out))
for name, rows, fmt in (("dd_rho_noise", ROWS, "{:.2f}"), ("dd_regret", [(k.replace("rho:", "reg:"), l) for k, l in ROWS[1:]], "{:.1f}")):
    out = []
    for k, lab in rows:
        cells = [cell(R[(R.model == m) & (R.side == s) & (R.noise == z)], k, fmt) for m in ("rf", "mlp") for z in (0.0, 0.2) for s in ("all", "under", "over")]
        out.append(lab + " & " + " & ".join(cells) + " \\\\" + ("\\midrule" if k == "share" else ""))
    open(f"paper/tables/{name}.tex", "w").write("\n".join(out))
a = R[R.side == "all"]
print(a.groupby(["model", "noise"])[["peak", "best_under", "best_over"]].mean().round(1))
print(a.groupby(["model", "noise"]).best_side.apply(lambda s: (s == "over").mean()))
print(R.groupby("model").apply(lambda g: g[["dataset", "noise", "seed"]].drop_duplicates().shape[0]))
