"""Regenerate every figure of the paper from analysis/*.csv.  Run from the repository root:
    python paper/make_figures.py
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

A, OUT = "analysis", "paper/figures"
os.makedirs(OUT, exist_ok=True)
INK, INK2, GRID, MUTED = "#0b0b0b", "#52514e", "#e4e3df", "#a7a59c"
BLUE, RED, GOOD = "#2a78d6", "#d03b3b", "#0ca30c"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
RES = {"cv_err", "loo_err", "oob_err", "loo_sq", "gcv", "cp"}
FAMS = ["logreg", "svm", "knn", "krr", "tree", "rf", "gbm", "mlp", "cnn"]
FAMLAB = {"logreg": "LogReg", "svm": "SVM", "knn": "k-NN", "krr": "KRR", "tree": "Tree", "rf": "RF",
          "gbm": "GBM", "mlp": "MLP", "cnn": "CNN", "pooled": "Pooled"}
GROUPS = [("Resampling", [("cv_err", "5-fold CV (reference)"), ("loo_err", "Closed-form LOO"),
                           ("oob_err", "Out-of-bag error"), ("gcv", "GCV")]),
          ("Fit only", [("train_err", "Training error"), ("train_nll", "Training NLL"),
                        ("neg_margin_mean", "Mean margin (neg.)"), ("neg_margin10", "10th-pct margin (neg.)"),
                        ("sotl", "Sum of training losses")]),
          ("Fit + penalty", [("aic", "AIC"), ("aicc", "AICc"), ("bic", "BIC"), ("tic", "TIC"),
                             ("neg_laplace_logml", "Laplace evidence (neg.)"), ("neg_logml", "GP evidence (neg.)"),
                             ("log_spec_complexity_over_margin", r"Spectral complexity / $\gamma^2$"),
                             ("log_path_over_margin", r"Path norm / $\gamma^2$")]),
          ("Perturbation", [("flip_rate_s01", "Flip rate, input noise"), ("input_sens", "Input sensitivity"),
                            ("log_pacbayes_mag_flat", "PAC-Bayes flatness (mag.)"),
                            ("log_sharpness", "Worst-case sharpness"), ("hess_trace", "Hessian trace")]),
          ("Complexity only", [("sv_frac", "Support-vector fraction"), ("dof", "Effective dof"),
                               ("rand_label_fit", "Random-label fit"), ("ww_alpha", r"Heavy-tail $\alpha$"),
                               ("log_spec_complexity", "Spectral complexity"), ("dist_init", "Distance from init."),
                               ("sum_fro", "Sum of Frobenius norms")])]


def fig_heatmap():
    s = pd.read_csv(f"{A}/summary_by_family.csv"); x = pd.read_csv(f"{A}/summary_crossfamily.csv")
    x["family"] = "pooled"; s = pd.concat([s, x]).set_index(["family", "measure"]).mean_rho
    cols = FAMS + ["pooled"]
    rows = []
    for g, ms in GROUPS:
        rows.append((g, None, g.upper())); rows += [(g, m, l) for m, l in ms]
    M = np.full((len(rows), len(cols)), np.nan)
    for i, (_, m, _) in enumerate(rows):
        for j, f in enumerate(cols):
            if m is None:
                continue
            if (f, m) in s.index:
                M[i, j] = s[(f, m)]
    cmap = LinearSegmentedColormap.from_list("div", [RED, "#f0efec", BLUE])
    fig, ax = plt.subplots(figsize=(6.6, 8.0))
    ax.imshow(np.ma.masked_invalid(M), cmap=cmap, vmin=-1, vmax=1, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if np.isfinite(M[i, j]):
                ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=6.5,
                        color="white" if abs(M[i, j]) > 0.65 else INK)
    ax.set_xticks(range(len(cols))); ax.set_xticklabels([FAMLAB[c] for c in cols])
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([l for _, _, l in rows])
    for t, (_, m, _) in zip(ax.get_yticklabels(), rows):
        if m is None:
            t.set_fontweight("bold"); t.set_fontsize(6.5); t.set_color(INK2)
    ax.axvline(len(FAMS) - 0.5, color=INK2, lw=1)
    ax.tick_params(length=0); [sp.set_visible(False) for sp in ax.spines.values()]
    fig.subplots_adjust(left=0.36, right=0.99, top=0.95, bottom=0.01)
    fig.savefig(f"{OUT}/fig_heatmap.pdf"); plt.close(fig)


def fig_gap_vs_test():
    s = pd.read_csv(f"{A}/summary_by_family.csv")
    s = s[s.family != "cnn"]
    fig, ax = plt.subplots(figsize=(4.6, 3.6))
    ax.axhline(0, color=MUTED, lw=0.8); ax.axvline(0, color=MUTED, lw=0.8)
    res = s.measure.isin(RES)
    ax.scatter(s.loc[~res, "mean_rho_gap"], s.loc[~res, "mean_rho"], s=14, color=MUTED, edgecolor="white",
               lw=0.5, label="Non-resampling measure", zorder=2)
    ax.scatter(s.loc[res, "mean_rho_gap"], s.loc[res, "mean_rho"], s=22, color=BLUE, edgecolor="white", lw=0.5,
               label="Resampling estimate", zorder=3)
    ax.plot([-1, 1], [1, -1], color=INK2, lw=0.6, ls=":")
    ax.set_xlabel(r"Mean Spearman $\rho$ with generalization gap")
    ax.set_ylabel(r"Mean Spearman $\rho$ with test error")
    ax.set_xlim(-1, 1); ax.set_ylim(-1, 1)
    ax.text(-0.97, -0.97, "Upper left: fit statistics (negative gap correlation,\n  positive test-error correlation).\nLower right: complexity measures (track the gap,\n  rank test error backwards).", ha="left", va="bottom", fontsize=6.2, color=INK2)
    ax.legend(frameon=False, fontsize=7, loc="upper right", bbox_to_anchor=(1.0, 1.0))
    ax.grid(color=GRID, lw=0.5)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_gap_vs_test.pdf"); plt.close(fig)
    return float(np.corrcoef(s.mean_rho_gap, s.mean_rho)[0, 1])


def fig_regimes():
    r = pd.read_csv(f"{A}/regimes.csv"); r = r[r.family == "ALL"].set_index(["regime", "measure"]).mean_rho
    L = [("cv_err", "5-fold CV"), ("train_err", "Training error"), ("neg_margin10", "10th-pct margin"),
         ("aicc", "AICc"), ("flip_rate_s03", "Flip rate, input noise"), ("rand_label_fit", "Random-label fit")]
    P = [("Label noise", "low label noise (<=5%)", "high label noise (>=20%)", r"$\leq$5% (48 tasks)", r"$\geq$20% (40 tasks)"),
         ("Interpolating candidates", "few interpolators (<25%)", "many interpolators (>=50%)", "<25% (117 tasks)",
          r"$\geq$50% (34 tasks)")]
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.6), sharey=True)
    for ax, (title, a, b, an, bn) in zip(axes, P):
        for i, (m, l) in enumerate(L):
            va, vb = r[(a, m)], r[(b, m)]
            col = MUTED if abs(vb - va) < 0.06 else (GOOD if vb > va else RED)
            ax.plot([va, vb], [i, i], color=col, lw=2, alpha=0.7, solid_capstyle="round")
            ax.scatter([va], [i], s=28, facecolor="white", edgecolor=MUTED, lw=1.4, zorder=3)
            ax.scatter([vb], [i], s=30, color=col, zorder=4)
        ax.axvline(0, color=MUTED, lw=0.8)
        ax.set_title(f"{title}\n" + r"$\circ$ " + an + r"  $\rightarrow$  $\bullet$ " + bn, fontsize=7.5, color=INK)
        ax.set_xlim(-0.7, 1); ax.grid(axis="x", color=GRID, lw=0.5)
        ax.set_xlabel(r"Mean Spearman $\rho$ with test error")
    axes[0].set_yticks(range(len(L))); axes[0].set_yticklabels([l for _, l in L]); axes[0].invert_yaxis()
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_regimes.pdf"); plt.close(fig)


POOLS = [("ALL(cross-family selection)", "Across all families"), ("ALL(within-family, shared model)", "Shared model, within family"),
         ("svm", "SVM"), ("krr", "KRR"), ("knn", "k-NN"), ("gbm", "GBM"), ("mlp", "MLP"), ("logreg", "LogReg"),
         ("tree", "Tree"), ("rf", "RF")]


def fig_metamodel():
    S = pd.read_csv(f"{A}/metamodel_summary.csv").set_index(["pool", "strategy"])
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for i, (p, lab) in enumerate(POOLS):
        hb, li, tr = S.loc[(p, "best_single(hindsight)"), "rho"], S.loc[(p, "ridge|ztask"), "rho"], S.loc[(p, "tree|rank"), "rho"]
        gb, cv = S.loc[(p, "gbm|rank"), "rho"], S.loc[(p, "cv_err (reference)"), "rho"]
        lo, hi = min(hb, li, tr, gb), max(hb, li, tr, gb)
        ax.plot([lo, hi], [i, i], color=GRID, lw=2, zorder=1)
        ax.plot([cv, cv], [i - 0.32, i + 0.32], color=INK2, lw=1.6, zorder=2)
        ax.scatter([hb], [i], s=30, facecolor="white", edgecolor=MUTED, lw=1.4, zorder=3)
        ax.scatter([gb], [i], s=26, marker="D", color=MUTED, zorder=3)
        ax.scatter([li], [i], s=26, marker="s", color=BLUE, alpha=0.5, zorder=4)
        ax.scatter([tr], [i], s=32, color=BLUE, zorder=5)
    ax.axhline(1.5, color=MUTED, lw=0.6)
    ax.set_yticks(range(len(POOLS))); ax.set_yticklabels([l for _, l in POOLS]); ax.invert_yaxis()
    ax.set_xlim(0.35, 1.0); ax.grid(axis="x", color=GRID, lw=0.5)
    ax.set_xlabel(r"Mean Spearman $\rho$ with test error on held-out datasets")
    h = [plt.Line2D([], [], ls="", marker="o", mfc="white", mec=MUTED, mew=1.4, label="Best single (hindsight)"),
         plt.Line2D([], [], ls="", marker="s", color=BLUE, alpha=0.5, label="Linear (ridge)"),
         plt.Line2D([], [], ls="", marker="o", color=BLUE, label="Decision tree"),
         plt.Line2D([], [], ls="", marker="D", color=MUTED, label="Boosted trees"),
         plt.Line2D([], [], color=INK2, lw=1.6, marker="|", ls="", ms=10, label="5-fold CV")]
    ax.legend(handles=h, frameon=False, fontsize=6.8, ncol=5, loc="lower center", bbox_to_anchor=(0.42, 1.0),
              handletextpad=0.3, columnspacing=0.9)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_metamodel.pdf"); plt.close(fig)



LAB = {"cv_err": "5-fold CV", "cv2": "2-fold CV", "holdout20": "20% hold-out", "holdout10": "10% hold-out",
       "cv_sub30": "CV on 30% subsample", "preq_err": "prequential error", "lc_extrap": "learning-curve extrap.",
       "oob_err": "OOB error", "loo_err": "closed-form LOO", "train_err": "training error", "train_nll": "training NLL",
       "neg_margin_mean": "mean margin", "aic": "AIC", "aic_gdf": "AIC (GDF)", "preq_codelen": "prequential code length",
       "neg_laplace_logml": "Laplace evidence", "tic": "TIC", "flip_rate_s01": "flip rate", "input_sens": "input sens.",
       "log_spec_complexity_over_margin": "spectral compl./$\\gamma^2$", "log_sharpness": "sharpness",
       "log_pacbayes_mag_flat": "PAC-Bayes flatness", "rand_label_fit": "random-label fit", "llc": "LLC",
       "self_influence": "GDF (self-influence)", "sv_frac": "SV fraction", "neg_logml": "GP evidence",
       "hess_trace": "Hessian trace", "ww_alpha": "heavy-tail $\\alpha$", "gcv": "GCV"}


def fig_pareto():
    """Ranking quality vs compute cost relative to 5-fold CV (PMLB runs, per-measure timing)."""
    c = pd.read_csv(f"{A}/v2_cost.csv")
    p = c.groupby("measure").agg(rel_cost=("rel_cost", "median"), rho=("mean_rho", "mean"), nf=("family", "size")).reset_index()
    p = p[(p.nf >= 2) | p.measure.isin(["oob_err", "neg_logml", "sv_frac", "log_spec_complexity_over_margin",
                                          "log_sharpness", "llc", "neg_laplace_logml", "tic"])]
    p = p[p.measure.isin(LAB)]
    p["rel_cost"] = p.rel_cost.clip(lower=1e-3)
    res = {"cv_err", "cv2", "holdout20", "holdout10", "cv_sub30", "preq_err", "lc_extrap", "oob_err", "loo_err", "gcv"}
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    OFF = {"oob_err": (5, -3), "loo_err": (-62, 5), "cv_err": (5, -6), "cv2": (-38, 2), "preq_err": (-20, 7),
           "holdout20": (-20, 7), "holdout10": (-58, -7), "lc_extrap": (5, -7), "cv_sub30": (5, -4), "gcv": (4, 3),
           "sv_frac": (-50, 0), "train_nll": (-48, 5), "train_err": (5, 2), "neg_margin_mean": (5, -8),
           "aic": (-20, -9), "tic": (-22, 6), "neg_laplace_logml": (-5, -10), "aic_gdf": (6, 3),
           "log_spec_complexity_over_margin": (5, -2), "preq_codelen": (-40, 6), "hess_trace": (5, -2),
           "log_sharpness": (5, -2), "flip_rate_s01": (-38, -2), "llc": (5, -2), "input_sens": (-42, -2),
           "self_influence": (5, 3), "rand_label_fit": (5, -7), "neg_logml": (-20, 6)}
    for _, r in p.iterrows():
        isr = r.measure in res
        ax.scatter(r.rel_cost, r.rho, s=30 if isr else 18, color=BLUE if isr else MUTED, edgecolor="white", lw=0.5, zorder=3)
        ax.annotate(LAB[r.measure], (r.rel_cost, r.rho), xytext=OFF.get(r.measure, (4, -2)), textcoords="offset points",
                    fontsize=6, color=INK if isr else INK2)
    # Pareto frontier
    q = p.sort_values("rel_cost"); best = -9; fx, fy = [], []
    for _, r in q.iterrows():
        if r.rho > best:
            best = r.rho; fx.append(r.rel_cost); fy.append(r.rho)
    ax.step(fx, fy, where="post", color=BLUE, lw=0.8, alpha=0.5, zorder=2)
    ax.set_xscale("log"); ax.axhline(0, color=MUTED, lw=0.6)
    ax.set_xlabel("Compute cost relative to 5-fold CV (median over models, log scale)")
    ax.set_ylabel(r"Mean Spearman $\rho$ with test error")
    ax.grid(color=GRID, lw=0.5)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_pareto.pdf"); plt.close(fig)


def fig_decomposition():
    b = pd.read_csv(f"{A}/decomposition_bins.csv")
    fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.5))
    labs = ["0-0.1", "0.1-0.25", "0.25-0.5", "0.5-0.75", "0.75-1"]
    x = np.arange(len(b))
    ax[0].bar(x, b.mean_spearman_T, color=[RED if v < 0 else BLUE for v in b.mean_spearman_T], width=0.6)
    ax[0].axhline(0, color=INK2, lw=0.6)
    for i, (v, n) in enumerate(zip(b.mean_spearman_T, b.n)):
        ax[0].text(i, v / 2, f"{v:.2f}", ha="center", va="center", fontsize=6.5, color="white")
    ax[0].set_ylabel(r"Mean Spearman $\rho$ with test error")
    ax[1].bar(x, 100 * b.frac_positive, color=MUTED, width=0.6)
    for i, (v, n) in enumerate(zip(b.frac_positive, b.n)):
        ax[1].text(i, 100 * v + 2, f"{100 * v:.0f}%", ha="center", fontsize=6.5, color=INK)
    ax[1].set_ylabel("Pairs ranking in right direction (%)"); ax[1].set_ylim(0, 100)
    for a in ax:
        a.set_xticks(x); a.set_xticklabels(labs, fontsize=6.5)
        a.set_xlabel(r"Gap-variance share $s_G^2/(s_G^2+s_E^2)$ across candidates")
        a.axvline(2.5, color=INK2, lw=0.6, ls=":")
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_decomposition.pdf"); plt.close(fig)


def fig_noise():
    n = pd.read_csv(f"{A}/v2_noise.csv")
    ms = [("cv_err", "5-fold CV", BLUE, "-"), ("train_err", "training error", INK, "-"),
          ("neg_margin10", "10th-pct margin", INK2, "--"), ("aicc", "AICc", MUTED, "-"),
          ("rand_label_fit", "random-label fit", RED, "-"), ("flip_rate_s03", "flip rate", MUTED, "--")]
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    for m, l, c, ls in ms:
        g = n[n.measure == m].sort_values("noise")
        if len(g):
            ax.plot(100 * g.noise, g.mean_rho, color=c, ls=ls, marker="o", ms=3.5, lw=1.4, label=l)
    ax.axhline(0, color=MUTED, lw=0.6)
    ax.set_xlabel("Injected training-label noise (%), clean test labels"); ax.set_ylabel(r"Mean Spearman $\rho$")
    ax.set_xticks([0, 15, 30]); ax.grid(color=GRID, lw=0.5)
    ax.legend(frameon=False, fontsize=6.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.22))
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_noise.pdf"); plt.close(fig)


def fig_cascade():
    c = pd.read_csv(f"{A}/v2_cascades.csv")
    fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.7))
    for a, lab, title in [(ax[0], "cross-family", "Selecting across families (~110 candidates)"),
                          (ax[1], None, "Within family, averaged over 8 families (~12 candidates)")]:
        g = c[c.label == lab] if lab else c[c.label != "cross-family"].groupby(["scorer", "k"], as_index=False).agg(
            cost_frac=("cost_frac", "mean"), regret=("regret", "mean"))
        for sc, col, l in [("tree|rank", BLUE, "shortlist by tree meta-model"), ("train_err", MUTED, "shortlist by training error")]:
            h = g[g.scorer == sc].copy(); h["kk"] = h.k.astype(str)
            h = h.sort_values("cost_frac")
            a.plot(100 * h.cost_frac, 100 * h.regret, marker="o", ms=3.5, color=col, lw=1.4, label=l)
            for _, r in h.iterrows():
                if r.kk in ("1", "3", "8"):
                    a.annotate(f"k={r.kk}", (100 * r.cost_frac, 100 * r.regret), xytext=(3, 3), textcoords="offset points",
                               fontsize=6, color=col)
        a.set_title(title, fontsize=7.5); a.set_xscale("symlog", linthresh=1); a.grid(color=GRID, lw=0.5)
        a.set_xlabel("CV compute spent (% of full CV)"); a.set_ylabel("Selection regret (test-error points)")
    ax[0].legend(frameon=False, fontsize=6.5)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_cascade.pdf"); plt.close(fig)


def fig_theory():
    sim = pd.read_csv(f"{A}/theory_simulation.csv"); cf = pd.read_csv(f"{A}/theory_closed_form.csv")
    fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.7))
    ax[0].plot([0, 1], [0, 1], color=MUTED, lw=0.8, ls=":")
    ax[0].scatter(cf.share_cf, cf.share_sim, s=16, color=BLUE, edgecolor="white", lw=0.4)
    ax[0].set_xlabel("Closed-form gap-variance share"); ax[0].set_ylabel("Simulated share (mean of 20 runs)")
    ax[0].set_title("Nested OLS: closed form vs simulation", fontsize=7.5)
    for mdl, col, mk in [("nested OLS", BLUE, "o"), ("k-NN (capacity 1/k)", INK2, "^")]:
        g = sim[sim.model == mdl]
        ax[1].scatter(g.share, g.rT, s=5, color=col, alpha=0.35, marker=mk, label=mdl, lw=0)
    ax[1].axvline(0.5, color=INK2, lw=0.7, ls=":"); ax[1].axhline(0, color=MUTED, lw=0.6)
    ax[1].set_xlabel("Gap-variance share of the candidate set"); ax[1].set_ylabel("corr(capacity, test error)")
    ax[1].set_title("Sign flips at share = 1/2", fontsize=7.5); ax[1].legend(frameon=False, fontsize=6.5, markerscale=2)
    for a in ax:
        a.grid(color=GRID, lw=0.5)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_theory.pdf"); plt.close(fig)


def fig_fidelity():
    s = pd.read_csv(f"{A}/fidelity_summary.csv")
    show = {"CV5": ("5-fold CV", INK, "s"), "HO20": ("20% hold-out", INK2, "s"), "SH eta=3": ("SH, η=3", BLUE, "D"),
            "SH eta=2": ("SH, η=2", BLUE, "D"), "SH eta=2 from 1/4": ("SH from 1/4", BLUE, "D"),
            "LC extrapolation": ("LC extrapolation", MUTED, "v"), "train_err": ("training error", RED, "o"),
            "rule": ("3-feature rule", RED, "o"), "rule -> HO20 (k=3)": ("rule→HO20, k=3", RED, "^"),
            "rule -> HO20 (k=8)": ("rule→HO20, k=8", RED, "^"), "rule -> CV5 (k=3)": ("rule→CV, k=3", RED, "v"),
            "rule -> CV5 (k=8)": ("rule→CV, k=8", RED, "v")}
    fig, ax = plt.subplots(1, 2, figsize=(6.8, 3.0))
    for a, setting, title in [(ax[0], "within-family", "Within family (~12 candidates)"), (ax[1], "cross-family", "Across families (~100 candidates)")]:
        g = s[s.setting == setting].set_index("method")
        for mth, (lab, col, mk) in show.items():
            if mth not in g.index:
                continue
            x, y = 100 * g.loc[mth, "cost_rel"], g.loc[mth, "regret"]
            a.scatter(x, y, color=col, marker=mk, s=22, edgecolor="white", lw=0.4, zorder=3)
            off = {"HO20": (6, 6), "SH eta=2": (4, 5), "SH eta=3": (-6, -11), "SH eta=2 from 1/4": (5, -9),
                   "rule -> HO20 (k=3)": (4, 3), "rule -> CV5 (k=3)": (4, -8), "rule -> HO20 (k=8)": (4, 3),
                   "rule -> CV5 (k=8)": (4, -8), "CV5": (-30, 5)}.get(mth, (4, 2))
            a.annotate(lab, (x, y), xytext=off, textcoords="offset points", fontsize=5.6, color=col)
        a.set_xlim(-2, 145); a.set_title(title, fontsize=7.5); a.grid(color=GRID, lw=0.5)
        a.set_xlabel("Compute (% of 5-fold CV, incl. training all candidates)"); a.set_ylabel("Mean regret (test-error points)")
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_fidelity.pdf"); plt.close(fig)


def fig_shap():
    """v4: SHAP attribution of the LightGBM meta-models (held-out rows, leave-one-dataset-out)."""
    if not os.path.exists(f"{A}/shap_importance.csv"):
        return
    imp = pd.read_csv(f"{A}/shap_importance.csv"); imp = imp[imp.learner == "gbm"]
    order = ["fit / margin", "information criteria", "evidence", "capacity", "input stability", "flatness / sharpness", "norms / spectra"]
    cols = ["#2a78d6", "#7aa6e0", "#9b6bd6", "#d03b3b", "#e8a33d", "#0ca30c", "#a7a59c"]
    pools = ["cross-family", "logreg", "svm", "knn", "krr", "tree", "rf", "gbm", "mlp"]
    G = imp.groupby(["pool", "group"]).share.sum().unstack().reindex(index=pools, columns=order).fillna(0)
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw=dict(width_ratios=[1.15, 1]))
    left = np.zeros(len(pools))
    for g, c in zip(order, cols):
        ax[0].barh(range(len(pools)), G[g].values, left=left, color=c, label=g, height=0.7); left += G[g].values
    ax[0].set_yticks(range(len(pools))); ax[0].set_yticklabels(["Cross-family"] + [FAMLAB[p] for p in pools[1:]])
    ax[0].invert_yaxis(); ax[0].set_xlim(0, 1); ax[0].set_xlabel("share of mean |SHAP|")
    ax[0].legend(fontsize=6.3, frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    ax[0].set_title("(a) attribution by measure group", fontsize=8, loc="left")
    x = imp[imp.pool == "cross-family"].sort_values("share", ascending=False).head(10)
    lab = {"train_err": "training error", "train_nll": "training NLL", "flip_rate_s03": "flip rate (σ=0.3)",
           "flip_rate_s01": "flip rate (σ=0.1)", "rand_label_fit": "random-label fit", "neg_margin_mean": "mean margin",
           "neg_margin10": "10th-pct margin", "aic": "AIC", "aicc": "AICc", "bic": "BIC", "dof": "effective dof",
           "input_sens": "input sensitivity", "param_count": "parameter count"}
    c = [BLUE if d > 0 else RED for d in x.direction]
    ax[1].barh(range(len(x)), x.share, color=c, height=0.7)
    for i, (sh, d) in enumerate(zip(x.share, x.direction)):
        ax[1].text(sh + 0.005, i, f"{d:+.2f}", va="center", fontsize=6.5, color=INK2)
    ax[1].set_yticks(range(len(x))); ax[1].set_yticklabels([lab.get(m, m) for m in x.measure]); ax[1].invert_yaxis()
    ax[1].set_xlabel("share of mean |SHAP|"); ax[1].set_xlim(0, x.share.max() * 1.25)
    ax[1].set_title("(b) cross-family, top 10 (label: direction)", fontsize=8, loc="left")
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_shap.pdf"); plt.close(fig)


LAB5 = {"cv_err": "5-fold CV", "cv2": "2-fold CV", "holdout20": "20% hold-out", "preq_err": "prequential error",
        "train_err": "training error", "train_nll": "training NLL", "neg_margin10": "10th-pct margin", "neg_margin_mean": "mean margin",
        "aic": "AIC", "aicc": "AICc", "bic": "BIC", "dof": "effective dof", "flip_rate_s01": "flip rate (σ=0.1)",
        "flip_rate_s03": "flip rate (σ=0.3)", "input_sens": "input sensitivity", "rand_label_fit": "random-label fit",
        "param_count": "parameter count", "nn1_loo": "1-NN LOO", "ridge_loo": "ridge LOO (closed form)", "neg_logme": "LogME",
        "neg_leep": "LEEP", "neg_nce": "NCE", "neg_hscore": "H-score", "eff_rank": "feature effective rank"}


def _cd_panel(ax, d, title):
    d = d.sort_values("avg_rank"); k = len(d); cd = d.cd.iloc[0]
    lo, hi = 1, k
    ax.set_xlim(lo - 0.5, hi + 0.5); ax.set_ylim(0, 1); ax.axis("off")
    ax.hlines(0.8, lo, hi, color=INK2, lw=0.8)
    for r in range(lo, hi + 1):
        ax.vlines(r, 0.8, 0.83, color=INK2, lw=0.6); ax.text(r, 0.86, str(r), ha="center", fontsize=6, color=INK2)
    half = (k + 1) // 2
    for i, (m, r) in enumerate(zip(d.measure, d.avg_rank)):
        left = i < half; j = i if left else k - 1 - i
        y = 0.72 - 0.085 * j
        x_text = lo - 0.4 if left else hi + 0.4
        ax.plot([r, r, x_text], [0.8, y, y], color=BLUE if m.startswith(("cv", "holdout", "preq")) else INK2, lw=0.6)
        ax.text(x_text + (-0.05 if left else 0.05), y, f"{LAB5.get(m, m)} ({r:.1f})", ha="right" if left else "left",
                va="center", fontsize=6)
    # cliques: groups whose rank range < cd
    rs = d.avg_rank.values; cl = []
    for i in range(k):
        j = max(jj for jj in range(i, k) if rs[jj] - rs[i] <= cd)
        if j > i and not any(a <= i and j <= b for a, b in cl):
            cl.append((i, j))
    for n_, (i, j) in enumerate(cl):
        yy = 0.77 - 0.02 * n_; ax.hlines(yy, rs[i] - 0.05, rs[j] + 0.05, color=RED, lw=1.6)
    ax.hlines(0.97, lo, lo + cd, color=INK, lw=1); ax.text(lo + cd / 2, 0.99, f"CD = {cd:.2f}", ha="center", va="bottom", fontsize=6)
    ax.set_title(title, fontsize=8, loc="left", pad=8)


def fig_cd():
    if not os.path.exists(f"{A}/stats_cd.csv"):
        return
    c = pd.read_csv(f"{A}/stats_cd.csv")
    fig, ax = plt.subplots(2, 1, figsize=(7.2, 4.4))
    _cd_panel(ax[0], c[c.setting == "within-family (with cheap resampling)"], f"(a) within families ({int(c[c.setting == 'within-family (with cheap resampling)'].N.iloc[0])} tasks)")
    _cd_panel(ax[1], c[c.setting == "cross-family"], f"(b) across families ({int(c[c.setting == 'cross-family'].N.iloc[0])} datasets)")
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_cd.pdf"); plt.close(fig)


def fig_zoo():
    if not os.path.exists(f"{A}/zoo_summary.csv"):
        return
    s = pd.read_csv(f"{A}/zoo_summary.csv"); mt = pd.read_csv(f"{A}/zoo_meta.csv").groupby("features")[["rho", "regret"]].mean()
    kind = {"cv_err": "res", "holdout20": "res", "ridge_loo": "cf", "nn1_loo": "cf", "neg_logme": "tr", "neg_leep": "tr",
            "neg_nce": "tr", "neg_hscore": "tr"}
    col = {"res": BLUE, "cf": "#7aa6e0", "tr": "#9b6bd6", "ours": "#e8a33d"}
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.7), gridspec_kw=dict(width_ratios=[1.25, 1]))
    a = s[s.setting == "all extractors"].sort_values("rho", ascending=True)
    names = [LAB5.get(m, m) for m in a.measure] + ["meta: this paper's measures", "meta: transferability only", "meta: all training-only"]
    vals = list(a.rho) + [mt.loc["this paper's measures only", "rho"], mt.loc["transferability estimators only", "rho"], mt.loc["all training-only scores", "rho"]]
    cols = [col[kind.get(m, "ours")] for m in a.measure] + [GOOD] * 3
    ax[0].barh(range(len(vals)), vals, color=cols, height=0.7)
    ax[0].set_yticks(range(len(vals))); ax[0].set_yticklabels(names, fontsize=6.3)
    ax[0].axvline(a[a.measure == "cv_err"].rho.iloc[0], color=BLUE, lw=0.8, ls="--"); ax[0].axvline(0, color=MUTED, lw=0.6)
    ax[0].set_xlabel("mean Spearman ρ with probe test error"); ax[0].set_title("(a) choosing among 66 extractors (7 targets)", fontsize=8, loc="left")
    b = s[s.setting == "checkpoint selection"].sort_values("top1", ascending=True)
    ax[1].barh(range(len(b)), b.top1, color=[col[kind.get(m, "ours")] for m in b.measure], height=0.7)
    ax[1].set_yticks(range(len(b))); ax[1].set_yticklabels([LAB5.get(m, m) for m in b.measure], fontsize=6.3)
    ax[1].axvline(1 / 3, color=MUTED, lw=0.6, ls=":"); ax[1].axvline(b[b.measure == "cv_err"].top1.iloc[0], color=BLUE, lw=0.8, ls="--")
    ax[1].set_xlabel("fraction picking the best checkpoint"); ax[1].set_title("(b) choosing among 3 checkpoints", fontsize=8, loc="left")
    from matplotlib.patches import Patch
    ax[0].legend(handles=[Patch(color=col["res"], label="resampling"), Patch(color=col["cf"], label="closed-form LOO"),
                          Patch(color=col["tr"], label="transferability"), Patch(color=col["ours"], label="this paper's measures"),
                          Patch(color=GOOD, label="learned combination")], fontsize=6, frameon=False, loc="upper center",
                 bbox_to_anchor=(0.45, -0.17), ncol=3)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_zoo.pdf"); plt.close(fig)


def fig_hpo():
    if not os.path.exists(f"{A}/hpo_curves.csv"):
        return
    c = pd.read_csv(f"{A}/hpo_curves.csv")
    fig, ax = plt.subplots(figsize=(5.6, 3.3))
    sty = {"random search + 5-fold CV": (BLUE, "o", "-"), "random search + hold-out": ("#7aa6e0", "o", "-"),
           "successive halving (eta=2)": (GOOD, "s", "-"), "successive halving (eta=3)": ("#5cc45c", "s", "--"),
           "Hyperband (eta=3)": ("#0b6b0b", "D", ""), "rule shortlist + hold-out": ("#e8a33d", "^", "-"),
           "3-feature rule": ("#e8a33d", "v", ""), "training error": (RED, "x", "")}
    lab = {"successive halving (eta=2)": "successive halving, η=2", "successive halving (eta=3)": "successive halving, η=3",
           "Hyperband (eta=3)": "Hyperband, η=3"}
    for st, (col, mk, ls) in sty.items():
        g = c[c.strategy == st].sort_values("cost")
        ax.plot(100 * g.cost, g.regret, color=col, marker=mk, ls=ls if ls else "none", ms=4, lw=1, label=lab.get(st, st))
        if st in ("rule shortlist + hold-out", "3-feature rule", "training error"):
            ax.plot(100 * g.cost_pretrained, g.regret, color=col, marker=mk, ls=":" if ls else "none", ms=4, lw=0.8, mfc="none")
    ax.set_xscale("log"); ax.set_xlabel("cost (% of 5-fold CV on all candidates; open markers: candidates pre-trained)")
    ax.set_ylabel("regret (test-error points)"); ax.legend(fontsize=6, frameon=False, ncol=2)
    ax.grid(color=GRID, lw=0.5)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_hpo.pdf"); plt.close(fig)


if __name__ == "__main__":
    fig_heatmap()
    print("corr(rho_gap, rho_test) across family x measure:", round(fig_gap_vs_test(), 3))
    fig_regimes(); fig_metamodel()
    for f in (fig_pareto, fig_decomposition, fig_noise, fig_cascade, fig_theory, fig_fidelity, fig_shap, fig_cd, fig_zoo, fig_hpo):
        try:
            f()
        except FileNotFoundError as e:
            print("skipped", f.__name__, e)
    print("figures written to", OUT)
