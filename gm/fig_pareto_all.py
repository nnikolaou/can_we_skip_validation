"""Figure 'Ranking quality against compute cost' (fig_pareto) with every measure group (analysis_5seed/allm/cost_all.csv).
The Pareto frontier is drawn over the measures defined for at least five of the eight families, so that it compares
like with like; family-specific exact shortcuts (OOB, closed-form LOO, GP evidence, SV fraction), whose mean rho is over
one or two families, are drawn as open circles and kept off the frontier."""
from gm._root import ROOT as _ROOT, TMP as _TMP
import sys
sys.path.insert(0, _ROOT + "/paper")
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import make_figures as mf

R = _ROOT
LAB = dict(mf.LAB)
LAB.update({"mix_err": "mixup error", "cons_task": "consensus criterion", "recon_auc": "reconstruction size",
            "flipchg_auc": "change set (flips)", "waic": "WAIC", "fcmi": "f-CMI", "mem_mean": "memorisation",
            "proto_frac": "prototype fraction", "v2": "expressed info. $V_2$", "aug_flip": "augm. flip rate",
            "fcmi_bound_err": "train. err.+f-CMI bound", "fcmi_heldout_err": "f-CMI by-product", "boot632p": ".632+ bootstrap"})
RES = {"cv_err", "cv2", "holdout20", "holdout10", "cv_sub30", "preq_err", "lc_extrap", "oob_err", "loo_err", "gcv",
       "boot632p", "fcmi_heldout_err"}
HA = {"preq_err": "center"}
LEAD = {"preq_err", "fcmi_heldout_err", "boot632p", "train_err", "flip_rate_s01"}
SPECIFIC = {"oob_err", "loo_err", "neg_logml", "sv_frac", "gcv"}
OFF = {"oob_err": (5, -3), "loo_err": (-30, 6), "cv_err": (5, -9), "cv2": (-42, 2), "preq_err": (-10, 19),
       "holdout20": (-58, -9), "holdout10": (-58, -12), "lc_extrap": (5, -8), "cv_sub30": (5, -6), "neg_logml": (6, -6),
       "sv_frac": (-50, 0), "train_nll": (-50, -2), "train_err": (-30, 16), "neg_margin_mean": (5, -8),
       "aic": (4, -3), "tic": (-22, 6), "neg_laplace_logml": (-5, -10), "aic_gdf": (6, 3),
       "log_spec_complexity_over_margin": (5, -2), "preq_codelen": (4, -2), "hess_trace": (5, -2),
       "log_sharpness": (5, -2), "flip_rate_s01": (-14, 13), "llc": (5, -2), "input_sens": (-42, -2),
       "self_influence": (5, 3), "rand_label_fit": (5, -7), "fcmi_heldout_err": (12, 12), "boot632p": (14, -12),
       "mix_err": (4, -8), "cons_task": (-25, 6), "fcmi_bound_err": (-30, 6), "waic": (5, -2), "flipchg_auc": (3, 5),
       "aug_flip": (-56, -9)}


def report_overlaps(fig, ax, TX, PT, sx, sy):
    """Print label-label, label-marker and label-frontier overlaps (display coordinates, 1.5 pt padding)."""
    fig.canvas.draw(); rr = fig.canvas.get_renderer()
    import matplotlib.text as mt
    bb = [mt.Text.get_window_extent(t, rr) for t in TX]
    pts = [ax.transData.transform((x, y)) for _, x, y in PT]
    rad = 3.0 * fig.dpi / 72
    n = 0
    for i, b in enumerate(bb):
        for j in range(i + 1, len(bb)):
            if b.overlaps(bb[j]):
                print("label/label:", PT[i][0], PT[j][0]); n += 1
        for j, (px, py) in enumerate(pts):
            if b.x0 - rad < px < b.x1 + rad and b.y0 - rad < py < b.y1 + rad:
                if j != i or b.contains(px, py):
                    print("label/point:", PT[i][0], "over", PT[j][0]); n += 1
        # frontier segments
        xs = [ax.transData.transform((x, y)) for x, y in zip(sx, sy)]
        for k in range(len(xs) - 1):
            (x0, y0), (x1, y1) = xs[k], xs[k + 1]
            # horizontal segment at y0 from x0 to x1, then vertical at x1 from y0 to y1
            if b.y0 < y0 < b.y1 and min(x0, x1) < b.x1 and max(x0, x1) > b.x0:
                print("label/frontier:", PT[i][0]); n += 1
            if b.x0 < x1 < b.x1 and min(y0, y1) < b.y1 and max(y0, y1) > b.y0:
                print("label/frontier(v):", PT[i][0]); n += 1
    print("overlaps:", n)


def main():
    c = pd.read_csv(f"{R}/analysis_5seed/allm/cost_all.csv")
    p = c.groupby("measure").agg(rel_cost=("rel_cost", "median"), rho=("mean_rho", "mean"), nf=("family", "size")).reset_index()
    p = p[(p.nf >= 2) | p.measure.isin(["oob_err", "neg_logml", "sv_frac", "log_spec_complexity_over_margin",
                                          "log_sharpness", "llc", "neg_laplace_logml", "tic"])]
    p = p[p.measure.isin(LAB)].copy()
    p["rel_cost"] = p.rel_cost.clip(lower=1e-3)
    fig, ax = plt.subplots(figsize=(6.4, 3.9))
    # frontier over general measures (>= 5 families)
    q = p[(p.nf >= 5) & ~p.measure.isin(SPECIFIC)].sort_values(["rel_cost", "rho"], ascending=[True, False])
    best, fx, fy = -9, [], []
    for _, r in q.iterrows():
        if r.rho > best:
            best = r.rho; fx.append(r.rel_cost); fy.append(r.rho)
    xmax = 14.0
    ax.step(fx + [xmax], fy + [fy[-1]], where="post", color=mf.BLUE, lw=1.4, alpha=0.85, zorder=2,
            label="Pareto frontier (measures defined for $\\geq$5 families)")
    TX, PT = [], []
    for _, r in p.iterrows():
        isr, sp = r.measure in RES, r.measure in SPECIFIC
        col = mf.BLUE if isr else mf.MUTED
        if sp:
            ax.scatter(r.rel_cost, r.rho, s=26, facecolor="white", edgecolor=col if isr else mf.INK2, lw=1.1, zorder=3)
        else:
            ax.scatter(r.rel_cost, r.rho, s=30 if isr else 18, color=col, edgecolor="white", lw=0.5, zorder=3)
        TX.append(ax.annotate(LAB[r.measure], (r.rel_cost, r.rho), xytext=OFF.get(r.measure, (4, -2)), textcoords="offset points", ha=HA.get(r.measure, "left"),
                    fontsize=6, color=mf.INK if isr else mf.INK2,
                    arrowprops=dict(arrowstyle="-", color=mf.INK2, lw=0.4, shrinkA=0.5, shrinkB=2.5) if r.measure in LEAD else None)); PT.append((r.measure, r.rel_cost, r.rho))
    ax.scatter([], [], s=26, facecolor="white", edgecolor=mf.INK2, lw=1.1, label="family-specific (1--2 families)")
    ax.set_xscale("log"); ax.set_xlim(right=xmax); ax.axhline(0, color=mf.MUTED, lw=0.6)
    ax.set_xlabel("Compute cost relative to 5-fold CV (median over models, log scale)")
    ax.set_ylabel(r"Mean Spearman $\rho$ with test error")
    ax.grid(color=mf.GRID, lw=0.5)
    ax.legend(frameon=False, fontsize=6.5, loc="lower left", bbox_to_anchor=(0.01, 0.02))
    fig.tight_layout()
    report_overlaps(fig, ax, TX, PT, fx + [xmax], fy + [fy[-1]])
    fig.savefig(f"{R}/paper/figures/fig_pareto.pdf"); plt.close(fig)
    print(list(zip(q.measure[q.rel_cost.isin(fx)], fx, fy)))


if __name__ == "__main__":
    main()
