"""Supplementary figure 'fidelity' (regret vs compute), five seeds, with the depth-3 tree and the meta-model on every
training-data-only measure. Labels are placed greedily so that no label overlaps another label, any point, or the
axes; points are kept off the axes by padded limits."""
import sys
from gm._root import ROOT as R
sys.path.insert(0, f"{R}/paper")
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import make_figures as mf
import matplotlib.text as mpl_text

SHOW = {"CV5": ("5-fold CV", mf.INK, "s"), "HO20": ("20% hold-out", mf.INK2, "s"), "SH eta=3": ("SH, η=3", mf.BLUE, "D"),
        "SH eta=2": ("SH, η=2", mf.BLUE, "D"), "SH eta=2 from 1/4": ("SH from 1/4", mf.BLUE, "D"),
        "LC extrapolation": ("LC extrapolation", mf.MUTED, "v"), "train_err": ("training error", mf.RED, "o"),
        "rule": ("3-feature rule", mf.RED, "o"), "rule -> HO20 (k=3)": ("rule→HO20, k=3", mf.RED, "^"),
        "rule -> HO20 (k=8)": ("rule→HO20, k=8", mf.RED, "^"), "rule -> CV5 (k=3)": ("rule→CV, k=3", mf.RED, "v"),
        "rule -> CV5 (k=8)": ("rule→CV, k=8", mf.RED, "v"),
        "depth-3 tree, every measure": ("depth-3 tree (every measure)", mf.RED, "P"),
        "meta-model, every measure": ("meta-model (every measure)", mf.RED, "*")}
CAND = [(5, 2), (5, -7), (-5, 3), (-5, -8), (5, 7), (5, -12), (-5, 8), (-5, -13), (0, 8), (0, -12), (10, 0), (-10, 0)]
CAND += [(r * np.cos(t), r * np.sin(t)) for r in (18, 26, 34, 44) for t in np.linspace(0, 2 * np.pi, 16, endpoint=False)]


def place(fig, ax, pts):
    fig.canvas.draw(); rr = fig.canvas.get_renderer()
    axbb = ax.get_window_extent(rr)
    pdisp = [ax.transData.transform((x, y)) for _, x, y, _ in pts]
    rad = 4.5 * fig.dpi / 72
    placed, bad = [], 0
    for i, (lab, x, y, col) in enumerate(pts):
        best = None
        for dx, dy in CAND:
            ha = "left" if dx >= 0 else "right"
            if dx == 0:
                ha = "center"
            far = abs(dx) + abs(dy) > 16
            t = ax.annotate(lab, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=5.6, color=col, ha=ha, va="center",
                            arrowprops=dict(arrowstyle="-", color=mf.INK2, lw=0.4, shrinkA=1, shrinkB=3) if far else None)
            t.update_positions(rr); b = mpl_text.Text.get_window_extent(t, rr).expanded(1.04, 1.15)
            ok = axbb.contains(b.x0, b.y0) and axbb.contains(b.x1, b.y1)
            ok = ok and not any(b.overlaps(o) for o in placed)
            ok = ok and not any(b.x0 - rad < px < b.x1 + rad and b.y0 - rad < py < b.y1 + rad for (px, py) in pdisp)
            if ok:
                best = t; placed.append(b); break
            t.remove()
        if best is None:
            bad += 1; print("could not place", lab)
    return bad


def main():
    s = pd.read_csv(f"{R}/analysis_5seed/allm/fidelity_summary_all.csv")
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 3.6))
    bad = 0; todo = []
    for a, setting, title in [(ax[0], "within-family", "Within family (~12 candidates)"), (ax[1], "cross-family", "Across families (~100 candidates)")]:
        g = s[s.setting == setting].set_index("method")
        pts = []
        for mth, (lab, col, mk) in SHOW.items():
            if mth not in g.index:
                continue
            x, y = 100 * g.loc[mth, "cost_rel"], g.loc[mth, "regret"]
            a.scatter(x, y, color=col, marker=mk, s=48 if mk in "P*" else 22, edgecolor="white", lw=0.4, zorder=3, clip_on=False)
            pts.append((lab, x, y, col))
        ys = [p[2] for p in pts]
        a.set_xlim(-12, 175); a.set_ylim(min(0, min(ys)) - 0.12 * max(ys), 1.12 * max(ys))
        a.set_title(title, fontsize=7.5); a.grid(color=mf.GRID, lw=0.5)
        a.set_xlabel("Compute (% of 5-fold CV, incl. training all candidates)", fontsize=7)
        a.set_ylabel("Mean regret (test-error points)", fontsize=7)
        a.tick_params(labelsize=6.5)
        todo.append((a, pts))
    fig.tight_layout()
    for a, pts in todo:
        bad += place(fig, a, pts)
    fig.savefig(f"{R}/paper/figures/fig_fidelity.pdf"); plt.close(fig)
    print("unplaced:", bad)


if __name__ == "__main__":
    main()
