"""Re-analyses of the main paper with EVERY measure (after the Tier 1-3 coverage runs), five training seeds.

  share     the share rule of Section "Why complexity measures rank candidates backwards": every complexity measure
            (capacity, dof, expressed information, stability and sensitivity, norms, flatness and curvature, f-CMI,
            training-data structure) on every within-family task of the internal data; per (task, measure) pair the
            Pearson correlations with training error and gap, the gap-variance share, the Spearman correlation with test
            error, and the general threshold tau = b^2 / (a^2 + b^2)
  regime    interpolating vs non-interpolating candidates (>= 4 on each side) and fewer vs at least one parameter per
            training example (trees, forests, boosting, MLPs), internal + external within-family tasks, every measure
Seed handling as everywhere: deterministic families from seed 0, stochastic ones (rf, gbm, mlp, cnn) from each seed; per
task seed means. Outputs analysis_5seed/allm/{share_pairs,share_summary,share_bins,regime_tasks,regime_summary}.csv
"""
from gm._root import ROOT as _ROOT, TMP as _TMP
import os, sys
import numpy as np, pandas as pd
from scipy.stats import spearmanr, pearsonr, wilcoxon
from .combo_full import frames, RESAMP, NONMEAS
from .coverage import GOF, META

R = _ROOT
OUT = f"{R}/analysis_5seed/allm"
CPLX_GROUPS = ("Capacity, degrees of freedom and expressed information", "Stability and sensitivity", "Norms and margins (networks)",
               "Flatness and curvature (networks)", "Information-theoretic",
               "Excess complexity, reconstruction, change sets, memorisation, valuation")
NOT_CPLX = {"mix_err", "aug_err", "sub_out_err", "fcmi_bound_err", "value_gini", "value_negfrac", "log_prod_spec_over_margin",
            "log_spec_complexity_over_margin", "log_fro_over_margin", "log_path_over_margin", "neg_hmargin_q25", "neg_hmargin_q50",
            "glmc_dim", "n_leaves_x"}


def complexity_measures(M):
    return [m for m in M if GOF.get(m) in CPLX_GROUPS and m not in NOT_CPLX] + ["n_leaves", "mean_leaves", "depth"]


def share_pairs(df, cplx):
    rows = []
    for (ds, fam), g in df.groupby(["dataset", "family"]):
        if len(g) < 6 or g.test_err.std() == 0:
            continue
        E = g.train_err.astype(float); G = (g.test_err - g.train_err).astype(float); T = g.test_err.astype(float)
        sE, sG = E.std(), G.std(); share = sG ** 2 / (sG ** 2 + sE ** 2 + 1e-12)
        for m in cplx:
            if m not in g:
                continue
            x = pd.to_numeric(g[m], errors="coerce")
            ok = x.notna()
            if ok.sum() < 6 or x[ok].std() == 0:
                continue
            rE = pearsonr(x[ok], E[ok])[0] if E[ok].std() > 0 else 0.0
            rG = pearsonr(x[ok], G[ok])[0] if G[ok].std() > 0 else 0.0
            rT = pearsonr(x[ok], T[ok])[0]
            a, b = rG, -rE
            tau = b ** 2 / (a ** 2 + b ** 2) if (a ** 2 + b ** 2) > 0 else np.nan
            rows.append(dict(dataset=ds, family=fam, measure=m, rE=rE, rG=rG, rT=rT, spearman_T=spearmanr(x[ok], T[ok]).correlation,
                             share=share, tau=tau))
    return rows


def regime_rows(df, M, nmap):
    rows = []
    for (ds, fam), g in df.groupby(["dataset", "family"]):
        T = g.test_err.values.astype(float)
        splits = []
        it = (g.train_err.values == 0)
        if it.sum() >= 4 and (~it).sum() >= 4:
            splits.append(("interp", it))
        if fam in ("tree", "rf", "gbm", "mlp") and "param_count" in g and ds in nmap:
            ov = pd.to_numeric(g.param_count, errors="coerce").values >= nmap[ds]
            if ov.sum() >= 4 and (~ov).sum() >= 4:
                splits.append(("pn", ov))
        for sp, mask in splits:
            for side, mk in (("no", ~mask), ("yes", mask)):
                h = g[mk]; Th = T[mk]
                if np.std(Th) == 0:
                    continue
                for m in M + ["cv_err", "holdout20"]:
                    if m not in h:
                        continue
                    x = pd.to_numeric(h[m], errors="coerce")
                    if x.notna().mean() < 0.9 or x.std() == 0:
                        continue
                    x = x.fillna(x.median())
                    rows.append(dict(dataset=ds, family=fam, split=sp, side=side, measure=m, rho=spearmanr(x, Th).correlation))
    return rows


def main():
    os.makedirs(OUT, exist_ok=True)
    seeds = [int(s) for s in os.environ.get("ALLM_SEEDS", "0,1,2,3,4").split(",")]
    meta = pd.read_csv(f"{R}/sandbox/s0/analysis/meta_all.csv").set_index("dataset")
    nmap = meta.n.to_dict()
    SP, RG = [], []
    for S in seeds:
        fr, M = frames(S)
        Mall = [m for m in M if m not in RESAMP and m not in NONMEAS and not m.startswith("t_") and m not in META] + \
               ["boot632p", "fcmi_heldout_err", "sub_out_err", "preq_err"]
        cplx = complexity_measures(M)
        I = fr["internal"]; E_ = fr["external"]
        for r in share_pairs(I, cplx):
            r["seed"] = S; SP.append(r)
        for coll, F in (("internal", I), ("external", E_)):
            for r in regime_rows(F, Mall, nmap):
                r["seed"] = S; r["coll"] = coll; RG.append(r)
        print("seed", S, len(SP), len(RG), flush=True)
    P = pd.DataFrame(SP).groupby(["dataset", "family", "measure"]).mean(numeric_only=True).reset_index()
    P.to_csv(f"{OUT}/share_pairs.csv", index=False)
    P = P.dropna(subset=["rT"])
    s = dict(pairs=len(P), measures=P.measure.nunique(), frac_rE_negative=(P.rE < 0).mean(), frac_rG_positive=(P.rG > 0).mean(),
             mean_rE=P.rE.mean(), mean_rG=P.rG.mean(), spearman_share_rhoT=spearmanr(P.share, P.spearman_T).correlation,
             pos_low=(P[P.share <= 0.5].rT > 0).mean(), pos_high=(P[P.share > 0.5].rT > 0).mean(),
             rho_low=P[P.share <= 0.5].spearman_T.mean(), rho_high=P[P.share > 0.5].spearman_T.mean(),
             median_tau=P.tau.median(),
             acc_half_spearman=((P.share > 0.5) == (P.spearman_T > 0)).mean(),
             acc_gen_spearman=((P.share > P.tau) == (P.spearman_T > 0)).mean())
    pd.Series(s).to_csv(f"{OUT}/share_summary.csv")
    bins = pd.cut(P.share, [0, 0.1, 0.25, 0.5, 0.75, 1.0], include_lowest=True)
    B = P.groupby(bins, observed=True).agg(mean_spearman_T=("spearman_T", "mean"), frac_positive=("rT", lambda x: (x > 0).mean()), n=("rT", "size")).reset_index()
    B["gap_share"] = B.share.astype(str); B.drop(columns="share").to_csv(f"{OUT}/share_bins.csv", index=False)
    pm = P.groupby("measure").apply(lambda h: pd.Series(dict(n=len(h), right_gd=(h[h.share > 0.5].spearman_T > 0).mean(),
                                                               right_fd=(h[h.share <= 0.5].spearman_T > 0).mean()))).reset_index()
    pm.to_csv(f"{OUT}/share_by_measure.csv", index=False)
    Rg = pd.DataFrame(RG).groupby(["coll", "dataset", "family", "split", "side", "measure"]).rho.mean().reset_index()
    Rg.to_csv(f"{OUT}/regime_tasks.csv", index=False)
    out = []
    for (sp, m), h in Rg.groupby(["split", "measure"]):
        W = h.pivot_table(index=["coll", "dataset", "family"], columns="side", values="rho").dropna()
        if len(W) < 8 or not {"no", "yes"} <= set(W.columns):
            continue
        d = W.yes - W.no
        out.append(dict(split=sp, measure=m, tasks=len(W), rho_no=W.no.mean(), rho_yes=W.yes.mean(),
                        p=wilcoxon(d).pvalue if d.abs().sum() > 0 else np.nan))
    O = pd.DataFrame(out); O.to_csv(f"{OUT}/regime_summary.csv", index=False)
    print(pd.Series(s).round(3).to_string())


if __name__ == "__main__":
    main()
