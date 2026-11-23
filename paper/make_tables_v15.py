"""Tables and macros for the v15 measures (run from repo root after paper/make_tables.py):
    python paper/make_tables_v15.py
Reads analysis/v15_*.csv; writes paper/tables/v15_main.tex, v15_family.tex, v15_costs.tex, v15_regime.tex,
v15_combos.tex, v15_meta.tex and v15_numbers.tex."""
import os, re
import numpy as np
import pandas as pd

A, OUT = "analysis", "paper/tables"
NM = {"boot632": ".632 bootstrap", "boot632p": ".632+ bootstrap", "boot_loo_err": "leave-one-out bootstrap",
      "fcmi_heldout_err": "f-CMI resampling by-product", "fcmi": "f-CMI", "fcmi_bound": "f-CMI gap bound",
      "fcmi_bound_err": "training error + f-CMI bound", "mix_err": "mixup error", "aug_err": "augmentation error",
      "aug_flip": "augmentation flip rate", "waic": "WAIC", "psis_loo": "PSIS-LOO",
      "neg_hmargin_q25": "hidden-layer margin, lower quartile", "neg_hmargin_q50": "hidden-layer margin, median",
      "lgg_var": "latent-graph label variation", "lgg_var_mean": "latent-graph label var.\\ (all layers)",
      "neg_gi": "Gi-score", "neg_pal": "Pal-score", "neg_gradnorm": "gradient norm (init.)", "neg_snip": "SNIP (init.)",
      "neg_grasp": "GraSP (init.)", "neg_log_synflow": "SynFlow (init.)", "neg_naswot": "NASWOT (init.)",
      "log_ntk_cond": "NTK condition number (init.)", "cv_err": "5-fold CV (reference)", "holdout20": "20\\% hold-out (reference)",
      "train_err": "training error (reference)", "dof": "effective dof", "rand_label_fit": "random-label fit"}
COST = {"boot632": "boot632", "boot632p": "boot632", "boot_loo_err": "boot632", "fcmi_heldout_err": "fcmi", "fcmi": "fcmi",
        "fcmi_bound": "fcmi", "fcmi_bound_err": "fcmi", "mix_err": "mixaug", "aug_err": "mixaug", "aug_flip": "mixaug",
        "waic": "waic", "psis_loo": "waic", "neg_hmargin_q25": "nn_hmargin", "neg_hmargin_q50": "nn_hmargin", "lgg_var": "nn_lgg",
        "lgg_var_mean": "nn_lgg", "neg_gi": "nn_prc", "neg_pal": "nn_prc", "neg_gradnorm": "nn_nas", "neg_snip": "nn_nas",
        "neg_grasp": "nn_nas", "neg_log_synflow": "nn_nas", "neg_naswot": "nn_nas", "log_ntk_cond": "nn_ntk"}
GROUPS = [("Resampling-type", ["boot632", "boot632p", "boot_loo_err", "fcmi_heldout_err"]),
          ("Information-theoretic", ["fcmi", "fcmi_bound", "fcmi_bound_err"]),
          ("Robustness to input transformations", ["mix_err", "aug_err", "aug_flip"]),
          ("Bayesian predictive (logistic regression and networks)", ["waic", "psis_loo"]),
          ("Networks only", ["neg_hmargin_q25", "neg_hmargin_q50", "lgg_var", "lgg_var_mean", "neg_gi", "neg_pal",
                             "neg_gradnorm", "neg_snip", "neg_grasp", "neg_log_synflow", "neg_naswot", "log_ntk_cond"])]
UP, DN = "$^{\\uparrow}$", "$^{\\downarrow}$"
f2 = lambda v: "--" if v is None or pd.isna(v) else f"{v:.2f}"



def _holm(p):
    import numpy as _np
    p = _np.asarray(p, float); o = _np.argsort(_np.where(_np.isnan(p), 2, p)); m = _np.isfinite(p).sum()
    adj = _np.full(len(p), _np.nan); run = 0.0
    for r, i in enumerate(o):
        if not _np.isfinite(p[i]):
            continue
        run = max(run, min(1.0, (m - r) * p[i])); adj[i] = run
    return adj

def fcost(v):
    if v is None or pd.isna(v):
        return "--"
    return f"{v:.2f}" if v < 0.1 else (f"{v:.1f}" if v < 10 else f"{v:.0f}")


def main():
    S = pd.read_csv(f"{A}/v15_single.csv"); V = pd.read_csv(f"{A}/v15_vscv.csv"); C = pd.read_csv(f"{A}/v15_costs.csv")
    # Holm adjustment over all measures compared with CV in the same setting / collection / family
    V["p_rho"] = V.groupby(["coll", "setting", "family", "ref"]).p_rho.transform(lambda x: pd.Series(_holm(x.values), index=x.index))
    W = S[S.setting == "within"]; X = S[S.setting == "cross"]
    M = {}

    def pooled(m, coll, ref=None):
        """mean rho / regret of m (or of ref on the same families) pooled over the families where m is defined"""
        w = W[(W.coll == coll) & (W.measure == m)]
        if not len(w):
            return np.nan, np.nan
        if ref:
            r = W[(W.coll == coll) & (W.measure == ref) & W.family.isin(w.family)]
            w = r
        return np.average(w.mean_rho, weights=w.n_tasks), 100 * np.average(w.mean_regret, weights=w.n_tasks)

    def arrow(m, coll, setting="within"):
        v = V[(V.coll == coll) & (V.setting == setting) & (V.family == "ALL") & (V.measure == m) & (V.ref == "cv_err")]
        if not len(v) or pd.isna(v.p_rho.iloc[0]) or v.p_rho.iloc[0] >= 0.05:
            return ""
        return UP if v.rho.iloc[0] > v.rho_ref.iloc[0] else DN

    def xrow(m, coll):
        x = X[(X.coll == coll) & (X.measure == m)]
        return (x.mean_rho.iloc[0], 100 * x.mean_regret.iloc[0]) if len(x) else (np.nan, np.nan)

    def cost(m):
        c = C[(C.cost_of == COST.get(m, "")) & (C.family == "ALL")]
        return c.median_ratio.iloc[0] if len(c) else np.nan

    lines = []
    for title, ms in GROUPS:
        lines.append(f"\\multicolumn{{8}}{{@{{}}l}}{{\\emph{{{title}}}}} \\\\")
        if title.startswith("Networks"):
            for ref in ("train_err", "cv_err"):
                ri, gi = pooled("neg_hmargin_q25", "internal", ref); re_, ge = pooled("neg_hmargin_q25", "external", ref)
                lab = {"train_err": "training error (networks, reference)", "cv_err": "3-fold CV (networks, reference)"}[ref]
                lines.append(f"\\quad {lab} & {f2(ri)} & {f2(gi)} & {f2(re_)} & {f2(ge)} & -- & -- & -- \\\\")
        for m in ms:
            ri, gi = pooled(m, "internal"); re_, ge = pooled(m, "external")
            xi, xg = xrow(m, "internal")
            lines.append(f"\\quad {NM[m]} & {f2(ri)}{arrow(m, 'internal')} & {f2(gi)} & {f2(re_)}{arrow(m, 'external')} & {f2(ge)} & "
                         f"{f2(xi)}{arrow(m, 'internal', 'cross') if not pd.isna(xi) else ''} & {f2(xg)} & {fcost(cost(m))} \\\\")
            M[m] = dict(ri=ri, gi=gi, re=re_, ge=ge, xi=xi, xg=xg, cost=cost(m))
        if title.startswith("Resampling"):
            pass
    refs = []
    for ref in ("cv_err", "holdout20", "train_err"):
        w_i = W[(W.coll == "internal") & (W.measure == ref)]; w_e = W[(W.coll == "external") & (W.measure == ref)]
        ri, gi = np.average(w_i.mean_rho, weights=w_i.n_tasks), 100 * np.average(w_i.mean_regret, weights=w_i.n_tasks)
        re_, ge = np.average(w_e.mean_rho, weights=w_e.n_tasks), 100 * np.average(w_e.mean_regret, weights=w_e.n_tasks)
        xi, xg = xrow(ref, "internal")
        refs.append(f"{NM[ref]} & {f2(ri)} & {f2(gi)} & {f2(re_)} & {f2(ge)} & {f2(xi)} & {f2(xg)} & "
                    f"{'1' if ref == 'cv_err' else ('--' if ref == 'train_err' else '0.2')} \\\\")
        M[ref] = dict(ri=ri, gi=gi, re=re_, ge=ge, xi=xi, xg=xg)
    open(f"{OUT}/v15_main.tex", "w").write("\n".join(refs + ["\\midrule"] + lines) + "\n")

    # ---------------- per-family table (internal, within): rho
    fams = ["logreg", "svm", "knn", "krr", "tree", "rf", "gbm", "mlp", "cnn"]
    wi = W[W.coll == "internal"].pivot_table(index="measure", columns="family", values="mean_rho")
    rows = []
    for m in ["cv_err", "train_err"] + [x for _, ms in GROUPS for x in ms]:
        if m not in wi.index:
            continue
        rows.append(NM[m] + " & " + " & ".join(f2(wi.loc[m].get(f, np.nan)) for f in fams) + " \\\\")
    open(f"{OUT}/v15_family.tex", "w").write("\n".join(rows) + "\n")

    # ---------------- costs per family
    fam_c = ["logreg", "svm", "knn", "krr", "tree", "rf", "gbm", "mlp", "cnn", "ALL"]
    lab = {"boot632": ".632/.632+ bootstrap ($B=10$)", "fcmi": "f-CMI ($K=10$ half-sample refits)", "mixaug": "mixup and augmentation",
           "waic": "WAIC / PSIS-LOO", "nn_hmargin": "hidden-layer margins", "nn_lgg": "latent-graph label variation",
           "nn_prc": "Gi- / Pal-score", "nn_nas": "zero-cost NAS proxies", "nn_ntk": "NTK condition number"}
    rows = []
    for k, l in lab.items():
        c = C[C.cost_of == k].set_index("family")
        rows.append(l + " & " + " & ".join(fcost(c.median_ratio.get(f, np.nan)) for f in fam_c) + " \\\\")
    open(f"{OUT}/v15_costs.tex", "w").write("\n".join(rows) + "\n")
    cb = C[C.cost_of == "boot632"].set_index("family").median_ratio; cf = C[C.cost_of == "fcmi"].set_index("family").median_ratio
    cw = C[C.cost_of == "waic"].set_index("family").median_ratio; cm = C[C.cost_of == "mixaug"].set_index("family").median_ratio
    nonknn = [f for f in fam_c[:-1] if f != "knn" and f in cb.index]
    M2 = {"vfBootCost": fcost(cb.get("ALL")), "vfBootLo": fcost(cb[nonknn].min()), "vfBootHi": fcost(cb[nonknn].max()),
          "vfBootKnn": fcost(cb.get("knn")), "vfFcmiCost": fcost(cf.get("ALL")), "vfFcmiLo": fcost(cf[nonknn].min()),
          "vfFcmiHi": fcost(cf[nonknn].max()), "vfFcmiKnn": fcost(cf.get("knn")), "vfWaicLr": fcost(cw.get("logreg")),
          "vfWaicMlp": fcost(cw.get("mlp")), "vfMixCost": fcost(cm.get("ALL")), "vfMixKnn": fcost(cm.get("knn"))}

    # ---------------- regime
    R = pd.read_csv(f"{A}/v15_regime.csv")
    rows = []
    for m in ["fcmi", "fcmi_bound", "aug_flip", "neg_gi", "neg_pal", "neg_snip", "neg_gradnorm", "neg_naswot", "log_ntk_cond", "dof", "rand_label_fit"]:
        r = R[R.measure == m].set_index("gap_dominates")
        if len(r) < 2:
            continue
        rows.append(f"{NM[m]} & {f2(r.rho.get(False))} & {100 * r.right.get(False):.0f}\\% & {int(r.n.get(False))} & "
                    f"{f2(r.rho.get(True))} & {100 * r.right.get(True):.0f}\\% & {int(r.n.get(True))} \\\\")
    open(f"{OUT}/v15_regime.tex", "w").write("\n".join(rows) + "\n")
    rf = R[R.measure == "fcmi"].set_index("gap_dominates")
    M2.update(vfFcmiRightGd=f"{100 * rf.right[True]:.0f}", vfFcmiRightFd=f"{100 * rf.right[False]:.0f}",
              vfFcmiRhoGd=f2(rf.rho[True]), vfFcmiRhoFd=f2(rf.rho[False]))

    # ---------------- combinations with training error
    Q = pd.read_csv(f"{A}/v15_combos.csv")
    rows = []
    for m in ["fcmi", "fcmi_bound", "mix_err", "aug_err", "aug_flip", "waic", "neg_hmargin_q25", "lgg_var"]:
        q = Q[(Q.measure == m) & Q.coll.isin(["internal", "external"])]
        cells = []
        for st in ("within", "cross"):
            for co in ("internal", "external"):
                x = q[(q.setting == st) & (q.coll == co)]
                if not len(x):
                    cells += ["--", "--"]; continue
                x = x.iloc[0]
                a = (UP if x.gain > 0 else DN) if (not pd.isna(x.p) and x.p < 0.05) else ""
                b = (UP if x.regret_combo < x.regret_train else DN) if (not pd.isna(x.p_regret) and x.p_regret < 0.05) else ""
                cells += [f"{x.rho_combo:.2f}{a} ({x.rho_train:.2f})", f"{x.regret_combo:.2f}{b} ({x.regret_train:.2f})"]
        rows.append(f"training error + {NM[m]} & " + " & ".join(cells) + " \\\\")
    open(f"{OUT}/v15_combos.tex", "w").write("\n".join(rows) + "\n")
    for st, co, tag in (("cross", "internal", "XI"), ("cross", "external", "XE"), ("within", "internal", "WI"), ("within", "external", "WE")):
        x = Q[(Q.measure == "fcmi") & (Q.setting == st) & (Q.coll == co)]
        if len(x):
            x = x.iloc[0]
            M2.update({f"vfCo{tag}Rho": f2(x.rho_combo), f"vfCo{tag}RhoTr": f2(x.rho_train), f"vfCo{tag}Reg": f"{x.regret_combo:.1f}",
                       f"vfCo{tag}RegTr": f"{x.regret_train:.1f}", f"vfCo{tag}Part": f2(x.partial_given_train),
                       f"vfCo{tag}P": "$p<0.001$" if x.p < 0.001 else f"$p={x.p:.3f}$"})

    # ---------------- meta-models
    Mt = pd.read_csv(f"{A}/v15_meta.csv")
    rows = []
    for lab_ in ["generic", "generic + new", "training error + new", "generic + .632+ bootstrap"]:
        cells = []
        for st in ("within", "cross"):
            for co in ("internal", "external"):
                x = Mt[(Mt.features == lab_) & (Mt.setting == st) & (Mt.coll == co)]
                cells += [f2(x.rho.iloc[0]) if len(x) else "--", f2(x.regret.iloc[0]) if len(x) else "--"]
        nice = {"generic": "13 generic measures (as in Section~\\ref{sec:meta})", "generic + new": "\\quad + f-CMI, mixup and augmentation measures",
                "training error + new": "training error + f-CMI, mixup and augmentation", "generic + .632+ bootstrap": "\\quad + .632+ bootstrap (resampling)"}[lab_]
        rows.append(nice + " & " + " & ".join(cells) + " \\\\")
    open(f"{OUT}/v15_meta.tex", "w").write("\n".join(rows) + "\n")
    for lab_, tag in (("generic", "Gen"), ("generic + new", "New")):
        for st, co, t2 in (("cross", "internal", "XI"), ("cross", "external", "XE"), ("within", "internal", "WI"), ("within", "external", "WE")):
            x = Mt[(Mt.features == lab_) & (Mt.setting == st) & (Mt.coll == co)]
            if len(x):
                M2[f"vfMeta{tag}{t2}"] = f2(x.rho.iloc[0]); M2[f"vfMeta{tag}{t2}Reg"] = f2(x.regret.iloc[0])

    # ---------------- macros for the text
    SPECIAL = {"holdout20": "Holdout", "boot632": "BootSix", "boot632p": "BootSixP", "neg_hmargin_q25": "HmarginLq", "neg_hmargin_q50": "HmarginMed"}

    def key(m):
        return SPECIAL.get(m) or "".join(w.capitalize() for w in m.split("_"))
    for m, d in M.items():
        for k, v in d.items():
            M2[f"vf{key(m)}{k.capitalize()}"] = fcost(v) if k == "cost" else f2(v)
    # vs CV p-values for the resampling-type ones
    for m in ["boot632", "boot632p", "boot_loo_err", "fcmi_heldout_err"]:
        for co, tag in (("internal", "I"), ("external", "E")):
            v = V[(V.coll == co) & (V.setting == "within") & (V.family == "ALL") & (V.measure == m) & (V.ref == "cv_err")]
            if len(v):
                M2[f"vf{key(m)}P{tag}"] = "$p<0.001$" if v.p_rho.iloc[0] < 0.001 else f"$p={v.p_rho.iloc[0]:.2f}$"
                M2[f"vf{key(m)}PReg{tag}"] = "$p<0.001$" if v.p_regret.iloc[0] < 0.001 else f"$p={v.p_regret.iloc[0]:.2f}$"
    n_meas = len([m for _, ms in GROUPS for m in ms])
    M2["vfNMeasures"] = str(n_meas)
    open(f"{OUT}/v15_numbers.tex", "w").write("\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in M2.items()) + "\n")
    print(len(M2), "macros")


if __name__ == "__main__":
    main()
