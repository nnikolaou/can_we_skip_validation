"""Supplement tables 'task regimes' and 'family-controlled associations' with every measure.
  tb/regimes_all.tex  mean rho of every measure in task regimes (original collection, five seeds; heatmap_tasks.csv + task_meta)
  tb/cond_all.tex     each measure's strongest family-controlled association with a task property (q <= 0.10)"""
from gm._root import ROOT as _ROOT, TMP as _TMP
import numpy as np, pandas as pd
from .fig_heatmap_all import NAME, DROP
from .combo_full import MULTI
from .coverage import GROUP

R = _ROOT
REG = [("All tasks", lambda t: np.ones(len(t), bool)), ("Label noise $\\le$5\\%", lambda t: t.true_label_noise <= 0.05),
       ("Label noise $\\ge$20\\%", lambda t: t.true_label_noise >= 0.20), ("Interpolating $<$25\\%", lambda t: t.frac_interpolating < 0.25),
       ("Interpolating $\\ge$50\\%", lambda t: t.frac_interpolating >= 0.5), ("$n\\le500$", lambda t: t.n <= 500),
       ("$n\\ge1500$", lambda t: t.n >= 1500), ("Real data", lambda t: t.source == "real"), ("Synthetic data", lambda t: t.source != "real")]
PROP = {"log_n": "$\\log n$", "log_n_over_d": "$\\log(n/d)$", "n_classes": "classes", "intrinsic_dim": "intrinsic dim.", "fisher_f1": "Fisher ratio F1",
        "n1_boundary": "boundary fraction N1", "linear_train_err": "linear separability", "true_label_noise": "label noise",
        "frac_interpolating": "frac.\\ interpolating", "median_train_err": "median training error", "min_test_err": "best test error",
        "test_err_spread": "test-error spread", "log_median_params_per_n": "params per sample"}


def nm(m):
    return NAME[m].replace("%", "\\%") + ("$^{r}$" if m in MULTI or m == "cons_task" else "")


def order():
    o = []
    for g, ms in GROUP:
        for m in ms.split():
            o.append("cons_task" if m == "consensus_v2" else m)
    return o


def main():
    T = pd.read_csv(f"{R}/analysis_5seed/allm/heatmap_tasks.csv"); T = T[(T.setting == "within") & ~T.measure.isin(DROP) & (T.family != "cnn")]
    tm = pd.read_csv(f"{R}/analysis_5seed/task_meta.csv")
    T = T.merge(tm, on=["dataset", "family"], how="left")
    tasks = T.drop_duplicates(["dataset", "family"])
    head = " & ".join(str(int(np.asarray(f(tasks), bool).sum())) for _, f in REG)
    L = ["tasks & " + head + " \\\\", "\\midrule"]
    ordm = [m for m in order() if m in set(T.measure)]
    for m in ordm:
        h = T[T.measure == m]
        cells = []
        for _, f in REG:
            x = h[np.asarray(f(h), bool)]
            cells.append("--" if len(x) < 5 else f"{x.rho.mean():.2f}")
        L.append(nm(m) + " & " + " & ".join(cells) + " \\\\")
    open(f"{R}/mlj/tb/regimes_all.tex", "w").write("\n".join(L) + "\n")
    C = pd.read_csv(f"{R}/analysis_5seed/allm/conditional_partial_all.csv")
    C = C[(C.q_bh <= 0.10) & ~C.measure.isin(DROP)]
    C = C.loc[C.groupby("measure").partial_rho.apply(lambda x: x.abs().idxmax())]
    rank = {m: i for i, m in enumerate(order())}
    C = C.sort_values("measure", key=lambda s: s.map(lambda m: rank.get(m, 999)))
    L = [f"{nm(r.measure)} & {PROP.get(r.meta_feature, r.meta_feature)} & {r.partial_rho:+.2f} & {int(r.n_tasks)} & {r.p_perm:.3f} & {r.q_bh:.3f} \\\\"
         for r in C.itertuples()]
    open(f"{R}/mlj/tb/cond_all.tex", "w").write("\n".join(L) + "\n")
    print(len(ordm), len(C))


if __name__ == "__main__":
    main()
