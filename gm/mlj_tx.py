"""Write the two compact tables of the MLJ manuscript (mlj/tx/combos.tex, mlj/tx/poison.tex) from an analysis directory.
Usage: python -m gm.mlj_tx [analysis_dir]   (default analysis_5seed)"""
import sys
import numpy as np
import pandas as pd

A = sys.argv[1] if len(sys.argv) > 1 else "analysis_5seed"
OUT = "mlj/tx"
COLS = [("within", "internal"), ("within", "external"), ("cross", "internal"), ("cross", "external")]
UP, DN = "$^{\\uparrow}$", "$^{\\downarrow}$"


def two_hdr(f):
    d = pd.read_csv(f, header=[0, 1], index_col=0)
    return d


def arrow(adv, p):
    if p is None or not np.isfinite(p) or p >= 0.05:
        return ""
    return UP if adv > 0 else DN


def f2(x):
    return "--" if x is None or not np.isfinite(x) else f"{x:.2f}"


def combos():
    V = two_hdr(f"{A}/v10_regret.csv")
    V9 = two_hdr(f"{A}/v9_regret_summary.csv")
    T10 = pd.read_csv(f"{A}/v10_tests.csv"); T10 = T10[T10.metric == "reg"]
    T9 = pd.read_csv(f"{A}/v9_tests.csv")
    S = pd.read_csv(f"{A}/stack_summary.csv"); S = S[S.regime == "refit"]
    TS = pd.read_csv(f"{A}/stack_tests.csv"); TS = TS[TS.regime == "refit"]
    R = pd.read_csv(f"{A}/v10_tasks.csv")

    def v10(key, versus=None):
        out = []
        for st, co in COLS:
            x = V.loc[f"reg:{key}", (st, co)] if f"reg:{key}" in V.index else np.nan
            a = ""
            if versus:
                t = T10[(T10.setting == st) & (T10.coll == co) & (T10.method == key) & (T10.versus == versus)]
                if len(t):
                    a = arrow(t.adv.iloc[0], t.p.iloc[0])
            out.append(f2(x) + a)
        return out

    def gated():
        out = []
        for st, co in COLS:
            if st == "cross":
                out.append("--"); continue
            x = V9.loc["gate_ho", (st, co)]
            t = T9[(T9.setting == st) & (T9.coll == co) & (T9.method == "gate_ho") & (T9.versus == "E_all")]
            out.append(f2(x) + (arrow(t.mean_adv.iloc[0], t.p.iloc[0]) if len(t) else ""))
        return out

    def stack(val, col):
        out = []
        for st, co in COLS:
            s = S[(S.setting == st) & (S.coll == co) & (S.validator == val)]
            x = s[col].iloc[0]
            a = ""
            if col in ("stack", "tb_meta"):
                t = TS[(TS.setting == st) & (TS.coll == co) & (TS.validator == val) & (TS.method == col) & (TS.versus == "val")]
                if len(t):
                    a = arrow(t.adv.iloc[0], t.p.iloc[0])
            out.append(f2(x) + a)
        return out

    def short(val):
        return [f2(R[(R.setting == st) & (R.coll == co)][f"val_{val}_refit"].mean()) for st, co in COLS]

    rows = [("\\multicolumn{5}{@{}l}{\\emph{Training-data-only (no validation)}}", None),
            ("training error (reference)", v10("train_err")),
            ("meta-model on 13 measure ranks (LightGBM)", v10("meta")),
            ("\\quad + capacity-path (knee) features", v10("meta_set", "meta")),
            ("\\quad trained with group-DRO reweighting", v10("dro", "meta")),
            ("\\quad with similarity-weighted training datasets", v10("sim", "meta")),
            ("\\quad regime-gated experts (hold-out gate)$^{a}$", gated()),
            ("training error + knee distance", v10("knee_fit", "train_err")),
            ("spectral meta-learner (unsupervised)", v10("sml", "train_err")),
            ("\\midrule", None),
            ("\\multicolumn{5}{@{}l}{\\emph{Measures combined with validation}}", None),
            ("20\\% hold-out alone (reference)", stack("ho", "val")),
            ("\\quad stacked with the 13 measures", stack("ho", "stack")),
            ("\\quad near-ties broken by the meta-model", stack("ho", "tb_meta")),
            ("\\quad validating only the meta-model's top 3$^{b}$", short("ho")),
            ("5-fold CV alone (reference)", stack("cv", "val")),
            ("\\quad stacked with the 13 measures", stack("cv", "stack")),
            ("\\quad near-ties broken by the meta-model", stack("cv", "tb_meta")),
            ("\\quad validating only the meta-model's top 3$^{b}$", short("cv"))]
    lines = []
    for name, vals in rows:
        if vals is None:
            lines.append(name if name == "\\midrule" else name + " \\\\")
        else:
            lines.append(name + " & " + " & ".join(vals) + " \\\\")
    open(f"{OUT}/combos.tex", "w").write("\n".join(lines) + "\n")
    # numbers quoted in the caption
    e = V9.loc["E_all"]
    kf = R.groupby(["setting"]).kfrac.mean()
    print("caption a: pooled baseline", e[("within", "internal")], e[("within", "external")], " b: cost W/X", kf.round(3).to_dict())


def poison():
    src = open("paper/tables/poison.tex").read().split("\\midrule")[0].split("\n")
    keep = {"Clean validation set": "clean validation set (reference)", "5-fold CV": "5-fold CV", "20\\% hold-out": "20\\% hold-out",
            "OOB": "OOB error (random forests)", "Training error &": "training error", "Meta-model": "meta-model (trained on clean data)",
            "Training error + memorisation": "training error + memorisation"}
    out = []
    for k, v in keep.items():
        ln = [s for s in src if s.startswith(k.rstrip(" &")) and (k.endswith("&") is False or s.split(" & ")[0] == k.rstrip(" &"))]
        out.append(v + " & " + ln[0].split(" & ", 1)[1])
    open(f"{OUT}/poison.tex", "w").write("\n".join(out) + "\n")


if __name__ == "__main__":
    combos(); poison()
    print(open(f"{OUT}/combos.tex").read()); print(open(f"{OUT}/poison.tex").read())
