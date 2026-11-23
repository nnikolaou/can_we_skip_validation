"""Five-seed averaging and LaTeX for the full-measure-set reruns of the Section 8.3 schemes (gm.combo_schemes_full).
For each feature set (free, all): the analysis files of sandbox/f{S}_{set}/analysis are combined over seeds exactly as in
gm.seed_average (numeric cells averaged, p-values median) into analysis_5seed/schemes_full/{set}/, and the rows of
Table "Further combination schemes" (gm.mlj_tx.combos) are rebuilt from them.
  mlj/tb/combos_full.tex   blocks of rows: the 13 measures defined for every family (reference), all training-data-only
                           measures, + refit-based measures; four columns W int./ext., X int./ext.
  mlj/tables/combos_full_numbers.tex   macros \\csf* (selected regrets quoted in the text)"""
from gm._root import ROOT as _ROOT, TMP as _TMP
import os, glob
import numpy as np, pandas as pd
from .seed_average import grid, combine
from . import mlj_tx

R = _ROOT
FILES = ["v10_regret.csv", "v10_rho.csv", "v10_tests.csv", "v10_tasks.csv", "v10_abstain.csv", "v9_regret_summary.csv", "v9_tests.csv",
         "v9_gate_by_regime.csv", "v9_rho_summary.csv", "v9_tasks.csv", "stack_summary.csv", "stack_tests.csv",
         "stack_poison_summary.csv", "stack_poison_tests.csv"]


def average(fset):
    outd = f"{R}/analysis_5seed/schemes_full/{fset}"; os.makedirs(outd, exist_ok=True)
    dirs = sorted(glob.glob(f"{R}/sandbox/f[0-9]_{fset}/analysis"))
    for rel in FILES:
        paths = [f"{d}/{rel}" for d in dirs if os.path.exists(f"{d}/{rel}")]
        if not paths:
            continue
        grids = [grid(p) for p in paths]
        out, _ = combine(grids) if len(grids) > 1 else (grids[0], None)
        if out is None:
            raise RuntimeError(f"{rel} could not be combined for {fset}")
        pd.DataFrame(out).to_csv(f"{outd}/{rel}", header=False, index=False)
    return len(dirs)


def rows_for(A):
    mlj_tx.A = A; mlj_tx.OUT = _TMP
    os.makedirs(mlj_tx.OUT, exist_ok=True)
    mlj_tx.combos()
    return open(f"{mlj_tx.OUT}/combos.tex").read().strip().split("\n")


def main():
    blocks = {"first": rows_for(f"{R}/analysis_5seed")}
    ns = {}
    for fset in ("free", "all"):
        ns[fset] = average(fset)
        blocks[fset] = rows_for(f"{R}/analysis_5seed/schemes_full/{fset}")
    head = {"first": "The 13 measures defined for every family",
            "free": "Every training-data-only measure", "all": "Every measure, including the refit-based ones"}
    L = []
    for fset in ("free", "all"):              # the reference block of the 13 measures is not printed
        L.append(f"\\multicolumn{{5}}{{@{{}}l}}{{\\textbf{{{head[fset]}}}}} \\\\")
        for ln in blocks[fset]:
            ln = ln.replace("13 measure ranks", "measure ranks").replace("with the 13 measures", "with the measures")
            if ln.startswith("\\multicolumn{5}{@{}l}{\\emph{"):
                ln = ln.replace("\\emph{", "\\emph{\\quad ")
            L.append(ln)
        if fset != "all":
            L.append("\\midrule")
    open(f"{R}/mlj/tb/combos_full.tex", "w").write("\n".join(L) + "\n")
    # macros: regret of selected rows per block and column
    D = {}
    cols = ["WI", "WE", "XI", "XE"]
    def cell(block, start):
        ln = [l for l in blocks[block] if l.startswith(start)]
        if not ln:
            return ["--"] * 4
        return [c.split("$")[0].strip().replace("\\textbf{", "").replace("}", "") for c in ln[0].rstrip(" \\").split(" & ")[1:]]
    names = {"tr": "training error (reference)", "meta": "meta-model on", "knee": "\\quad + capacity-path", "dro": "\\quad trained with group-DRO",
             "sim": "\\quad with similarity", "gate": "\\quad regime-gated", "sml": "spectral meta-learner",
             "hostack": None, "cvstack": None}
    for b, B in (("first", "First"), ("free", "Free"), ("all", "All")):
        for k, st in names.items():
            if st is None:
                continue
            for c, v in zip(cols, cell(b, st)):
                D[f"csf{B}{k.capitalize()}{c}"] = v
        lines = blocks[b]
        idx_ho = [i for i, l in enumerate(lines) if l.startswith("20\\% hold-out alone")][0]
        idx_cv = [i for i, l in enumerate(lines) if l.startswith("5-fold CV alone")][0]
        for tag, i in (("Ho", idx_ho), ("Cv", idx_cv)):
            for off, nm in ((0, "Alone"), (1, "Stack"), (2, "Tie"), (3, "Short")):
                vals = [c.split("$")[0].strip().replace("\\textbf{", "").replace("}", "") for c in lines[i + off].rstrip(" \\").split(" & ")[1:]]
                for c, v in zip(cols, vals):
                    D[f"csf{B}{tag}{nm}{c}"] = v
    open(f"{R}/mlj/tables/combos_full_numbers.tex", "w").write("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in D.items()))
    print(ns); print(open(f"{R}/mlj/tb/combos_full.tex").read())


if __name__ == "__main__":
    main()
