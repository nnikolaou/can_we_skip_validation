"""Rebuild the detailed scheme tables of the supplement (v9, v9 gate, v10, v10 abstain, stack, stack poison) from the
five-seed averages of the every-measure runs (analysis_5seed/schemes_full/{free,all}); writes mlj/tb/sch_<set>_<name>.tex
and mlj/tables/sch_numbers.tex (v9 macros of the training-data-only set, as \\renewcommand)."""
from gm._root import ROOT as _ROOT, TMP as _TMP
import os, sys, re, importlib
R = _ROOT
sys.path.insert(0, f"{R}/paper")


def build(fset):
    import make_tables as mt
    importlib.reload(mt)
    mt.A = f"{R}/analysis_5seed/schemes_full/{fset}"; mt.OUT = f"{_TMP}/sch_{fset}"; os.makedirs(mt.OUT, exist_ok=True)
    M = mt.t_v9(); mt.t_v10(); mt.t_stack()
    for nm in ("v9_main", "v9_gate", "v10", "v10abst", "stack", "stack_poison"):
        p = f"{mt.OUT}/{nm}.tex"
        if os.path.exists(p):
            t = open(p).read().replace("13 measure ranks", "measure ranks").replace("validator + 13 measures", "validator + measures") \
                .replace("Rank average of the 13 measures", "Rank average of all measures")
            from gm import boldify
            key = {"v9_main": "tables/v9_main.tex", "v9_gate": "tables/v9_gate.tex", "v10": "tables/v10.tex", "v10abst": "tables/v10abst.tex",
                   "stack": "tables/stack.tex", "stack_poison": "tables/stack_poison.tex"}[nm]
            t = boldify.process(t, boldify.SPECS[key])
            open(f"{R}/mlj/tb/sch_{fset}_{nm}.tex", "w").write(t)
    return M


if __name__ == "__main__":
    M = build("free"); build("all")
    v = open(_TMP + "/sch_free/v9_numbers.tex").read()
    v = v.replace("\\newcommand", "\\renewcommand")
    open(f"{R}/mlj/tables/sch_numbers.tex", "w").write(v)
    print(sorted(os.listdir(_TMP + "/sch_free")))
