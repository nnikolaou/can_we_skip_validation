"""Re-run the further combination schemes of Section 8.3 (gm.v9_analysis: learning to rank, regime-gated experts,
measure-guided hold-out; gm.v10_analysis: capacity-path features, abstain-or-validate / shortlist, DRO and
similarity-weighted meta-learning, spectral meta-learner; gm.stack_analysis part A: stacking with a validator and
near-tie breaking) with the FULL measure set in place of the 13 generic measures.

Feature sets (the cross-family sets of gm.combo_full: every measure available for > 80% of the internal candidates)
  free  every training-data-only measure needing at most one extra fit (20 measures)
  all   free + refit-based measures (prequential code length, reconstruction, change sets, memorisation and data values,
        f-CMI and its bound, V2 variants, consensus criterion per task and per dataset)
Per training seed S a sandbox sandbox/f{S}_{set} links the seed-S sandbox (results of that seed), with its own copy of
analysis/, and the scripts run there with GM_FEATLIST (feature names, read by gm.prereg) and GM_FULLFEAT (per-candidate
values, merged by gm.v8_analysis.data). Refit regime only: the measures of the 80% models (no-refit regime) exist only for
the measures of the original runs (gm.v8_measures).
Usage: python -m gm.combo_schemes_full prep S   |   python -m gm.combo_schemes_full summary
"""
from gm._root import ROOT as _ROOT, TMP as _TMP
import os, sys, glob, shutil, subprocess
import numpy as np, pandas as pd
from .combo_full import frames, RESAMP, MULTI, NONMEAS
from .coverage import META

R = _ROOT
SB = f"{R}/sandbox"


def feature_lists(fr, M):
    I = fr["internal"]
    cand = [m for m in M if m not in RESAMP and m not in NONMEAS and not m.startswith("t_") and m not in META]
    elig = [m for m in cand if m in I and I[m].notna().mean() > 0.8]
    from .prereg import GENERIC, RESAMPLING
    gen13 = [m for m in GENERIC if m not in RESAMPLING]
    free = gen13 + [m for m in elig if m not in MULTI and m not in gen13]
    allf = free + [m for m in elig if m in MULTI] + ["cons_task", "cons_ds"]
    return free, allf


def prep(S):
    fr, M = frames(S)
    free, allf = feature_lists(fr, M)
    F = pd.concat([fr["internal"], fr["external"]], ignore_index=True)
    cols = ["dataset", "family", "config_id"] + [c for c in allf if c in F]
    os.makedirs(f"{R}/analysis_5seed/schemes_full", exist_ok=True)
    path = f"{R}/analysis_5seed/schemes_full/feat_s{S}.csv"
    F[cols].to_csv(path, index=False)
    for name, fs in (("free", free), ("all", allf)):
        d = f"{SB}/f{S}_{name}"
        if not os.path.isdir(d):
            os.makedirs(d)
            src = f"{SB}/s{S}"
            for x in os.listdir(src):
                if x == "analysis" or x.endswith(".log"):
                    continue
                os.symlink(os.path.realpath(f"{src}/{x}") if os.path.islink(f"{src}/{x}") else f"{src}/{x}", f"{d}/{x}")
            shutil.copytree(f"{src}/analysis", f"{d}/analysis", symlinks=True)
        open(f"{d}/featlist.txt", "w").write(",".join(fs))
        open(f"{d}/fullfeat.txt", "w").write(path)
    print(S, len(free), len(allf), flush=True)


def summary():
    rows = []
    for d in sorted(glob.glob(f"{SB}/f*_*")):
        S, name = os.path.basename(d)[1:].split("_")
        for f, tag in (("v10_tasks.csv", "v10"), ("v9_tasks.csv", "v9"), ("stack_tasks.csv", "stack")):
            p = f"{d}/analysis/{f}"
            if os.path.exists(p):
                x = pd.read_csv(p); x["seed"] = int(S); x["fset"] = name; x["src"] = tag; rows.append(x)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


if __name__ == "__main__":
    if sys.argv[1] == "prep":
        prep(int(sys.argv[2]))
