"""Five-seed re-analysis. For a training seed S in 1..4, build sandbox/sS/: a copy of the working tree in which every
results directory holds the seed-S models of the stochastic families (random forests, gradient boosting, MLPs, CNNs)
and the original models of the deterministic families (logistic regression, SVM, k-NN, kernel ridge, decision tree),
with exactly the columns of the original files. Then run the whole analysis pipeline inside the sandbox, so that every
analysis table exists once per seed. `gm.seed_average` combines them.

Usage: python -m gm.seed_sandbox build S | run S [step ...]
"""
from gm._root import ROOT as _ROOT, TMP as _TMP
import glob, os, shutil, subprocess, sys
import pandas as pd

ROOT = _ROOT
STO = ("__rf", "__gbm", "__mlp", "__cnn", "__mlp_fixedloss", "__cnn_fixedloss")
SEEDS2 = "results_seeds2"


def seed_dirs(S):
    """results dir -> list of seed-S source dirs (searched in order)."""
    s = f"_s{S}"
    m = {"results": [f"results_seeds/orig{s}"], "results_addon": [f"results_seeds/orig{s}"],
         "results_pmlb": [f"results_seeds/pmlb{s}"], "results_external": [f"results_seeds/ext{s}"],
         "results_v8": [f"results_seeds/v8{s}"], "results_v7": [f"results_seeds/v7{s}"]}
    for d in ("v16", "v16_fixedloss", "v16_noise", "v16_cnn", "v16_cnn_fixedloss", "v16_poison"):
        m[f"results_{d}"] = [f"{SEEDS2}/{d}{s}"]
    for d in ("noise", "fixedloss", "fidelity", "fidelity2", "fidelity_large", "large", "hardshift", "probe", "resplit", "poison",
              "v9", "cnn", "cnn_fixedloss", "v7_cnn", "reg", "v15", "v15_cnn"):
        m[f"results_{d}"] = [f"{SEEDS2}/{d}{s}"]
    return m


def stochastic(fname):
    b = os.path.basename(fname)
    return b.endswith(".csv") and any(b[:-4].endswith(t) for t in STO)


def build(S):
    sb = f"{ROOT}/sandbox/s{S}"
    os.makedirs(sb, exist_ok=True)
    for name in ("gm", "data", "benchmark", "data_meta.csv", "results_seed1", "results_seed2", "results_seeds", "results_smoke",
                 "results_dd", "results_dd_v16", SEEDS2):
        dst = f"{sb}/{name}"
        if not os.path.exists(dst) and os.path.exists(f"{ROOT}/{name}"):
            os.symlink(f"{ROOT}/{name}", dst)
    for name in ("analysis", "paper"):
        if not os.path.exists(f"{sb}/{name}"):
            shutil.copytree(f"{ROOT}/{name}", f"{sb}/{name}", symlinks=True)
    report = []
    for rd, srcs in seed_dirs(S).items():
        out = f"{sb}/{rd}"
        os.makedirs(out, exist_ok=True)
        n_seed = n_missing = 0
        for f in sorted(glob.glob(f"{ROOT}/{rd}/*.csv")):
            b = os.path.basename(f); dst = f"{out}/{b}"
            if not stochastic(f):
                if not os.path.exists(dst):
                    shutil.copy(f, dst)
                continue
            if S == 0:
                if not os.path.exists(dst):
                    shutil.copy(f, dst)
                continue
            src = next((f"{ROOT}/{s}/{b}" for s in srcs if os.path.exists(f"{ROOT}/{s}/{b}")), None)
            if src is None:
                n_missing += 1
                shutil.copy(f, dst)          # fall back to seed 0 (reported)
                continue
            cols = pd.read_csv(f, nrows=0).columns
            d = pd.read_csv(src)
            d = d.reindex(columns=cols)
            if "seed" in d:
                d["seed"] = S
            d.to_csv(dst, index=False); n_seed += 1
        report.append((rd, n_seed, n_missing))
    # model zoo: seed-S zoo file
    os.makedirs(f"{sb}/results_zoo", exist_ok=True)
    z = f"{ROOT}/results_zoo/zoo_s{S}.csv" if S else f"{ROOT}/results_zoo/zoo.csv"
    shutil.copy(z if os.path.exists(z) else f"{ROOT}/results_zoo/zoo.csv", f"{sb}/results_zoo/zoo.csv")
    report.append(("results_zoo", int(os.path.exists(z)), int(not os.path.exists(z))))
    for r in report:
        print(f"{r[0]:24s} seed files {r[1]:4d}  missing (seed 0 used) {r[2]:4d}")
    return report


PIPE = [
    "gm.meta", "gm.analyze", "gm.analyze_extra", "gm.nn_interpolating",
    *[f"gm.metamodel {p}" for p in ("mlp", "svm", "krr", "logreg", "knn", "tree", "rf", "gbm", "shared", "cross")],
    "CONCAT", "gm.metamodel_analysis", "gm.metamodel_conditions", "gm.metamodel_interpret",
    "gm.decomposition", "gm.v2_analysis", "gm.fidelity_analysis", "gm.simple_rule", "SMALL_TREE=1 gm.simple_rule",
    "gm.large_analysis", "gm.v3_analysis", "gm.shap_analysis", "gm.partial_check", "gm.v4_probe_analysis",
    "gm.zoo analyse", "gm.detector_free", "gm.stats_v5", "gm.v5_cnn", "gm.hpo_analysis",
    "gm.prereg evaluate", "gm.theory_rank", "gm.search_measures", "gm.v7_analysis", "gm.v8_analysis", "gm.v8_tuning_compare",
    "gm.v9_analysis", "gm.vscv_analysis", "gm.poison_analysis", "gm.v10_analysis", "gm.stack_analysis", "gm.regime_analysis", "gm.v15_analysis", "gm.v16_analysis", "gm.v16_combos"]


def run(S, steps=None):
    sb = f"{ROOT}/sandbox/s{S}"
    log = open(f"{sb}/pipeline.log", "a")
    for st in (steps or PIPE):
        if st == "CONCAT":
            fs = glob.glob(f"{sb}/analysis/meta_parts/*.csv")
            pd.concat([pd.read_csv(f) for f in fs]).to_csv(f"{sb}/analysis/metamodel_lodo.csv", index=False)
            continue
        env = dict(os.environ, PYTHONPATH=sb)
        parts = st.split()
        while "=" in parts[0]:
            k, v = parts.pop(0).split("="); env[k] = v
        cmd = [sys.executable, "-m"] + parts
        log.write(f"\n===== {st}\n"); log.flush()
        r = subprocess.run(cmd, cwd=sb, env=env, stdout=log, stderr=subprocess.STDOUT)
        log.write(f"===== exit {r.returncode}\n"); log.flush()
        print(st, "exit", r.returncode, flush=True)


if __name__ == "__main__":
    what, S = sys.argv[1], int(sys.argv[2])
    if what == "build":
        build(S)
    else:
        run(S, sys.argv[3:] or None)
