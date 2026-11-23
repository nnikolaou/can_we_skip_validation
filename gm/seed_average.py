"""Combine the analysis outputs of the five seed sandboxes into one set of five-seed analysis files.

Every CSV under sandbox/s0..s4/analysis is read as a grid of strings. Cells that are numeric in every seed are averaged
(p-values and q-values: median over seeds); other cells must agree and are kept. Files whose rows differ between seeds
are aligned by the non-numeric cells of each row. Output: analysis_5seed/ (same layout), plus analysis_5seed/_sd/ with
the between-seed standard deviation of every averaged cell and _report.txt listing files that could not be combined.
"""
from gm._root import ROOT as _ROOT, TMP as _TMP
import glob, os, re, sys
from collections import defaultdict
import numpy as np
import pandas as pd

ROOT = _ROOT
PCOL = re.compile(r"^(p|q|p_.*|.*_p|p_perm|q_bh|pvalue|p vs.*|p_vs_.*|.*_pval)$", re.I)


def num(s):
    try:
        v = float(s)
        return v if np.isfinite(v) or s.strip().lower() in ("nan", "inf", "-inf") else None
    except (TypeError, ValueError):
        return None


def fmt(v, like):
    if like is not None and re.fullmatch(r"-?\d+", str(like).strip()) and float(v).is_integer():
        return str(int(v))
    return f"{v:.6g}"


def grid(f):
    return pd.read_csv(f, header=None, dtype=str, keep_default_na=False).values


def combine(grids):
    g0 = grids[0]
    if any(g.shape[1] != g0.shape[1] for g in grids):
        return None, None
    hdr = [" ".join(str(g0[r, c]) for r in range(min(2, len(g0)))) for c in range(g0.shape[1])]
    pc = [bool(PCOL.match(str(g0[0, c]).strip())) or bool(len(g0) > 1 and PCOL.match(str(g0[1, c]).strip())) for c in range(g0.shape[1])]
    # align rows
    def labels(g):
        return [[x if num(x) is None else None for x in row] for row in g]
    if all(g.shape == g0.shape for g in grids) and all(labels(g) == labels(g0) for g in grids[1:]):
        aligned = grids
    else:
        def keyrows(g):
            d, cnt = {}, defaultdict(int)
            for r in range(len(g)):
                k = []
                for x in g[r]:                      # leading identifier cells (stop at the first number)
                    if num(x) is not None:
                        break
                    k.append(x)
                k = tuple(k)
                cnt[k] += 1; d[k + (cnt[k],)] = g[r]
            return d
        ks = [keyrows(g) for g in grids]
        k0 = list(ks[0].keys())
        aligned = [np.array([k.get(key, np.full(g0.shape[1], "", dtype=object)) for key in k0], dtype=object) for k in ks]
        g0 = aligned[0]
    out = g0.copy().astype(object); sd = np.full(g0.shape, "", dtype=object)
    for r in range(g0.shape[0]):
        for c in range(g0.shape[1]):
            vals = [num(g[r, c]) for g in aligned if str(g[r, c]) != ""]
            if vals and all(v is not None for v in vals) and len(vals) >= 1:
                arr = np.array(vals, float)
                if np.all(arr == arr[0]) or (np.isnan(arr).all()):
                    continue
                fin = arr[np.isfinite(arr)]
                if not len(fin):
                    continue
                v = np.median(fin) if pc[c] else fin.mean()
                out[r, c] = fmt(v, g0[r, c]); sd[r, c] = f"{fin.std(ddof=1):.4g}" if len(fin) > 1 else ""
    return out, sd


def main(seeds=(0, 1, 2, 3, 4)):
    dirs = [f"{ROOT}/sandbox/s{s}/analysis" for s in seeds]
    outd = f"{ROOT}/analysis_5seed"
    files = sorted({os.path.relpath(f, dirs[0]) for f in glob.glob(f"{dirs[0]}/**/*.csv", recursive=True)})
    rep = []
    for rel in files:
        paths = [f"{d}/{rel}" for d in dirs if os.path.exists(f"{d}/{rel}")]
        os.makedirs(os.path.dirname(f"{outd}/{rel}"), exist_ok=True)
        try:
            grids = [grid(p) for p in paths]
            out, sd = combine(grids) if len(grids) > 1 else (grids[0], None)
        except Exception as e:
            out, sd = None, None
            rep.append(f"{rel}: error {e}")
        if out is None:
            pd.read_csv(paths[0], header=None, dtype=str, keep_default_na=False).to_csv(f"{outd}/{rel}", header=False, index=False)
            rep.append(f"{rel}: NOT combined (seed 0 copied); seeds found {len(paths)}")
            continue
        pd.DataFrame(out).to_csv(f"{outd}/{rel}", header=False, index=False)
        if sd is not None:
            os.makedirs(os.path.dirname(f"{outd}/_sd/{rel}"), exist_ok=True)
            pd.DataFrame(sd).to_csv(f"{outd}/_sd/{rel}", header=False, index=False)
        if len(paths) < len(dirs):
            rep.append(f"{rel}: only {len(paths)} seeds")
    # JSON results (pre-registered evaluation): numeric leaves averaged, p-values median
    import json
    for f in glob.glob(f"{dirs[0]}/*.json"):
        rel = os.path.basename(f)
        Js = [json.load(open(f"{d}/{rel}")) for d in dirs if os.path.exists(f"{d}/{rel}")]

        def comb(xs, key=""):
            x0 = xs[0]
            if isinstance(x0, dict):
                return {k: comb([x[k] for x in xs if isinstance(x, dict) and k in x], k) for k in x0}
            if isinstance(x0, list):
                return [comb([x[i] for x in xs if isinstance(x, list) and len(x) > i], key) for i in range(len(x0))]
            if isinstance(x0, (int, float)) and not isinstance(x0, bool):
                v = [float(x) for x in xs if isinstance(x, (int, float))]
                r = float(np.median(v)) if key.lower().startswith("p") else float(np.mean(v))
                return int(r) if isinstance(x0, int) and r.is_integer() else r
            return x0
        json.dump(comb(Js), open(f"{outd}/{rel}", "w"), indent=1)
        rep.append(f"{rel}: JSON averaged over {len(Js)} seeds")
    # the double-descent sweep is analysed over all five seeds directly (gm.dd_analysis), not per sandbox
    import shutil
    for f in glob.glob(f"{ROOT}/analysis/dd_*.csv"):
        shutil.copy(f, f"{outd}/{os.path.basename(f)}"); rep.append(f"{os.path.basename(f)}: taken from analysis/ (all seeds)")
    open(f"{outd}/_report.txt", "w").write("\n".join(rep))
    print(f"{len(files)} files; {len(rep)} notes")


if __name__ == "__main__":
    main(tuple(int(s) for s in sys.argv[1:]) or (0, 1, 2, 3, 4))
