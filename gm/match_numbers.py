"""Helper for the five-seed update of hand-written numbers: for every number in a TeX file, find the analysis cells
(seed-0 analysis) that round to it (also x100 for percentages/points) and print the five-seed value of the same cell.
Usage: python -m gm.match_numbers file.tex [first_line last_line]"""
from gm._root import ROOT as _ROOT, TMP as _TMP
import glob, os, re, sys
from collections import defaultdict
import numpy as np
import pandas as pd

ROOT = _ROOT
A0, A5 = f"{ROOT}/sandbox/s0/analysis", f"{ROOT}/analysis_5seed"


def index():
    idx = defaultdict(list)
    for f in glob.glob(f"{A0}/**/*.csv", recursive=True):
        rel = os.path.relpath(f, A0)
        if not os.path.exists(f"{A5}/{rel}"):
            continue
        g0 = pd.read_csv(f, header=None, dtype=str, keep_default_na=False).values
        g5 = pd.read_csv(f"{A5}/{rel}", header=None, dtype=str, keep_default_na=False).values
        if g0.shape != g5.shape:
            continue
        for (r, c), s in np.ndenumerate(g0):
            try:
                v, w = float(s), float(g5[r, c])
            except ValueError:
                continue
            if not np.isfinite(v):
                continue
            lab = f"{rel}[{g0[r, 0]}|{g0[0, c]}]"
            for sc in (1, 100):
                for d in (0, 1, 2, 3):
                    idx[(round(v * sc, d), d)].append((lab, round(w * sc, d)))
    return idx


NUM = re.compile(r"(?<![\w.\\])(-?\$?-?\d+\.\d+|\d+(?=\\%))")


def main(path, lo=1, hi=10 ** 9):
    idx = index()
    for i, line in enumerate(open(path), 1):
        if not lo <= i <= hi:
            continue
        for m in NUM.finditer(line):
            s = m.group(1).replace("$", "")
            d = len(s.split(".")[1]) if "." in s else 0
            v = float(s)
            hits = idx.get((round(v, d), d), []) + (idx.get((round(-v, d), d), []) if v > 0 else [])
            news = sorted({h[1] for h in hits})
            ctx = line[max(0, m.start() - 40):m.end() + 10].replace("\n", " ")
            flag = "" if len(news) <= 1 else " AMBIG"
            print(f"L{i} {s} -> {news[:6]}{flag} n={len(hits)} | {ctx}")
            for h in hits[:4]:
                print("      ", h)


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], *(int(x) for x in a[1:3]))
