"""Bold the best value(s) per metric per comparison in LaTeX table bodies (and the corresponding method label).

Spec keys
  mode      "col": best down each listed column, within row groups (method = row label, bolded too)
            "row": best across listed columns within each row (method = column header; optional name cells bolded)
  cols      col mode: {col_index: "max"|"min"}; row mode: list of (list_of_col_indices, "max"|"min")
  names     row mode: {value_col: name_col} -- bold the name cell that belongs to a winning value cell
  exclude   substrings; rows whose label contains one are shown but not compared (references, oracles, subsets)
  breaks    substrings; a row whose label contains one starts a new comparison group
Cell 0 is the row label. Rows that are \\multicolumn headers or end with \\midrule also delimit groups.
Ties (equal displayed values) are all bolded. Cells that are composite ("a / b", "a $\\to$ b") are ignored.
"""
import re

NUM = re.compile(r"^(\s*(?:\\quad\s*)?)(\$?)(-?\d+(?:\.\d+)?)(\$?)(.*)$", re.S)


def split_row(line):
    if "\\\\" not in line:
        return None
    body, tail = line.split("\\\\", 1)
    cells = re.split(r"(?<!\\)&", body)
    return cells, tail


def value(cell):
    c = cell.strip()
    if not c or "/" in c or "\\to" in c or c.startswith("--"):
        return None
    m = NUM.match(c)
    if not m:
        return None
    return float(m.group(3))


def bold_cell(cell):
    m = re.match(r"^(\s*(?:\\quad\s*)?)(\$(-?\d+(?:\.\d+)?)\$|(-?\d+(?:\.\d+)?))(.*)$", cell, re.S)
    if not m:
        return cell
    lead, whole, mathnum, plainnum, rest = m.groups()
    core = f"$\\mathbf{{{mathnum}}}$" if mathnum is not None else f"\\textbf{{{plainnum}}}"
    return f"{lead}{core}{rest}"


def bold_label(cell):
    m = re.match(r"^(\s*(?:\\quad\s*)?)(.*?)(\s*)$", cell, re.S)
    lead, txt, trail = m.groups()
    if not txt or txt.startswith("\\textbf"):
        return cell
    return f"{lead}\\textbf{{{txt}}}{trail}"


def process(text, spec):
    lines = text.split("\n")
    rows = []          # (line_index, cells, tail)
    groups, cur = [], []
    for i, ln in enumerate(lines):
        s = ln.strip()
        if not s or s.startswith("\\multicolumn") or s.startswith("\\midrule") or s.startswith("%"):
            if cur:
                groups.append(cur)
            cur = []
            continue
        sp = split_row(ln)
        if sp is None:
            continue
        cells, tail = sp
        label = cells[0]
        if any(b in label for b in spec.get("breaks", [])) and cur:
            groups.append(cur)
            cur = []
        cur.append([i, cells, tail])
        if "\\midrule" in tail and spec.get("tailbreak", True):
            groups.append(cur)
            cur = []
    if cur:
        groups.append(cur)
    excl = spec.get("exclude", [])
    for g in groups:
        if spec["mode"] == "col":
            cand = [r for r in g if not any(e in r[1][0] for e in excl)]
            if len(cand) < 2:
                continue
            for c, d in spec["cols"].items():
                vals = [(value(r[1][c]) if c < len(r[1]) else None) for r in cand]
                ok = [v for v in vals if v is not None]
                if len(ok) < 2:
                    continue
                best = max(ok) if d == "max" else min(ok)
                if all(v == best for v in ok):
                    continue
                for r, v in zip(cand, vals):
                    if v is not None and v == best:
                        r[1][c] = bold_cell(r[1][c])
                        r.append("win")
            for r in cand:
                if "win" in r[3:]:
                    r[1][0] = bold_label(r[1][0])
        else:
            for r in g:
                if any(e in r[1][0] for e in excl):
                    continue
                for cs, d in spec["cols"]:
                    vals = [(value(r[1][c]) if c < len(r[1]) else None) for c in cs]
                    ok = [v for v in vals if v is not None]
                    if len(ok) < 2:
                        continue
                    best = max(ok) if d == "max" else min(ok)
                    if all(v == best for v in ok):
                        continue
                    for c, v in zip(cs, vals):
                        if v is not None and v == best:
                            r[1][c] = bold_cell(r[1][c])
                            nc = spec.get("names", {}).get(c)
                            if nc is not None:
                                r[1][nc] = bold_label(r[1][nc])
    for g in groups:
        for r in g:
            lines[r[0]] = "&".join(r[1]) + "\\\\" + r[2]
    return "\n".join(lines)


HI, LO = "max", "min"
REF = ["(reference)", "oracle"]
SPECS = {
    # ---- main paper
    "tables/vscv.tex": dict(mode="row", cols=[([1, 4, 7, 10], HI), ([2, 5, 8, 11], LO)], names={4: 3, 5: 3, 7: 6, 8: 6}),
    "tables/v5_detector.tex": dict(mode="col", cols={1: HI, 2: HI, 4: HI, 5: HI}),
    "tables/v2_fixedloss.tex": dict(mode="col", cols={1: HI, 2: HI}),
    "tx/combos.tex": dict(mode="col", cols={1: LO, 2: LO, 3: LO, 4: LO}, breaks=["20\\% hold-out alone", "5-fold CV alone"]),
    "tables/v8_norefit.tex": dict(mode="col", cols={c: LO for c in range(1, 7)}),
    "tables/v15_main.tex": dict(mode="col", cols={1: HI, 2: LO, 3: HI, 4: LO, 5: HI, 6: LO}, exclude=["reference"]),
    "tx/poison.tex": dict(mode="col", cols={1: HI, 2: LO, 3: HI, 4: LO, 5: HI, 6: LO, 7: HI, 8: LO}, exclude=["clean validation", "OOB"]),
    # ---- supplement
    "tables/v15_family.tex": dict(mode="col", cols={c: HI for c in range(1, 10)}, exclude=["reference"]),
    "tables/v15_meta.tex": dict(mode="col", cols={1: HI, 2: LO, 3: HI, 4: LO, 5: HI, 6: LO, 7: HI, 8: LO}),
    "tables/best_single.tex": dict(mode="row", cols=[([2, 4, 6], HI), ([3, 5], LO)], names={2: 1, 3: 1}),
    "tables/v2_pmlb_best.tex": dict(mode="row", cols=[([2, 4, 6], HI), ([3, 5], LO)], names={2: 1, 3: 1}),
    "tables/v2_baselines.tex": dict(mode="col", cols={1: HI, 2: HI, 3: LO, 4: HI, 5: LO}, exclude=REF),
    "tables/seeds_norefit.tex": dict(mode="row", cols=[([1, 2, 3, 4, 5], LO)]),
    "tables/regimes.tex": dict(mode="row", cols=[([3, 4, 5, 6, 7], HI)]),
    "tables/meta_rho.tex": dict(mode="row", cols=[(list(range(1, 10)), HI)]),
    "tables/v3_rule.tex": dict(mode="col", cols={c: HI for c in range(1, 10)}),
    "tables/v3_fidelity.tex": dict(mode="col", cols={1: LO, 2: LO, 3: LO, 4: LO, 5: LO, 6: LO}),
    "tables/v5_zoo.tex": dict(mode="col", cols={1: HI, 2: LO, 4: LO, 5: HI, 6: HI}),
    "tables/poison.tex": dict(mode="col", cols={1: HI, 2: LO, 3: HI, 4: LO, 5: HI, 6: LO, 7: HI, 8: LO},
                              exclude=["Clean validation", "OOB", "Exact LOO"]),
    "tables/stack.tex": dict(mode="col", cols={1: LO, 2: LO, 3: LO, 4: LO}),
    "tables/stack_poison.tex": dict(mode="col", cols={c: LO for c in range(1, 9)}, exclude=["clean validation"]),
    "tables/full_ci.tex": dict(mode="col", cols={1: HI, 3: HI, 4: LO}),
    "tables/v5_boot.tex": dict(mode="col", cols={1: HI, 2: LO, 3: HI, 4: LO}),
    "tables/v5_cnn.tex": dict(mode="col", cols={1: HI, 2: LO, 3: HI, 4: HI}),
    "tables/v3_large.tex": dict(mode="col", cols={1: HI, 2: LO, 3: HI, 4: HI}),
    "tables/v3_reg.tex": dict(mode="row", cols=[([3, 4, 5, 6, 7, 8], HI)]),
    "tables/v4_probe.tex": dict(mode="row", cols=[([1, 2], HI), ([3, 4], HI), ([5, 6], HI), ([7, 8], HI), ([9, 10], HI)]),
    "tables/v2_noise.tex": dict(mode="col", cols={1: HI, 2: HI, 3: HI}),
    "tables/v2_shift.tex": dict(mode="col", cols={1: HI, 2: HI}),
    "tables/v3_hardshift.tex": dict(mode="col", cols={1: HI, 2: HI, 4: LO, 5: LO}),
    "tables/combos.tex": dict(mode="row", cols=[(list(range(1, 8)), HI)]),
    "tables/v9_main.tex": dict(mode="col", cols={1: LO, 2: LO, 3: LO, 4: LO}, exclude=["oracle"]),
    "tables/v9_gate.tex": dict(mode="col", cols={1: LO, 2: LO, 3: LO, 4: LO}, exclude=["oracle", "hold-out (refit)", "tasks"]),
    "tables/v10.tex": dict(mode="col", cols={c: (HI if c <= 4 else LO) for c in range(1, 9)}, breaks=["20\\% hold-out"], tailbreak=False),
    "tables/v10abst.tex": dict(mode="row", cols=[([4, 5, 6, 7, 8], LO)]),
    "tables/meta_regret.tex": dict(mode="row", cols=[([2, 3, 4, 5], LO), ([7, 8, 9], HI)]),
    "tables/meta_regimes.tex": dict(mode="row", cols=[([2, 4, 6], HI), ([3, 5, 7], LO)]),
    "tables/v2_lodo.tex": dict(mode="row", cols=[([2, 3, 4, 5], HI), ([7, 8, 9], HI)]),
    "tables/v6_cnnfl.tex": dict(mode="col", cols={1: HI, 2: HI}),
    "tables/dd_main.tex": dict(mode="col", cols={c: HI for c in range(1, 7)}, exclude=["gap-variance share"]),
    "tables/dd_rho_noise.tex": dict(mode="col", cols={c: HI for c in range(1, 13)}, exclude=["gap-variance share"]),
    "tables/dd_regret.tex": dict(mode="col", cols={c: LO for c in range(1, 13)}),
    "tables/regime_split.tex": dict(mode="col", cols={1: HI, 2: HI, 4: HI, 5: HI}, exclude=["tasks", "gap-variance share"]),
}


def bold_file(path, text=None):
    text = open(path).read() if text is None else text
    spec = SPECS.get(path)
    return process(text, spec) if spec else text
