"""Show seed-0 vs five-seed values of an analysis file side by side: python -m gm.seed_diff file.csv [pandas query] [cols]"""
import sys, pandas as pd
f = sys.argv[1]
a = pd.read_csv(f"sandbox/s0/analysis/{f}"); b = pd.read_csv(f"analysis_5seed/{f}")
q = sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] else None
cols = sys.argv[3].split(",") if len(sys.argv) > 3 else None
if q:
    m = a.query(q).index; a, b = a.loc[m], b.loc[m]
if cols:
    keep = [c for c in a.columns if not pd.api.types.is_numeric_dtype(a[c])][:3] + cols
    a, b = a[keep], b[keep]
num = [c for c in a.columns if pd.api.types.is_numeric_dtype(a[c])]
out = a.copy().astype(object)
for c in num:
    out[c] = [f"{x:.3g}>{y:.3g}" if pd.notna(x) and abs(x - y) > 1e-9 else (f"{x:.3g}" if pd.notna(x) else "") for x, y in zip(a[c], b[c])]
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30); pd.set_option("display.max_rows", 200)
print(out.to_string())
