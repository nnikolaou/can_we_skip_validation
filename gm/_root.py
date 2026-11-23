"""Repository root and scratch directory used by the analysis scripts.

ROOT defaults to the repository root (the parent of gm/); override with the GM_ROOT environment variable.
TMP is a scratch directory for intermediate files; override with GM_TMP.
Generated figures and LaTeX table fragments are written to paper/ and mlj/ under ROOT (created on import).
"""
import os
import tempfile

ROOT = os.environ.get("GM_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TMP = os.environ.get("GM_TMP", os.path.join(tempfile.gettempdir(), "gm"))
os.makedirs(TMP, exist_ok=True)
# output folders for generated figures (paper/figures) and LaTeX table fragments (paper/tables, mlj/tb, mlj/tables)
for _d in ("paper/figures", "paper/tables", "mlj/tb", "mlj/tables"):
    os.makedirs(os.path.join(ROOT, _d), exist_ok=True)
