"""V alone and base alone in the v16_combos settings -> analysis/v16_combos_alone.csv"""
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from .v16_analysis import data, regret
from .v16_combos import settings, BASES, VS
rows = []
df = data()
for s, tasks in settings(df).items():
    for k, coll, ds, g in tasks:
        if len(g) < 4 or g.test_err.std() == 0: continue
        for m in BASES + VS:
            if m not in g or g[m].notna().mean() < 0.9: continue
            x = g[m].fillna(g[m].median()).values
            rows.append(dict(setting=s, m=m, coll=coll, rho=spearmanr(x, g.test_err).correlation if np.std(x) > 0 else 0, reg=regret(x, g.test_err.values)))
pd.DataFrame(rows).groupby(["setting", "m", "coll"]).agg(n=("rho", "size"), rho=("rho", "mean"), reg=("reg", "mean")).reset_index().to_csv("analysis/v16_combos_alone.csv", index=False)
