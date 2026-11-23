"""Fit the cross-family tree and ridge meta-models on all datasets and print them (for interpretation only)."""
import numpy as np, pandas as pd
from sklearn.tree import DecisionTreeRegressor, export_text
from sklearn.linear_model import Ridge
from gm.analyze import load, RESAMPLING, GENERIC
from gm.metamodel import build, META
df = load(); tm = pd.read_csv("analysis/task_meta.csv").set_index("task")
gen = [m for m in GENERIC if m not in RESAMPLING]
dx = df.assign(task=df.dataset + "/ALL", family="ALL")
tmx = tm.groupby("dataset")[META].mean(); tmx.index = tmx.index + "/ALL"
T = build(dx, gen, tmx)
X = np.vstack([T[k]["rank"] for k in T]); y = np.concatenate([T[k]["y"] for k in T])
t = DecisionTreeRegressor(max_depth=3, min_samples_leaf=20, random_state=0).fit(X, y)
txt = export_text(t, feature_names=gen, decimals=2)
Z = np.vstack([T[k]["ztask"] for k in T])
coef = pd.Series(Ridge(10).fit(Z, y).coef_, gen).sort_values(key=abs, ascending=False)
open("analysis/metamodel_crossfamily_tree.txt", "w").write(txt + "\nimportances:\n" +
    pd.Series(t.feature_importances_, gen).sort_values(ascending=False).round(3).to_string() +
    "\n\nridge (ztask) coefficients:\n" + coef.round(3).to_string())
print(txt); print(coef.round(3).head(6))

# pooled ridge on within-task ranks (Section 7.1 weights)
from gm.analyze import rank_features, MIN_MODELS
Xs, Ys = [], []
for k, g in dx.groupby("task"):
    if len(g) < MIN_MODELS or g.test_err.std() == 0:
        continue
    F, tt = rank_features(g, gen); Xs.append(F); Ys.append(tt)
w = pd.Series(Ridge(1.0).fit(np.vstack(Xs), np.concatenate(Ys)).coef_, gen).sort_values(key=abs, ascending=False)
open("analysis/metamodel_crossfamily_tree.txt", "a").write("\n\npooled ridge on ranks (alpha=1) weights:\n" + w.round(3).to_string())
print(w.round(2).head(5))
