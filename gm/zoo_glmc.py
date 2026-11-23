"""v7: G-LMC nuisance score for the model zoo (already-trained extractors; the setting G-LMC was designed for).
Rebuilds the deterministic zoo of gm.zoo, computes D_perp,1 of each extractor's penultimate features on each target's
TRAINING set (T_hat = reference logistic regression on pixels, or the probe's own probabilities), plus the
prototype reconstruction size of the probe, and merges them into results_zoo/zoo.csv."""
import os
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from .zoo import sources, targets, build_zoo, feats
from .v7_measures import glmc_dperp, hart_prototypes


def main():
    seed = int(os.environ.get('GM_SEED', '0')); f = 'results_zoo/zoo.csv' if seed == 0 else f'results_zoo/zoo_s{seed}.csv'
    S = sources(); T = targets(); zoo = build_zoo(S, seed); rows = []
    for tname, (Xtr, ytr, Xte, yte) in T.items():
        ref = LogisticRegression(C=1.0, max_iter=3000).fit(Xtr.reshape(len(Xtr), -1), ytr).predict_proba(Xtr.reshape(len(Xtr), -1))
        for ext in zoo:
            F, _ = feats(ext["net"], Xtr); Z = np.nan_to_num(StandardScaler().fit_transform(F))
            pr = LogisticRegression(C=1.0, max_iter=2000).fit(Z, ytr)
            rows.append(dict(target=tname, extractor=ext["name"], glmc_dperp_ref=glmc_dperp(F, ref), glmc_dperp_self=glmc_dperp(F, pr.predict_proba(Z)),
                             glmc_dim=F.shape[1], proto_frac=hart_prototypes(Z, pr.predict(Z)) / len(ytr)))
        print("target", tname, flush=True)
    g = pd.DataFrame(rows); z = pd.read_csv(f)
    z = z.drop(columns=[c for c in g.columns if c in z and c not in ("target", "extractor")]).merge(g, on=["target", "extractor"], how="left")
    z.to_csv(f, index=False); print(z[["glmc_dperp_ref", "glmc_dperp_self", "proto_frac"]].describe().round(3))


if __name__ == "__main__":
    main()
