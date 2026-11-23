"""v17: the consensus criterion of the GLMC paper (arXiv version, eq. 3 and Appendix F) in its recommended form, against
CV / hold-out / 2-fold CV / f-CMI, with cost accounting, in every regime of the benchmark.

LF_j = D_j + pibar_j (1 - (K-1)/K D_j),  D_j = P(m_j(X) != c(X)),  c = plurality of the modal predictions of a REFERENCE
POOL of candidates (which may be larger than the selection set, as in the paper: consensus of all 19 configurations,
selection among the 6 interpolators). One pair of disjoint half fits per candidate (the V2 fits), unlabelled pool of 500
test-distribution inputs; modal prediction = the two copies' common value, ties broken by the full-data model; pibar =
disagreement / 2.

Consensus variants (reference pool, voting):
  cR      all candidates of the dataset (every family), one vote per candidate (paper's default)
  cRf     all candidates of the dataset, one vote per family
  cRk     all candidates of the dataset, adaptive clustering (average linkage at disagreement 0.05, one vote per cluster
          with the cluster's own plurality, only if some cluster holds >= 1/3 of the voters; paper App. F)
  cS      the selection set only (e.g. the interpolators), one vote per candidate
  cSk     the selection set only, adaptive clustering
  cT      the candidate's own task (family grid), one vote per candidate (within-family settings)
Per-seed output: analysis/v17_long.csv (one row per selection problem x measure: rho, regret, cost relative to 5-fold CV)."""
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from .v16_analysis import data as data16, dec, regret
from .v7_analysis import load

A = "analysis"
BASE = ["v2", "v2s", "v2r2", "v2r2s", "cv2_v16", "cv_err", "holdout20", "train_err", "fcmi", "fcmi_bound_err", "fcmi_heldout_err", "clean_val_err"]
TCOL = {"v2": "t_v2", "v2s": "t_v2", "v2r2": "t_v2r2", "v2r2s": "t_v2r2", "cv2_v16": "t_v2", "cv_err": "t_cv_err", "holdout20": "t_holdout20",
        "train_err": None, "fcmi": "t_fcmi_v15", "fcmi_bound_err": "t_fcmi_v15", "fcmi_heldout_err": "t_fcmi_v15"}


def modes(g):
    P = [(dec(x), dec(y), dec(z)) for x, y, z in zip(g.p2a, g.p2b, g.p2f)]
    if any(p is None for t in P for p in t) or len({len(t[0]) for t in P}) != 1:
        return None, None
    A_ = np.array([t[0] for t in P]); B_ = np.array([t[1] for t in P]); F_ = np.array([t[2] for t in P])
    return np.where(A_ == B_, A_, F_), 0.5 * (A_ != B_).mean(1)


def plurality(M, w, K):
    votes = np.zeros((K, M.shape[1]))
    for j in range(len(M)):
        votes[M[j], np.arange(M.shape[1])] += w[j]
    return votes.argmax(0)


def consensus_ref(M, K, vote="cand", fam=None):
    if vote == "cand":
        return plurality(M, np.ones(len(M)), K)
    if vote == "fam":
        f = pd.Series(fam); return plurality(M, (1.0 / f.map(f.value_counts())).values, K)
    if len(M) < 3:
        return plurality(M, np.ones(len(M)), K)
    D = (M[:, None, :] != M[None, :, :]).mean(2)
    lab = fcluster(linkage(squareform(D, checks=False), "average"), 0.05, "distance")
    if np.bincount(lab).max() < len(M) / 3:
        return plurality(M, np.ones(len(M)), K)
    cm = np.array([plurality(M[lab == c], np.ones((lab == c).sum()), K) for c in np.unique(lab)])
    return plurality(cm, np.ones(len(cm)), K)


def lf(Ms, pis, c, K):
    D = (Ms != c).mean(1)
    return D + pis * (1 - (K - 1) / K * D)


def evaluate(rows, key, S, R, fam_R, extra=None, cost_ok=True):
    """S: selection frame, R: reference frame (S subset of R by index)."""
    T = S.test_err.values
    if len(S) < 4 or np.std(T) < 1e-9:
        return
    MR, pR = modes(R)
    if MR is None:
        return
    pos = {ix: i for i, ix in enumerate(R.index)}; si = np.array([pos[i] for i in S.index])
    K = int(MR.max()) + 1
    MS, pS = MR[si], pR[si]
    sc = {}
    sc["cR"] = lf(MS, pS, consensus_ref(MR, K), K)
    sc["cRf"] = lf(MS, pS, consensus_ref(MR, K, "fam", fam_R), K)
    sc["cRk"] = lf(MS, pS, consensus_ref(MR, K, "clu"), K)
    sc["cS"] = lf(MS, pS, consensus_ref(MS, K), K)
    sc["cSk"] = lf(MS, pS, consensus_ref(MS, K, "clu"), K)
    if extra is not None:
        sc.update(extra)
    for m in BASE:
        if m in S and S[m].notna().mean() >= 0.9:
            sc[m] = S[m].fillna(S[m].median()).values
    tcv = S.t_cv_err.sum() if "t_cv_err" in S and S.t_cv_err.notna().all() else np.nan
    for m, x in sc.items():
        x = np.asarray(x, float)
        if np.isnan(x).mean() > 0.1:
            continue
        cost = np.nan
        if cost_ok and np.isfinite(tcv) and tcv > 0:
            if m in ("cR", "cRf", "cRk", "cS", "cSk", "cT"):
                ref = R if m[1] == "R" else S
                cost = ref.t_v2.sum() / tcv if "t_v2" in ref else np.nan
            elif TCOL.get(m) and TCOL[m] in S:
                cost = S[TCOL[m]].sum() / tcv
        rows.append(dict(**key, measure=m, n_cand=len(S), n_ref=len(R),
                         rho=spearmanr(x, T).correlation if np.std(x) > 0 else 0.0, regret=regret(x, T), cost=cost))


def main():
    df = data16()
    try:
        v15 = pd.concat([load("results_v15").assign(src="main")], ignore_index=True)
        f = ["fcmi", "fcmi_bound_err", "fcmi_heldout_err", "t_fcmi"]
        v15 = v15[["dataset", "family", "config_id"] + [c for c in f if c in v15]].rename(columns={"t_fcmi": "t_fcmi_v15"})
        df = df.merge(v15, on=["dataset", "family", "config_id"], how="left")
        df.loc[~df.coll.isin(["internal", "external"]), ["fcmi", "fcmi_bound_err", "fcmi_heldout_err", "t_fcmi_v15"]] = np.nan
    except Exception as e:
        print("no v15", e)
    rows = []
    for (coll, ds), R in df.groupby(["coll", "dataset"]):
        fam = R.family.values
        lvl = R.dataset.str.extract(r"trnoise(\d+)")[0].iloc[0] if coll == "noise" else ""
        ip = R.train_err == 0
        base = dict(coll=coll, ds=ds, level=lvl)
        # cross-family
        if R.family.nunique() >= 2:
            evaluate(rows, dict(base, setting="cross-all", task=ds), R, R, fam)
            S = R[ip]
            if len(S) >= 4 and S.family.nunique() >= 2:
                evaluate(rows, dict(base, setting="cross-interp", task=ds), S, R, fam)
        # within family
        for f_, Tk in R.groupby("family"):
            MT, pT = modes(Tk)
            if MT is None:
                continue
            K = int(max(MT.max(), 1)) + 1
            cT = lf(MT, pT, consensus_ref(MT, K), K)
            evaluate(rows, dict(base, setting="within-all", task=f"{ds}/{f_}"), Tk, R, fam, extra={"cT": cT})
            ipT = (Tk.train_err == 0).values
            if ipT.sum() >= 4:
                evaluate(rows, dict(base, setting="within-interp", task=f"{ds}/{f_}"), Tk[ipT], R, fam, extra={"cT": cT[ipT]})
            if (~ipT).sum() >= 4:
                evaluate(rows, dict(base, setting="within-noninterp", task=f"{ds}/{f_}"), Tk[~ipT], R, fam, extra={"cT": cT[~ipT]})
    # poisoning: target = clean test error
    v = load("results_v16_poison"); b = load("results_poison")
    if len(v) and len(b):
        keep = ["dataset", "family", "config_id"] + [c for c in v.columns if c in ("v2", "v2r2", "cv2_v16", "t_v2", "t_v2r2") or c[:2] == "p2"]
        d = b.drop(columns=[c for c in keep[3:] if c in b], errors="ignore").merge(v[keep], on=["dataset", "family", "config_id"], how="inner")
        for (ds), R in d.groupby("dataset"):
            att = ds.split("__")[1] if "__" in ds else "clean"
            base = dict(coll="poison", ds=ds.split("__")[0], level=att)
            S = R[R.train_err == 0]
            if len(S) >= 4 and S.family.nunique() >= 2:
                evaluate(rows, dict(base, setting="cross-interp", task=ds), S, R, R.family.values, cost_ok=False)
            evaluate(rows, dict(base, setting="cross-all", task=ds), R, R, R.family.values, cost_ok=False)
            for f_, Tk in R.groupby("family"):
                ipT = (Tk.train_err == 0).values
                if ipT.sum() >= 4:
                    evaluate(rows, dict(base, setting="within-interp", task=f"{ds}/{f_}"), Tk[ipT], R, R.family.values, cost_ok=False)
    pd.DataFrame(rows).to_csv(f"{A}/v17_long.csv", index=False)
    print(len(rows))


if __name__ == "__main__":
    main()
