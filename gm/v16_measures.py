"""v16: expressed information V (the "V measure" of the GLMC/TMLR paper, 'What interpolators store and what they
express') and its label-free consensus extension.

V(x) = H(h_W(x)): entropy over training samples of the prediction at a fresh input x. From a single dataset it is
estimated from copies of the candidate trained on DISJOINT parts of the training data (V2 in the paper: the two fold
models of 2-fold CV), evaluated on unlabelled inputs, with the Miller-Madow correction. With R = 2 copies, the plug-in
estimate is (1 + 1/(4 ln 2)) x the disagreement rate of the two copies, in bits.

Columns
  v2          V2 on an unlabelled pool of 500 inputs from the test distribution (labels never used), one random split
              into stratified halves (as in the paper)
  v2r2        mean of v2 over two independent random half-splits (variance-reduced; 4 half-sample fits)
  v2tr        TRAINING-DATA-ONLY variant: copies trained on two disjoint thirds of the training set, evaluated on the
              inputs of the remaining third (fresh for both copies), so no input outside the training set is used
  cv2_v16     2-fold CV error of the two half-sample copies (by-product, uses labels)
  p2a, p2b, p2f   predictions of the two half copies and of the full-data model on the pool (encoded strings);
  p3a, p3b, p3f   the same for the thirds variant on the held-out third: used for the consensus criterion (computed
              in the analysis, because it needs every candidate of a task)
Orientation: lower V = predicted better generalization.
"""
import time
import numpy as np

ALPH = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
MM2 = 1 + 1 / (4 * np.log(2))       # entropy (bits) of a 2-way split of 2 predictions + Miller-Madow correction
M_POOL = 500


def enc(p):
    return "p" + "".join(ALPH[int(v)] for v in p)      # prefixed so that CSV readers keep it a string


def _strat_parts(y, k, seed):
    rng = np.random.RandomState(seed)
    parts = [[] for _ in range(k)]
    for c in np.unique(y):
        idx = rng.permutation(np.where(y == c)[0])
        off = rng.randint(k)
        for j, i in enumerate(idx):
            parts[(j + off) % k].append(i)
    return [np.array(sorted(p)) for p in parts]


def v16_measures(model, fit_fn, X, y, ds, fam, seed=0):
    out = {}
    pred = lambda m, Z: np.asarray(m.predict(Z)).astype(int)
    rng = np.random.RandomState(1616)
    Xte = ds["Xte"]
    pool = Xte[rng.permutation(len(Xte))[:M_POOL]]
    t0 = time.perf_counter()
    dis = []
    for sp in (16, 17):
        A, B = _strat_parts(y, 2, sp)
        ma, mb = fit_fn(X[A], y[A]), fit_fn(X[B], y[B])
        pa, pb = pred(ma, pool), pred(mb, pool)
        dis.append(float(np.mean(pa != pb)))
        if sp == 16:
            out["p2a"], out["p2b"] = enc(pa), enc(pb)
            out["cv2_v16"] = float((np.sum(pred(ma, X[B]) != y[B]) + np.sum(pred(mb, X[A]) != y[A])) / len(y))
            out["t_v2"] = time.perf_counter() - t0
    out["v2"] = MM2 * dis[0]; out["v2r2"] = MM2 * float(np.mean(dis))
    out["t_v2r2"] = time.perf_counter() - t0
    if model is not None:
        out["p2f"] = enc(pred(model, pool))
    t0 = time.perf_counter()
    A, B, C = _strat_parts(y, 3, 18)
    C = C[np.random.RandomState(19).permutation(len(C))[:M_POOL]]
    ma, mb = fit_fn(X[A], y[A]), fit_fn(X[B], y[B])
    pa, pb = pred(ma, X[C]), pred(mb, X[C])
    out["v2tr"] = MM2 * float(np.mean(pa != pb))
    out["p3a"], out["p3b"] = enc(pa), enc(pb)
    if model is not None:
        out["p3f"] = enc(pred(model, X[C]))
    out["t_v2tr"] = time.perf_counter() - t0
    return out
